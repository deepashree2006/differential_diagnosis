"""Evidence Verification Engine orchestrating deterministic checks across CaseView & Bayesian outputs."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from src.common.clock import Clock, IdFactory, SequentialIdFactory, SystemClock
from src.common.models import CaseView, FindingNode
from src.common.types import (
    Assertion,
    ConfirmationStatus,
    EdgeType,
    MappingStatus,
    TrustTier,
    ValidationStatus,
)
from src.graph.client import GraphClient
from src.graph.schema_validation import GraphSchemaValidator
from src.reasoning.kb import KnowledgeBase
from src.reasoning.models import BayesianCohortResult, BayesianConditionResult
from src.verifiers.base import VerdictSchemaValidator, Verifier
from src.verifiers.consistency_checker import ConsistencyAndProvenanceChecker
from src.verifiers.kb_link_checker import KBLinkChecker
from src.verifiers.lab_interpreter import LabInterpreterVerifier
from src.verifiers.mnm_status_verifier import MNMStatusVerifier
from src.verifiers.models import (
    Claim,
    EvidenceVerificationOutcome,
    EvidenceVerificationReport,
    FindingVerificationRecord,
    Verdict,
    VerdictResult,
)

if TYPE_CHECKING:
    from src.safety.kb_rules import MustNotMissRuleSet

_TRUSTED_TIERS = frozenset({TrustTier.T1, TrustTier.T2, TrustTier.T3, TrustTier.T4, TrustTier.T5})


class EvidenceVerificationEngine:
    """Deterministic Evidence Verification Engine (P1-4).

    Verifies provenance, source traceability, schema validity, Checkpoint 1 status,
    trust tier, mapping status, contradictions, duplicates, and claims across a
    read-only CaseView (and optional BayesianConditionResult/BayesianCohortResult).

    Never alters Case Graph data, never promotes unverified/unapproved items to
    `clinically_approved=True`, and never emits diagnostic verdicts.
    """

    engine_version: str = "evidence-verifier@0.1.0"

    def __init__(
        self,
        kb: KnowledgeBase,
        *,
        verifiers: list[Verifier] | None = None,
        mnm_rules: MustNotMissRuleSet | None = None,
        clock: Clock | None = None,
        id_factory: IdFactory | None = None,
        require_clinically_approved_kb: bool = True,
        require_clinically_approved_rules: bool | None = None,
    ) -> None:
        self.kb = kb
        self.clock = clock or SystemClock()
        self.id_factory = id_factory or SequentialIdFactory()
        self._finding_validator = GraphSchemaValidator()
        self._verdict_validator = VerdictSchemaValidator()
        mnm_require_approved = (
            require_clinically_approved_kb
            if require_clinically_approved_rules is None
            else require_clinically_approved_rules
        )
        self.verifiers: list[Verifier] = verifiers or [
            KBLinkChecker(
                id_factory=self.id_factory,
                require_clinically_approved_kb=require_clinically_approved_kb,
            ),
            ConsistencyAndProvenanceChecker(
                id_factory=self.id_factory,
                schema_validator=self._finding_validator,
            ),
            LabInterpreterVerifier(
                id_factory=self.id_factory,
                require_clinically_approved_kb=require_clinically_approved_kb,
            ),
            MNMStatusVerifier(
                mnm_rules=mnm_rules,
                id_factory=self.id_factory,
                require_clinically_approved_rules=mnm_require_approved,
            ),
        ]

    def verify_from_graph(
        self,
        graph_client: GraphClient,
        *,
        claims: list[Claim] | None = None,
        bayesian_results: BayesianCohortResult | list[BayesianConditionResult] | None = None,
    ) -> EvidenceVerificationReport:
        """Read-only entrypoint taking a GraphClient (calls only `.view()`, never mutates Case Graph)."""
        return self.verify_case(
            graph_client.view(),
            claims=claims,
            bayesian_results=bayesian_results,
        )

    def verify_claim(self, claim: Claim, view: CaseView) -> list[Verdict]:
        """Run applicable verifiers on `claim` with deterministic-wins rule & schema checks."""
        raw_verdicts: list[Verdict] = []
        for verifier in self.verifiers:
            if claim.type not in verifier.handles:
                continue
            verdict = verifier.verify(claim, view, self.kb)
            self._verdict_validator.validate(verdict)
            raw_verdicts.append(verdict)

        # Deterministic verifiers win if deterministic and non-deterministic verdicts disagree
        det_verdicts = [v for v in raw_verdicts if v.deterministic and v.result != VerdictResult.NOT_APPLICABLE]
        if det_verdicts:
            return det_verdicts
        return raw_verdicts

    def verify_case(
        self,
        view: CaseView,
        *,
        claims: list[Claim] | None = None,
        bayesian_results: BayesianCohortResult | list[BayesianConditionResult] | None = None,
    ) -> EvidenceVerificationReport:
        """Audit all Case Graph findings, verify supplied claims, and validate Bayesian alignment."""
        now = self.clock.now()
        sources_by_id = {s.id: s for s in view.sources}
        derived_edges_by_finding: dict[str, list[str]] = defaultdict(list)
        contradiction_nodes: set[str] = set()

        for edge in view.edges:
            if edge.type == EdgeType.DERIVED_FROM:
                derived_edges_by_finding[edge.src].append(edge.dst)
            elif edge.type in {EdgeType.CONTRADICTS, EdgeType.CONTRADICTED_BY}:
                contradiction_nodes.add(edge.src)
                if edge.type == EdgeType.CONTRADICTS:
                    contradiction_nodes.add(edge.dst)

        # Identify duplicate concepts and opposing polarity pairs
        concept_occurrences: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        polarity_by_concept: dict[tuple[str, str], set[Assertion]] = defaultdict(set)
        for fn in view.finding_nodes:
            f = fn.finding
            concept_occurrences[(f.code.system, f.code.code, f.assertion.value)].append(fn.id)
            if f.assertion in {Assertion.PRESENT, Assertion.ABSENT}:
                polarity_by_concept[(f.code.system, f.code.code)].add(f.assertion)

        duplicate_ids: set[str] = set()
        for fids in concept_occurrences.values():
            if len(fids) > 1:
                # Keep first deterministic occurrence as primary; subsequent identical entries flagged DUPLICATE
                duplicate_ids.update(fids[1:])

        opposing_concept_keys = {
            key for key, pols in polarity_by_concept.items() if len(pols) > 1
        }

        audits: list[FindingVerificationRecord] = []
        verified_ids: list[str] = []
        caveated_ids: list[str] = []
        unverified_ids: list[str] = []
        contradicted_ids: list[str] = []
        duplicate_out_ids: list[str] = []
        rejected_ids: list[str] = []
        missing_findings: list[str] = []
        contains_unapproved = False

        for fn in view.finding_nodes:
            audit = self._audit_finding(
                fn=fn,
                view=view,
                sources_by_id=sources_by_id,
                derived_edges=derived_edges_by_finding.get(fn.id, []),
                is_contradicted=(
                    fn.id in contradiction_nodes
                    or (fn.finding.code.system, fn.finding.code.code) in opposing_concept_keys
                ),
                is_duplicate=(fn.id in duplicate_ids),
                verified_at=now,
            )
            audits.append(audit)
            if not audit.clinically_approved:
                contains_unapproved = True
            if fn.missing_fields or fn.finding.assertion == Assertion.UNKNOWN:
                missing_findings.append(fn.id)

            if audit.outcome == EvidenceVerificationOutcome.VERIFIED:
                verified_ids.append(fn.id)
            elif audit.outcome == EvidenceVerificationOutcome.VERIFIED_WITH_CAVEATS:
                caveated_ids.append(fn.id)
            elif audit.outcome == EvidenceVerificationOutcome.UNVERIFIED:
                unverified_ids.append(fn.id)
            elif audit.outcome == EvidenceVerificationOutcome.CONTRADICTED:
                contradicted_ids.append(fn.id)
            elif audit.outcome == EvidenceVerificationOutcome.DUPLICATE:
                duplicate_out_ids.append(fn.id)
            elif audit.outcome == EvidenceVerificationOutcome.REJECTED:
                rejected_ids.append(fn.id)

        # Verify claims & track unsupported claims
        all_verdicts: list[Verdict] = []
        unsupported_claims: list[str] = []
        for claim in claims or []:
            verdicts = self.verify_claim(claim, view)
            all_verdicts.extend(verdicts)
            if not verdicts or all(
                v.result in {VerdictResult.UNVERIFIABLE, VerdictResult.REFUTE, VerdictResult.NOT_APPLICABLE}
                for v in verdicts
            ):
                unsupported_claims.append(claim.claim_id)

        # Verify alignment with optional BayesianConditionResult / BayesianCohortResult
        alignment_issues = self._check_bayesian_alignment(
            audits=audits,
            bayesian_results=bayesian_results,
        )
        if bayesian_results is not None:
            cond_list = (
                list(bayesian_results.results.values())
                if isinstance(bayesian_results, BayesianCohortResult)
                else bayesian_results
            )
            if any(cr.contains_unapproved_evidence for cr in cond_list):
                contains_unapproved = True

        return EvidenceVerificationReport(
            encounter_id=view.encounter_id,
            verifier_engine_version=self.engine_version,
            evaluated_at=now,
            finding_audits=audits,
            claim_verdicts=all_verdicts,
            verified_finding_ids=verified_ids,
            caveated_finding_ids=caveated_ids,
            unverified_finding_ids=unverified_ids,
            contradicted_finding_ids=contradicted_ids,
            duplicate_finding_ids=duplicate_out_ids,
            rejected_finding_ids=rejected_ids,
            missing_findings=missing_findings,
            unsupported_claims=unsupported_claims,
            bayesian_alignment_issues=alignment_issues,
            contains_unapproved_evidence=contains_unapproved,
        )

    def _audit_finding(
        self,
        *,
        fn: FindingNode,
        view: CaseView,
        sources_by_id: dict,
        derived_edges: list[str],
        is_contradicted: bool,
        is_duplicate: bool,
        verified_at,
    ) -> FindingVerificationRecord:
        f = fn.finding
        tr = fn.traceability
        issues: list[str] = []
        uncertainty = list(tr.uncertainty_flags)

        # 1. Schema validity
        schema_valid = True
        try:
            self._finding_validator.validate_finding(f)
        except Exception as exc:
            schema_valid = False
            issues.append(f"Schema validation failure: {exc}")

        # 2. Provenance & Source traceability
        provenance_valid = bool(f.provenance.source_id.strip() and f.provenance.extractor.strip() and tr.original_source_id.strip())
        if not provenance_valid:
            issues.append("Missing provenance source_id or extractor.")

        # SourceNode + DERIVED_FROM edge OR fhir_resource / source_id trace
        source_refs: list[str] = []
        for sid in derived_edges:
            if sid in sources_by_id:
                snode = sources_by_id[sid]
                source_refs.append(snode.file_or_resource_id)
        if f.provenance.fhir_resource:
            source_refs.append(f.provenance.fhir_resource)
        elif tr.original_record_id:
            source_refs.append(tr.original_record_id)

        source_traceable = bool(derived_edges) or bool(f.provenance.fhir_resource) or bool(tr.ingestion_record_id)
        if not source_traceable:
            issues.append("Missing traceable source node or resource reference.")

        # 3. Checkpoint 1 & rejection status
        cp1_ok = tr.validation_status in {
            ValidationStatus.ACCEPTED,
            ValidationStatus.ACCEPTED_WITH_WARNINGS,
        }
        if not cp1_ok:
            issues.append(f"Blocked by Checkpoint 1 status '{tr.validation_status.value}'.")
        if f.confirmation.status == ConfirmationStatus.REJECTED:
            issues.append("Finding explicitly rejected by clinician.")

        # 4. Terminology mapping status
        if tr.mapping_status in {MappingStatus.PROVISIONAL, MappingStatus.UNMAPPED, MappingStatus.PENDING, MappingStatus.UNKNOWN}:
            uncertainty.append(f"terminology_{tr.mapping_status.value.lower()}")
            issues.append(f"Terminology mapping status is '{tr.mapping_status.value}'.")

        # 5. Missingness / unknown / unapproved / T6
        if fn.missing_fields:
            uncertainty.append(f"missing_fields:{','.join(fn.missing_fields)}")
        if f.assertion == Assertion.UNKNOWN:
            uncertainty.append("unknown_assertion")
            issues.append("Finding assertion is 'unknown'.")
        if f.trust_tier not in _TRUSTED_TIERS:
            uncertainty.append("unconfirmed_t6_tier")
            issues.append("Trust tier T6 is unconfirmed.")
        if not tr.clinically_approved:
            uncertainty.append("clinically_unapproved")

        # Determine final outcome cleanly without ever promoting unverified items
        if not schema_valid or not provenance_valid or not source_traceable or not cp1_ok or f.confirmation.status == ConfirmationStatus.REJECTED:
            outcome = EvidenceVerificationOutcome.REJECTED
        elif is_contradicted:
            outcome = EvidenceVerificationOutcome.CONTRADICTED
            issues.append("Finding has unresolved contradiction in CaseView.")
        elif is_duplicate:
            outcome = EvidenceVerificationOutcome.DUPLICATE
            issues.append("Duplicate finding for same concept and assertion.")
        elif f.trust_tier not in _TRUSTED_TIERS or f.assertion == Assertion.UNKNOWN:
            outcome = EvidenceVerificationOutcome.UNVERIFIED
        elif tr.validation_status == ValidationStatus.ACCEPTED_WITH_WARNINGS or tr.mapping_status != MappingStatus.VERIFIED or fn.missing_fields or not tr.clinically_approved:
            outcome = EvidenceVerificationOutcome.VERIFIED_WITH_CAVEATS
        else:
            outcome = EvidenceVerificationOutcome.VERIFIED

        return FindingVerificationRecord(
            finding_id=fn.id,
            outcome=outcome,
            trust_tier=f.trust_tier,
            checkpoint1_status=tr.validation_status,
            mapping_status=tr.mapping_status,
            review_status=tr.review_status,
            clinically_approved=tr.clinically_approved,
            provenance_valid=provenance_valid,
            source_traceable=source_traceable,
            schema_valid=schema_valid,
            issues=issues,
            source_refs=list(dict.fromkeys(source_refs)),
            uncertainty_flags=list(dict.fromkeys(uncertainty)),
            verified_at=verified_at,
        )

    @staticmethod
    def _check_bayesian_alignment(
        *,
        audits: list[FindingVerificationRecord],
        bayesian_results: BayesianCohortResult | list[BayesianConditionResult] | None,
    ) -> list[str]:
        if bayesian_results is None:
            return []
        cond_list = (
            list(bayesian_results.results.values())
            if isinstance(bayesian_results, BayesianCohortResult)
            else bayesian_results
        )
        audit_by_id = {a.finding_id: a for a in audits}
        disallowed_outcomes = {
            EvidenceVerificationOutcome.REJECTED,
            EvidenceVerificationOutcome.UNVERIFIED,
            EvidenceVerificationOutcome.CONTRADICTED,
            EvidenceVerificationOutcome.DUPLICATE,
        }
        alignment_issues: list[str] = []
        for cr in cond_list:
            for used in cr.evidence_used:
                for fid in used.finding_ids:
                    rec = audit_by_id.get(fid)
                    if rec is None:
                        alignment_issues.append(
                            f"Bayesian result '{cr.condition_id}' used unknown finding '{fid}' absent from CaseView."
                        )
                    elif rec.outcome in disallowed_outcomes:
                        alignment_issues.append(
                            f"Bayesian result '{cr.condition_id}' used finding '{fid}' whose verification outcome is '{rec.outcome.value}'."
                        )
        return alignment_issues
