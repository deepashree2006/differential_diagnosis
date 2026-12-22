"""Deterministic MedAgents Orchestrator State Machine coordinating all pipeline stages."""

import math
from collections.abc import Callable
from typing import Literal

from src.common.clock import Clock, IdFactory, SequentialIdFactory, SystemClock
from src.common.errors import SourceUnavailableError
from src.common.models import CaseView, Hypothesis, HypothesisCode, LRTrailEntry
from src.common.types import (
    Band,
    ClaimType,
    ConfirmationStatus,
    TrustTier,
    ValidationStatus,
    VerdictResult,
)
from src.graph import CaseGraphStore, GraphClient, IngestionGraphAdapter, SQLiteCaseGraphStore
from src.ingestion.checkpoint1 import Checkpoint1Verifier
from src.ingestion.pipeline import IngestionPipeline
from src.orchestrator.models import (
    TERMINAL_STATES,
    ClinicianReviewBundle,
    InvalidStateTransitionError,
    OrchestratorAuditEvent,
    OrchestratorRun,
    OrchestratorState,
    PatientInputPayload,
)
from src.orchestrator.state_machine import OrchestratorRunStore, validate_transition
from src.reasoning import BayesianReasoningEngine, KnowledgeBase
from src.reasoning.bayes import clip_lr
from src.reasoning.matcher import check_lr_eligibility, partition_case_findings
from src.safety import MustNotMissRuleSet, MustNotMissSafetyEngine
from src.verifiers import Claim, EvidenceVerificationEngine


class MedAgentsOrchestrator:
    """Deterministic state machine coordinating intake, ingestion/CP1, graph, verification, Bayes, and MNM safety."""

    orchestrator_version: str = "orchestrator@0.1.0"

    def __init__(
        self,
        *,
        kb: KnowledgeBase,
        mnm_rules: MustNotMissRuleSet,
        graph_store: CaseGraphStore | None = None,
        run_store: OrchestratorRunStore | None = None,
        ingestion_pipeline: IngestionPipeline | None = None,
        verifier_engine: EvidenceVerificationEngine | None = None,
        bayesian_engine: BayesianReasoningEngine | None = None,
        safety_engine: MustNotMissSafetyEngine | None = None,
        clock: Clock | None = None,
        id_factory: IdFactory | None = None,
        max_retries: int = 2,
        strict_checkpoint_1: bool = True,
        require_clinically_approved_kb: bool = True,
        require_clinically_approved_rules: bool = True,
    ) -> None:
        self.clock = clock or SystemClock()
        self.id_factory = id_factory or SequentialIdFactory()
        self.kb = kb
        self.mnm_rules = mnm_rules
        self.graph_store = graph_store or SQLiteCaseGraphStore(":memory:")
        self.run_store = run_store or OrchestratorRunStore(":memory:")
        self.max_retries = max_retries
        self.strict_checkpoint_1 = strict_checkpoint_1

        self.ingestion = ingestion_pipeline or IngestionPipeline(
            clock=self.clock,
            id_factory=self.id_factory,
            emit_logs=False,
        )
        self.graph_adapter = IngestionGraphAdapter()
        self.verifier = verifier_engine or EvidenceVerificationEngine(
            kb,
            mnm_rules=mnm_rules,
            clock=self.clock,
            id_factory=self.id_factory,
            require_clinically_approved_kb=require_clinically_approved_kb,
            require_clinically_approved_rules=require_clinically_approved_rules,
        )
        self.bayesian = bayesian_engine or BayesianReasoningEngine(
            kb,
            clock=self.clock,
            require_clinically_approved_kb=require_clinically_approved_kb,
        )
        self.safety = safety_engine or MustNotMissSafetyEngine(
            mnm_rules,
            clock=self.clock,
            require_clinically_approved_rules=require_clinically_approved_rules,
        )

    def _component_versions(self) -> dict[str, str]:
        return {
            "orchestrator": self.orchestrator_version,
            "kb": self.kb.version,
            "mnm_rules": self.mnm_rules.version,
            "verifier": self.verifier.engine_version,
            "bayesian": self.bayesian.engine_version,
            "safety": self.safety.engine_version,
        }

    def start_run(self, payload: PatientInputPayload) -> OrchestratorRun:
        """Create a new OrchestratorRun at INTAKE and persist initial state."""
        now = self.clock.now()
        run = OrchestratorRun(
            run_id=self.id_factory.new_id("orch"),
            encounter_id=payload.encounter_id,
            patient_id=payload.patient_id,
            state=OrchestratorState.INTAKE,
            max_retries=self.max_retries,
            versions=self._component_versions(),
            started_at=now,
            updated_at=now,
        )
        self.run_store.save(run)
        return run

    def transition(
        self,
        run: OrchestratorRun,
        to_state: OrchestratorState,
        *,
        action: str,
        status: Literal["OK", "RETRY", "PAUSED", "BLOCKED", "ESCALATED", "FAILED"] = "OK",
        details: str,
        attempt: int = 1,
    ) -> OrchestratorRun:
        """Validate and perform a single state transition with immutable audit logging."""
        validate_transition(run.state, to_state)
        now = self.clock.now()
        event = OrchestratorAuditEvent(
            event_id=self.id_factory.new_id("oev"),
            run_id=run.run_id,
            encounter_id=run.encounter_id,
            at=now,
            from_state=run.state,
            to_state=to_state,
            attempt=attempt,
            action=action,
            status=status,
            details=details,
            versions=run.versions,
        )
        run.state = to_state
        run.updated_at = now
        run.audit_trail.append(event)
        self.run_store.save(run)
        return run

    def run_to_completion(self, payload: PatientInputPayload) -> OrchestratorRun:
        """Execute deterministic state transitions until a terminal or paused state is reached."""
        run = self.start_run(payload)
        while run.state not in TERMINAL_STATES and run.state != OrchestratorState.CONFIRM_PAUSE:
            run = self.step(run, payload)
        return run

    def resume_after_checkpoint_1(
        self,
        run: OrchestratorRun,
        payload: PatientInputPayload,
        *,
        confirm_after_graph: bool = True,
        clinician_id: str = "clinician-review",
    ) -> OrchestratorRun:
        """Resume a run paused at CONFIRM_PAUSE, persist graph, and optionally confirm findings."""
        if run.state != OrchestratorState.CONFIRM_PAUSE:
            raise InvalidStateTransitionError(
                f"Cannot resume run '{run.run_id}' from state '{run.state.value}'; expected CONFIRM_PAUSE."
            )
        run.paused_reason = None
        self.transition(
            run,
            OrchestratorState.UPDATE_GRAPH,
            action="checkpoint_1_resume",
            details=f"Resumed by '{clinician_id}' after Checkpoint 1 pause.",
        )
        while run.state not in TERMINAL_STATES:
            if run.state == OrchestratorState.UPDATE_GRAPH:
                self._step_update_graph(run, payload)
                if confirm_after_graph and run.state == OrchestratorState.VERIFY:
                    cp1 = GraphClient(
                        "checkpoint_1",
                        "0.1.0",
                        run.encounter_id,
                        self.graph_store,
                        clock=self.clock,
                        id_factory=self.id_factory,
                    )
                    for fn in cp1.view().finding_nodes:
                        if fn.finding.trust_tier == TrustTier.T6:
                            cp1.confirm_finding(
                                fn.id,
                                by=clinician_id,
                                status=ConfirmationStatus.CONFIRMED,
                                new_trust_tier=TrustTier.T1,
                            )
                continue
            run = self.step(run, payload)
        return run

    def step(self, run: OrchestratorRun, payload: PatientInputPayload) -> OrchestratorRun:
        """Execute exactly one deterministic state transition step."""
        if run.state in TERMINAL_STATES or run.state == OrchestratorState.CONFIRM_PAUSE:
            return run

        if run.state == OrchestratorState.INTAKE:
            return self._step_intake(run, payload)
        if run.state == OrchestratorState.INGEST_AND_CHECKPOINT_1:
            return self._step_ingest_and_checkpoint_1(run, payload)
        if run.state == OrchestratorState.UPDATE_GRAPH:
            return self._step_update_graph(run, payload)
        if run.state == OrchestratorState.VERIFY:
            return self._step_verify(run, payload)
        if run.state == OrchestratorState.SCORE:
            return self._step_score(run, payload)
        if run.state == OrchestratorState.SAFETY_CHECK:
            return self._step_safety_check(run)
        if run.state == OrchestratorState.ESCALATE:
            return self._step_escalate(run)
        if run.state == OrchestratorState.PREPARE_OUTPUT:
            return self._step_prepare_output(run)

        raise InvalidStateTransitionError(f"Unhandled orchestrator state: {run.state.value}")

    def _step_intake(self, run: OrchestratorRun, payload: PatientInputPayload) -> OrchestratorRun:
        if not payload.encounter_id.strip() or not payload.patient_id.strip():
            run.error_message = "Encounter ID and Patient ID are required at INTAKE."
            return self.transition(
                run,
                OrchestratorState.FAILED,
                action="validate_intake",
                status="FAILED",
                details=run.error_message,
            )
        has_sources = bool(
            payload.csv_files
            or payload.json_files
            or payload.fhir_bundle_dict is not None
            or payload.pre_ingested_records is not None
        )
        if not has_sources:
            run.error_message = "No patient input data sources supplied at INTAKE."
            return self.transition(
                run,
                OrchestratorState.FAILED,
                action="validate_intake",
                status="FAILED",
                details=run.error_message,
            )
        return self.transition(
            run,
            OrchestratorState.INGEST_AND_CHECKPOINT_1,
            action="validate_intake",
            details="Patient input payload validated at INTAKE.",
        )

    def _step_ingest_and_checkpoint_1(
        self, run: OrchestratorRun, payload: PatientInputPayload
    ) -> OrchestratorRun:
        def _do_ingest():
            if payload.pre_ingested_records is not None:
                records = list(payload.pre_ingested_records)
                report = payload.pre_checkpoint_report or Checkpoint1Verifier(
                    clock=self.clock
                ).verify(records, run_id=run.run_id, fail_on_rejected=self.strict_checkpoint_1)
                return records, report

            all_records = []
            for csv_path in payload.csv_files:
                res = self.ingestion.run_csv_file(csv_path, fail_on_rejected=False)
                all_records.extend(res.records)
            for json_path in payload.json_files:
                res = self.ingestion.run_json_file(json_path, fail_on_rejected=False)
                all_records.extend(res.records)
            if payload.fhir_bundle_dict is not None:
                recs = self.ingestion.fhir.ingest_bundle_dict(
                    payload.fhir_bundle_dict,
                    run_id=run.run_id,
                )
                all_records.extend(recs)

            report = Checkpoint1Verifier(clock=self.clock).verify(
                all_records,
                run_id=run.run_id,
                fail_on_rejected=self.strict_checkpoint_1,
            )
            return all_records, report

        try:
            records, report = self._run_with_retry(
                run,
                stage_name=OrchestratorState.INGEST_AND_CHECKPOINT_1.value,
                fn=_do_ingest,
            )
        except Exception as exc:
            run.error_message = f"Ingestion failed after retries: {exc}"
            return self.transition(
                run,
                OrchestratorState.FAILED,
                action="ingest_and_checkpoint_1",
                status="FAILED",
                details=run.error_message,
                attempt=run.attempt_counts.get(OrchestratorState.INGEST_AND_CHECKPOINT_1.value, 1),
            )

        run.ingested_records = records
        run.checkpoint_report = report
        allowed = {ValidationStatus.ACCEPTED, ValidationStatus.ACCEPTED_WITH_WARNINGS}
        run.passed_records = [r for r in records if r.validation_status in allowed]

        if (self.strict_checkpoint_1 and not report.passed) or not run.passed_records:
            reasons = "; ".join(report.blocking_reasons) or "Zero records cleared Checkpoint 1."
            run.error_message = f"Checkpoint 1 rejected batch: {reasons}"
            return self.transition(
                run,
                OrchestratorState.REJECTED,
                action="checkpoint_1_gate",
                status="BLOCKED",
                details=run.error_message,
            )

        if payload.pause_for_checkpoint_1_confirmation:
            run.paused_reason = "checkpoint_1"
            return self.transition(
                run,
                OrchestratorState.CONFIRM_PAUSE,
                action="checkpoint_1_pause",
                status="PAUSED",
                details="Paused for clinician Checkpoint 1 confirmation.",
            )

        return self.transition(
            run,
            OrchestratorState.UPDATE_GRAPH,
            action="checkpoint_1_gate",
            details=f"Checkpoint 1 cleared {len(run.passed_records)}/{len(records)} records.",
        )

    def _step_update_graph(
        self, run: OrchestratorRun, payload: PatientInputPayload
    ) -> OrchestratorRun:
        try:
            ing_client = GraphClient(
                "ingestion",
                "0.1.0",
                run.encounter_id,
                self.graph_store,
                clock=self.clock,
                id_factory=self.id_factory,
            )
            if not self.graph_store.case_exists(run.encounter_id):
                self.graph_adapter.ensure_case_from_record(
                    ing_client,
                    run.passed_records[0],
                    patient_id=payload.patient_id,
                    context=payload.context,
                    checkpoint_report=run.checkpoint_report,
                )

            created_findings = 0
            for rec in run.passed_records:
                nodes = self.graph_adapter.ingest_record_to_case(
                    ing_client,
                    rec,
                    checkpoint_report=run.checkpoint_report,
                )
                created_findings += len(nodes)
        except Exception as exc:
            run.error_message = f"Case Graph persistence failed: {exc}"
            return self.transition(
                run,
                OrchestratorState.FAILED,
                action="update_case_graph",
                status="FAILED",
                details=run.error_message,
            )

        if created_findings == 0 and not ing_client.view().finding_nodes:
            run.error_message = "No clinical findings available in Case Graph after ingestion."
            return self.transition(
                run,
                OrchestratorState.INSUFFICIENT_EVIDENCE,
                action="update_case_graph",
                status="BLOCKED",
                details=run.error_message,
            )

        return self.transition(
            run,
            OrchestratorState.VERIFY,
            action="update_case_graph",
            details=f"Persisted {created_findings} FindingNode(s) into isolated Case Graph.",
        )

    def _step_verify(self, run: OrchestratorRun, payload: PatientInputPayload) -> OrchestratorRun:
        try:
            ver_client = GraphClient(
                "verifiers",
                "0.1.0",
                run.encounter_id,
                self.graph_store,
                clock=self.clock,
                id_factory=self.id_factory,
            )
            view_now = ver_client.view()
            auto_claims = self._build_kb_claims(view_now, payload)
            effective_claims: list[Claim] = []
            seen_claim_ids: set[str] = set()
            for cl in [*payload.claims, *auto_claims]:
                if cl.claim_id not in seen_claim_ids:
                    seen_claim_ids.add(cl.claim_id)
                    effective_claims.append(cl)

            report = self.verifier.verify_from_graph(ver_client, claims=effective_claims)
            run.verification_report = report
            if payload.persist_graph_artifacts and effective_claims:
                proposer_client = GraphClient(
                    "proposer",
                    "0.1.0",
                    run.encounter_id,
                    self.graph_store,
                    clock=self.clock,
                    id_factory=self.id_factory,
                )
                kb_client = GraphClient(
                    "kb_lookup",
                    "0.1.0",
                    run.encounter_id,
                    self.graph_store,
                    clock=self.clock,
                    id_factory=self.id_factory,
                )
                existing_hyp_ids = {h.id for h in view_now.hypotheses}
                existing_claim_ids = {c.claim_id for c in view_now.claims}
                for cl in effective_claims:
                    if cl.hypothesis_id and cl.hypothesis_id not in existing_hyp_ids:
                        if self._ensure_kb_hypothesis(kb_client, run.encounter_id, cl.hypothesis_id):
                            existing_hyp_ids.add(cl.hypothesis_id)
                    if cl.claim_id not in existing_claim_ids:
                        proposer_client.add_claim(cl)
                        existing_claim_ids.add(cl.claim_id)
                existing_verdict_ids = {v.verdict_id for v in ver_client.view().verdicts}
                existing_verdict_claims = {v.claim_id for v in ver_client.view().verdicts}
                for vd in report.claim_verdicts:
                    if (
                        vd.verdict_id not in existing_verdict_ids
                        and vd.claim_id not in existing_verdict_claims
                    ):
                        ver_client.add_verdict(vd)
                        existing_verdict_ids.add(vd.verdict_id)
                        existing_verdict_claims.add(vd.claim_id)
        except Exception as exc:
            run.error_message = f"Evidence verification failed: {exc}"
            return self.transition(
                run,
                OrchestratorState.FAILED,
                action="verify_evidence",
                status="FAILED",
                details=run.error_message,
            )

        return self.transition(
            run,
            OrchestratorState.SCORE,
            action="verify_evidence",
            details=(
                f"Verified {len(report.verified_finding_ids)} clean, "
                f"{len(report.caveated_finding_ids)} caveated, "
                f"{len(report.unverified_finding_ids)} unverified, "
                f"{len(report.rejected_finding_ids)} rejected findings."
            ),
        )

    def _step_score(self, run: OrchestratorRun, payload: PatientInputPayload) -> OrchestratorRun:
        try:
            scorer_client = GraphClient(
                "scorer",
                "0.1.0",
                run.encounter_id,
                self.graph_store,
                clock=self.clock,
                id_factory=self.id_factory,
            )
            cohort = self.bayesian.evaluate_conditions(
                scorer_client.view(),
                condition_identifiers=payload.condition_identifiers,
                normalization_mode=payload.normalization_mode,
                illness_day=payload.illness_day,
            )
            run.bayesian_results = cohort
            if payload.persist_graph_artifacts:
                self._persist_hypotheses_and_scores(run.encounter_id, cohort)

            # Post-score Bayesian alignment verification (strictly read-only on Case Graph)
            ver_client = GraphClient(
                "verifiers",
                "0.1.0",
                run.encounter_id,
                self.graph_store,
                clock=self.clock,
                id_factory=self.id_factory,
            )
            ver_view = ver_client.view()
            post_claims = (
                list(ver_view.claims)
                if payload.persist_graph_artifacts and ver_view.claims
                else payload.claims
            )
            post_score_report = self.verifier.verify_from_graph(
                ver_client,
                claims=post_claims,
                bayesian_results=cohort,
            )
            run.verification_report = post_score_report
            if post_score_report.bayesian_alignment_issues:
                now = self.clock.now()
                run.audit_trail.append(
                    OrchestratorAuditEvent(
                        event_id=self.id_factory.new_id("oev"),
                        run_id=run.run_id,
                        encounter_id=run.encounter_id,
                        at=now,
                        from_state=OrchestratorState.SCORE,
                        to_state=OrchestratorState.SCORE,
                        attempt=1,
                        action="post_score_bayesian_alignment",
                        status="BLOCKED",
                        details=(
                            "Bayesian alignment issues detected: "
                            + "; ".join(post_score_report.bayesian_alignment_issues)
                        ),
                        versions=run.versions,
                    )
                )
                run.updated_at = now
                self.run_store.save(run)
        except Exception as exc:
            run.error_message = f"Bayesian reasoning failed: {exc}"
            return self.transition(
                run,
                OrchestratorState.FAILED,
                action="bayesian_scoring",
                status="FAILED",
                details=run.error_message,
            )

        alignment_note = (
            f"alignment_issues={len(run.verification_report.bayesian_alignment_issues)}"
            if run.verification_report
            else "alignment_issues=0"
        )
        return self.transition(
            run,
            OrchestratorState.SAFETY_CHECK,
            action="bayesian_scoring",
            details=(
                f"Scored {len(cohort.scored_conditions)} condition(s); "
                f"{len(cohort.insufficient_evidence_conditions)} marked INSUFFICIENT_EVIDENCE; "
                f"{alignment_note}."
            ),
        )

    def _step_safety_check(self, run: OrchestratorRun) -> OrchestratorRun:
        try:
            scorer_client = GraphClient(
                "scorer",
                "0.1.0",
                run.encounter_id,
                self.graph_store,
                clock=self.clock,
                id_factory=self.id_factory,
            )
            safety_report = self.safety.evaluate_from_graph(
                scorer_client,
                bayesian_results=run.bayesian_results,
                verification_report=run.verification_report,
            )
            run.safety_report = safety_report
        except Exception as exc:
            run.error_message = f"Must-not-miss safety check failed: {exc}"
            return self.transition(
                run,
                OrchestratorState.FAILED,
                action="mnm_safety_check",
                status="FAILED",
                details=run.error_message,
            )

        if safety_report.any_escalation_required:
            return self.transition(
                run,
                OrchestratorState.ESCALATE,
                action="mnm_safety_check",
                status="ESCALATED",
                details=f"Immediate escalation triggered for: {safety_report.escalated_conditions}",
            )
        return self.transition(
            run,
            OrchestratorState.PREPARE_OUTPUT,
            action="mnm_safety_check",
            details="No confirmed must-not-miss escalation triggers; proceeding to clinician bundle.",
        )

    def _step_escalate(self, run: OrchestratorRun) -> OrchestratorRun:
        conds = run.safety_report.escalated_conditions if run.safety_report else []
        return self.transition(
            run,
            OrchestratorState.PREPARE_OUTPUT,
            action="emit_escalation_alert",
            status="ESCALATED",
            details=f"Escalation alert recorded for urgent clinician review: {conds}",
        )

    def _step_prepare_output(self, run: OrchestratorRun) -> OrchestratorRun:
        view = self.graph_store.load_view(run.encounter_id)
        alerts: list[str] = []
        if run.safety_report and run.safety_report.any_escalation_required:
            for cid in run.safety_report.escalated_conditions:
                ass = run.safety_report.assessments[cid]
                alerts.append(
                    f"URGENT SAFETY ESCALATION ({ass.name}): {'; '.join(ass.escalation_reasons)}"
                )

        insuff_reasons: list[str] = []
        if run.bayesian_results:
            for cid in run.bayesian_results.insufficient_evidence_conditions:
                cr = run.bayesian_results.results[cid]
                insuff_reasons.extend(cr.insufficient_evidence_reasons)

        limitations: list[str] = []
        if run.verification_report and run.verification_report.bayesian_alignment_issues:
            for issue in run.verification_report.bayesian_alignment_issues:
                limitations.append(f"BAYESIAN ALIGNMENT ISSUE: {issue}")
        if run.bayesian_results:
            for cr in run.bayesian_results.results.values():
                limitations.extend(cr.uncertainty_and_limitations)
        if run.safety_report:
            for ass in run.safety_report.assessments.values():
                limitations.extend(ass.limitations)

        all_bayes_insufficient = bool(
            run.bayesian_results
            and not run.bayesian_results.scored_conditions
            and run.bayesian_results.insufficient_evidence_conditions
        )
        no_escalation = not (run.safety_report and run.safety_report.any_escalation_required)
        target_state = (
            OrchestratorState.INSUFFICIENT_EVIDENCE
            if (all_bayes_insufficient and no_escalation)
            else OrchestratorState.AWAITING_CLINICIAN_REVIEW
        )

        contains_unapproved = bool(
            (run.verification_report and run.verification_report.contains_unapproved_evidence)
            or (
                run.bayesian_results
                and any(r.contains_unapproved_evidence for r in run.bayesian_results.results.values())
            )
            or (run.safety_report and bool(run.safety_report.unresolved_unapproved_conditions))
        )

        bundle = ClinicianReviewBundle(
            run_id=run.run_id,
            encounter_id=run.encounter_id,
            patient_id=run.patient_id,
            generated_at=self.clock.now(),
            terminal_state=target_state,
            total_findings_in_graph=len(view.finding_nodes),
            confirmed_findings_count=len(view.confirmed_findings()),
            unconfirmed_or_missing_count=len(view.uncertain_or_missing_findings()),
            verification_report=run.verification_report,
            bayesian_results=run.bayesian_results,
            safety_report=run.safety_report,
            escalation_alerts=alerts,
            insufficient_evidence_reasons=list(dict.fromkeys(insuff_reasons)),
            uncertainty_and_limitations=list(dict.fromkeys(limitations)),
            contains_unapproved_evidence=contains_unapproved,
            versions=run.versions,
        )
        run.clinician_bundle = bundle
        return self.transition(
            run,
            target_state,
            action="prepare_clinician_bundle",
            status="BLOCKED" if target_state == OrchestratorState.INSUFFICIENT_EVIDENCE else "OK",
            details=f"Clinician review bundle prepared (terminal_state={target_state.value}).",
        )

    def _run_with_retry(
        self,
        run: OrchestratorRun,
        *,
        stage_name: str,
        fn: Callable,
    ):
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            run.attempt_counts[stage_name] = attempt
            try:
                return fn()
            except SourceUnavailableError as exc:
                last_exc = exc
                if attempt <= self.max_retries:
                    now = self.clock.now()
                    run.audit_trail.append(
                        OrchestratorAuditEvent(
                            event_id=self.id_factory.new_id("oev"),
                            run_id=run.run_id,
                            encounter_id=run.encounter_id,
                            at=now,
                            from_state=run.state,
                            to_state=run.state,
                            attempt=attempt,
                            action=f"retry_{stage_name.lower()}",
                            status="RETRY",
                            details=f"Transient source failure on attempt {attempt}: {exc}",
                            versions=run.versions,
                        )
                    )
                    self.run_store.save(run)
                else:
                    raise
        assert last_exc is not None
        raise last_exc

    def _build_kb_claims(self, view: CaseView, payload: PatientInputPayload) -> list[Claim]:
        """Deterministically generate missing FINDING_DISEASE_LINK claims for eligible KB matches."""
        eligible_nodes, _, _ = partition_case_findings(view)
        if not eligible_nodes:
            return []

        if payload.condition_identifiers is not None:
            raw_targets = list(payload.condition_identifiers)
        else:
            raw_targets = [c.condition_id for c in self.kb.list_conditions()]

        canonical_targets: list[str] = []
        seen_targets: set[str] = set()
        for ident in sorted(raw_targets):
            cond = self.kb.get_condition(ident)
            cid = cond.condition_id if cond is not None else ident
            if cid not in seen_targets:
                seen_targets.add(cid)
                canonical_targets.append(cid)

        if not canonical_targets:
            return []

        existing_links: set[tuple[str | None, str | None]] = set()
        for cl in [*view.claims, *payload.claims]:
            if cl.type != ClaimType.FINDING_DISEASE_LINK:
                continue
            existing_links.add((cl.finding_id, cl.hypothesis_id))
            if cl.hypothesis_id:
                cond = self.kb.get_condition(cl.hypothesis_id)
                if cond is not None:
                    existing_links.add((cl.finding_id, cond.condition_id))

        generated: list[Claim] = []
        sorted_nodes = sorted(
            eligible_nodes,
            key=lambda fn: (
                fn.finding.code.system,
                fn.finding.code.code,
                fn.finding.assertion.value,
                fn.id,
            ),
        )
        for cond_id in canonical_targets:
            for fnode in sorted_nodes:
                if (fnode.id, cond_id) in existing_links:
                    continue
                candidates = self.kb.find_lrs(cond_id, fnode.finding.code)
                if not candidates:
                    continue
                best_raw_lr: float | None = None
                best_abs_log: float = -1.0
                for lr_entry in candidates:
                    raw_lr, excl_item, _ = check_lr_eligibility(
                        fnode,
                        lr_entry,
                        patient_context=view.context,
                        illness_day=payload.illness_day,
                        require_clinically_approved_kb=self.bayesian.require_clinically_approved_kb,
                    )
                    if excl_item is not None or raw_lr is None or raw_lr == 1.0:
                        continue
                    eff_lr, _ = clip_lr(raw_lr, lr_entry.quality)
                    mag = abs(math.log(eff_lr))
                    if mag > best_abs_log:
                        best_abs_log = mag
                        best_raw_lr = raw_lr
                if best_raw_lr is None:
                    continue

                generated.append(
                    Claim(
                        claim_id=self.id_factory.new_id("cl"),
                        encounter_id=view.encounter_id,
                        type=ClaimType.FINDING_DISEASE_LINK,
                        finding_id=fnode.id,
                        hypothesis_id=cond_id,
                        proposed_relation="supports" if best_raw_lr > 1.0 else "refutes",
                        proposed_by="kb_auto_claim@0.1.0",
                        round=0,
                    )
                )
                existing_links.add((fnode.id, cond_id))
        return generated

    def _ensure_kb_hypothesis(
        self,
        kb_client: GraphClient,
        encounter_id: str,
        condition_identifier: str,
    ) -> bool:
        """Materialize a KB condition as an active Hypothesis node if present in the KB."""
        cond_def = self.kb.get_condition(condition_identifier)
        if cond_def is None:
            return False
        mnm_ids = {r.condition_id for r in self.mnm_rules.list_rules()}
        is_mnm = cond_def.condition_id in mnm_ids
        hyp = Hypothesis(
            id=cond_def.condition_id,
            encounter_id=encounter_id,
            code=HypothesisCode(code=cond_def.snomed_ct, display=cond_def.name)
            if cond_def.snomed_ct
            else None,
            icd10=cond_def.icd10_code,
            name=cond_def.name,
            origin=["KB", "MNM"] if is_mnm else ["KB"],
            must_not_miss=is_mnm,
            kb_version=self.kb.version,
            round=0,
        )
        kb_client.add_hypothesis(hyp)
        return True

    def _persist_hypotheses_and_scores(self, encounter_id: str, cohort) -> None:
        """Persist KB hypotheses and Bayesian score updates via permission-checked GraphClients."""
        kb_client = GraphClient(
            "kb_lookup",
            "0.1.0",
            encounter_id,
            self.graph_store,
            clock=self.clock,
            id_factory=self.id_factory,
        )
        scorer_client = GraphClient(
            "scorer",
            "0.1.0",
            encounter_id,
            self.graph_store,
            clock=self.clock,
            id_factory=self.id_factory,
        )
        mnm_ids = {r.condition_id for r in self.mnm_rules.list_rules()}

        for cid, cr in cohort.results.items():
            view = scorer_client.view()
            existing_hyps = {h.id for h in view.hypotheses}
            if cid not in existing_hyps:
                if not self._ensure_kb_hypothesis(kb_client, encounter_id, cid):
                    kb_client.add_hypothesis(
                        Hypothesis(
                            id=cid,
                            encounter_id=encounter_id,
                            code=HypothesisCode(code=cr.disease_code, display=cr.condition_name)
                            if cr.disease_code
                            else None,
                            name=cr.condition_name,
                            origin=["KB", "MNM"] if cid in mnm_ids else ["KB"],
                            must_not_miss=cid in mnm_ids,
                            kb_version=cr.kb_version,
                            round=0,
                        )
                    )
                view = scorer_client.view()

            # Link LR trail entries only to verified Verdict nodes (SUPPORT/REFUTE) in CaseView
            verdict_for_finding_hyp: dict[tuple[str | None, str | None], str] = {}
            for cl in view.claims:
                if cl.type != ClaimType.FINDING_DISEASE_LINK:
                    continue
                vd = view.verdict_for(cl.claim_id)
                if vd is None or vd.result not in {VerdictResult.SUPPORT, VerdictResult.REFUTE}:
                    continue
                hyp_key = cl.hypothesis_id
                if hyp_key:
                    cond = self.kb.get_condition(hyp_key)
                    canon = cond.condition_id if cond is not None else hyp_key
                else:
                    canon = hyp_key
                for target_h in {hyp_key, canon}:
                    if (cl.finding_id, target_h) not in verdict_for_finding_hyp or (
                        vd.result == VerdictResult.SUPPORT
                    ):
                        verdict_for_finding_hyp[(cl.finding_id, target_h)] = vd.verdict_id

            lr_trail: list[LRTrailEntry] = []
            because: list[str] = []
            for ev in cr.evidence_used:
                vid = None
                for fid in ev.finding_ids:
                    vid = verdict_for_finding_hyp.get((fid, cid))
                    if vid is not None:
                        break
                if vid is not None:
                    lr_trail.append(
                        LRTrailEntry(
                            finding_or_group=ev.finding_group or ev.concept.display,
                            lr=ev.lr_effective,
                            kb_entry=ev.lr_entry_id,
                            verdict_id=vid,
                        )
                    )
                    if vid not in because:
                        because.append(vid)

            scorer_client.update_scores(
                cid,
                prior=cr.prior_probability,
                p_raw=cr.posterior_probability,
                p_calibrated=None,
                band=Band.UNSCORED,
                lr_trail=lr_trail,
                because=because,
                expected_version=view.version,
                kb_version=cr.kb_version,
            )
