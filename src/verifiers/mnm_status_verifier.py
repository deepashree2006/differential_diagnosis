"""Deterministic Must-Not-Miss status verifier wrapping MustNotMissSafetyEngine rules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.common.clock import IdFactory, SequentialIdFactory
from src.common.models import CaseView
from src.common.types import HypothesisStatus
from src.reasoning.kb import KnowledgeBase
from src.verifiers.models import Claim, ClaimType, UnverifiableReason, Verdict, VerdictResult

if TYPE_CHECKING:
    from src.safety.kb_rules import MustNotMissRuleSet
    from src.safety.models import (
        MustNotMissAssessment,
        MustNotMissConditionRule,
    )


class MNMStatusVerifier:
    """Deterministic verifier for ClaimType.MNM_STATUS claims using MustNotMissSafetyEngine."""

    name: str = "mnm-status-verifier"
    version: str = "0.1.0"
    deterministic: bool = True
    handles: frozenset[ClaimType] = frozenset({ClaimType.MNM_STATUS})

    def __init__(
        self,
        *,
        mnm_rules: MustNotMissRuleSet | None = None,
        id_factory: IdFactory | None = None,
        require_clinically_approved_rules: bool = True,
    ) -> None:
        self._mnm_rules = mnm_rules
        self._id_factory = id_factory or SequentialIdFactory()
        self.require_approved_rules = require_clinically_approved_rules

    @property
    def verifier_id(self) -> str:
        return f"{self.name}@{self.version}"

    def _resolve_ruleset(self, view: CaseView, kb: KnowledgeBase) -> MustNotMissRuleSet | None:
        if self._mnm_rules is not None:
            return self._mnm_rules
        complaint = view.context.presenting_complaint or "acute_fever"
        kb_rules = kb.must_not_miss(complaint)
        if not kb_rules and view.context.presenting_complaint:
            kb_rules = kb.must_not_miss("acute_fever")
        if not kb_rules:
            return None
        from src.safety.kb_rules import MustNotMissRuleSet

        return MustNotMissRuleSet(
            version=kb.version,
            rules=kb_rules,
            presenting_complaint=complaint,
        )

    @staticmethod
    def _match_rule(
        rule_set: MustNotMissRuleSet,
        hypothesis_id: str,
    ) -> MustNotMissConditionRule | None:
        target = hypothesis_id.strip()
        target_lower = target.lower()
        for rule in rule_set.list_rules():
            if rule.condition_id == target or rule.snomed_code == target:
                return rule
            if rule.name.lower() == target_lower:
                return rule
        return None

    @staticmethod
    def _is_explicitly_ruled_out(view: CaseView, rule: MustNotMissConditionRule) -> bool:
        for hyp in view.hypotheses:
            matches_id = hyp.id == rule.condition_id
            matches_snomed = hyp.code is not None and hyp.code.code == rule.snomed_code
            if (matches_id or matches_snomed) and (
                hyp.status == HypothesisStatus.RULED_OUT and bool(hyp.ruled_out_by)
            ):
                return True
        return False

    def verify(self, claim: Claim, view: CaseView, kb: KnowledgeBase) -> Verdict:
        """Verify MNM escalation or rule-out claims via MustNotMissSafetyEngine."""
        if claim.type not in self.handles:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.NOT_APPLICABLE,
                deterministic=True,
                verifier=self.verifier_id,
                reason=f"{self.name} does not handle claim type '{claim.type.value}'.",
            )

        if not claim.hypothesis_id:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason="MNM_STATUS claim lacks required hypothesis_id.",
            )

        rule_set = self._resolve_ruleset(view, kb)
        if rule_set is None or not rule_set.list_rules():
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason="No must-not-miss safety rules available in rule set or KnowledgeBase.",
            )

        rule = self._match_rule(rule_set, claim.hypothesis_id)
        if rule is None:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason=f"Hypothesis '{claim.hypothesis_id}' does not match any must-not-miss rule.",
            )

        from src.safety.engine import MustNotMissSafetyEngine
        from src.safety.models import SafetyAssessmentStatus

        safety_engine = MustNotMissSafetyEngine(
            rule_set,
            require_clinically_approved_rules=self.require_approved_rules,
        )
        report = safety_engine.evaluate_case(view)
        assessment = report.assessments.get(rule.condition_id)
        if assessment is None:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason=f"Safety engine produced no assessment for '{rule.condition_id}'.",
            )

        if assessment.status == SafetyAssessmentStatus.UNRESOLVED_UNAPPROVED_RULES:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                kb_entry=rule.condition_id,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason=(
                    f"Must-not-miss rule '{rule.condition_id}' has review_status='{rule.review_status}' "
                    "(clinically unapproved)."
                ),
            )

        proposed = claim.proposed_relation or "supports"
        if claim.finding_id:
            return self._verify_finding_claim(claim, view, rule, assessment, proposed)
        return self._verify_case_claim(claim, view, rule, assessment, proposed)

    def _verify_finding_claim(
        self,
        claim: Claim,
        view: CaseView,
        rule: MustNotMissConditionRule,
        assessment: MustNotMissAssessment,
        proposed: str,
    ) -> Verdict:
        fid = claim.finding_id or ""
        if not any(fn.id == fid for fn in view.finding_nodes):
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                kb_entry=rule.condition_id,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason=f"Finding '{fid}' not found in CaseView '{view.encounter_id}'.",
            )

        pos_sig = next((s for s in assessment.positive_red_flags if fid in s.finding_ids), None)
        if pos_sig is not None:
            agrees = proposed == "supports"
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.SUPPORT if agrees else VerdictResult.REFUTE,
                kb_entry=rule.condition_id,
                rule_id=pos_sig.rule_id,
                deterministic=True,
                verifier=self.verifier_id,
                reason=(
                    f"Confirmed red flag '{pos_sig.rule_id}' ({pos_sig.description}) triggered "
                    f"for '{rule.condition_id}', {'confirming' if agrees else 'refuting'} '{proposed}'."
                ),
            )

        abs_sig = next((s for s in assessment.absent_red_flags if fid in s.finding_ids), None)
        if abs_sig is not None:
            agrees = proposed == "refutes"
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.SUPPORT if agrees else VerdictResult.REFUTE,
                kb_entry=rule.condition_id,
                rule_id=abs_sig.rule_id,
                deterministic=True,
                verifier=self.verifier_id,
                reason=(
                    f"Red-flag check '{abs_sig.rule_id}' was verified negative/absent on '{fid}', "
                    f"{'supporting' if agrees else 'contradicting'} proposed relation '{proposed}'."
                ),
            )

        if any(fid in s.finding_ids for s in assessment.contradictory_signals):
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                kb_entry=rule.condition_id,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.CONFLICTING_SOURCES,
                reason=f"Finding '{fid}' has conflicting signals in CaseView for '{rule.condition_id}'.",
            )

        if any(fid in s.finding_ids for s in assessment.unverified_or_t6_signals):
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                kb_entry=rule.condition_id,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason=f"Finding '{fid}' is unverified or T6 and cannot validate '{rule.condition_id}'.",
            )

        return Verdict(
            verdict_id=self._id_factory.new_id("v"),
            claim_id=claim.claim_id,
            claim_type=claim.type,
            result=VerdictResult.UNVERIFIABLE,
            kb_entry=rule.condition_id,
            deterministic=True,
            verifier=self.verifier_id,
            unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
            reason=f"Finding '{fid}' did not resolve any deterministic MNM rule for '{rule.condition_id}'.",
        )

    def _verify_case_claim(
        self,
        claim: Claim,
        view: CaseView,
        rule: MustNotMissConditionRule,
        assessment: MustNotMissAssessment,
        proposed: str,
    ) -> Verdict:
        from src.safety.models import SafetyAssessmentStatus

        if assessment.escalation_required:
            rule_id = (
                assessment.positive_red_flags[0].rule_id
                if assessment.positive_red_flags
                else f"MNM-THRESHOLD-{rule.condition_id.upper()}"
            )
            agrees = proposed == "supports"
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.SUPPORT if agrees else VerdictResult.REFUTE,
                kb_entry=rule.condition_id,
                rule_id=rule_id,
                deterministic=True,
                verifier=self.verifier_id,
                reason=(
                    f"Must-not-miss escalation active for '{rule.condition_id}': "
                    f"{'; '.join(assessment.escalation_reasons)}"
                ),
            )

        # Architecture Rule P5: dangerous diagnoses cannot be silently dismissed without explicit rule-out
        if proposed == "refutes":
            if (
                assessment.status == SafetyAssessmentStatus.NO_RED_FLAGS_NOT_RULED_OUT
                and self._is_explicitly_ruled_out(view, rule)
            ):
                return Verdict(
                    verdict_id=self._id_factory.new_id("v"),
                    claim_id=claim.claim_id,
                    claim_type=claim.type,
                    result=VerdictResult.SUPPORT,
                    kb_entry=rule.condition_id,
                    rule_id=f"MNM-RULE-OUT-VERIFIED-{rule.condition_id.upper()}",
                    deterministic=True,
                    verifier=self.verifier_id,
                    reason=(
                        f"All red flags verified absent and '{rule.condition_id}' has explicit "
                        "ruled_out_by provenance in CaseView."
                    ),
                )
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.REFUTE,
                kb_entry=rule.condition_id,
                rule_id=f"MNM-RULE-OUT-BLOCKED-{rule.condition_id.upper()}",
                deterministic=True,
                verifier=self.verifier_id,
                reason=(
                    f"Cannot refute/dismiss must-not-miss '{rule.condition_id}' "
                    f"(status='{assessment.status.value}', missing_items={len(assessment.missing_safety_items)}, "
                    f"unverified={len(assessment.unverified_or_t6_signals)})."
                ),
            )

        if assessment.contradictory_signals:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                kb_entry=rule.condition_id,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.CONFLICTING_SOURCES,
                reason=f"Conflicting safety signals prevent confirming MNM status for '{rule.condition_id}'.",
            )

        return Verdict(
            verdict_id=self._id_factory.new_id("v"),
            claim_id=claim.claim_id,
            claim_type=claim.type,
            result=VerdictResult.UNVERIFIABLE,
            kb_entry=rule.condition_id,
            deterministic=True,
            verifier=self.verifier_id,
            unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
            reason=(
                f"No confirmed red-flag trigger for '{rule.condition_id}' yet "
                f"(status='{assessment.status.value}')."
            ),
        )
