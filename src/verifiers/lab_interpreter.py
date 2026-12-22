"""Deterministic Lab Interpreter verifier checking ranges, hospital bounds, and trends."""

from src.common.clock import IdFactory, SequentialIdFactory
from src.common.models import CaseView, FindingNode
from src.common.types import ConfirmationStatus, FindingInterpretation, FindingKind, FindingTrend
from src.reasoning.kb import KnowledgeBase
from src.verifiers.models import Claim, ClaimType, UnverifiableReason, Verdict, VerdictResult


class LabInterpreterVerifier:
    """Deterministic verifier for LAB_INTERPRETATION claims."""

    name: str = "lab-interpreter"
    version: str = "0.2.0"
    deterministic: bool = True
    handles: frozenset[ClaimType] = frozenset({ClaimType.LAB_INTERPRETATION})

    def __init__(
        self,
        *,
        id_factory: IdFactory | None = None,
        require_clinically_approved_kb: bool = True,
    ) -> None:
        self._id_factory = id_factory or SequentialIdFactory()
        self.require_approved_kb = require_clinically_approved_kb

    @property
    def verifier_id(self) -> str:
        return f"{self.name}@{self.version}"

    def verify(self, claim: Claim, view: CaseView, kb: KnowledgeBase) -> Verdict:
        """Verify numeric lab values against reference intervals and serial lab trends."""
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

        fnode = next((fn for fn in view.finding_nodes if fn.id == claim.finding_id), None)
        if fnode is None:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason=f"Lab finding '{claim.finding_id}' not found in CaseView.",
            )

        f = fnode.finding
        if f.kind != FindingKind.LAB:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.OUT_OF_SCOPE,
                reason=f"Finding '{f.id}' has kind '{f.kind.value}', expected 'lab'.",
            )

        if not isinstance(f.value, (int, float)) or isinstance(f.value, bool):
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.UNVERIFIABLE,
                deterministic=True,
                verifier=self.verifier_id,
                unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                reason=f"Lab finding '{f.id}' has non-numeric or missing value ({f.value}).",
            )

        if f.value < 0:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.REFUTE,
                rule_id="RULE-LAB-PLAUSIBILITY",
                deterministic=True,
                verifier=self.verifier_id,
                reason=f"Lab finding '{f.id}' has implausible negative value {f.value}.",
            )

        kb_range = kb.lab_range(
            f.code.code,
            age_years=view.context.age_years,
            sex=view.context.sex,
            require_approved=self.require_approved_kb,
        )

        has_attached = f.reference_range is not None and (
            f.reference_range.low is not None or f.reference_range.high is not None
        )
        low: float | None = None
        high: float | None = None
        crit_low: float | None = None
        crit_high: float | None = None
        used_local_kb = False

        if has_attached and f.reference_range is not None:
            low = f.reference_range.low
            high = f.reference_range.high
            if kb_range is not None and _units_compatible(f.unit, kb_range.ucum_unit):
                crit_low = kb_range.critical_low
                crit_high = kb_range.critical_high
        else:
            kb_has_bounds = kb_range is not None and any(
                v is not None
                for v in (
                    kb_range.ref_low,
                    kb_range.ref_high,
                    kb_range.critical_low,
                    kb_range.critical_high,
                )
            )
            if not kb_has_bounds or kb_range is None:
                unapproved_range = kb.lab_range(
                    f.code.code,
                    age_years=view.context.age_years,
                    sex=view.context.sex,
                    require_approved=False,
                )
                if unapproved_range is not None and not unapproved_range.clinically_approved:
                    return Verdict(
                        verdict_id=self._id_factory.new_id("v"),
                        claim_id=claim.claim_id,
                        claim_type=claim.type,
                        result=VerdictResult.UNVERIFIABLE,
                        deterministic=True,
                        verifier=self.verifier_id,
                        unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                        reason=(
                            f"Lab finding '{f.id}' has no attached reference_range and hospital "
                            f"range in KB is unapproved ('{unapproved_range.review_status}')."
                        ),
                    )
                return Verdict(
                    verdict_id=self._id_factory.new_id("v"),
                    claim_id=claim.claim_id,
                    claim_type=claim.type,
                    result=VerdictResult.UNVERIFIABLE,
                    deterministic=True,
                    verifier=self.verifier_id,
                    unverifiable_reason=UnverifiableReason.NO_SOURCE_FOUND,
                    reason=f"Lab finding '{f.id}' lacks reference_range bounds.",
                )

            if not _units_compatible(f.unit, kb_range.ucum_unit):
                return Verdict(
                    verdict_id=self._id_factory.new_id("v"),
                    claim_id=claim.claim_id,
                    claim_type=claim.type,
                    result=VerdictResult.REFUTE,
                    rule_id="RULE-LAB-UNIT-MISMATCH",
                    deterministic=True,
                    verifier=self.verifier_id,
                    reason=(
                        f"Lab finding '{f.id}' unit '{f.unit}' contradicts KB local range "
                        f"unit '{kb_range.ucum_unit}'."
                    ),
                )
            low = kb_range.ref_low
            high = kb_range.ref_high
            crit_low = kb_range.critical_low
            crit_high = kb_range.critical_high
            used_local_kb = True

        if crit_low is not None and f.value < crit_low:
            expected = FindingInterpretation.CRITICAL_LOW
        elif crit_high is not None and f.value > crit_high:
            expected = FindingInterpretation.CRITICAL_HIGH
        elif low is not None and f.value < low:
            expected = FindingInterpretation.LOW
        elif high is not None and f.value > high:
            expected = FindingInterpretation.HIGH
        else:
            expected = FindingInterpretation.NORMAL

        if f.interpretation is not None:
            abnormal_ok = (
                f.interpretation == FindingInterpretation.ABNORMAL
                and expected != FindingInterpretation.NORMAL
            )
            if not abnormal_ok and f.interpretation != expected:
                return Verdict(
                    verdict_id=self._id_factory.new_id("v"),
                    claim_id=claim.claim_id,
                    claim_type=claim.type,
                    result=VerdictResult.REFUTE,
                    rule_id="RULE-LAB-INTERPRETATION-MISMATCH",
                    deterministic=True,
                    verifier=self.verifier_id,
                    reason=(
                        f"Lab finding '{f.id}' value {f.value} implies '{expected.value}', "
                        f"contradicting recorded interpretation '{f.interpretation.value}'."
                    ),
                )

        trend_issue = _check_trend_consistency(fnode, view, low=low, high=high)
        if trend_issue is not None:
            return Verdict(
                verdict_id=self._id_factory.new_id("v"),
                claim_id=claim.claim_id,
                claim_type=claim.type,
                result=VerdictResult.REFUTE,
                rule_id="RULE-LAB-TREND-MISMATCH",
                deterministic=True,
                verifier=self.verifier_id,
                reason=trend_issue,
            )

        rule_id = "RULE-LAB-LOCAL-RANGE-CHECK" if used_local_kb else "RULE-LAB-RANGE-CHECK"
        range_label = "hospital KB local range" if used_local_kb else "attached reference_range"
        return Verdict(
            verdict_id=self._id_factory.new_id("v"),
            claim_id=claim.claim_id,
            claim_type=claim.type,
            result=VerdictResult.SUPPORT,
            rule_id=rule_id,
            deterministic=True,
            verifier=self.verifier_id,
            reason=(
                f"Lab finding '{f.id}' value {f.value} {f.unit or ''} verified against "
                f"{range_label} as '{expected.value}'."
            ),
        )


def _units_compatible(finding_unit: str | None, kb_unit: str | None) -> bool:
    u1 = (finding_unit or "").strip().lower()
    u2 = (kb_unit or "").strip().lower()
    if not u1 and not u2:
        return True
    if not u1 or not u2:
        return False
    return u1 == u2


def _check_trend_consistency(
    target_node: FindingNode,
    view: CaseView,
    *,
    low: float | None,
    high: float | None,
) -> str | None:
    """Validate Finding.trend against other numeric measurements of the same LOINC/code."""
    f = target_node.finding
    trend = f.trend
    if trend is None or trend == FindingTrend.UNKNOWN:
        return None

    series: list[tuple[int, FindingNode]] = []
    for idx, fn in enumerate(view.finding_nodes):
        cand = fn.finding
        if fn.encounter_id != target_node.encounter_id or cand.encounter_id != f.encounter_id:
            continue
        if cand.kind != FindingKind.LAB:
            continue
        if cand.confirmation.status == ConfirmationStatus.REJECTED:
            continue
        if (cand.code.system, cand.code.code) != (f.code.system, f.code.code):
            continue
        if not isinstance(cand.value, (int, float)) or isinstance(cand.value, bool):
            continue
        if not _units_compatible(cand.unit, f.unit):
            continue
        series.append((idx, fn))

    if len(series) < 2:
        return None

    if trend == FindingTrend.SINGLE_VALUE:
        return (
            f"Lab finding '{f.id}' claims trend 'single_value', but {len(series)} numeric "
            f"measurements exist for {f.code.system}:{f.code.code}."
        )

    if all(fn.finding.onset_day is not None for _, fn in series):
        series.sort(key=lambda pair: (int(pair[1].finding.onset_day or 0), pair[0]))

    target_pos = next((i for i, (_, fn) in enumerate(series) if fn.id == target_node.id), None)
    if target_pos is None or target_pos == 0:
        return None

    prev_fn = series[target_pos - 1][1]
    prev_val = float(prev_fn.finding.value)
    cur_val = float(f.value)

    if trend == FindingTrend.RISING and cur_val <= prev_val:
        return (
            f"Lab finding '{f.id}' claims trend 'rising' (value {cur_val}), but prior "
            f"measurement '{prev_fn.id}' was {prev_val}."
        )
    if trend == FindingTrend.FALLING and cur_val >= prev_val:
        return (
            f"Lab finding '{f.id}' claims trend 'falling' (value {cur_val}), but prior "
            f"measurement '{prev_fn.id}' was {prev_val}."
        )
    if trend == FindingTrend.STABLE and prev_val != cur_val:
        rel_change = abs(cur_val - prev_val) / max(abs(prev_val), 1e-9)
        crossed_low = low is not None and ((prev_val < low) != (cur_val < low))
        crossed_high = high is not None and ((prev_val > high) != (cur_val > high))
        if rel_change > 0.10 or crossed_low or crossed_high:
            return (
                f"Lab finding '{f.id}' claims trend 'stable' (value {cur_val}), contradicting "
                f"prior measurement '{prev_fn.id}' ({prev_val})."
            )
    return None
