"""Deterministic Bayesian Reasoning Engine reading strictly from CaseView and KnowledgeBase."""

import math
from dataclasses import dataclass

from src.common.clock import Clock, SystemClock
from src.common.models import CaseView, FindingNode
from src.common.types import Assertion
from src.graph.client import GraphClient
from src.reasoning.bayes import (
    clip_lr,
    log_odds_to_odds,
    log_odds_to_prob,
    normalize_posteriors,
    prob_to_log_odds,
    prob_to_odds,
)
from src.reasoning.kb import KnowledgeBase
from src.reasoning.matcher import (
    ApplicabilityAssessment,
    assess_applicability,
    build_source_summary,
    check_lr_eligibility,
    partition_case_findings,
)
from src.reasoning.models import (
    BayesianCohortResult,
    BayesianConditionResult,
    CalculationStep,
    ExcludedEvidenceItem,
    ExclusionReason,
    KBLikelihoodRatio,
    NormalizationMode,
    ReasoningStatus,
    SourceCitationSummary,
    UsedEvidenceItem,
)


@dataclass
class _MatchedCandidate:
    fnode: FindingNode
    lr_entry: KBLikelihoodRatio
    lr_raw: float
    lr_effective: float
    clipped: bool
    assessment: ApplicabilityAssessment
    member_ids: list[str] | None = None


class BayesianReasoningEngine:
    """Deterministic log-odds Bayesian inference engine with dependency handling and full audit trace.

    Reads Case Graph snapshots read-only via CaseView or GraphClient.view().
    Never writes to storage, never invents missing priors/LRs, and never emits diagnostic verdicts.
    """

    engine_version: str = "bayesian-engine@0.1.0"

    def __init__(
        self,
        kb: KnowledgeBase,
        *,
        clock: Clock | None = None,
        require_clinically_approved_kb: bool = True,
    ) -> None:
        self.kb = kb
        self.clock = clock or SystemClock()
        self.require_clinically_approved_kb = require_clinically_approved_kb

    def evaluate_from_graph(
        self,
        graph_client: GraphClient,
        condition_identifier: str,
        *,
        illness_day: int | None = None,
    ) -> BayesianConditionResult:
        """Read-only entrypoint taking a GraphClient (calls only `.view()`, never mutates Case Graph)."""
        case_view = graph_client.view()
        return self.evaluate_condition(
            case_view,
            condition_identifier,
            illness_day=illness_day,
        )

    def evaluate_condition(
        self,
        case_view: CaseView,
        condition_identifier: str,
        *,
        illness_day: int | None = None,
        starting_result: BayesianConditionResult | None = None,
        additional_findings: list[FindingNode] | None = None,
    ) -> BayesianConditionResult:
        """Calculate deterministic posterior odds/probability and trace for one condition."""
        now = self.clock.now()
        cond_def = self.kb.get_condition(condition_identifier)
        cond_id = cond_def.condition_id if cond_def else condition_identifier
        cond_name = cond_def.name if cond_def else condition_identifier
        disease_code = cond_def.snomed_ct if cond_def else condition_identifier

        # Support sequential multi-round continuation from an existing scored result
        if starting_result is not None and additional_findings is not None:
            return self._continue_sequential_update(
                case_view=case_view,
                previous=starting_result,
                additional_findings=additional_findings,
                illness_day=illness_day,
            )

        prior_entry, prior_err = self.kb.get_prior(
            cond_id,
            context=case_view.context,
            require_approved=self.require_clinically_approved_kb,
        )

        eligible_nodes, excluded, conflict_warnings = partition_case_findings(case_view)
        if prior_entry is None or prior_entry.prior is None:
            reasons = [prior_err or "Prior probability unavailable in KB."]
            if cond_def and not cond_def.clinically_approved:
                reasons.append(f"Condition '{cond_id}' awaits clinical lead sign-off.")
            return BayesianConditionResult(
                encounter_id=case_view.encounter_id,
                condition_id=cond_id,
                condition_name=cond_name,
                disease_code=disease_code,
                status=ReasoningStatus.INSUFFICIENT_EVIDENCE,
                insufficient_evidence_reasons=reasons,
                prior_probability=None,
                prior_status="UNAVAILABLE",
                excluded_evidence=excluded,
                uncertainty_and_limitations=conflict_warnings + reasons,
                contains_unapproved_evidence=any(
                    not fn.traceability.clinically_approved for fn in case_view.finding_nodes
                ),
                dependency_assumption_note=(
                    "Calculation halted at prior lookup: missing clinically approved prior probability."
                ),
                kb_version=self.kb.version,
                engine_version=self.engine_version,
                timestamp=now,
            )

        prior_p = float(prior_entry.prior)
        prior_odds = prob_to_odds(prior_p)
        log_odds_prior = prob_to_log_odds(prior_p)

        matched, extra_excluded, source_refs, app_warnings, contains_unapproved = self._match_and_screen(
            cond_id=cond_id,
            eligible_nodes=eligible_nodes,
            case_view=case_view,
            illness_day=illness_day,
        )
        excluded.extend(extra_excluded)
        if not prior_entry.clinically_approved:
            contains_unapproved = True
            app_warnings.append(
                f"Prior p0={prior_p} from '{prior_entry.source_id}' is unapproved/fixture-only."
            )

        selected_units, group_excluded, dep_warnings = self._resolve_dependencies(
            cond_id=cond_id,
            matched=matched,
            case_view=case_view,
        )
        excluded.extend(group_excluded)

        # Deduplicate source refs & add group-combined sources if used
        seen_src_keys = {(s.lr_entry_id, s.source_id) for s in source_refs}
        for unit in selected_units:
            key = (unit.lr_entry.id, unit.lr_entry.source_id)
            if key not in seen_src_keys:
                seen_src_keys.add(key)
                source_refs.append(build_source_summary(unit.lr_entry, unit.assessment))

        used_items, steps, final_log_odds = self._run_sequential_log_odds(
            start_log_odds=log_odds_prior,
            selected_units=selected_units,
            step_offset=0,
        )
        posterior_prob = log_odds_to_prob(final_log_odds)
        posterior_odds, odds_clamped = log_odds_to_odds(final_log_odds)

        all_limitations = list(dict.fromkeys(conflict_warnings + app_warnings + dep_warnings))
        if odds_clamped:
            all_limitations.append(
                f"Extreme log-odds ({final_log_odds:.2f}) clamped for finite posterior_odds representation; probability remained exact in log-odds space."
            )
        if any(fn.missing_fields for fn in case_view.finding_nodes):
            all_limitations.append(
                "One or more Case Graph findings contain explicit missing/null fields (`LR = 1` where absent)."
            )

        dep_note = (
            "Findings sharing a KB `finding_group` were deduplicated (combined pattern LR or single strongest LR). "
            "Conditional independence across separate ungrouped findings is assumed by sequential Bayes updating and requires empirical calibration."
        )
        status = (
            ReasoningStatus.SCORED_WITH_LIMITATIONS
            if (all_limitations or contains_unapproved)
            else ReasoningStatus.SCORED
        )

        return BayesianConditionResult(
            encounter_id=case_view.encounter_id,
            condition_id=cond_id,
            condition_name=cond_name,
            disease_code=disease_code,
            status=status,
            prior_probability=prior_p,
            prior_status="AVAILABLE",
            prior_source_id=prior_entry.source_id,
            prior_citation=prior_entry.citation,
            prior_odds=prior_odds,
            log_odds_prior=log_odds_prior,
            evidence_used=used_items,
            likelihood_ratios_used=list(used_items),
            posterior_probability=posterior_prob,
            normalized_probability=None,
            normalization_applied=NormalizationMode.NONE,
            posterior_odds=posterior_odds,
            log_odds_posterior=final_log_odds,
            excluded_evidence=excluded,
            source_references=source_refs,
            calculation_trace=steps,
            uncertainty_and_limitations=all_limitations,
            contains_unapproved_evidence=contains_unapproved,
            dependency_assumption_note=dep_note,
            kb_version=self.kb.version,
            engine_version=self.engine_version,
            timestamp=now,
        )

    def evaluate_conditions(
        self,
        case_view: CaseView,
        *,
        condition_identifiers: list[str] | None = None,
        normalization_mode: NormalizationMode = NormalizationMode.NONE,
        illness_day: int | None = None,
    ) -> BayesianCohortResult:
        """Evaluate multiple candidate conditions without inventing missing priors or verdicts."""
        now = self.clock.now()
        targets = condition_identifiers or [c.condition_id for c in self.kb.list_conditions()]
        results: dict[str, BayesianConditionResult] = {}
        scored_ids: list[str] = []
        insufficient_ids: list[str] = []

        for cid in targets:
            res = self.evaluate_condition(case_view, cid, illness_day=illness_day)
            results[res.condition_id] = res
            if res.status == ReasoningStatus.INSUFFICIENT_EVIDENCE:
                insufficient_ids.append(res.condition_id)
            else:
                scored_ids.append(res.condition_id)

        norm_sum: float | None = None
        if normalization_mode == NormalizationMode.MUTUALLY_EXCLUSIVE and scored_ids:
            raw_map = {
                cid: float(results[cid].posterior_probability)
                for cid in scored_ids
                if results[cid].posterior_probability is not None and results[cid].posterior_probability > 0.0
            }
            if raw_map:
                normalized = normalize_posteriors(raw_map)
                norm_sum = math.fsum(normalized.values())
                for cid, norm_p in normalized.items():
                    results[cid] = results[cid].model_copy(
                        update={
                            "normalized_probability": norm_p,
                            "normalization_applied": NormalizationMode.MUTUALLY_EXCLUSIVE,
                        }
                    )

        return BayesianCohortResult(
            encounter_id=case_view.encounter_id,
            kb_version=self.kb.version,
            engine_version=self.engine_version,
            timestamp=now,
            normalization_mode=normalization_mode,
            normalization_sum_check=norm_sum,
            results=results,
            scored_conditions=scored_ids,
            insufficient_evidence_conditions=insufficient_ids,
        )

    def _continue_sequential_update(
        self,
        *,
        case_view: CaseView,
        previous: BayesianConditionResult,
        additional_findings: list[FindingNode],
        illness_day: int | None,
    ) -> BayesianConditionResult:
        """Sequentially apply newly confirmed findings onto a previously scored condition trace."""
        now = self.clock.now()
        if (
            previous.status == ReasoningStatus.INSUFFICIENT_EVIDENCE
            or previous.log_odds_posterior is None
        ):
            return previous

        # Filter additional findings against strict Checkpoint 1 and CaseView rules
        sub_view = case_view.model_copy(update={"finding_nodes": additional_findings})
        eligible_new, excluded_new, conflict_warnings = partition_case_findings(sub_view)
        already_used_groups = {
            u.finding_group for u in previous.evidence_used if u.finding_group
        }
        already_used_ids = {
            fid for u in previous.evidence_used for fid in u.finding_ids
        }
        filtered_new: list[FindingNode] = []
        for fn in eligible_new:
            if fn.id in already_used_ids:
                excluded_new.append(
                    ExcludedEvidenceItem(
                        finding_id=fn.id,
                        concept=fn.finding.code,
                        reason=ExclusionReason.DUPLICATE_CONCEPT_EVIDENCE_SUPPRESSED,
                        detail=f"Finding '{fn.id}' was already incorporated in an earlier sequential step.",
                    )
                )
            else:
                filtered_new.append(fn)

        matched, screen_excl, src_refs, app_warnings, contains_unapproved = self._match_and_screen(
            cond_id=previous.condition_id,
            eligible_nodes=filtered_new,
            case_view=case_view,
            illness_day=illness_day,
        )
        excluded_new.extend(screen_excl)

        # Prevent double counting against a finding_group already scored in round 1
        dep_excluded: list[ExcludedEvidenceItem] = []
        non_dup_matched: list[_MatchedCandidate] = []
        for m in matched:
            if m.lr_entry.finding_group and m.lr_entry.finding_group in already_used_groups:
                dep_excluded.append(
                    ExcludedEvidenceItem(
                        finding_id=m.fnode.id,
                        concept=m.fnode.finding.code,
                        lr_entry_id=m.lr_entry.id,
                        reason=ExclusionReason.CORRELATED_FINDING_GROUP_SUPPRESSED,
                        detail=f"Finding group '{m.lr_entry.finding_group}' already updated odds in earlier round.",
                    )
                )
            else:
                non_dup_matched.append(m)

        selected_units, grp_excl, dep_warnings = self._resolve_dependencies(
            cond_id=previous.condition_id,
            matched=non_dup_matched,
            case_view=case_view,
        )
        excluded_new.extend(dep_excluded + grp_excl)

        used_new, steps_new, final_log_odds = self._run_sequential_log_odds(
            start_log_odds=previous.log_odds_posterior,
            selected_units=selected_units,
            step_offset=len(previous.calculation_trace),
        )
        posterior_prob = log_odds_to_prob(final_log_odds)
        posterior_odds, odds_clamped = log_odds_to_odds(final_log_odds)

        all_lims = list(
            dict.fromkeys(
                previous.uncertainty_and_limitations + conflict_warnings + app_warnings + dep_warnings
            )
        )
        if odds_clamped:
            all_lims.append(
                f"Extreme log-odds ({final_log_odds:.2f}) clamped for finite posterior_odds."
            )

        return previous.model_copy(
            update={
                "status": ReasoningStatus.SCORED_WITH_LIMITATIONS
                if (all_lims or previous.contains_unapproved_evidence or contains_unapproved)
                else ReasoningStatus.SCORED,
                "evidence_used": previous.evidence_used + used_new,
                "likelihood_ratios_used": previous.likelihood_ratios_used + used_new,
                "posterior_probability": posterior_prob,
                "posterior_odds": posterior_odds,
                "log_odds_posterior": final_log_odds,
                "excluded_evidence": previous.excluded_evidence + excluded_new,
                "source_references": previous.source_references + src_refs,
                "calculation_trace": previous.calculation_trace + steps_new,
                "uncertainty_and_limitations": all_lims,
                "contains_unapproved_evidence": previous.contains_unapproved_evidence or contains_unapproved,
                "timestamp": now,
            }
        )

    def _match_and_screen(
        self,
        *,
        cond_id: str,
        eligible_nodes: list[FindingNode],
        case_view: CaseView,
        illness_day: int | None,
    ) -> tuple[
        list[_MatchedCandidate],
        list[ExcludedEvidenceItem],
        list[SourceCitationSummary],
        list[str],
        bool,
    ]:
        matched: list[_MatchedCandidate] = []
        excluded: list[ExcludedEvidenceItem] = []
        source_refs: list[SourceCitationSummary] = []
        warnings: list[str] = []
        contains_unapproved = False

        for fnode in eligible_nodes:
            lr_candidates = self.kb.find_lrs(cond_id, fnode.finding.code)
            if not lr_candidates:
                excluded.append(
                    ExcludedEvidenceItem(
                        finding_id=fnode.id,
                        concept=fnode.finding.code,
                        reason=ExclusionReason.NO_KB_LR_ENTRY,
                        detail=f"No KB LR entry links ({fnode.finding.code.system}:{fnode.finding.code.code}) to condition '{cond_id}'.",
                    )
                )
                continue

            best_candidate: _MatchedCandidate | None = None
            last_excl: ExcludedEvidenceItem | None = None
            for lr_entry in lr_candidates:
                raw_lr, excl_item, assessment = check_lr_eligibility(
                    fnode,
                    lr_entry,
                    patient_context=case_view.context,
                    illness_day=illness_day,
                    require_clinically_approved_kb=self.require_clinically_approved_kb,
                )
                if excl_item is not None or raw_lr is None:
                    last_excl = excl_item
                    continue
                eff_lr, clipped = clip_lr(raw_lr, lr_entry.quality)
                candidate = _MatchedCandidate(
                    fnode=fnode,
                    lr_entry=lr_entry,
                    lr_raw=raw_lr,
                    lr_effective=eff_lr,
                    clipped=clipped,
                    assessment=assessment,
                )
                if best_candidate is None or abs(math.log(eff_lr)) > abs(math.log(best_candidate.lr_effective)):
                    best_candidate = candidate

            if best_candidate is None:
                if last_excl is not None:
                    excluded.append(last_excl)
                continue

            matched.append(best_candidate)
            source_refs.append(build_source_summary(best_candidate.lr_entry, best_candidate.assessment))
            warnings.extend(best_candidate.assessment.warnings)
            if best_candidate.clipped:
                warnings.append(
                    f"Expert-opinion LR {best_candidate.lr_raw} for '{best_candidate.lr_entry.id}' clipped to {best_candidate.lr_effective} per docs/07 §B4."
                )
            if not best_candidate.lr_entry.clinically_approved or not best_candidate.fnode.traceability.clinically_approved:
                contains_unapproved = True

        return matched, excluded, source_refs, warnings, contains_unapproved

    def _resolve_dependencies(
        self,
        *,
        cond_id: str,
        matched: list[_MatchedCandidate],
        case_view: CaseView,
    ) -> tuple[list[_MatchedCandidate], list[ExcludedEvidenceItem], list[str]]:
        """Prevent double counting correlated findings sharing a KB `finding_group`."""
        grouped: dict[str, list[_MatchedCandidate]] = {}
        selected: list[_MatchedCandidate] = []
        excluded: list[ExcludedEvidenceItem] = []
        warnings: list[str] = []

        for item in matched:
            grp = item.lr_entry.finding_group or item.fnode.finding.finding_group
            if grp:
                grouped.setdefault(grp, []).append(item)
            else:
                selected.append(item)

        for grp_name in sorted(grouped):
            members = sorted(
                grouped[grp_name],
                key=lambda m: (
                    m.fnode.finding.code.system,
                    m.fnode.finding.code.code,
                    m.fnode.finding.assertion.value,
                    m.fnode.id,
                ),
            )
            if len(members) == 1:
                selected.append(members[0])
                continue

            # Rule-03: >= 2 correlated findings present -> check combined pattern LR first
            combined_lr = self.kb.find_combined_group_lr(cond_id, grp_name)
            all_present = all(m.fnode.finding.assertion == Assertion.PRESENT for m in members)
            if (
                combined_lr is not None
                and all_present
                and (not self.require_clinically_approved_kb or combined_lr.clinically_approved)
                and combined_lr.lr_positive is not None
            ):
                eff_lr, clipped = clip_lr(combined_lr.lr_positive, combined_lr.quality)
                combined_unit = _MatchedCandidate(
                    fnode=members[0].fnode,
                    lr_entry=combined_lr,
                    lr_raw=combined_lr.lr_positive,
                    lr_effective=eff_lr,
                    clipped=clipped,
                    assessment=assess_applicability(combined_lr, case_view.context),
                    member_ids=[m.fnode.id for m in members],
                )
                selected.append(combined_unit)
                warnings.append(
                    f"Dependent finding_group '{grp_name}' ({len(members)} findings) evaluated using single combined LR {eff_lr} ('{combined_lr.id}') to prevent double-counting."
                )
                for m in members:
                    excluded.append(
                        ExcludedEvidenceItem(
                            finding_id=m.fnode.id,
                            concept=m.fnode.finding.code,
                            lr_entry_id=m.lr_entry.id,
                            reason=ExclusionReason.DEDUPLICATED_INTO_GROUP_COMBINED,
                            detail=f"Suppressed individual LR ({m.lr_effective}) in favor of combined pattern '{combined_lr.id}' ({eff_lr}).",
                        )
                    )
            else:
                # Rule-04: no usable combined LR -> retain only single strongest |log(LR)| in group
                strongest = max(
                    members,
                    key=lambda m: (
                        abs(math.log(m.lr_effective)),
                        m.fnode.finding.code.system,
                        m.fnode.finding.code.code,
                        m.fnode.id,
                    ),
                )
                selected.append(strongest)
                warnings.append(
                    f"Dependent finding_group '{grp_name}' has no combined LR; retained single strongest finding '{strongest.fnode.id}' (LR={strongest.lr_effective}) and suppressed {len(members) - 1} correlated finding(s)."
                )
                for m in members:
                    if m.fnode.id == strongest.fnode.id:
                        continue
                    excluded.append(
                        ExcludedEvidenceItem(
                            finding_id=m.fnode.id,
                            concept=m.fnode.finding.code,
                            lr_entry_id=m.lr_entry.id,
                            reason=ExclusionReason.CORRELATED_FINDING_GROUP_SUPPRESSED,
                            detail=f"Correlated with stronger finding '{strongest.fnode.id}' in group '{grp_name}'; suppressed to avoid independence violation.",
                        )
                    )

        # Deterministic ordering across selected units independent of random finding UUIDs
        selected.sort(
            key=lambda u: (
                u.lr_entry.finding_group or "",
                u.fnode.finding.code.system,
                u.fnode.finding.code.code,
                u.lr_entry.id,
                ",".join(u.member_ids or [u.fnode.id]),
            )
        )
        return selected, excluded, warnings

    @staticmethod
    def _run_sequential_log_odds(
        *,
        start_log_odds: float,
        selected_units: list[_MatchedCandidate],
        step_offset: int,
    ) -> tuple[list[UsedEvidenceItem], list[CalculationStep], float]:
        used_items: list[UsedEvidenceItem] = []
        steps: list[CalculationStep] = []
        cur_log_odds = start_log_odds

        for idx, unit in enumerate(selected_units, start=step_offset + 1):
            member_ids = list(unit.member_ids or [unit.fnode.id])
            log_lr = math.log(unit.lr_effective)
            new_log_odds = cur_log_odds + log_lr

            odds_before, _ = log_odds_to_odds(cur_log_odds)
            odds_after, _ = log_odds_to_odds(new_log_odds)
            p_before = log_odds_to_prob(cur_log_odds)
            p_after = log_odds_to_prob(new_log_odds)

            if unit.lr_entry.is_group_combined:
                lr_kind = (
                    "GROUP_COMBINED_LR+"
                    if unit.fnode.finding.assertion == Assertion.PRESENT
                    else "GROUP_COMBINED_LR-"
                )
            else:
                lr_kind = "LR+" if unit.fnode.finding.assertion == Assertion.PRESENT else "LR-"

            used_items.append(
                UsedEvidenceItem(
                    finding_ids=member_ids,
                    concept=unit.lr_entry.finding,
                    assertion=unit.fnode.finding.assertion,
                    trust_tier=unit.fnode.finding.trust_tier,
                    finding_group=unit.lr_entry.finding_group,
                    is_group_combined=unit.lr_entry.is_group_combined,
                    lr_entry_id=unit.lr_entry.id,
                    lr_kind=lr_kind,  # type: ignore[arg-type]
                    lr_raw=unit.lr_raw,
                    lr_effective=unit.lr_effective,
                    clipped=unit.clipped,
                    clip_note=f"Clipped from {unit.lr_raw} to {unit.lr_effective}" if unit.clipped else None,
                    source_id=unit.lr_entry.source_id,
                    citation=unit.lr_entry.citation,
                    clinically_approved=unit.lr_entry.clinically_approved,
                )
            )
            steps.append(
                CalculationStep(
                    step_index=idx,
                    description=(
                        f"Update log-odds using {unit.lr_entry.finding.display} ({lr_kind}={unit.lr_effective})"
                    ),
                    finding_ids=member_ids,
                    finding_group=unit.lr_entry.finding_group,
                    lr_entry_id=unit.lr_entry.id,
                    lr_raw=unit.lr_raw,
                    lr_effective=unit.lr_effective,
                    log_lr=log_lr,
                    prior_odds_before=odds_before,
                    posterior_odds_after=odds_after,
                    log_odds_before=cur_log_odds,
                    log_odds_after=new_log_odds,
                    probability_before=p_before,
                    probability_after=p_after,
                    clipped=unit.clipped,
                    source_ids=[unit.lr_entry.source_id] if unit.lr_entry.source_id else [],
                )
            )
            cur_log_odds = new_log_odds

        return used_items, steps, cur_log_odds
