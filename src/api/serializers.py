"""Shared serialization helpers for MedAgents API responses."""

from __future__ import annotations

from typing import Any

from src.reasoning.models import BayesianCohortResult


def band_for_probability(p: float | None) -> str:
    """Map posterior probability to clinician-facing probability band."""
    if p is None:
        return "Unscored"
    if p >= 0.45:
        return "High"
    if p >= 0.14:
        return "Moderate"
    if p >= 0.05:
        return "Low"
    return "Very low"


def serialize_bayesian_differential(
    cohort: BayesianCohortResult | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Serialize scored hypotheses (with LR calculation trail) and unscored items."""
    if cohort is None:
        return [], []

    scored = [cohort.results[cid] for cid in cohort.scored_conditions]
    scored.sort(key=lambda r: (-(r.posterior_probability or 0.0), r.condition_name))

    differential: list[dict[str, Any]] = []
    for r in scored:
        differential.append(
            {
                "condition_id": r.condition_id,
                "condition_name": r.condition_name,
                "prior_probability": round(r.prior_probability or 0.0, 4),
                "posterior_odds": round(r.posterior_odds or 0.0, 4),
                "posterior_probability": round(r.posterior_probability or 0.0, 3),
                "band": band_for_probability(r.posterior_probability),
                "evidence_used": [
                    {
                        "finding_ids": list(e.finding_ids),
                        "display": e.concept.display,
                        "assertion": e.assertion.value,
                        "lr_effective": round(e.lr_effective, 3),
                        "source_id": e.source_id,
                        "citation": e.citation,
                        "lr_entry_id": e.lr_entry_id,
                    }
                    for e in r.evidence_used
                ],
                "calculation_trace": [
                    {
                        "step": s.step_index,
                        "description": s.description,
                        "lr_applied": round(s.lr_effective, 3),
                        "odds_after": round(s.posterior_odds_after, 4),
                        "probability_after": round(s.probability_after, 3),
                    }
                    for s in r.calculation_trace
                ],
            }
        )

    also_consider = [
        {
            "condition_name": cohort.results[cid].condition_name,
            "reason": "; ".join(cohort.results[cid].insufficient_evidence_reasons),
        }
        for cid in cohort.insufficient_evidence_conditions
    ]
    return differential, also_consider
