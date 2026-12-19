"""Evaluation Harness v0 and synthetic DDXPlus KB utilities for MedAgents Phase 1."""

from src.evaluation.ddxplus_kb import (
    SyntheticDDXPlusKBSummary,
    build_synthetic_ddxplus_kb,
)
from src.evaluation.harness import (
    CaseEvalResult,
    EvalV0Report,
    GoldenCaseCheck,
    compute_ranking_metrics,
    evaluate_ddxplus_sample,
    run_eval_v0,
    verify_golden_worked_example,
)

__all__ = [
    "CaseEvalResult",
    "EvalV0Report",
    "GoldenCaseCheck",
    "SyntheticDDXPlusKBSummary",
    "build_synthetic_ddxplus_kb",
    "compute_ranking_metrics",
    "evaluate_ddxplus_sample",
    "run_eval_v0",
    "verify_golden_worked_example",
]
