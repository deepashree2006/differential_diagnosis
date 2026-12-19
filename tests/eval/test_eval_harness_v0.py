"""Tests for Phase 1 Evaluation Harness v0 and synthetic DDXPlus KB integration."""

from pathlib import Path

from src.evaluation.ddxplus_kb import build_synthetic_ddxplus_kb
from src.evaluation.harness import (
    compute_ranking_metrics,
    run_eval_v0,
    verify_golden_worked_example,
)
from src.reasoning import KnowledgeBase


def test_golden_worked_example_exact_numbers(project_root: Path) -> None:
    checks = verify_golden_worked_example(project_root / "eval" / "golden" / "worked-example.json")
    assert len(checks) == 8
    assert all(c.passed for c in checks)


def test_compute_ranking_metrics_math() -> None:
    top1, top3, top5, mrr = compute_ranking_metrics([1, 2, 4, None])
    assert top1 == 0.25
    assert top3 == 0.50
    assert top5 == 0.75
    assert abs(mrr - ((1.0 + 0.5 + 0.25 + 0.0) / 4.0)) < 1e-9


def test_ddxplus_synthetic_kb_and_eval_harness_end_to_end(
    tmp_path: Path, project_root: Path
) -> None:
    synth_kb_dir = tmp_path / "synthetic_ddxplus_kb"
    summary = build_synthetic_ddxplus_kb(
        ddxplus_dir=project_root / "data sets" / "ddxplus",
        output_dir=synth_kb_dir,
        train_limit=1500,
        min_condition_count=3,
    )
    assert summary.adult_train_rows_used > 0
    assert summary.conditions_count >= 10
    assert summary.lr_entries_count > 50

    kb = KnowledgeBase.load(
        synth_kb_dir,
        schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
        version="ddxplus-synth-0.1",
    )
    assert all(not c.clinically_approved for c in kb.list_conditions())

    report = run_eval_v0(
        project_root=project_root,
        synthetic_kb_dir=synth_kb_dir,
        split="validate",
        sample_size=10,
    )
    assert report.golden_checks_passed == report.golden_checks_total
    assert report.evaluated_cases == 10
    assert report.skipped_or_failed_cases == 0
    assert 0.0 < report.top_5_accuracy <= 1.0
    assert 0.0 < report.mrr <= 1.0
