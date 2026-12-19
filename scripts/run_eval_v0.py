"""CLI runner for Phase 1 Evaluation Harness v0 (DDXPlus synthetic benchmark + golden checks)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ddxplus_kb import build_synthetic_ddxplus_kb  # noqa: E402
from src.evaluation.harness import run_eval_v0  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build synthetic DDXPlus KB and run Eval Harness v0.")
    parser.add_argument("--train-limit", type=int, default=10000, help="Adult/total train rows to fit synthetic KB")
    parser.add_argument("--sample-size", type=int, default=200, help="Number of adult eval encounters to score")
    parser.add_argument("--split", choices=("validate", "test"), default="validate")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    ddx_dir = repo_root / "data sets" / "ddxplus"
    synth_kb_dir = repo_root / "eval" / "synthetic_ddxplus_kb"
    reports_dir = repo_root / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    kb_summary = build_synthetic_ddxplus_kb(
        ddxplus_dir=ddx_dir,
        output_dir=synth_kb_dir,
        train_limit=args.train_limit,
    )
    print(
        f"Built synthetic DDXPlus KB: {kb_summary.conditions_count} conditions, "
        f"{kb_summary.lr_entries_count} LRs (from {kb_summary.adult_train_rows_used} adult train rows)"
    )

    report = run_eval_v0(
        project_root=repo_root,
        synthetic_kb_dir=synth_kb_dir,
        split=args.split,
        sample_size=args.sample_size,
    )
    (reports_dir / "eval_v0_report.json").write_text(
        json.dumps(report.to_dict(), indent=2),
        encoding="utf-8",
    )
    (reports_dir / "eval_v0_report.md").write_text(
        report.to_markdown(),
        encoding="utf-8",
    )
    print(
        f"Eval v0 ({report.split}, n={report.evaluated_cases}): "
        f"Top-1={report.top_1_accuracy:.3f}, Top-3={report.top_3_accuracy:.3f}, "
        f"Top-5={report.top_5_accuracy:.3f}, MRR={report.mrr:.3f} | "
        f"Golden={report.golden_checks_passed}/{report.golden_checks_total}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
