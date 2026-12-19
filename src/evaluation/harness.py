"""Evaluation Harness v0: Golden worked-example verification and DDXPlus top-k / MRR evaluation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from src.common.clock import FixedClock, SequentialIdFactory
from src.common.models import PatientContext
from src.graph import SQLiteCaseGraphStore
from src.ingestion.config import IngestionConfig
from src.ingestion.ddxplus_ingester import DDXPlusIngester
from src.ingestion.pipeline import IngestionPipeline
from src.orchestrator import MedAgentsOrchestrator, OrchestratorRunStore, PatientInputPayload
from src.reasoning import KnowledgeBase
from src.safety import MustNotMissRuleSet


@dataclass(frozen=True)
class GoldenCaseCheck:
    """Result of checking one golden worked-example scoring step."""

    case_id: str
    round_label: str
    hypothesis: str
    expected_odds: float
    actual_odds: float
    expected_p_raw: float
    actual_p_raw: float
    passed: bool


@dataclass(frozen=True)
class CaseEvalResult:
    """Evaluation outcome for a single DDXPlus encounter."""

    encounter_id: str
    ground_truth_pathology: str
    rank_of_truth: int | None
    top_5_predictions: list[str]
    terminal_state: str


@dataclass(frozen=True)
class EvalV0Report:
    """Aggregate Phase 1 Eval Harness v0 report."""

    generated_at: str
    split: str
    sample_requested: int
    evaluated_cases: int
    skipped_or_failed_cases: int
    top_1_accuracy: float
    top_3_accuracy: float
    top_5_accuracy: float
    mrr: float
    golden_checks_total: int
    golden_checks_passed: int
    versions: dict[str, str]
    sample_results: list[CaseEvalResult]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "# MedAgents Phase 1 — Evaluation Harness v0 Report",
            "",
            f"- **Generated at:** `{self.generated_at}`",
            f"- **DDXPlus Split:** `{self.split}` (adults $\\ge 18$ only)",
            f"- **Cases Evaluated:** `{self.evaluated_cases}` (skipped/failed: `{self.skipped_or_failed_cases}`)",
            "",
            "## 1. Ranking Metrics",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| **Top-1 Accuracy** | {self.top_1_accuracy:.4f} ({self.top_1_accuracy * 100:.1f}%) |",
            f"| **Top-3 Accuracy** | {self.top_3_accuracy:.4f} ({self.top_3_accuracy * 100:.1f}%) |",
            f"| **Top-5 Accuracy** | {self.top_5_accuracy:.4f} ({self.top_5_accuracy * 100:.1f}%) |",
            f"| **Mean Reciprocal Rank (MRR)** | {self.mrr:.4f} |",
            "",
            "## 2. Golden Worked-Example Regression",
            "",
            f"- **Checks Passed:** `{self.golden_checks_passed}/{self.golden_checks_total}` (`eval/golden/worked-example.json`)",
            "",
            "## 3. Component Versions",
            "",
        ]
        for k, v in sorted(self.versions.items()):
            lines.append(f"- `{k}`: `{v}`")
        lines.append("")
        return "\n".join(lines)


def verify_golden_worked_example(golden_path: Path | str) -> list[GoldenCaseCheck]:
    """Verify every expected odds and p_raw in eval/golden/worked-example.json."""
    golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    tol = float(golden.get("tolerance", 0.001))
    checks: list[GoldenCaseCheck] = []

    for case in golden.get("cases", []):
        cid = str(case["case_id"])
        for rnd in case.get("rounds", []):
            rlabel = str(rnd["round"])
            for item in rnd.get("scoring", []):
                start_odds = (
                    float(item["prior"]) / (1.0 - float(item["prior"]))
                    if "prior" in item
                    else float(item["starting_odds"])
                )
                lrs = [float(entry["lr"]) for entry in item.get("lrs_used", [])]
                log_odds = math.log(start_odds) + sum(math.log(lr) for lr in lrs)
                actual_odds = math.exp(log_odds)
                actual_p = actual_odds / (1.0 + actual_odds)
                exp_odds = float(item["expected_odds"])
                exp_p = float(item["expected_p_raw"])
                ok = (abs(actual_odds - exp_odds) <= tol) and (abs(actual_p - exp_p) <= tol)
                checks.append(
                    GoldenCaseCheck(
                        case_id=cid,
                        round_label=rlabel,
                        hypothesis=str(item["hypothesis"]),
                        expected_odds=exp_odds,
                        actual_odds=round(actual_odds, 4),
                        expected_p_raw=exp_p,
                        actual_p_raw=round(actual_p, 4),
                        passed=ok,
                    )
                )
    return checks


def compute_ranking_metrics(ranks: list[int | None]) -> tuple[float, float, float, float]:
    """Compute (top_1, top_3, top_5, mrr) from 1-based ground-truth ranks (None = miss)."""
    n = len(ranks)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    top1 = sum(1 for r in ranks if r is not None and r <= 1) / n
    top3 = sum(1 for r in ranks if r is not None and r <= 3) / n
    top5 = sum(1 for r in ranks if r is not None and r <= 5) / n
    mrr = sum((1.0 / r) for r in ranks if r is not None and r >= 1) / n
    return top1, top3, top5, mrr


def evaluate_ddxplus_sample(
    *,
    project_root: Path | str,
    synthetic_kb_dir: Path | str,
    split: Literal["validate", "test"] = "validate",
    sample_size: int = 200,
    duplicate_handling: Literal["preserve", "skip"] = "skip",
) -> tuple[list[CaseEvalResult], int, dict[str, str]]:
    """Run MedAgentsOrchestrator end-to-end on adult DDXPlus encounters from `validate` or `test`."""
    if split not in {"validate", "test"}:
        raise ValueError("Evaluation split must be 'validate' or 'test' (never 'train').")

    root = Path(project_root)
    kb = KnowledgeBase.load(
        synthetic_kb_dir,
        schema_path=root / "schemas" / "likelihood-ratio.schema.json",
        version="ddxplus-synth-0.1",
    )
    mnm_rules = MustNotMissRuleSet.from_fixtures(version="synthetic-ddxplus-safety-0.1", rules=[])

    clock = FixedClock(datetime(2026, 12, 19, 12, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    ingester = DDXPlusIngester(config=IngestionConfig(project_root=root), clock=clock, id_factory=ids)

    # Collect up to `sample_size` adult encounters from the requested isolated split
    adult_records = []
    for batch in ingester.iter_split_batches(
        split,
        run_id="eval-v0-ingest",
        batch_size=max(sample_size * 2, 200),
        limit=sample_size * 3,
        duplicate_handling=duplicate_handling,
    ):
        for rec in batch.records:
            if rec.validation_status.value in {"ACCEPTED", "ACCEPTED_WITH_WARNINGS"}:
                adult_records.append(rec)
                if len(adult_records) >= sample_size:
                    break
        if len(adult_records) >= sample_size:
            break

    results: list[CaseEvalResult] = []
    skipped_or_failed = 0
    versions: dict[str, str] = {}

    for rec in adult_records:
        truth = str((rec.normalized_payload.get("reference_labels") or {}).get("pathology") or "")
        if not truth:
            skipped_or_failed += 1
            continue

        orch = MedAgentsOrchestrator(
            kb=kb,
            mnm_rules=mnm_rules,
            graph_store=SQLiteCaseGraphStore(":memory:"),
            run_store=OrchestratorRunStore(":memory:"),
            ingestion_pipeline=IngestionPipeline(
                config=IngestionConfig(project_root=root),
                clock=clock,
                id_factory=ids,
                emit_logs=False,
            ),
            clock=clock,
            id_factory=ids,
            strict_checkpoint_1=True,
            require_clinically_approved_kb=False,
            require_clinically_approved_rules=False,
        )
        if not versions:
            versions = orch._component_versions()

        obs = rec.normalized_payload.get("observed_findings") or {}
        payload = PatientInputPayload(
            encounter_id=rec.encounter_id or rec.original_record_id,
            patient_id=rec.patient_id or rec.original_record_id,
            context=PatientContext(
                age_years=obs.get("age"),
                sex=obs.get("sex"),
                presenting_complaint="synthetic_ddxplus",
                setting=f"SYNTHETIC_DDXPLUS_{split.upper()}",
            ),
            pre_ingested_records=[rec],
            pause_for_checkpoint_1_confirmation=True,
        )

        run = orch.run_to_completion(payload)
        run = orch.resume_after_checkpoint_1(
            run,
            payload,
            confirm_after_graph=True,
            clinician_id="eval-v0-harness",
        )

        if run.bayesian_results is None or not run.bayesian_results.scored_conditions:
            skipped_or_failed += 1
            continue

        scored = [
            run.bayesian_results.results[cid]
            for cid in run.bayesian_results.scored_conditions
        ]
        scored.sort(
            key=lambda r: (-(r.posterior_probability or 0.0), r.condition_name, r.condition_id)
        )
        ranked_names = [r.condition_name for r in scored]
        rank: int | None = None
        for idx, name in enumerate(ranked_names, start=1):
            if name.lower() == truth.lower():
                rank = idx
                break

        results.append(
            CaseEvalResult(
                encounter_id=payload.encounter_id,
                ground_truth_pathology=truth,
                rank_of_truth=rank,
                top_5_predictions=ranked_names[:5],
                terminal_state=run.state.value,
            )
        )

    return results, skipped_or_failed, versions


def run_eval_v0(
    *,
    project_root: Path | str,
    synthetic_kb_dir: Path | str,
    split: Literal["validate", "test"] = "validate",
    sample_size: int = 200,
) -> EvalV0Report:
    """Run golden checks + DDXPlus sample evaluation and return a full EvalV0Report."""
    root = Path(project_root)
    golden_checks = verify_golden_worked_example(root / "eval" / "golden" / "worked-example.json")
    case_results, skipped, versions = evaluate_ddxplus_sample(
        project_root=root,
        synthetic_kb_dir=synthetic_kb_dir,
        split=split,
        sample_size=sample_size,
    )
    ranks = [r.rank_of_truth for r in case_results]
    top1, top3, top5, mrr = compute_ranking_metrics(ranks)

    return EvalV0Report(
        generated_at=datetime.now(UTC).isoformat(),
        split=split,
        sample_requested=sample_size,
        evaluated_cases=len(case_results),
        skipped_or_failed_cases=skipped,
        top_1_accuracy=round(top1, 4),
        top_3_accuracy=round(top3, 4),
        top_5_accuracy=round(top5, 4),
        mrr=round(mrr, 4),
        golden_checks_total=len(golden_checks),
        golden_checks_passed=sum(1 for c in golden_checks if c.passed),
        versions=versions,
        sample_results=case_results[:10],
    )
