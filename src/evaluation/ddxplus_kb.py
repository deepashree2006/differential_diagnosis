"""Build an isolated synthetic KB from DDXPlus `train` split only (never for clinical use)."""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SyntheticDDXPlusKBSummary:
    """Summary of the generated synthetic DDXPlus knowledge base."""

    output_dir: Path
    train_rows_scanned: int
    adult_train_rows_used: int
    conditions_count: int
    binary_evidences_count: int
    lr_entries_count: int


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "condition"


def build_synthetic_ddxplus_kb(
    *,
    ddxplus_dir: Path | str,
    output_dir: Path | str,
    train_limit: int = 10000,
    min_condition_count: int = 5,
    laplace_alpha: float = 0.5,
    max_lrs_per_condition: int = 35,
) -> SyntheticDDXPlusKBSummary:
    """Derive a schema-valid synthetic KB from DDXPlus `train` split ONLY.

    Never reads `validate` or `test` splits. Kept strictly separate from clinical `kb/`
    so synthetic numbers never ship with clinical data (docs/team/deepa.md Phase 1).
    """
    ddx_path = Path(ddxplus_dir)
    out_dir = Path(output_dir)
    cond_meta = json.loads((ddx_path / "release_conditions.json").read_text(encoding="utf-8"))
    ev_meta = json.loads((ddx_path / "release_evidences.json").read_text(encoding="utf-8"))
    train_zip = ddx_path / "release_train_patients.zip"
    if not train_zip.exists():
        raise FileNotFoundError(f"Missing DDXPlus train archive: {train_zip}")

    binary_ev_codes = {
        code for code, meta in ev_meta.items() if str(meta.get("data_type")) == "B"
    }

    cond_counts: Counter[str] = Counter()
    ev_cond_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_scanned = 0
    adult_used = 0

    with zipfile.ZipFile(train_zip, "r") as zf:
        member = [info.filename for info in zf.infolist() if not info.is_dir()][0]
        with zf.open(member, "r") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            for row in reader:
                if total_scanned >= train_limit:
                    break
                total_scanned += 1
                try:
                    age = int(float(row["AGE"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if age < 18:
                    continue
                pathology = (row.get("PATHOLOGY") or "").strip()
                if not pathology:
                    continue
                adult_used += 1
                cond_counts[pathology] += 1
                evs = ast.literal_eval(row["EVIDENCES"])
                seen_binary: set[str] = set()
                for tok in evs:
                    tok_str = str(tok).strip()
                    if "_@_" in tok_str:
                        continue
                    if tok_str in binary_ev_codes:
                        seen_binary.add(tok_str)
                for ev_code in seen_binary:
                    ev_cond_counts[pathology][ev_code] += 1

    eligible_conditions = sorted(
        c for c, cnt in cond_counts.items() if cnt >= min_condition_count
    )
    if not eligible_conditions:
        raise ValueError("No DDXPlus conditions met min_condition_count in train slice.")

    # Prepare clean output subdirectories
    for sub in ("conditions", "evidence", "sources"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    for old_yaml in (out_dir / "conditions").glob("*.yaml"):
        old_yaml.unlink()

    src_id = "SRC-SYNTHETIC-DDXPLUS-TRAIN"
    citation = (
        "Tchango AF et al. DDXPlus (NeurIPS 2022) — empirical train-split derivation "
        "(SYNTHETIC BENCHMARK ONLY)"
    )

    # 1. source_registry.csv
    with (out_dir / "sources" / "source_registry.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "source_id",
                "title",
                "organization_or_authors",
                "publication_year",
                "url_or_doi",
                "population_studied",
                "verification_status",
            ]
        )
        writer.writerow(
            [
                src_id,
                "DDXPlus Synthetic Train Slice",
                "Mila / DDXPlus",
                "2022",
                "10.6084/m9.figshare.22687585",
                "Synthetic adult patients (train split only)",
                "SYNTHETIC_BENCHMARK_ONLY",
            ]
        )

    # 2. conditions/*.yaml and priors.csv
    total_eligible_rows = sum(cond_counts[c] for c in eligible_conditions)
    num_conds = len(eligible_conditions)
    cond_id_by_name: dict[str, str] = {}

    with (out_dir / "priors.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "condition_id",
                "disease_snomed",
                "disease_name",
                "complaint",
                "age_band",
                "season",
                "region",
                "clinical_setting",
                "prior",
                "source",
                "citation",
                "review_status",
                "version",
            ]
        )
        for cname in eligible_conditions:
            cid = f"ddx-{_slugify(cname)}"
            cond_id_by_name[cname] = cid
            meta = cond_meta.get(cname) or {}
            icd10 = str(meta.get("icd10-id") or "")
            cond_doc = {
                "condition_id": cid,
                "condition_identification": {
                    "condition_name": cname,
                    "icd10_code": icd10,
                    "standard_terminology": {"snomed_ct": cid},
                },
                "source_ids": [src_id],
                "review_status": "SYNTHETIC_BENCHMARK_ONLY",
            }
            (out_dir / "conditions" / f"{_slugify(cname)}.yaml").write_text(
                yaml.safe_dump(cond_doc, sort_keys=False),
                encoding="utf-8",
            )
            prior_val = round(
                (cond_counts[cname] + laplace_alpha)
                / (total_eligible_rows + laplace_alpha * num_conds),
                6,
            )
            writer.writerow(
                [
                    cid,
                    cid,
                    cname,
                    "synthetic_ddxplus",
                    "adult_ge_18",
                    "any",
                    "synthetic",
                    "SYNTHETIC_DDXPLUS_VALIDATE",
                    f"{prior_val:.6f}",
                    src_id,
                    citation,
                    "SYNTHETIC_BENCHMARK_ONLY",
                    "ddxplus-synth-0.1",
                ]
            )

    # 3. empirical binary LRs: lr_positive and lr_negative
    total_ev_counts: Counter[str] = Counter()
    for cname in eligible_conditions:
        total_ev_counts.update(ev_cond_counts[cname])

    lr_entries: list[dict] = []
    study_rows: list[list[str]] = []
    lr_idx = 1

    active_binary_codes = sorted(total_ev_counts.keys())
    for cname in eligible_conditions:
        cid = cond_id_by_name[cname]
        pos_total = cond_counts[cname]
        neg_total = total_eligible_rows - pos_total
        if neg_total <= 0:
            continue
        cond_candidates: list[tuple[float, str, float, float]] = []
        for ev_code in active_binary_codes:
            tp = ev_cond_counts[cname].get(ev_code, 0)
            fp = total_ev_counts[ev_code] - tp
            if tp == 0 and fp == 0:
                continue
            p_ev_given_pos = (tp + laplace_alpha) / (pos_total + 2.0 * laplace_alpha)
            p_ev_given_neg = (fp + laplace_alpha) / (neg_total + 2.0 * laplace_alpha)
            lr_pos = max(0.05, min(20.0, p_ev_given_pos / p_ev_given_neg))
            lr_neg = max(0.05, min(20.0, (1.0 - p_ev_given_pos) / (1.0 - p_ev_given_neg)))
            if tp == 0 and abs(lr_pos - 1.0) < 0.05:
                continue
            info_score = abs(math.log(lr_pos))
            cond_candidates.append((info_score, ev_code, lr_pos, lr_neg))

        cond_candidates.sort(key=lambda item: (-item[0], item[1]))
        for _, ev_code, lr_pos, lr_neg in cond_candidates[:max_lrs_per_condition]:
            lr_id = f"lr-ddx-{lr_idx:05d}"
            lr_idx += 1
            ev_q = str((ev_meta.get(ev_code) or {}).get("question_en") or ev_code)
            lr_entries.append(
                {
                    "id": lr_id,
                    "disease": {"system": "LOCAL", "code": cid, "display": cname},
                    "finding": {"system": "LOCAL", "code": ev_code, "display": ev_q[:120]},
                    "finding_group": None,
                    "is_group_combined": False,
                    "lr_positive": round(lr_pos, 4),
                    "lr_negative": round(lr_neg, 4),
                    "population": "Synthetic DDXPlus adult train slice (non-clinical)",
                    "source": {"type": "local_data", "citation": citation, "doi": None},
                    "quality": "low",
                    "reviewed_by": ["SYNTHETIC_DDXPLUS_ONLY", "NOT_CLINICALLY_APPROVED"],
                    "version": "ddxplus-synth-0.1",
                    "notes": f"{src_id}; derived from {adult_used} adult DDXPlus train rows.",
                }
            )
            study_rows.append(
                [
                    lr_id,
                    src_id,
                    "Synthetic train-split empirical",
                    "Synthetic (DDXPlus)",
                    "Synthetic simulator",
                    "Derived from DDXPlus train split only; not for clinical use.",
                    "SYNTHETIC_BENCHMARK_ONLY",
                ]
            )

    (out_dir / "evidence" / "likelihood_ratios.yaml").write_text(
        yaml.safe_dump(lr_entries, sort_keys=False),
        encoding="utf-8",
    )
    with (out_dir / "evidence" / "lr_study_details.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "lr_id",
                "source_id",
                "confidence_intervals",
                "geographic_setting",
                "clinical_setting",
                "limitations",
                "review_status",
            ]
        )
        writer.writerows(study_rows)

    (out_dir / "README.md").write_text(
        "# Synthetic DDXPlus KB (Benchmarking Only)\n\n"
        "> **WARNING:** Derived strictly from `data sets/ddxplus/release_train_patients.zip` "
        "for Phase 1 software evaluation (`Eval Harness v0`). Never ship with clinical `kb/`.\n",
        encoding="utf-8",
    )

    return SyntheticDDXPlusKBSummary(
        output_dir=out_dir,
        train_rows_scanned=total_scanned,
        adult_train_rows_used=adult_used,
        conditions_count=num_conds,
        binary_evidences_count=len(active_binary_codes),
        lr_entries_count=len(lr_entries),
    )
