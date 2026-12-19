"""DDXPlus official dataset ingester preserving split isolation, metadata mapping, and streaming batches."""

import ast
import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.common.errors import MalformedInputError, SourceUnavailableError
from src.common.models import IngestedRecord
from src.common.types import IssueSeverity, MappingStatus, ReviewStatus, SourceType, TrustTier
from src.ingestion.base import BaseIngester
from src.ingestion.validators import (
    add_issue,
    safe_float,
    validate_adult_age,
    validate_mapping_status,
    validate_required_fields,
)

DDXPLUS_LICENSE = "CC BY 4.0"
DDXPLUS_ATTRIBUTION = (
    "Tchango AF, Goel R, Wen Z, Martel J, Ghosn J. "
    "DDXPlus: A New Dataset for Automatic Medical Diagnosis. NeurIPS 2022."
)

SplitName = Literal["train", "validate", "test"]
DuplicateHandlingMode = Literal["preserve", "flag_warning", "quarantine", "skip"]

_SPLIT_ZIP_NAMES: dict[SplitName, str] = {
    "train": "release_train_patients.zip",
    "validate": "release_validate_patients.zip",
    "test": "release_test_patients.zip",
}

_VALID_SEX_VALUES = frozenset({"M", "F", "O", "OTHER", "UNKNOWN"})


@dataclass(frozen=True)
class DDXPlusBatch:
    """One bounded-memory batch of ingested DDXPlus records plus per-batch accounting."""

    split: SplitName
    batch_index: int
    records: list[IngestedRecord]
    total_rows_read: int
    duplicate_rows_in_batch: int
    skipped_duplicates_in_batch: int
    unknown_evidence_rows: int
    unknown_condition_rows: int
    adult_rows: int
    pediatric_rows: int


class DDXPlusIngester(BaseIngester):
    """Ingests DDXPlus patient splits and reference metadata without merging or leaking splits."""

    def load_reference_metadata(
        self,
        ddxplus_dir: Path | str | None = None,
        *,
        run_id: str,
    ) -> tuple[list[IngestedRecord], dict[str, Any], dict[str, Any]]:
        """Ingest release_evidences.json and release_conditions.json reference dictionaries."""
        base_dir = Path(ddxplus_dir) if ddxplus_dir else self.config.ddxplus_dir
        ev_path = base_dir / "release_evidences.json"
        cond_path = base_dir / "release_conditions.json"
        if not ev_path.exists():
            raise SourceUnavailableError(f"Missing DDXPlus evidences file: {ev_path}")
        if not cond_path.exists():
            raise SourceUnavailableError(f"Missing DDXPlus conditions file: {cond_path}")

        try:
            evidences = json.loads(ev_path.read_text(encoding="utf-8"))
            conditions = json.loads(cond_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MalformedInputError(f"Malformed DDXPlus reference JSON: {exc}") from exc

        if not isinstance(evidences, dict) or not isinstance(conditions, dict):
            raise MalformedInputError("DDXPlus evidences and conditions must be JSON objects.")

        records: list[IngestedRecord] = []
        for code, payload in evidences.items():
            records.append(
                self.build_record(
                    run_id=run_id,
                    source_dataset="ddxplus_reference",
                    source_system="ddxplus_json",
                    source_type=SourceType.DDXPLUS,
                    file_or_resource_id=f"{ev_path.name}#{code}",
                    original_record_id=code,
                    patient_id=None,
                    encounter_id=None,
                    data_type="ddxplus_evidence",
                    schema_name="ddxplus.evidence",
                    schema_version="neurips-2022",
                    source_timestamp=None,
                    source_id=ev_path.name,
                    extraction_method="ddxplus_reference_loader",
                    raw_payload=payload,
                    normalized_payload={"code": code, **payload} if isinstance(payload, dict) else {"code": code},
                    original_source_reference={"file_path": str(ev_path), "key": code},
                    license_name=DDXPLUS_LICENSE,
                    attribution=DDXPLUS_ATTRIBUTION,
                    review_status=ReviewStatus.PENDING_CLINICIAN_REVIEW,
                    clinically_approved=False,
                    terminology_mapping_status=MappingStatus.PROVISIONAL,
                    trust_tier=TrustTier.T6,
                )
            )

        for cond_name, payload in conditions.items():
            records.append(
                self.build_record(
                    run_id=run_id,
                    source_dataset="ddxplus_reference",
                    source_system="ddxplus_json",
                    source_type=SourceType.DDXPLUS,
                    file_or_resource_id=f"{cond_path.name}#{cond_name}",
                    original_record_id=cond_name,
                    patient_id=None,
                    encounter_id=None,
                    data_type="ddxplus_condition",
                    schema_name="ddxplus.condition",
                    schema_version="neurips-2022",
                    source_timestamp=None,
                    source_id=cond_path.name,
                    extraction_method="ddxplus_reference_loader",
                    raw_payload=payload,
                    normalized_payload={"condition_name": cond_name, **payload} if isinstance(payload, dict) else {"condition_name": cond_name},
                    original_source_reference={"file_path": str(cond_path), "key": cond_name},
                    license_name=DDXPLUS_LICENSE,
                    attribution=DDXPLUS_ATTRIBUTION,
                    review_status=ReviewStatus.PENDING_CLINICIAN_REVIEW,
                    clinically_approved=False,
                    terminology_mapping_status=MappingStatus.PROVISIONAL,
                    trust_tier=TrustTier.T6,
                )
            )

        return records, evidences, conditions

    def iter_split_batches(
        self,
        split: SplitName,
        *,
        run_id: str,
        ddxplus_dir: Path | str | None = None,
        batch_size: int | None = None,
        limit: int | None = None,
        offset: int = 0,
        duplicate_handling: DuplicateHandlingMode | None = None,
        evidences_map: dict[str, Any] | None = None,
        conditions_map: dict[str, Any] | None = None,
    ) -> Iterator[DDXPlusBatch]:
        """Stream one isolated DDXPlus split archive in bounded-memory batches."""
        base_dir = Path(ddxplus_dir) if ddxplus_dir else self.config.ddxplus_dir
        zip_name = _SPLIT_ZIP_NAMES.get(split)
        if not zip_name:
            raise MalformedInputError(f"Invalid DDXPlus split '{split}'.")

        zip_path = base_dir / zip_name
        if not zip_path.exists():
            raise SourceUnavailableError(f"DDXPlus archive not found: {zip_path}")

        effective_batch_size = batch_size or self.config.batch_size
        if effective_batch_size < 1:
            raise MalformedInputError(f"batch_size must be >= 1, got {effective_batch_size}.")
        dup_mode: DuplicateHandlingMode = duplicate_handling or self.config.duplicate_handling

        if evidences_map is None or conditions_map is None:
            _, ev_loaded, cond_loaded = self.load_reference_metadata(base_dir, run_id=run_id)
            evidences_map = evidences_map if evidences_map is not None else ev_loaded
            conditions_map = conditions_map if conditions_map is not None else cond_loaded

        seen_profile_hashes: dict[str, int] = {}
        ev_cache: dict[str, dict[str, Any] | None] = {}
        cond_cache: dict[str, dict[str, Any]] = {}
        ref_date = self.clock.now().date()

        batch_records: list[IngestedRecord] = []
        batch_idx = 0
        rows_read_in_batch = 0
        dup_in_batch = 0
        skipped_in_batch = 0
        unk_ev_in_batch = 0
        unk_cond_in_batch = 0
        adult_in_batch = 0
        pediatric_in_batch = 0
        total_processed = 0

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                member_names = [info.filename for info in zf.infolist() if not info.is_dir()]
                if not member_names:
                    raise MalformedInputError(f"DDXPlus ZIP '{zip_path.name}' contains no patient data files.")
                target_member = member_names[0]

                with zf.open(target_member, "r") as binary_stream:
                    text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8-sig", newline="")
                    reader = csv.DictReader(
                        text_stream,
                        restkey="__extra_columns__",
                        restval="__MISSING__",
                    )
                    required_cols = {
                        "AGE",
                        "SEX",
                        "PATHOLOGY",
                        "EVIDENCES",
                        "INITIAL_EVIDENCE",
                        "DIFFERENTIAL_DIAGNOSIS",
                    }
                    if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
                        missing_cols = sorted(required_cols - set(reader.fieldnames or []))
                        raise MalformedInputError(
                            f"DDXPlus member '{target_member}' missing required columns: {missing_cols}."
                        )

                    for row_idx, row in enumerate(reader):
                        if row_idx < offset:
                            continue
                        if limit is not None and total_processed >= limit:
                            break

                        total_processed += 1
                        rows_read_in_batch += 1

                        profile_hash = _hash_ddxplus_profile(row)
                        seen_count = seen_profile_hashes.get(profile_hash, 0) + 1
                        seen_profile_hashes[profile_hash] = seen_count
                        is_dup = seen_count > 1
                        if is_dup:
                            dup_in_batch += 1
                            if dup_mode == "skip":
                                skipped_in_batch += 1
                                if rows_read_in_batch >= effective_batch_size:
                                    yield DDXPlusBatch(
                                        split=split,
                                        batch_index=batch_idx,
                                        records=batch_records,
                                        total_rows_read=rows_read_in_batch,
                                        duplicate_rows_in_batch=dup_in_batch,
                                        skipped_duplicates_in_batch=skipped_in_batch,
                                        unknown_evidence_rows=unk_ev_in_batch,
                                        unknown_condition_rows=unk_cond_in_batch,
                                        adult_rows=adult_in_batch,
                                        pediatric_rows=pediatric_in_batch,
                                    )
                                    batch_idx += 1
                                    batch_records = []
                                    rows_read_in_batch = 0
                                    dup_in_batch = 0
                                    skipped_in_batch = 0
                                    unk_ev_in_batch = 0
                                    unk_cond_in_batch = 0
                                    adult_in_batch = 0
                                    pediatric_in_batch = 0
                                continue

                        rec, stats = self._build_patient_record(
                            row=row,
                            row_idx=row_idx,
                            split=split,
                            zip_path=zip_path,
                            member_name=target_member,
                            run_id=run_id,
                            evidences_map=evidences_map,
                            conditions_map=conditions_map,
                            profile_hash=profile_hash,
                            seen_count=seen_count,
                            duplicate_handling=dup_mode,
                            ref_date=ref_date,
                            ev_cache=ev_cache,
                            cond_cache=cond_cache,
                        )
                        if stats["unknown_evidence"]:
                            unk_ev_in_batch += 1
                        if stats["unknown_condition"]:
                            unk_cond_in_batch += 1
                        if stats["is_adult"] is True:
                            adult_in_batch += 1
                        elif stats["is_adult"] is False:
                            pediatric_in_batch += 1

                        batch_records.append(rec)

                        if rows_read_in_batch >= effective_batch_size:
                            yield DDXPlusBatch(
                                split=split,
                                batch_index=batch_idx,
                                records=batch_records,
                                total_rows_read=rows_read_in_batch,
                                duplicate_rows_in_batch=dup_in_batch,
                                skipped_duplicates_in_batch=skipped_in_batch,
                                unknown_evidence_rows=unk_ev_in_batch,
                                unknown_condition_rows=unk_cond_in_batch,
                                adult_rows=adult_in_batch,
                                pediatric_rows=pediatric_in_batch,
                            )
                            batch_idx += 1
                            batch_records = []
                            rows_read_in_batch = 0
                            dup_in_batch = 0
                            skipped_in_batch = 0
                            unk_ev_in_batch = 0
                            unk_cond_in_batch = 0
                            adult_in_batch = 0
                            pediatric_in_batch = 0
        except zipfile.BadZipFile as exc:
            raise MalformedInputError(f"Corrupt DDXPlus ZIP '{zip_path.name}': {exc}") from exc

        if rows_read_in_batch > 0:
            yield DDXPlusBatch(
                split=split,
                batch_index=batch_idx,
                records=batch_records,
                total_rows_read=rows_read_in_batch,
                duplicate_rows_in_batch=dup_in_batch,
                skipped_duplicates_in_batch=skipped_in_batch,
                unknown_evidence_rows=unk_ev_in_batch,
                unknown_condition_rows=unk_cond_in_batch,
                adult_rows=adult_in_batch,
                pediatric_rows=pediatric_in_batch,
            )

    def ingest_split(
        self,
        split: SplitName,
        *,
        run_id: str,
        ddxplus_dir: Path | str | None = None,
        limit: int | None = None,
        offset: int = 0,
        duplicate_handling: DuplicateHandlingMode | None = None,
        evidences_map: dict[str, Any] | None = None,
        conditions_map: dict[str, Any] | None = None,
    ) -> list[IngestedRecord]:
        """Ingest one isolated DDXPlus split archive, keeping labels and findings distinct."""
        records: list[IngestedRecord] = []
        for batch in self.iter_split_batches(
            split,
            run_id=run_id,
            ddxplus_dir=ddxplus_dir,
            limit=limit,
            offset=offset,
            duplicate_handling=duplicate_handling,
            evidences_map=evidences_map,
            conditions_map=conditions_map,
        ):
            records.extend(batch.records)
        return records

    def _build_patient_record(
        self,
        *,
        row: dict[str, Any],
        row_idx: int,
        split: SplitName,
        zip_path: Path,
        member_name: str,
        run_id: str,
        evidences_map: dict[str, Any],
        conditions_map: dict[str, Any],
        profile_hash: str,
        seen_count: int,
        duplicate_handling: DuplicateHandlingMode,
        ref_date: Any,
        ev_cache: dict[str, dict[str, Any] | None] | None = None,
        cond_cache: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[IngestedRecord, dict[str, Any]]:
        parsed_evidences, ev_parse_error = _safe_literal_eval(row.get("EVIDENCES"), expected_type=list)
        parsed_diff, diff_parse_error = _safe_literal_eval(
            row.get("DIFFERENTIAL_DIAGNOSIS"), expected_type=list
        )

        def _get_enriched_ev(raw_tok: Any) -> dict[str, Any] | None:
            if raw_tok is None:
                return None
            key = str(raw_tok).strip()
            if not key:
                return None
            if ev_cache is not None and key in ev_cache:
                return ev_cache[key]
            parsed_tok = _parse_evidence_token(key)
            enriched = _enrich_evidence_token(parsed_tok, evidences_map) if parsed_tok else None
            if ev_cache is not None:
                ev_cache[key] = enriched
            return enriched

        def _get_enriched_cond(cname: str) -> dict[str, Any]:
            if cond_cache is not None and cname in cond_cache:
                return cond_cache[cname]
            cmeta = _enrich_condition(cname, conditions_map)
            if cond_cache is not None:
                cond_cache[cname] = cmeta
            return cmeta

        enriched_tokens = []
        for raw_tok in parsed_evidences or []:
            item = _get_enriched_ev(raw_tok)
            if item is not None:
                enriched_tokens.append(item)
        enriched_initial = _get_enriched_ev(row.get("INITIAL_EVIDENCE"))

        pathology = (row.get("PATHOLOGY") or "").strip() or None
        pathology_meta = _get_enriched_cond(pathology) if pathology else None

        diff_mapped: list[dict[str, Any]] = []
        unknown_diff_conditions: list[str] = []
        if isinstance(parsed_diff, list):
            for entry in parsed_diff:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    cname = str(entry[0]).strip()
                    prob = safe_float(entry[1])
                    cmeta = _get_enriched_cond(cname)
                    if not cmeta["mapping_found"]:
                        unknown_diff_conditions.append(cname)
                    diff_mapped.append(
                        {
                            "condition_name": cname,
                            "probability": prob,
                            "icd10_id": cmeta["icd10_id"],
                            "severity": cmeta["severity"],
                            "mapping_found": cmeta["mapping_found"],
                        }
                    )

        sex_raw = (row.get("SEX") or "").strip() or None
        normalized = {
            "split": split,
            "synthetic_record": True,
            "observed_findings": {
                "age": safe_float(row.get("AGE")),
                "sex": sex_raw,
                "initial_evidence": enriched_initial,
                "evidences": enriched_tokens,
            },
            # Reference labels are kept strictly isolated from observed findings.
            "reference_labels": {
                "pathology": pathology,
                "pathology_metadata": pathology_meta,
                "differential_diagnosis": parsed_diff,
                "differential_diagnosis_mapped": diff_mapped,
            },
        }

        uncertainty_flags = [
            "synthetic_benchmark_patient_profile",
            "ddxplus_reference_labels_excluded_from_observations",
        ]
        if seen_count > 1:
            uncertainty_flags.append("duplicate_clinical_profile_in_split")

        original_id = f"{split}:{row_idx}"
        record = self.build_record(
            run_id=run_id,
            source_dataset=f"ddxplus_{split}",
            source_system="ddxplus_archive",
            source_type=SourceType.DDXPLUS,
            file_or_resource_id=f"{zip_path.name}:{member_name}#{row_idx}",
            original_record_id=original_id,
            patient_id=f"DDX-{split.upper()}-{row_idx}",
            encounter_id=f"DDX-ENC-{split.upper()}-{row_idx}",
            data_type="ddxplus_patient",
            schema_name="ddxplus.patient_profile",
            schema_version="neurips-2022",
            source_timestamp=None,
            source_id=f"{zip_path.name}:{member_name}",
            extraction_method="ddxplus_zip_csv_reader",
            raw_payload=dict(row),
            normalized_payload=normalized,
            original_source_reference={
                "zip_path": str(zip_path),
                "zip_member": member_name,
                "split": split,
                "row_index": row_idx,
            },
            license_name=DDXPLUS_LICENSE,
            attribution=DDXPLUS_ATTRIBUTION,
            review_status=ReviewStatus.PENDING_CLINICIAN_REVIEW,
            clinically_approved=False,
            terminology_mapping_status=MappingStatus.PROVISIONAL,
            trust_tier=TrustTier.T6,
            uncertainty_flags=uncertainty_flags,
            metadata={
                "split": split,
                "synthetic_record": True,
                "clinical_profile_hash": profile_hash,
                "profile_occurrence_in_batch": seen_count,
                "evidence_count": len(enriched_tokens),
            },
        )

        validate_required_fields(
            record, row, ("AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE")
        )
        if sex_raw and sex_raw.upper() not in _VALID_SEX_VALUES:
            add_issue(
                record,
                code="INVALID_SEX_VALUE",
                severity=IssueSeverity.WARNING,
                criterion="type_correctness",
                field="SEX",
                message=f"Unexpected DDXPlus SEX value '{sex_raw}'.",
            )
        if "__extra_columns__" in row or any(v == "__MISSING__" for v in row.values()):
            add_issue(
                record,
                code="MALFORMED_CSV_ROW",
                severity=IssueSeverity.ERROR,
                criterion="schema_validity",
                message=f"DDXPlus CSV row {row_idx} column count mismatches header.",
            )
        if ev_parse_error:
            add_issue(
                record,
                code="MALFORMED_EVIDENCES_LIST",
                severity=IssueSeverity.ERROR,
                criterion="schema_validity",
                field="EVIDENCES",
                message=f"Could not parse EVIDENCES column: {ev_parse_error}",
            )
        if diff_parse_error:
            add_issue(
                record,
                code="MALFORMED_DIFFERENTIAL_LIST",
                severity=IssueSeverity.ERROR,
                criterion="schema_validity",
                field="DIFFERENTIAL_DIAGNOSIS",
                message=f"Could not parse DIFFERENTIAL_DIAGNOSIS column: {diff_parse_error}",
            )

        validate_mapping_status(record, "PROVISIONAL")
        computed_age = validate_adult_age(
            record,
            age_value=row.get("AGE"),
            reference_date=ref_date,
            bounds=self.config.bounds,
            enforce_adult=self.config.enforce_adult_cohort,
        )

        unknown_condition = False
        if pathology and pathology not in conditions_map:
            unknown_condition = True
            add_issue(
                record,
                code="UNKNOWN_DDXPLUS_PATHOLOGY",
                severity=IssueSeverity.ERROR,
                criterion="terminology_mapping",
                field="PATHOLOGY",
                message=f"PATHOLOGY '{pathology}' missing from release_conditions.json.",
            )
        if unknown_diff_conditions:
            unknown_condition = True
            add_issue(
                record,
                code="UNKNOWN_DDXPLUS_DIFFERENTIAL_CONDITION",
                severity=IssueSeverity.ERROR,
                criterion="terminology_mapping",
                field="DIFFERENTIAL_DIAGNOSIS",
                message=(
                    f"Differential condition(s) missing from release_conditions.json: "
                    f"{sorted(set(unknown_diff_conditions))[:5]}."
                ),
            )

        all_tokens = ([enriched_initial] if enriched_initial else []) + enriched_tokens
        unknown_ev_codes = [tok["code"] for tok in all_tokens if not tok["mapping_found"]]
        unknown_evidence = bool(unknown_ev_codes)
        if unknown_ev_codes:
            add_issue(
                record,
                code="UNKNOWN_DDXPLUS_EVIDENCE_CODE",
                severity=IssueSeverity.ERROR,
                criterion="terminology_mapping",
                field="EVIDENCES",
                message=f"Unknown DDXPlus evidence code(s): {sorted(set(unknown_ev_codes))[:5]}.",
            )

        if seen_count > 1:
            if duplicate_handling == "quarantine":
                add_issue(
                    record,
                    code="QUARANTINE_DUPLICATE_PROFILE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    message="Duplicate clinical profile quarantined per duplicate_handling='quarantine'.",
                )
            elif duplicate_handling == "flag_warning":
                add_issue(
                    record,
                    code="DUPLICATE_CLINICAL_PROFILE",
                    severity=IssueSeverity.WARNING,
                    criterion="referential_integrity",
                    message="Exact clinical profile appears multiple times in split.",
                )
            else:
                add_issue(
                    record,
                    code="DUPLICATE_CLINICAL_PROFILE",
                    severity=IssueSeverity.INFO,
                    criterion="referential_integrity",
                    message="Exact clinical profile appears multiple times in split (preserved per audit rules).",
                )

        is_adult: bool | None = None
        if computed_age is not None:
            is_adult = computed_age >= self.config.bounds.min_adult_age

        return record, {
            "unknown_evidence": unknown_evidence,
            "unknown_condition": unknown_condition,
            "is_adult": is_adult,
        }


def _hash_ddxplus_profile(row: dict[str, Any]) -> str:
    canonical = "|".join(
        str(row.get(col) or "")
        for col in (
            "AGE",
            "SEX",
            "PATHOLOGY",
            "EVIDENCES",
            "INITIAL_EVIDENCE",
            "DIFFERENTIAL_DIAGNOSIS",
        )
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _enrich_condition(cond_name: str, conditions_map: dict[str, Any]) -> dict[str, Any]:
    meta = conditions_map.get(cond_name)
    if not isinstance(meta, dict):
        return {
            "condition_name": cond_name,
            "cond_name_eng": None,
            "icd10_id": None,
            "severity": None,
            "mapping_found": False,
        }
    return {
        "condition_name": meta.get("condition_name") or cond_name,
        "cond_name_eng": meta.get("cond-name-eng") or meta.get("condition_name") or cond_name,
        "icd10_id": meta.get("icd10-id"),
        "severity": meta.get("severity"),
        "mapping_found": True,
    }


def _enrich_evidence_token(
    tok: dict[str, str | None] | None,
    evidences_map: dict[str, Any],
) -> dict[str, Any] | None:
    if tok is None:
        return None
    code = str(tok["code"])
    val_code = tok.get("value_code")
    meta = evidences_map.get(code)
    if not isinstance(meta, dict):
        return {
            "raw": tok["raw"],
            "code": code,
            "value_code": val_code,
            "value_label": None,
            "evidence_name": None,
            "question_en": None,
            "data_type": None,
            "is_antecedent": None,
            "mapping_found": False,
        }
    val_label: str | None = None
    if val_code is not None:
        vm = meta.get("value_meaning") or {}
        if isinstance(vm, dict) and val_code in vm and isinstance(vm[val_code], dict):
            val_label = vm[val_code].get("en") or vm[val_code].get("fr")
        else:
            val_label = str(val_code)
    return {
        "raw": tok["raw"],
        "code": code,
        "value_code": val_code,
        "value_label": val_label,
        "evidence_name": meta.get("name") or code,
        "question_en": meta.get("question_en"),
        "data_type": meta.get("data_type"),
        "is_antecedent": meta.get("is_antecedent"),
        "mapping_found": True,
    }


def _safe_literal_eval(raw: Any, expected_type: type) -> tuple[Any, str | None]:
    if raw is None:
        return None, "Empty literal expression"
    text = str(raw).strip()
    if not text:
        return None, "Empty literal expression"
    if text[0] == "[" and '"' not in text and "\\" not in text:
        try:
            parsed_fast = json.loads(text.replace("'", '"'))
        except json.JSONDecodeError:
            parsed_fast = None
        if isinstance(parsed_fast, expected_type):
            return parsed_fast, None
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:
        return None, str(exc)
    if not isinstance(parsed, expected_type):
        return None, f"Expected {expected_type.__name__}, got {type(parsed).__name__}"
    return parsed, None


def _parse_evidence_token(token: Any) -> dict[str, str | None] | None:
    if token is None or not str(token).strip():
        return None
    text = str(token).strip()
    if "_@_" in text:
        code, value_code = text.split("_@_", 1)
        return {"raw": text, "code": code, "value_code": value_code}
    return {"raw": text, "code": text, "value_code": None}
