"""Reusable non-destructive record validators for MedAgents ingestion."""

import math
import re
from datetime import UTC, date, datetime
from typing import Any

from src.common.models import IngestedRecord, ValidationIssue
from src.common.types import IssueSeverity, MappingStatus, ValidationStatus
from src.ingestion.config import PlausibilityBounds

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_iso_date_or_datetime(value: str | None) -> date | datetime | None:
    """Parse an ISO-8601 date or datetime string; return None on failure."""
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if _ISO_DATE_RE.match(cleaned):
        try:
            return date.fromisoformat(cleaned)
        except ValueError:
            return None
    try:
        normalized = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
        parsed = datetime.fromisoformat(normalized)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def safe_float(value: Any) -> float | None:
    """Convert numeric string/number to finite float without raising."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"null", "none", "na", "nan"}:
            return None
        try:
            num = float(stripped)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def compute_age_years(birth_date_str: str | None, reference_date: date) -> float | None:
    """Compute chronological age in years against a deterministic reference date."""
    parsed = parse_iso_date_or_datetime(birth_date_str)
    if parsed is None:
        return None
    bdate = parsed.date() if isinstance(parsed, datetime) else parsed
    days = (reference_date - bdate).days
    return days / 365.2425


def classify_issues(issues: list[ValidationIssue]) -> ValidationStatus:
    """Derive deterministic ValidationStatus from accumulated ValidationIssue entries."""
    has_quarantine = any(i.code.startswith("QUARANTINE_") for i in issues)
    if has_quarantine:
        return ValidationStatus.QUARANTINED
    if any(i.severity == IssueSeverity.ERROR for i in issues):
        return ValidationStatus.REJECTED
    if any(i.severity == IssueSeverity.WARNING for i in issues):
        return ValidationStatus.ACCEPTED_WITH_WARNINGS
    return ValidationStatus.ACCEPTED


def add_issue(
    record: IngestedRecord,
    *,
    code: str,
    severity: IssueSeverity,
    criterion: str,
    message: str,
    field: str | None = None,
) -> None:
    """Append a ValidationIssue and recompute record.validation_status without altering clinical values."""
    record.issues.append(
        ValidationIssue(
            code=code,
            severity=severity,
            criterion=criterion,
            field=field,
            message=message,
        )
    )
    record.validation_status = classify_issues(record.issues)


def validate_required_fields(
    record: IngestedRecord,
    payload: dict[str, Any],
    required_fields: tuple[str, ...],
) -> None:
    """Check required non-empty fields on a record's normalized payload."""
    for field_name in required_fields:
        val = payload.get(field_name)
        if val is None or (isinstance(val, str) and not val.strip()):
            add_issue(
                record,
                code="MISSING_REQUIRED_FIELD",
                severity=IssueSeverity.ERROR,
                criterion="completeness",
                field=field_name,
                message=f"Required field '{field_name}' is missing or empty.",
            )


def validate_adult_age(
    record: IngestedRecord,
    *,
    age_value: Any = None,
    birth_date: str | None = None,
    reference_date: date,
    bounds: PlausibilityBounds,
    enforce_adult: bool = True,
) -> float | None:
    """Validate age >= 18 and human bounds when age or birthDate is provided."""
    computed_age: float | None = None
    field_name = "age"
    if age_value is not None and str(age_value).strip() != "":
        computed_age = safe_float(age_value)
        if computed_age is None:
            add_issue(
                record,
                code="INVALID_AGE_TYPE",
                severity=IssueSeverity.ERROR,
                criterion="type_correctness",
                field="age",
                message=f"Age value '{age_value}' is not numeric.",
            )
            return None
    elif birth_date is not None:
        field_name = "birthDate"
        computed_age = compute_age_years(birth_date, reference_date)
        if computed_age is None:
            add_issue(
                record,
                code="INVALID_BIRTHDATE",
                severity=IssueSeverity.ERROR,
                criterion="date_consistency",
                field="birthDate",
                message=f"Unparseable birthDate '{birth_date}'.",
            )
            return None
    else:
        return None

    if computed_age < 0 or computed_age > bounds.max_human_age:
        add_issue(
            record,
            code="IMPLAUSIBLE_AGE",
            severity=IssueSeverity.ERROR,
            criterion="type_correctness",
            field=field_name,
            message=f"Age {computed_age:.1f} outside plausible human bounds [0, {bounds.max_human_age}].",
        )
    elif enforce_adult and computed_age < bounds.min_adult_age:
        add_issue(
            record,
            code="ADULT_COHORT_VIOLATION",
            severity=IssueSeverity.ERROR,
            criterion="adult_cohort",
            field=field_name,
            message=f"Patient age {computed_age:.1f} < {bounds.min_adult_age} violates adult-only cohort scope.",
        )
    return computed_age


def validate_timestamp(
    record: IngestedRecord,
    timestamp_str: str | None,
    *,
    field: str,
    now_utc: datetime,
    allow_missing: bool = False,
) -> None:
    """Validate ISO date/datetime format and reject timestamps far in the future."""
    if not timestamp_str or not str(timestamp_str).strip():
        if not allow_missing:
            add_issue(
                record,
                code="MISSING_TIMESTAMP",
                severity=IssueSeverity.ERROR,
                criterion="date_consistency",
                field=field,
                message=f"Expected timestamp in '{field}' is missing.",
            )
        return

    parsed = parse_iso_date_or_datetime(str(timestamp_str))
    if parsed is None:
        add_issue(
            record,
            code="INVALID_TIMESTAMP_FORMAT",
            severity=IssueSeverity.ERROR,
            criterion="date_consistency",
            field=field,
            message=f"Invalid ISO date/datetime '{timestamp_str}' in '{field}'.",
        )
        return

    parsed_dt = (
        datetime.combine(parsed, datetime.min.time(), tzinfo=UTC)
        if isinstance(parsed, date) and not isinstance(parsed, datetime)
        else parsed
    )
    # Allow small clock skew (1 day) for synthetically timestamped or timezone-offset feeds.
    if (parsed_dt - now_utc).total_seconds() > 86400:
        add_issue(
            record,
            code="FUTURE_TIMESTAMP",
            severity=IssueSeverity.WARNING,
            criterion="date_consistency",
            field=field,
            message=f"Timestamp '{timestamp_str}' in '{field}' is in the future relative to ingestion clock.",
        )


def validate_vitals_plausibility(
    record: IngestedRecord,
    payload: dict[str, Any],
    bounds: PlausibilityBounds,
) -> None:
    """Check numeric type and biological bounds for adult vitals without altering values."""
    checks: list[tuple[str, float, float]] = [
        ("temperature_c", bounds.temp_c_min, bounds.temp_c_max),
        ("pulse_bpm", bounds.pulse_bpm_min, bounds.pulse_bpm_max),
        ("systolic_bp_mmhg", bounds.sbp_mmhg_min, bounds.sbp_mmhg_max),
        ("diastolic_bp_mmhg", bounds.dbp_mmhg_min, bounds.dbp_mmhg_max),
        ("respiratory_rate_min", bounds.rr_min, bounds.rr_max),
        ("spo2_percent", bounds.spo2_min, bounds.spo2_max),
    ]
    for field_name, low, high in checks:
        raw_val = payload.get(field_name)
        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            continue
        num = safe_float(raw_val)
        if num is None:
            add_issue(
                record,
                code="INVALID_NUMERIC_TYPE",
                severity=IssueSeverity.ERROR,
                criterion="type_correctness",
                field=field_name,
                message=f"Vital '{field_name}' has non-numeric value '{raw_val}'.",
            )
            continue
        if num < low or num > high:
            add_issue(
                record,
                code="IMPLAUSIBLE_VITAL_VALUE",
                severity=IssueSeverity.ERROR,
                criterion="type_correctness",
                field=field_name,
                message=f"Vital '{field_name}'={num} outside biological bounds [{low}, {high}].",
            )

    sbp = safe_float(payload.get("systolic_bp_mmhg"))
    dbp = safe_float(payload.get("diastolic_bp_mmhg"))
    if sbp is not None and dbp is not None and dbp >= sbp:
        add_issue(
            record,
            code="IMPLAUSIBLE_BP_RELATION",
            severity=IssueSeverity.ERROR,
            criterion="type_correctness",
            field="diastolic_bp_mmhg",
            message=f"Diastolic BP ({dbp}) >= Systolic BP ({sbp}).",
        )


def validate_lab_value(
    record: IngestedRecord,
    *,
    value: Any,
    test_name: str | None,
    bounds: PlausibilityBounds,
) -> None:
    """Validate lab numeric values where numeric (or flag qualitative/missing safely)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        add_issue(
            record,
            code="MISSING_LAB_VALUE",
            severity=IssueSeverity.ERROR,
            criterion="completeness",
            field="value",
            message="Lab result value is missing.",
        )
        return
    num = safe_float(value)
    if num is None:
        return
    if num < 0:
        add_issue(
            record,
            code="IMPLAUSIBLE_NEGATIVE_LAB",
            severity=IssueSeverity.ERROR,
            criterion="type_correctness",
            field="value",
            message=f"Lab '{test_name or 'unknown'}' has negative numeric value {num}.",
        )
        return
    if test_name and "platelet" in test_name.lower() and num > bounds.platelets_max_x10_3_ul:
        # Handle raw cells/uL vs x10^3/uL suspicion as warning rather than fabricating conversion.
        add_issue(
            record,
            code="SUSPECT_UNIT_OR_DECIMAL",
            severity=IssueSeverity.WARNING,
            criterion="type_correctness",
            field="value",
            message=f"Platelet value {num} exceeds {bounds.platelets_max_x10_3_ul}; verify unit scale.",
        )


def validate_mapping_status(record: IngestedRecord, mapping_status_raw: str | None) -> MappingStatus:
    """Normalize terminology mapping status and emit explicit uncertainty warnings if unverified."""
    normalized = (mapping_status_raw or "").strip().upper()
    mapping_map = {
        "VERIFIED": MappingStatus.VERIFIED,
        "PROVISIONAL": MappingStatus.PROVISIONAL,
        "UNMAPPED": MappingStatus.UNMAPPED,
        "PENDING": MappingStatus.PENDING,
    }
    status = mapping_map.get(normalized, MappingStatus.UNKNOWN)
    record.provenance.terminology_mapping_status = status

    if status == MappingStatus.PROVISIONAL:
        record.provenance.uncertainty_flags.append("provisional_terminology_mapping")
        add_issue(
            record,
            code="PROVISIONAL_TERMINOLOGY_MAPPING",
            severity=IssueSeverity.WARNING,
            criterion="terminology_mapping",
            field="mapping_status",
            message="Concept relies on a provisional terminology mapping awaiting clinical sign-off.",
        )
    elif status in {MappingStatus.UNMAPPED, MappingStatus.PENDING}:
        record.provenance.uncertainty_flags.append(f"terminology_{status.value.lower()}")
        add_issue(
            record,
            code="UNMAPPED_OR_PENDING_TERMINOLOGY",
            severity=IssueSeverity.WARNING,
            criterion="terminology_mapping",
            field="mapping_status",
            message=f"Terminology mapping status is '{status.value}'; local concept preserved.",
        )
    return status


def apply_batch_integrity_checks(
    records: list[IngestedRecord],
    *,
    reject_on_duplicate_id: bool = False,
    duplicate_handling: str | None = None,
    known_patient_ids: set[str] | None = None,
    known_encounter_ids: set[str] | None = None,
    require_encounter_parent: bool = False,
) -> dict[str, int]:
    """Detect duplicate source record IDs and broken parent references across a batch."""
    seen_keys: dict[tuple[str, str, str], str] = {}
    batch_patients = set(known_patient_ids or ())
    batch_encounters = set(known_encounter_ids or ())
    dup_mode = duplicate_handling or ("quarantine" if reject_on_duplicate_id else "preserve")

    for rec in records:
        if rec.data_type in {"patient", "fhir_patient"} and rec.patient_id:
            batch_patients.add(rec.patient_id)
        if rec.data_type in {"encounter", "fhir_encounter"} and rec.encounter_id:
            batch_encounters.add(rec.encounter_id)

    duplicate_count = 0
    skipped_indices: list[int] = []
    for idx, rec in enumerate(records):
        if rec.original_record_id:
            key = (rec.source_dataset, rec.data_type, rec.original_record_id)
            if key in seen_keys:
                duplicate_count += 1
                if dup_mode == "skip":
                    skipped_indices.append(idx)
                    continue
                is_quarantine = dup_mode == "quarantine" or reject_on_duplicate_id
                add_issue(
                    record=rec,
                    code="QUARANTINE_DUPLICATE_ID" if is_quarantine else "DUPLICATE_RECORD_ID",
                    severity=(
                        IssueSeverity.ERROR
                        if is_quarantine
                        else (IssueSeverity.WARNING if dup_mode in {"flag_warning", "preserve"} else IssueSeverity.INFO)
                    ),
                    criterion="referential_integrity",
                    field="original_record_id",
                    message=f"Duplicate original_record_id '{rec.original_record_id}' (first seen in {seen_keys[key]}).",
                )
            else:
                seen_keys[key] = rec.ingestion_record_id

        if require_encounter_parent and rec.data_type in {
            "symptom",
            "vital",
            "lab_result",
            "timeline_event",
            "fhir_observation",
            "fhir_condition",
            "fhir_medication_request",
            "fhir_medication_administration",
            "fhir_procedure",
            "fhir_diagnostic_report",
            "fhir_immunization",
            "fhir_imaging_study",
            "fhir_care_plan",
            "fhir_care_team",
            "fhir_document_reference",
        }:
            if rec.encounter_id and rec.encounter_id not in batch_encounters:
                add_issue(
                    record=rec,
                    code="BROKEN_ENCOUNTER_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="encounter_id",
                    message=f"Referenced encounter_id '{rec.encounter_id}' does not exist in known encounter index.",
                )
            if rec.patient_id and batch_patients and rec.patient_id not in batch_patients:
                add_issue(
                    record=rec,
                    code="BROKEN_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="patient_id",
                    message=f"Referenced patient_id '{rec.patient_id}' does not exist in known patient index.",
                )

    for idx in reversed(skipped_indices):
        records.pop(idx)

    return {"duplicate_count": duplicate_count, "skipped_count": len(skipped_indices)}
