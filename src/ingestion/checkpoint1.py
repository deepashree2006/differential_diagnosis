"""Checkpoint 1 data-quality and trust-verification boundary."""

from collections import Counter
from datetime import datetime

from src.common.clock import Clock, SystemClock
from src.common.models import Checkpoint1Report, CriterionResult, IngestedRecord
from src.common.types import IssueSeverity, MappingStatus, ValidationStatus


class Checkpoint1Verifier:
    """Enforces Checkpoint 1 across ingested batches before downstream reasoning.

    Evaluates 9 criteria:
      CP1-01 Schema validity
      CP1-02 Completeness checks
      CP1-03 Type correctness & biological plausibility
      CP1-04 Referential integrity
      CP1-05 Provenance verification
      CP1-06 Source traceability
      CP1-07 Terminology mapping status checks
      CP1-08 Adult cohort validation (age >= 18)
      CP1-09 Uncertainty & review status preservation
    """

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()

    def verify(
        self,
        records: list[IngestedRecord],
        *,
        run_id: str,
        evaluated_at: datetime | None = None,
        fail_on_rejected: bool = True,
    ) -> Checkpoint1Report:
        """Verify all Checkpoint 1 criteria on a batch and produce a structured report."""
        timestamp = evaluated_at or self._clock.now()
        status_counts = Counter(rec.validation_status.value for rec in records)
        total = len(records)

        if total == 0:
            criteria = [
                CriterionResult(
                    criterion_id="CP1-00",
                    name="Non-empty ingestion batch",
                    passed=False,
                    severity=IssueSeverity.ERROR,
                    checked_count=0,
                    failed_count=1,
                    warning_count=0,
                    details="No records supplied to Checkpoint 1.",
                )
            ]
            return Checkpoint1Report(
                run_id=run_id,
                evaluated_at=timestamp,
                passed=False,
                total_records=0,
                counts_by_status={s.value: 0 for s in ValidationStatus},
                blocking_reasons=["Batch contains 0 records."],
                criteria=criteria,
                record_decisions={},
            )

        criteria: list[CriterionResult] = []
        blocking_reasons: list[str] = []

        # Single-pass aggregation across all 9 criteria for O(N) large-batch throughput.
        err_counts: dict[str, int] = {
            "schema_validity": 0,
            "completeness": 0,
            "type_or_date": 0,
            "referential_integrity": 0,
            "terminology_mapping": 0,
            "adult_cohort": 0,
        }
        warn_counts: dict[str, int] = {
            "schema_validity": 0,
            "completeness": 0,
            "type_or_date": 0,
            "referential_integrity": 0,
            "terminology_mapping": 0,
            "adult_cohort": 0,
        }
        prov_err = 0
        trace_err = 0
        unmapped_or_prov = 0
        uncertainty_count = 0
        decisions: dict[str, ValidationStatus] = {}
        mapping_warn_states = {MappingStatus.PROVISIONAL, MappingStatus.UNMAPPED, MappingStatus.PENDING}

        for rec in records:
            decisions[rec.ingestion_record_id] = rec.validation_status
            prov = rec.provenance
            if (
                not prov.source_dataset.strip()
                or not prov.source_system.strip()
                or not prov.source_id.strip()
                or not prov.extraction_method.strip()
            ):
                prov_err += 1
            if not rec.file_or_resource_id.strip() or not rec.original_source_reference:
                trace_err += 1
            if prov.terminology_mapping_status in mapping_warn_states:
                unmapped_or_prov += 1
            if prov.uncertainty_flags or not prov.clinically_approved:
                uncertainty_count += 1

            rec_err_buckets: set[str] = set()
            rec_warn_buckets: set[str] = set()
            for issue in rec.issues:
                crit = issue.criterion
                bucket: str | None = None
                if crit in {"type_correctness", "date_consistency"}:
                    bucket = "type_or_date"
                elif crit in err_counts:
                    bucket = crit
                if bucket is None:
                    continue
                if issue.severity == IssueSeverity.ERROR:
                    rec_err_buckets.add(bucket)
                elif issue.severity == IssueSeverity.WARNING:
                    rec_warn_buckets.add(bucket)
            for b in rec_err_buckets:
                err_counts[b] += 1
            for b in rec_warn_buckets - rec_err_buckets:
                warn_counts[b] += 1

        # CP1-01 Schema validity
        schema_err, schema_warn = err_counts["schema_validity"], warn_counts["schema_validity"]
        criteria.append(
            CriterionResult(
                criterion_id="CP1-01",
                name="Schema validity",
                passed=schema_err == 0,
                severity=IssueSeverity.ERROR if schema_err else IssueSeverity.INFO,
                checked_count=total,
                failed_count=schema_err,
                warning_count=schema_warn,
                details="Validates structural conformity to canonical schemas and JSON Schemas.",
            )
        )

        # CP1-02 Completeness checks
        comp_err, comp_warn = err_counts["completeness"], warn_counts["completeness"]
        criteria.append(
            CriterionResult(
                criterion_id="CP1-02",
                name="Completeness checks",
                passed=comp_err == 0,
                severity=IssueSeverity.ERROR if comp_err else IssueSeverity.INFO,
                checked_count=total,
                failed_count=comp_err,
                warning_count=comp_warn,
                details="Ensures mandatory fields exist without inventing absent clinical data.",
            )
        )

        # CP1-03 Type correctness & plausibility
        type_err, type_warn = err_counts["type_or_date"], warn_counts["type_or_date"]
        criteria.append(
            CriterionResult(
                criterion_id="CP1-03",
                name="Type correctness and plausibility bounds",
                passed=type_err == 0,
                severity=IssueSeverity.ERROR if type_err else IssueSeverity.INFO,
                checked_count=total,
                failed_count=type_err,
                warning_count=type_warn,
                details="Checks numeric parsing, ISO timestamps, and biological plausibility ranges.",
            )
        )

        # CP1-04 Referential integrity
        ref_err, ref_warn = err_counts["referential_integrity"], warn_counts["referential_integrity"]
        criteria.append(
            CriterionResult(
                criterion_id="CP1-04",
                name="Referential integrity",
                passed=ref_err == 0,
                severity=IssueSeverity.ERROR if ref_err else (IssueSeverity.WARNING if ref_warn else IssueSeverity.INFO),
                checked_count=total,
                failed_count=ref_err,
                warning_count=ref_warn,
                details="Verifies patient/encounter links and flags duplicate IDs cleanly.",
            )
        )

        # CP1-05 Provenance verification
        criteria.append(
            CriterionResult(
                criterion_id="CP1-05",
                name="Provenance verification",
                passed=prov_err == 0,
                severity=IssueSeverity.ERROR if prov_err else IssueSeverity.INFO,
                checked_count=total,
                failed_count=prov_err,
                warning_count=0,
                details="Confirms every record retains dataset, system, source_id, and extraction method.",
            )
        )

        # CP1-06 Source traceability
        criteria.append(
            CriterionResult(
                criterion_id="CP1-06",
                name="Source traceability",
                passed=trace_err == 0,
                severity=IssueSeverity.ERROR if trace_err else IssueSeverity.INFO,
                checked_count=total,
                failed_count=trace_err,
                warning_count=0,
                details="Confirms file/resource ID and exact source locator metadata exist.",
            )
        )

        # CP1-07 Terminology mapping status checks
        term_err, term_warn = err_counts["terminology_mapping"], warn_counts["terminology_mapping"]
        criteria.append(
            CriterionResult(
                criterion_id="CP1-07",
                name="Terminology mapping status",
                passed=term_err == 0,
                severity=IssueSeverity.WARNING if max(term_warn, unmapped_or_prov) > 0 else IssueSeverity.INFO,
                checked_count=total,
                failed_count=term_err,
                warning_count=max(term_warn, unmapped_or_prov),
                details="Surfaces VERIFIED vs PROVISIONAL/UNMAPPED status without forcing invalid codes.",
            )
        )

        # CP1-08 Adult cohort validation
        adult_err, adult_warn = err_counts["adult_cohort"], warn_counts["adult_cohort"]
        criteria.append(
            CriterionResult(
                criterion_id="CP1-08",
                name="Adult cohort validation (age >= 18)",
                passed=adult_err == 0,
                severity=IssueSeverity.ERROR if adult_err else IssueSeverity.INFO,
                checked_count=total,
                failed_count=adult_err,
                warning_count=adult_warn,
                details="Blocks pediatric (< 18 years) clinical patient records from entering adult inference.",
            )
        )

        # CP1-09 Uncertainty & clinician-review status preservation
        criteria.append(
            CriterionResult(
                criterion_id="CP1-09",
                name="Uncertainty and review status preservation",
                passed=True,
                severity=IssueSeverity.INFO,
                checked_count=total,
                failed_count=0,
                warning_count=uncertainty_count,
                details="Preserves explicit nulls, review_status, and clinically_approved=False flags.",
            )
        )

        rejected_or_quarantined = (
            status_counts.get(ValidationStatus.REJECTED.value, 0)
            + status_counts.get(ValidationStatus.QUARANTINED.value, 0)
        )
        if prov_err > 0:
            blocking_reasons.append(f"{prov_err} record(s) missing mandatory provenance fields.")
        if trace_err > 0:
            blocking_reasons.append(f"{trace_err} record(s) missing source traceability references.")
        if fail_on_rejected and rejected_or_quarantined > 0:
            blocking_reasons.append(
                f"{rejected_or_quarantined} record(s) classified as REJECTED or QUARANTINED."
            )

        passed = len(blocking_reasons) == 0 and all(c.passed for c in criteria)

        return Checkpoint1Report(
            run_id=run_id,
            evaluated_at=timestamp,
            passed=passed,
            total_records=total,
            counts_by_status={s.value: status_counts.get(s.value, 0) for s in ValidationStatus},
            blocking_reasons=blocking_reasons,
            criteria=criteria,
            record_decisions=decisions,
        )
