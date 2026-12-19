"""Unified orchestration facade for running ingesters, Checkpoint 1, storage, and audit logging."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from src.common.clock import Clock, IdFactory, SequentialIdFactory, SystemClock
from src.common.errors import CheckpointFailedError, MalformedInputError
from src.common.models import Checkpoint1Report, IngestedRecord, IngestionAuditLog
from src.common.types import SourceType, ValidationStatus
from src.ingestion.audit import build_audit_log, emit_audit_log, get_ingestion_logger
from src.ingestion.checkpoint1 import Checkpoint1Verifier
from src.ingestion.config import IngestionConfig
from src.ingestion.csv_ingester import CSVIngester
from src.ingestion.ddxplus_ingester import DDXPlusIngester, DuplicateHandlingMode, SplitName
from src.ingestion.fhir_ingester import (
    SUPPORTED_FHIR_RESOURCES,
    FHIRIngester,
    FHIRIngestionSummary,
)
from src.ingestion.json_ingester import JSONIngester
from src.ingestion.kb_ingester import KBIngester
from src.ingestion.storage import IngestionStagingStore, JSONLBatchExporter


@dataclass(frozen=True)
class PipelineRunResult:
    """Output bundle from a single supervised ingestion + Checkpoint 1 run."""

    records: list[IngestedRecord]
    checkpoint_report: Checkpoint1Report
    audit_log: IngestionAuditLog
    duplicate_count: int = 0
    skipped_count: int = 0
    skipped_by_type: dict[str, int] = field(default_factory=dict)
    unsupported_resource_types: list[str] = field(default_factory=list)
    unresolved_reference_count: int = 0
    stored_count: int = 0
    existing_ignored_count: int = 0
    storage_destination: str = "memory"

    def passed_records(self) -> list[IngestedRecord]:
        """Return only records eligible to pass Checkpoint 1 (ACCEPTED / ACCEPTED_WITH_WARNINGS)."""
        allowed = {ValidationStatus.ACCEPTED, ValidationStatus.ACCEPTED_WITH_WARNINGS}
        return [r for r in self.records if r.validation_status in allowed]


@dataclass(frozen=True)
class BatchIngestionReport:
    """Aggregated report for bounded-memory streaming ingestion of large datasets."""

    run_id: str
    source_name: str
    source_type: SourceType
    split: str | None
    batches_processed: int
    total_rows_read: int
    emitted_records: int
    accepted_count: int
    accepted_with_warnings_count: int
    rejected_count: int
    quarantined_count: int
    duplicate_count: int
    skipped_count: int
    unknown_evidence_rows: int
    unknown_condition_rows: int
    adult_rows: int
    pediatric_rows: int
    stored_count: int
    existing_ignored_count: int
    storage_destination: str
    checkpoint_passed: bool
    duration_ms: float
    failed_batches: int = 0
    failed_records_count: int = 0
    batch_errors: list[str] = field(default_factory=list)


class IngestionPipeline:
    """Entrypoint composing source ingesters, Checkpoint 1 gate, storage, and structured audit logging."""

    def __init__(
        self,
        *,
        config: IngestionConfig | None = None,
        clock: Clock | None = None,
        id_factory: IdFactory | None = None,
        emit_logs: bool = True,
    ) -> None:
        self.config = config or IngestionConfig()
        self.clock = clock or SystemClock()
        self.id_factory = id_factory or SequentialIdFactory()
        self.emit_logs = emit_logs
        self.logger = get_ingestion_logger()

        self.csv = CSVIngester(config=self.config, clock=self.clock, id_factory=self.id_factory)
        self.json = JSONIngester(config=self.config, clock=self.clock, id_factory=self.id_factory)
        self.fhir = FHIRIngester(config=self.config, clock=self.clock, id_factory=self.id_factory)
        self.ddxplus = DDXPlusIngester(config=self.config, clock=self.clock, id_factory=self.id_factory)
        self.kb = KBIngester(config=self.config, clock=self.clock, id_factory=self.id_factory)
        self.checkpoint = Checkpoint1Verifier(clock=self.clock)

    def _persist_records(
        self,
        records: list[IngestedRecord],
        *,
        storage_destination: str,
        storage_path: Path | str | None,
        checkpoint_report: Checkpoint1Report | None = None,
        case_graph_store: Any | None = None,
        staging_store: IngestionStagingStore | None = None,
        jsonl_exporter: JSONLBatchExporter | None = None,
        allow_ddxplus_train_in_case_graph: bool = False,
    ) -> tuple[int, int]:
        if storage_destination == "memory":
            return 0, 0
        if storage_destination == "sqlite":
            owns = staging_store is None
            store = staging_store or IngestionStagingStore(storage_path or ":memory:")
            try:
                stats = store.write_records(records)
                return stats["inserted"], stats["existing_ignored"]
            finally:
                if owns:
                    store.close()
        if storage_destination == "jsonl_export":
            if jsonl_exporter is None and storage_path is None:
                raise MalformedInputError("storage_path is required when storage_destination='jsonl_export'.")
            exporter = jsonl_exporter or JSONLBatchExporter(storage_path)  # type: ignore[arg-type]
            stats = exporter.write_records(records)
            return stats["inserted"], stats["existing_ignored"]
        if storage_destination == "case_graph":
            from src.graph.adapter import IngestionGraphAdapter
            from src.graph.client import GraphClient
            from src.graph.store import SQLiteCaseGraphStore

            owns = case_graph_store is None
            gstore = case_graph_store or SQLiteCaseGraphStore(storage_path or ":memory:")
            adapter = IngestionGraphAdapter(
                allow_ddxplus_train_in_case_graph=allow_ddxplus_train_in_case_graph
            )
            allowed = {ValidationStatus.ACCEPTED, ValidationStatus.ACCEPTED_WITH_WARNINGS}
            clients: dict[str, GraphClient] = {}
            inserted = 0
            ignored = 0
            try:
                for rec in records:
                    if rec.validation_status not in allowed:
                        ignored += 1
                        continue
                    enc_id = rec.encounter_id or rec.patient_id or rec.original_record_id or rec.ingestion_record_id
                    if enc_id not in clients:
                        clients[enc_id] = GraphClient(
                            "ingestion",
                            "0.1.0",
                            enc_id,
                            gstore,
                            clock=self.clock,
                            id_factory=self.id_factory,
                        )
                    client = clients[enc_id]
                    if not gstore.case_exists(enc_id):
                        adapter.ensure_case_from_record(
                            client,
                            rec,
                            checkpoint_report=checkpoint_report,
                        )
                    created = adapter.ingest_record_to_case(
                        client,
                        rec,
                        checkpoint_report=checkpoint_report,
                    )
                    inserted += len(created)
                return inserted, ignored
            finally:
                if owns:
                    gstore.close()
        raise MalformedInputError(f"Unsupported storage_destination: '{storage_destination}'.")

    def _finalize(
        self,
        *,
        run_id: str,
        started_at: Any,
        source_name: str,
        source_type: SourceType,
        records: list[IngestedRecord],
        fail_on_rejected: bool,
        strict_checkpoint: bool,
        duplicate_count: int = 0,
        skipped_count: int = 0,
        skipped_by_type: dict[str, int] | None = None,
        unsupported_resource_types: list[str] | None = None,
        unresolved_reference_count: int = 0,
        storage_destination: str = "memory",
        storage_path: Path | str | None = None,
        staging_store: IngestionStagingStore | None = None,
        case_graph_store: Any | None = None,
    ) -> PipelineRunResult:
        report = self.checkpoint.verify(
            records,
            run_id=run_id,
            evaluated_at=self.clock.now(),
            fail_on_rejected=fail_on_rejected,
        )
        stored_cnt, ignored_cnt = self._persist_records(
            records,
            storage_destination=storage_destination,
            storage_path=storage_path,
            checkpoint_report=report,
            case_graph_store=case_graph_store,
            staging_store=staging_store,
        )
        if staging_store is not None and storage_destination == "sqlite":
            staging_store.save_run_summary(
                run_id=run_id,
                source_name=source_name,
                source_type=source_type.value,
                split=None,
                total_read=len(records) + skipped_count,
                accepted_count=report.counts_by_status.get(ValidationStatus.ACCEPTED.value, 0),
                accepted_with_warnings_count=report.counts_by_status.get(
                    ValidationStatus.ACCEPTED_WITH_WARNINGS.value, 0
                ),
                rejected_count=report.counts_by_status.get(ValidationStatus.REJECTED.value, 0),
                quarantined_count=report.counts_by_status.get(ValidationStatus.QUARANTINED.value, 0),
                duplicate_count=duplicate_count,
                skipped_count=skipped_count,
                summary_dict={
                    "skipped_by_type": dict(skipped_by_type or {}),
                    "unsupported_resource_types": list(unsupported_resource_types or []),
                    "unresolved_reference_count": unresolved_reference_count,
                },
                recorded_at=self.clock.now().isoformat(),
            )
        ended_at = self.clock.now()
        audit_log = build_audit_log(
            run_id=run_id,
            source_name=source_name,
            source_type=source_type,
            started_at=started_at,
            ended_at=ended_at,
            records=records,
            checkpoint_passed=report.passed,
        )
        if self.emit_logs:
            emit_audit_log(self.logger, audit_log)
        if strict_checkpoint and not report.passed:
            raise CheckpointFailedError(
                f"Checkpoint 1 failed for run '{run_id}': {'; '.join(report.blocking_reasons)}"
            )
        return PipelineRunResult(
            records=records,
            checkpoint_report=report,
            audit_log=audit_log,
            duplicate_count=duplicate_count,
            skipped_count=skipped_count,
            skipped_by_type=dict(skipped_by_type or {}),
            unsupported_resource_types=list(unsupported_resource_types or []),
            unresolved_reference_count=unresolved_reference_count,
            stored_count=stored_cnt,
            existing_ignored_count=ignored_cnt,
            storage_destination=storage_destination,
        )

    def run_csv_file(
        self,
        csv_path: Path | str,
        *,
        source_name: str | None = None,
        source_dataset: str = "cleaned_adult_only",
        limit: int | None = None,
        fail_on_rejected: bool = True,
        strict_checkpoint: bool = False,
    ) -> PipelineRunResult:
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records = self.csv.ingest_file(
            csv_path,
            run_id=run_id,
            source_dataset=source_dataset,
            limit=limit,
        )
        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name=source_name or Path(csv_path).name,
            source_type=SourceType.CSV,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
        )

    def run_csv_directory(
        self,
        directory: Path | str | None = None,
        *,
        source_dataset: str = "cleaned_adult_only",
        limit_per_file: int | None = None,
        fail_on_rejected: bool = True,
        strict_checkpoint: bool = False,
    ) -> PipelineRunResult:
        target = Path(directory) if directory else self.config.cleaned_adult_dir
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records = self.csv.ingest_directory(
            target,
            run_id=run_id,
            source_dataset=source_dataset,
            limit_per_file=limit_per_file,
        )
        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name=target.name,
            source_type=SourceType.CSV,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
        )

    def run_json_file(
        self,
        json_path: Path | str,
        *,
        source_dataset: str = "structured_json",
        data_type: str = "json_record",
        required_fields: tuple[str, ...] = (),
        json_schema: dict[str, Any] | None = None,
        fail_on_rejected: bool = True,
        strict_checkpoint: bool = False,
    ) -> PipelineRunResult:
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records = self.json.ingest_file(
            json_path,
            run_id=run_id,
            source_dataset=source_dataset,
            data_type=data_type,
            required_fields=required_fields,
            json_schema=json_schema,
        )
        src_type = SourceType.JSONL if Path(json_path).suffix.lower() == ".jsonl" else SourceType.JSON
        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name=Path(json_path).name,
            source_type=src_type,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
        )

    def run_fhir_server(
        self,
        *,
        resource_types: tuple[str, ...] = SUPPORTED_FHIR_RESOURCES,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        max_resources_per_type: int | None = None,
        verify_references: bool = False,
        fail_on_rejected: bool = True,
        strict_checkpoint: bool = False,
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
    ) -> PipelineRunResult:
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records = self.fhir.ingest_from_server(
            run_id=run_id,
            resource_types=resource_types,
            base_url=base_url,
            client=client,
            max_resources_per_type=max_resources_per_type,
            verify_references=verify_references,
            include_billing_resources=include_billing_resources,
            duplicate_handling=duplicate_handling,
        )
        summary: FHIRIngestionSummary = self.fhir.last_summary
        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name="hapi_fhir_r4",
            source_type=SourceType.FHIR,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
            duplicate_count=summary.duplicate_count,
            skipped_count=summary.skipped_duplicate_count + sum(summary.skipped_by_type.values()),
            skipped_by_type=summary.skipped_by_type,
            unsupported_resource_types=summary.unsupported_resource_types,
            unresolved_reference_count=summary.unresolved_reference_count,
        )

    def run_fhir_bundle_file(
        self,
        bundle_path: Path | str,
        *,
        source_dataset: str = "synthea_fhir_r4",
        verify_references: bool = True,
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
        fail_on_rejected: bool = True,
        strict_checkpoint: bool = False,
        storage_destination: str | None = None,
        storage_path: Path | str | None = None,
        staging_store: IngestionStagingStore | None = None,
        case_graph_store: Any | None = None,
    ) -> PipelineRunResult:
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records = self.fhir.ingest_bundle_file(
            bundle_path,
            run_id=run_id,
            source_dataset=source_dataset,
            verify_references=verify_references,
            include_billing_resources=include_billing_resources,
            duplicate_handling=duplicate_handling,
        )
        summary = self.fhir.last_summary
        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name=Path(bundle_path).name,
            source_type=SourceType.FHIR,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
            duplicate_count=summary.duplicate_count,
            skipped_count=summary.skipped_duplicate_count + sum(summary.skipped_by_type.values()),
            skipped_by_type=summary.skipped_by_type,
            unsupported_resource_types=summary.unsupported_resource_types,
            unresolved_reference_count=summary.unresolved_reference_count,
            storage_destination=storage_destination or self.config.storage_destination,
            storage_path=storage_path or self.config.storage_path,
            staging_store=staging_store,
            case_graph_store=case_graph_store,
        )

    def run_fhir_directory(
        self,
        directory: Path | str | None = None,
        *,
        source_dataset: str = "synthea_fhir_r4",
        verify_references: bool = True,
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
        fail_on_rejected: bool = False,
        strict_checkpoint: bool = False,
        storage_destination: str | None = None,
        storage_path: Path | str | None = None,
        staging_store: IngestionStagingStore | None = None,
        case_graph_store: Any | None = None,
    ) -> PipelineRunResult:
        target = Path(directory) if directory else self.config.synthea_fhir_dir
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records = self.fhir.ingest_bundle_directory(
            target,
            run_id=run_id,
            source_dataset=source_dataset,
            verify_references=verify_references,
            include_billing_resources=include_billing_resources,
            duplicate_handling=duplicate_handling,
        )
        summary = self.fhir.last_summary
        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name=target.name,
            source_type=SourceType.FHIR,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
            duplicate_count=summary.duplicate_count,
            skipped_count=summary.skipped_duplicate_count + sum(summary.skipped_by_type.values()),
            skipped_by_type=summary.skipped_by_type,
            unsupported_resource_types=summary.unsupported_resource_types,
            unresolved_reference_count=summary.unresolved_reference_count,
            storage_destination=storage_destination or self.config.storage_destination,
            storage_path=storage_path or self.config.storage_path,
            staging_store=staging_store,
            case_graph_store=case_graph_store,
        )

    def run_ddxplus_split(
        self,
        split: SplitName,
        *,
        ddxplus_dir: Path | str | None = None,
        limit: int | None = 100,
        offset: int = 0,
        duplicate_handling: DuplicateHandlingMode | None = None,
        fail_on_rejected: bool = False,
        strict_checkpoint: bool = False,
        storage_destination: str | None = None,
        storage_path: Path | str | None = None,
        staging_store: IngestionStagingStore | None = None,
        case_graph_store: Any | None = None,
    ) -> PipelineRunResult:
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records: list[IngestedRecord] = []
        dup_total = 0
        skip_total = 0
        for batch in self.ddxplus.iter_split_batches(
            split,
            run_id=run_id,
            ddxplus_dir=ddxplus_dir,
            limit=limit,
            offset=offset,
            duplicate_handling=duplicate_handling,
        ):
            records.extend(batch.records)
            dup_total += batch.duplicate_rows_in_batch
            skip_total += batch.skipped_duplicates_in_batch

        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name=f"ddxplus_{split}",
            source_type=SourceType.DDXPLUS,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
            duplicate_count=dup_total,
            skipped_count=skip_total,
            storage_destination=storage_destination or self.config.storage_destination,
            storage_path=storage_path or self.config.storage_path,
            staging_store=staging_store,
            case_graph_store=case_graph_store,
        )

    def run_ddxplus_split_batches(
        self,
        split: SplitName,
        *,
        ddxplus_dir: Path | str | None = None,
        batch_size: int | None = None,
        limit: int | None = None,
        offset: int = 0,
        duplicate_handling: DuplicateHandlingMode | None = None,
        validation_mode: str | None = None,
        storage_destination: str | None = None,
        storage_path: Path | str | None = None,
        staging_store: IngestionStagingStore | None = None,
        case_graph_store: Any | None = None,
        allow_ddxplus_train_in_case_graph: bool = False,
        on_batch_error: Literal["raise", "record_and_continue"] = "raise",
    ) -> BatchIngestionReport:
        """Stream a full DDXPlus split in bounded-memory batches with Checkpoint 1 and optional storage."""
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        val_mode = validation_mode or self.config.validation_mode
        fail_on_rejected = val_mode == "strict"
        dest = storage_destination or self.config.storage_destination
        dest_path = storage_path or self.config.storage_path

        owns_staging = False
        active_staging = staging_store
        if dest == "sqlite" and active_staging is None:
            active_staging = IngestionStagingStore(dest_path or ":memory:")
            owns_staging = True

        active_exporter: JSONLBatchExporter | None = None
        if dest == "jsonl_export":
            if dest_path is None:
                raise MalformedInputError("storage_path is required for jsonl_export.")
            active_exporter = JSONLBatchExporter(dest_path, overwrite=True)

        batches = 0
        total_read = 0
        emitted = 0
        accepted = 0
        accepted_warn = 0
        rejected = 0
        quarantined = 0
        duplicates = 0
        skipped = 0
        unk_ev = 0
        unk_cond = 0
        adults = 0
        pediatrics = 0
        stored_total = 0
        ignored_total = 0
        failed_batches = 0
        failed_records_count = 0
        batch_errors: list[str] = []
        all_passed = True

        try:
            for batch in self.ddxplus.iter_split_batches(
                split,
                run_id=run_id,
                ddxplus_dir=ddxplus_dir,
                batch_size=batch_size,
                limit=limit,
                offset=offset,
                duplicate_handling=duplicate_handling,
            ):
                batches += 1
                total_read += batch.total_rows_read
                emitted += len(batch.records)
                duplicates += batch.duplicate_rows_in_batch
                skipped += batch.skipped_duplicates_in_batch
                unk_ev += batch.unknown_evidence_rows
                unk_cond += batch.unknown_condition_rows
                adults += batch.adult_rows
                pediatrics += batch.pediatric_rows

                if batch.records:
                    try:
                        cp_rep = self.checkpoint.verify(
                            batch.records,
                            run_id=f"{run_id}#b{batch.batch_index}",
                            evaluated_at=self.clock.now(),
                            fail_on_rejected=fail_on_rejected,
                        )
                        if not cp_rep.passed:
                            all_passed = False
                        ins, ign = self._persist_records(
                            batch.records,
                            storage_destination=dest,
                            storage_path=dest_path,
                            checkpoint_report=cp_rep,
                            case_graph_store=case_graph_store,
                            staging_store=active_staging,
                            jsonl_exporter=active_exporter,
                            allow_ddxplus_train_in_case_graph=allow_ddxplus_train_in_case_graph,
                        )
                    except Exception as exc:
                        if on_batch_error != "record_and_continue":
                            raise
                        failed_batches += 1
                        failed_records_count += len(batch.records)
                        batch_errors.append(
                            f"batch {batch.batch_index}: {type(exc).__name__}: {exc}"
                        )
                        all_passed = False
                        continue

                    accepted += cp_rep.counts_by_status.get(ValidationStatus.ACCEPTED.value, 0)
                    accepted_warn += cp_rep.counts_by_status.get(
                        ValidationStatus.ACCEPTED_WITH_WARNINGS.value, 0
                    )
                    rejected += cp_rep.counts_by_status.get(ValidationStatus.REJECTED.value, 0)
                    quarantined += cp_rep.counts_by_status.get(ValidationStatus.QUARANTINED.value, 0)
                    stored_total += ins
                    ignored_total += ign

            ended_at = self.clock.now()
            duration_ms = round(max(0.0, (ended_at - started_at).total_seconds() * 1000.0), 3)
            if active_staging is not None:
                active_staging.save_run_summary(
                    run_id=run_id,
                    source_name=f"ddxplus_{split}",
                    source_type=SourceType.DDXPLUS.value,
                    split=split,
                    total_read=total_read,
                    accepted_count=accepted,
                    accepted_with_warnings_count=accepted_warn,
                    rejected_count=rejected,
                    quarantined_count=quarantined,
                    duplicate_count=duplicates,
                    skipped_count=skipped,
                    summary_dict={
                        "batches_processed": batches,
                        "unknown_evidence_rows": unk_ev,
                        "unknown_condition_rows": unk_cond,
                        "adult_rows": adults,
                        "pediatric_rows": pediatrics,
                        "failed_batches": failed_batches,
                        "failed_records_count": failed_records_count,
                        "batch_errors": batch_errors,
                    },
                    recorded_at=ended_at.isoformat(),
                )
        finally:
            if owns_staging and active_staging is not None:
                active_staging.close()

        return BatchIngestionReport(
            run_id=run_id,
            source_name=f"ddxplus_{split}",
            source_type=SourceType.DDXPLUS,
            split=split,
            batches_processed=batches,
            total_rows_read=total_read,
            emitted_records=emitted,
            accepted_count=accepted,
            accepted_with_warnings_count=accepted_warn,
            rejected_count=rejected,
            quarantined_count=quarantined,
            duplicate_count=duplicates,
            skipped_count=skipped,
            unknown_evidence_rows=unk_ev,
            unknown_condition_rows=unk_cond,
            adult_rows=adults,
            pediatric_rows=pediatrics,
            stored_count=stored_total,
            existing_ignored_count=ignored_total,
            storage_destination=dest,
            checkpoint_passed=all_passed,
            duration_ms=duration_ms,
            failed_batches=failed_batches,
            failed_records_count=failed_records_count,
            batch_errors=batch_errors,
        )

    def run_kb_bundle(
        self,
        kb_dir: Path | str | None = None,
        *,
        fail_on_rejected: bool = True,
        strict_checkpoint: bool = False,
    ) -> PipelineRunResult:
        run_id = self.id_factory.new_id("run")
        started_at = self.clock.now()
        records = self.kb.ingest_kb_bundle(kb_dir, run_id=run_id)
        return self._finalize(
            run_id=run_id,
            started_at=started_at,
            source_name="medagents_fever_kb",
            source_type=SourceType.KB,
            records=records,
            fail_on_rejected=fail_on_rejected,
            strict_checkpoint=strict_checkpoint,
        )

    def run_from_config(
        self,
        config: IngestionConfig | None = None,
        *,
        limit: int | None = None,
        staging_store: IngestionStagingStore | None = None,
        case_graph_store: Any | None = None,
    ) -> PipelineRunResult | BatchIngestionReport:
        """Unified entrypoint executing any configured dataset ingestion from IngestionConfig."""
        cfg = config or self.config
        if not cfg.dataset_type:
            raise MalformedInputError("IngestionConfig.dataset_type must be set for run_from_config().")
        fail_on_rejected = cfg.validation_mode == "strict"

        if cfg.dataset_type == "ddxplus":
            split: SplitName = cfg.dataset_split or "validate"
            return self.run_ddxplus_split_batches(
                split,
                ddxplus_dir=cfg.dataset_path or cfg.ddxplus_dir,
                batch_size=cfg.batch_size,
                limit=limit,
                duplicate_handling=cfg.duplicate_handling,
                validation_mode=cfg.validation_mode,
                storage_destination=cfg.storage_destination,
                storage_path=cfg.storage_path,
                staging_store=staging_store,
                case_graph_store=case_graph_store,
            )
        if cfg.dataset_type == "fhir":
            target = cfg.dataset_path or cfg.synthea_fhir_dir
            if target.is_file():
                return self.run_fhir_bundle_file(
                    target,
                    include_billing_resources=cfg.include_billing_fhir_resources,
                    duplicate_handling=cfg.duplicate_handling,
                    fail_on_rejected=fail_on_rejected,
                    storage_destination=cfg.storage_destination,
                    storage_path=cfg.storage_path,
                    staging_store=staging_store,
                    case_graph_store=case_graph_store,
                )
            return self.run_fhir_directory(
                target,
                include_billing_resources=cfg.include_billing_fhir_resources,
                duplicate_handling=cfg.duplicate_handling,
                fail_on_rejected=fail_on_rejected,
                storage_destination=cfg.storage_destination,
                storage_path=cfg.storage_path,
                staging_store=staging_store,
                case_graph_store=case_graph_store,
            )
        if cfg.dataset_type == "csv":
            target = cfg.dataset_path or cfg.cleaned_adult_dir
            if target.is_file():
                return self.run_csv_file(target, limit=limit, fail_on_rejected=fail_on_rejected)
            return self.run_csv_directory(target, limit_per_file=limit, fail_on_rejected=fail_on_rejected)
        if cfg.dataset_type in {"json", "jsonl"}:
            if not cfg.dataset_path:
                raise MalformedInputError("dataset_path is required for json/jsonl ingestion.")
            return self.run_json_file(cfg.dataset_path, fail_on_rejected=fail_on_rejected)
        if cfg.dataset_type == "kb":
            return self.run_kb_bundle(cfg.dataset_path or cfg.kb_dir, fail_on_rejected=fail_on_rejected)
        raise MalformedInputError(f"Unsupported dataset_type '{cfg.dataset_type}'.")
