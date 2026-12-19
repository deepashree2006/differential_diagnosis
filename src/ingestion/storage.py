"""Deterministic, idempotent staging storage backends for bulk MedAgents dataset ingestion."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from src.common.models import IngestedRecord


class IngestionStagingStore:
    """SQLite-backed staging repository for validated dataset records and ingestion summaries.

    Keeps bulk benchmark/synthetic dataset records (e.g., DDXPlus splits, Synthea bundles)
    physically isolated from live clinical Case Graph runs while preserving provenance,
    validation status, and deterministic repeat-ingestion idempotency.
    """

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.execute("PRAGMA temp_store = MEMORY;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ingestion_runs (
                run_id TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                split TEXT,
                total_read INTEGER NOT NULL,
                accepted_count INTEGER NOT NULL,
                accepted_with_warnings_count INTEGER NOT NULL,
                rejected_count INTEGER NOT NULL,
                quarantined_count INTEGER NOT NULL,
                duplicate_count INTEGER NOT NULL,
                skipped_count INTEGER NOT NULL,
                summary_json TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ingested_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_dataset TEXT NOT NULL,
                data_type TEXT NOT NULL,
                original_record_id TEXT NOT NULL,
                ingestion_record_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                patient_id TEXT,
                encounter_id TEXT,
                validation_status TEXT NOT NULL,
                is_synthetic INTEGER NOT NULL,
                split TEXT,
                payload_json TEXT NOT NULL,
                UNIQUE(source_dataset, data_type, original_record_id)
            );

            CREATE INDEX IF NOT EXISTS idx_ingested_dataset_status
                ON ingested_records (source_dataset, validation_status);

            CREATE INDEX IF NOT EXISTS idx_ingested_patient_encounter
                ON ingested_records (patient_id, encounter_id);
            """
        )
        self._conn.commit()

    def write_records(self, records: list[IngestedRecord]) -> dict[str, int]:
        """Idempotently store records in bulk without creating duplicates on repeat runs."""
        if not records:
            return {"inserted": 0, "existing_ignored": 0}
        rows: list[tuple[Any, ...]] = []
        for rec in records:
            orig_id = rec.original_record_id or rec.ingestion_record_id
            split = rec.metadata.get("split") or rec.normalized_payload.get("split")
            is_syn = int(
                bool(
                    rec.metadata.get("is_synthetic")
                    or rec.metadata.get("synthetic_record")
                    or rec.normalized_payload.get("synthetic_record")
                    or rec.source_dataset.startswith(("ddxplus", "synthea", "hapi_fhir_synthea"))
                )
            )
            rows.append(
                (
                    rec.source_dataset,
                    rec.data_type,
                    orig_id,
                    rec.ingestion_record_id,
                    rec.run_id,
                    rec.patient_id,
                    rec.encounter_id,
                    rec.validation_status.value,
                    is_syn,
                    str(split) if split is not None else None,
                    rec.model_dump_json(),
                )
            )
        before_changes = self._conn.total_changes
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO ingested_records (
                    source_dataset, data_type, original_record_id,
                    ingestion_record_id, run_id, patient_id, encounter_id,
                    validation_status, is_synthetic, split, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
        inserted = self._conn.total_changes - before_changes
        dedup_ignored = len(rows) - inserted
        return {"inserted": inserted, "existing_ignored": dedup_ignored}

    def save_run_summary(
        self,
        *,
        run_id: str,
        source_name: str,
        source_type: str,
        split: str | None,
        total_read: int,
        accepted_count: int,
        accepted_with_warnings_count: int,
        rejected_count: int,
        quarantined_count: int,
        duplicate_count: int,
        skipped_count: int,
        summary_dict: dict[str, Any],
        recorded_at: str,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO ingestion_runs (
                    run_id, source_name, source_type, split, total_read,
                    accepted_count, accepted_with_warnings_count,
                    rejected_count, quarantined_count,
                    duplicate_count, skipped_count, summary_json, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    total_read = excluded.total_read,
                    accepted_count = excluded.accepted_count,
                    accepted_with_warnings_count = excluded.accepted_with_warnings_count,
                    rejected_count = excluded.rejected_count,
                    quarantined_count = excluded.quarantined_count,
                    duplicate_count = excluded.duplicate_count,
                    skipped_count = excluded.skipped_count,
                    summary_json = excluded.summary_json,
                    recorded_at = excluded.recorded_at;
                """,
                (
                    run_id,
                    source_name,
                    source_type,
                    split,
                    total_read,
                    accepted_count,
                    accepted_with_warnings_count,
                    rejected_count,
                    quarantined_count,
                    duplicate_count,
                    skipped_count,
                    json.dumps(summary_dict, sort_keys=True),
                    recorded_at,
                ),
            )

    def count_records(
        self,
        *,
        source_dataset: str | None = None,
        validation_status: str | None = None,
    ) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if source_dataset is not None:
            clauses.append("source_dataset = ?")
            params.append(source_dataset)
        if validation_status is not None:
            clauses.append("validation_status = ?")
            params.append(validation_status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        row = self._conn.execute(f"SELECT COUNT(*) FROM ingested_records {where};", params).fetchone()
        return int(row[0]) if row else 0

    def counts_by_data_type(self, *, source_dataset: str | None = None) -> dict[str, int]:
        if source_dataset is not None:
            rows = self._conn.execute(
                "SELECT data_type, COUNT(*) FROM ingested_records WHERE source_dataset = ? GROUP BY data_type;",
                (source_dataset,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT data_type, COUNT(*) FROM ingested_records GROUP BY data_type;"
            ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def counts_by_validation_status(self, *, source_dataset: str | None = None) -> dict[str, int]:
        if source_dataset is not None:
            rows = self._conn.execute(
                "SELECT validation_status, COUNT(*) FROM ingested_records WHERE source_dataset = ? GROUP BY validation_status;",
                (source_dataset,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT validation_status, COUNT(*) FROM ingested_records GROUP BY validation_status;"
            ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def get_run_summary(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT run_id, source_name, source_type, split, total_read,
                   accepted_count, accepted_with_warnings_count,
                   rejected_count, quarantined_count,
                   duplicate_count, skipped_count, summary_json, recorded_at
            FROM ingestion_runs
            WHERE run_id = ?;
            """,
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "run_id": str(row[0]),
            "source_name": str(row[1]),
            "source_type": str(row[2]),
            "split": row[3],
            "total_read": int(row[4]),
            "accepted_count": int(row[5]),
            "accepted_with_warnings_count": int(row[6]),
            "rejected_count": int(row[7]),
            "quarantined_count": int(row[8]),
            "duplicate_count": int(row[9]),
            "skipped_count": int(row[10]),
            "summary": json.loads(str(row[11])),
            "recorded_at": str(row[12]),
        }

    def close(self) -> None:
        self._conn.close()


class JSONLBatchExporter:
    """Append-safe JSONL writer for streaming dataset batches to disk."""

    def __init__(self, output_path: Path | str, *, overwrite: bool = False) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and self.output_path.exists():
            self.output_path.unlink()
        self._written_keys: set[tuple[str, str, str]] = set()

    def write_records(self, records: list[IngestedRecord]) -> dict[str, int]:
        inserted = 0
        ignored = 0
        with self.output_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                orig = rec.original_record_id or rec.ingestion_record_id
                key = (rec.source_dataset, rec.data_type, orig)
                if key in self._written_keys:
                    ignored += 1
                    continue
                self._written_keys.add(key)
                fh.write(rec.model_dump_json() + "\n")
                inserted += 1
        return {"inserted": inserted, "existing_ignored": ignored}
