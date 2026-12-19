# MedAgents Data Ingestion Layer — Final Audit & Developer Handover

**Audit Status:** Completed & Verified  
**Target Scope:** `src/ingestion/`, `src/graph/adapter.py`, `tests/ingestion/test_dataset_ingestion_complete.py`

---

## 1. Completed Ingestion Features

The MedAgents Data Ingestion Layer processes batch datasets (`DDXPlus`, `Synthea FHIR R4`, CSV/JSON/JSONL, and Knowledge Base tables) into canonical `IngestedRecord` envelopes, validates data quality and provenance at **Checkpoint 1**, and persists records safely into isolated SQLite staging (`IngestionStagingStore`) before selective adaptation into the clinical Case Graph (`IngestionGraphAdapter`).

Key implemented modules:
- [`src/ingestion/config.py`](../src/ingestion/config.py): Extended `IngestionConfig` with `dataset_path`, `dataset_type`, `dataset_split`, `batch_size`, `validation_mode`, `duplicate_handling`, `storage_destination`, `storage_path`, and `include_billing_fhir_resources`.
- [`src/ingestion/ddxplus_ingester.py`](../src/ingestion/ddxplus_ingester.py): Added bounded-memory split streaming (`iter_split_batches`, `DDXPlusBatch`), per-split evidence/condition metadata enrichment caches, `json.loads` fast-path with `ast.literal_eval` fallback, unknown code detection, `SEX` validation, adult cohort rule enforcement (`age >= 18`), and configurable duplicate handling (`preserve`, `flag_warning`, `quarantine`, `skip`).
- [`src/ingestion/fhir_ingester.py`](../src/ingestion/fhir_ingester.py): Expanded support to `22` clinical and directory FHIR R4 resource types (`CLINICAL_FHIR_RESOURCES` + `DIRECTORY_FHIR_RESOURCES`) plus opt-in billing resources (`Claim`, `ExplanationOfBenefit`), added `FHIRReferenceIndex` (`fullUrl`, `ResourceType/id`, contained `#id`, conditional `?identifier=`), bundle directory streaming (`ingest_bundle_directory`), explicit unsupported/skipped reporting, and `FHIRIngestionSummary`.
- [`src/ingestion/validators.py`](../src/ingestion/validators.py): Added configurable duplicate handling modes and expanded clinical FHIR encounter reference parent validation.
- [`src/ingestion/checkpoint1.py`](../src/ingestion/checkpoint1.py): Refactored `Checkpoint1Verifier.verify()` into a single `O(N)` validation pass over batches while preserving all quality/trust criteria and audit decisions.
- [`src/ingestion/storage.py`](../src/ingestion/storage.py): Implemented `IngestionStagingStore` (SQLite with WAL/NORMAL pragmas, bulk `executemany()`, deterministic `INSERT OR IGNORE` idempotency, `count_records`, `counts_by_validation_status`, `counts_by_data_type`, `get_run_summary`) and `JSONLBatchExporter`.
- [`src/ingestion/pipeline.py`](../src/ingestion/pipeline.py): Added `BatchIngestionReport`, `run_ddxplus_split_batches` (including `on_batch_error="record_and_continue"` and `offset` recovery), `run_fhir_directory`, `run_from_config`, and `_persist_records`.
- [`src/ingestion/__init__.py`](../src/ingestion/__init__.py): Exported public ingestion configuration, batching, FHIR, and staging APIs.
- [`src/graph/adapter.py`](../src/graph/adapter.py): Enforced `allow_ddxplus_train_in_case_graph=False` by default, tagged synthetic FHIR context (`synthetic_fhir_evaluation`), blocked `REJECTED`/`QUARANTINED` records, and kept deterministic Case Graph node IDs for idempotency.
- [`tests/ingestion/test_dataset_ingestion_complete.py`](../tests/ingestion/test_dataset_ingestion_complete.py): End-to-end tests covering DDXPlus mapping/batching/duplicates, Case Graph isolation, batch failure isolation and `offset` recovery, duplicate skip & provenance preservation, all 31 Synthea bundles (`35,969` records), unresolved reference detection, and billing opt-in regression.

---

## 2. Exact Verified Dataset Counts

### DDXPlus (`data sets/ddxplus/`)

All splits preserve `split` isolation, label/observation separation (`reference_labels` excluded from `observed_findings`), `T6` trust tier, `PROVISIONAL` terminology mapping, `ReviewStatus.PENDING_CLINICIAN_REVIEW`, and `clinically_approved=False`. Pediatric records (`AGE < 18`) are marked `REJECTED` (`ADULT_COHORT_VIOLATION`).

| Split | Batches | Total Read & Emitted | Adult (`ACCEPTED_WITH_WARNINGS`) | Pediatric (`REJECTED`) | Duplicates Detected | Unknown Evidence / Condition Rows | Storage Verified In |
|---|---:|---:|---:|---:|---:|---:|---|
| `train` | 42 | **1,025,602** | **837,465** | **188,137** | 10,162 | 0 / 0 | On-disk `data/runtime/ingestion_staging.sqlite3` |
| `validate` | 6 | **132,448** | **108,372** | **24,076** | 75 | 0 / 0 | In-memory `IngestionStagingStore(":memory:")` |
| `test` | 6 | **134,529** | **109,938** | **24,591** | 101 | 0 / 0 | In-memory `IngestionStagingStore(":memory:")` |

> **Important Storage Note:** Only the DDXPlus `train` split (`1,025,602` rows) is persisted in the `10.23 GB` on-disk staging database (`data/runtime/ingestion_staging.sqlite3`). The `validate` (`132,448`), `test` (`134,529`), and Synthea (`35,969`) runs were verified separately using `IngestionStagingStore(":memory:")` without modifying `data/runtime/ingestion_staging.sqlite3`.

### Synthea FHIR R4 (`data sets/synthea/fhir/` — 31 Bundles)

Verified via `IngestionPipeline.run_fhir_directory(..., verify_references=True)` using in-memory SQLite staging:
- **Default mode (`include_billing_resources=False`):**
  - **Accepted records (`ACCEPTED`):** `35,969` (`0` `REJECTED`)
  - **Supported FHIR resource types persisted:** `22` (`fhir_observation`: `17,390`, `fhir_procedure`: `4,875`, `fhir_diagnostic_report`: `4,011`, `fhir_document_reference`: `1,845`, `fhir_encounter`: `1,845`, `fhir_medication_request`: `1,508`, `fhir_condition`: `1,123`, `fhir_supply_delivery`: `754`, `fhir_medication`: `632`, `fhir_medication_administration`: `632`, `fhir_immunization`: `355`, `fhir_device`: `171`, `fhir_imaging_study`: `149`, `fhir_care_plan`: `102`, `fhir_care_team`: `102`, `fhir_location`: `98`, `fhir_organization`: `97`, `fhir_practitioner`: `97`, `fhir_practitioner_role`: `97`, `fhir_patient`: `29`, `fhir_provenance`: `29`, `fhir_allergy_intolerance`: `28`)
  - **Explicitly skipped billing types:** `Claim` (`3,353`) and `ExplanationOfBenefit` (`3,353`)
  - **Unresolved references:** `0`
  - **Synthetic provenance:** `source_dataset="synthea_fhir_r4"`, `source_system="fhir_bundle_r4"`, `trust_tier="T6"`, `review_status="PENDING_CLINICIAN_REVIEW"`, `clinically_approved=False`, `metadata["is_synthetic"]=True`
- **Opt-in billing mode (`include_billing_resources=True`):**
  - **Total emitted records:** `42,675` (`35,969 + 3,353 + 3,353`), `skipped_by_type={}`, `unresolved_reference_count=0`

---

## 3. SQLite Integrity & Idempotency Verification

### On-Disk Staging Database (`data/runtime/ingestion_staging.sqlite3`)
Reopened read-only (`?mode=ro` SQLite URI) after ingestion finished:
- **File size:** `10,232,967,168` bytes (`~9.53 GiB` / `10.23 GB`, gitignored via `data/` and `*.sqlite3`)
- **`PRAGMA quick_check;`:** `ok`
- **`ddxplus_train` distinct `original_record_id` count:** `1,025,602` (`0` missing/empty IDs, datasets, splits, or JSON payloads; `0` non-synthetic rows)
- **Validation status totals in SQLite:** `ACCEPTED_WITH_WARNINGS = 837,465`, `REJECTED = 188,137`
- **Case Graph isolation (`data/runtime/medagents_casegraph.sqlite3`):** Unmodified (`cases = 1`, `nodes = 29`, `edges = 28`, `events = 57`)

### Repeat-Run Idempotency Results

| Dataset / Split | Storage Target | Pass 1 Stored | Pass 2 Stored | Pass 2 Existing Ignored | Final Row Count |
|---|---|---:|---:|---:|---:|
| `ddxplus_train` | On-disk `ingestion_staging.sqlite3` | 1,025,602 | **0** | **1,025,602** | 1,025,602 |
| `ddxplus_validate` | `:memory:` SQLite staging | 132,448 | **0** | **132,448** | 132,448 |
| `ddxplus_test` | `:memory:` SQLite staging | 134,529 | **0** | **134,529** | 134,529 |
| `synthea_fhir_r4` | `:memory:` SQLite staging | 35,969 | **0** | **35,969** | 35,969 |

---

## 4. Test & Lint Verification Results

- **Non-API pytest suites (`python -m pytest tests/ingestion tests/graph tests/orchestrator tests/reasoning tests/safety tests/verifiers -v -p no:cacheprovider`):**
  - **`77 passed, 5 skipped, 0 failed`**
  - **Skipped tests (5) — require live external services (not running locally):**
    1. `tests/ingestion/test_fhir_ingester.py::test_live_local_hapi_fhir_r4_non_destructive_ingestion` (live HAPI FHIR R4 server required)
    2. `tests/graph/test_postgres_case_graph.py::test_postgres_migrations_crud_fk_concurrency_permissions_and_replay` (PostgreSQL server required)
    3. `tests/graph/test_postgres_case_graph.py::test_postgres_atomic_transaction_and_rollback` (PostgreSQL server required)
    4. `tests/graph/test_postgres_case_graph.py::test_sqlite_and_postgres_behavioral_parity` (PostgreSQL server required)
    5. `tests/graph/test_postgres_case_graph.py::test_orchestrator_end_to_end_on_postgres_store` (PostgreSQL server required)
- **API pytest suite (`python -m pytest tests/api/test_api_priority1.py -v -p no:cacheprovider`):**
  - **`6 passed, 0 failed, 0 skipped`**
- **Combined total:** **`83 passed, 5 skipped, 0 failed`**
- **Ruff (`python -m ruff check --no-cache .`):** **`All checks passed!`** (exit code `0`)

---

## 5. Remaining Limitations

1. **Live external servers not verified:** Neither HAPI FHIR R4 nor PostgreSQL was active locally during verification; the 5 corresponding integration tests remain skipped.
2. **Staging DB size:** Persisting complete raw + normalized JSON payloads for `1,025,602` `ddxplus_train` rows produces a `~10.23 GB` SQLite file (`data/runtime/ingestion_staging.sqlite3`, excluded from Git). Initial full-train write takes ~14.2 minutes (~9.4 minutes on repeat idempotency check).
3. **Lenient staging vs. Case Graph blocking:** In `lenient` validation mode, pediatric DDXPlus rows (`AGE < 18`) are retained in staging with `validation_status="REJECTED"` for audit completeness; `IngestionGraphAdapter` enforces exclusion of `REJECTED` records and blocks `ddxplus_train` unless explicitly opted in.

---

## 6. Instructions for the Next Developer

### Running the Test & Lint Checks
```bash
python -m pytest tests/ingestion tests/graph tests/orchestrator tests/reasoning tests/safety tests/verifiers -v -p no:cacheprovider
python -m pytest tests/api/test_api_priority1.py -v -p no:cacheprovider
python -m ruff check --no-cache .
```
*(Note: `test_dataset_ingestion_complete.py` exercises the 31 local Synthea bundles end-to-end and uses small fixtures for DDXPlus so standard CI/pytest does not scan the 1M-row training archive.)*

### Streaming DDXPlus Splits into SQLite Staging
```python
from pathlib import Path
from src.ingestion import IngestionConfig, IngestionPipeline, IngestionStagingStore

root = Path(".")
pipe = IngestionPipeline(config=IngestionConfig(project_root=root), emit_logs=False)
report = pipe.run_ddxplus_split_batches(
    "validate",  # or "train" / "test"
    batch_size=25000,
    validation_mode="lenient",
    duplicate_handling="preserve",
    storage_destination="sqlite",
    storage_path=root / "data" / "runtime" / "ingestion_staging.sqlite3",
    on_batch_error="record_and_continue",
)
```

### Querying Staging Counts Safely
```python
from src.ingestion import IngestionStagingStore

store = IngestionStagingStore("data/runtime/ingestion_staging.sqlite3")
try:
    print(store.count_records(source_dataset="ddxplus_train"))
    print(store.counts_by_validation_status(source_dataset="ddxplus_train"))
finally:
    store.close()
```

### Running Synthea FHIR Bundle Directory Ingestion
```python
from pathlib import Path
from src.ingestion import IngestionConfig, IngestionPipeline

root = Path(".")
pipe = IngestionPipeline(config=IngestionConfig(project_root=root), emit_logs=False)
res = pipe.run_fhir_directory(
    root / "data sets" / "synthea" / "fhir",
    verify_references=True,
    include_billing_resources=False,
    fail_on_rejected=False,
)
```
