"""Comprehensive verification tests for DDXPlus, Synthea FHIR R4, batching, storage, and Case Graph."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.common.clock import FixedClock, SequentialIdFactory
from src.common.errors import InvalidGraphInputError
from src.common.types import ValidationStatus
from src.graph import GraphClient, IngestionGraphAdapter, SQLiteCaseGraphStore
from src.ingestion import (
    CLINICAL_FHIR_RESOURCES,
    DIRECTORY_FHIR_RESOURCES,
    IngestionConfig,
    IngestionPipeline,
    IngestionStagingStore,
)


def _write_synthetic_ddxplus(ddx_dir: Path) -> None:
    ddx_dir.mkdir(parents=True, exist_ok=True)
    (ddx_dir / "release_evidences.json").write_text(
        json.dumps(
            {
                "E_1": {
                    "name": "E_1",
                    "question_en": "Do you have fever?",
                    "data_type": "B",
                    "is_antecedent": False,
                    "value_meaning": {},
                },
                "E_2": {
                    "name": "E_2",
                    "question_en": "Where is the pain?",
                    "data_type": "M",
                    "is_antecedent": False,
                    "value_meaning": {"V_1": {"en": "forehead", "fr": "front"}},
                },
            }
        ),
        encoding="utf-8",
    )
    (ddx_dir / "release_conditions.json").write_text(
        json.dumps(
            {
                "Influenza": {
                    "condition_name": "Influenza",
                    "cond-name-eng": "Influenza",
                    "icd10-id": "J11",
                    "severity": 3,
                },
                "Dengue": {
                    "condition_name": "Dengue",
                    "cond-name-eng": "Dengue",
                    "icd10-id": "A90",
                    "severity": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    header = "AGE,DIFFERENTIAL_DIAGNOSIS,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE\n"
    r1 = "29,\"[['Influenza', 0.8], ['Dengue', 0.2]]\",F,Influenza,\"['E_1', 'E_2_@_V_1']\",E_1\n"
    r2 = "42,\"[['Dengue', 0.9]]\",M,Dengue,\"['E_1', 'E_UNKNOWN']\",E_1\n"
    r3 = "10,\"[['Influenza', 0.9]]\",M,Influenza,\"['E_1']\",E_1\n"
    r4 = "35,\"[['UnknownDisease', 0.5]]\",F,Influenza,\"['E_1']\",E_1\n"

    with zipfile.ZipFile(ddx_dir / "release_train_patients.zip", "w") as zf:
        zf.writestr("release_train_patients", header + r1 + r1 + r3)
    with zipfile.ZipFile(ddx_dir / "release_validate_patients.zip", "w") as zf:
        zf.writestr("release_validate_patients", header + r1 + r1 + r2 + r3 + r4)
    with zipfile.ZipFile(ddx_dir / "release_test_patients.zip", "w") as zf:
        zf.writestr("release_test_patients", header + r1)


def test_ddxplus_metadata_mapping_unknown_codes_batching_and_duplicate_modes(
    tmp_path: Path,
) -> None:
    ddx_dir = tmp_path / "ddxplus"
    _write_synthetic_ddxplus(ddx_dir)

    clock = FixedClock(datetime(2026, 12, 19, 8, 0, tzinfo=UTC))
    ids = SequentialIdFactory()

    # 1. Batch streaming with duplicate_handling='preserve'
    cfg = IngestionConfig(
        dataset_path=ddx_dir,
        dataset_type="ddxplus",
        dataset_split="validate",
        batch_size=2,
        validation_mode="lenient",
        duplicate_handling="preserve",
        storage_destination="sqlite",
        storage_path=tmp_path / "ddx_staging.sqlite3",
    )
    pipe = IngestionPipeline(config=cfg, clock=clock, id_factory=ids, emit_logs=False)
    report = pipe.run_from_config(cfg)

    assert report.split == "validate"
    assert report.batches_processed == 3  # 5 rows / batch_size=2 -> 2+2+1
    assert report.total_rows_read == 5
    assert report.emitted_records == 5
    assert report.accepted_with_warnings_count == 2  # r1 + dup r1
    assert report.rejected_count == 3  # r2 unknown ev + r3 minor + r4 unknown diff cond
    assert report.duplicate_count == 1
    assert report.skipped_count == 0
    assert report.unknown_evidence_rows == 1
    assert report.unknown_condition_rows == 1
    assert report.adult_rows == 4
    assert report.pediatric_rows == 1
    assert report.stored_count == 5

    # Verify repeat ingestion idempotency in staging store
    report_repeat = pipe.run_from_config(cfg)
    assert report_repeat.stored_count == 0
    assert report_repeat.existing_ignored_count == 5

    # 2. Verify metadata mapping details on single run
    res = pipe.run_ddxplus_split("validate", ddxplus_dir=ddx_dir, limit=10)
    rec0 = res.records[0]
    ev_tokens = rec0.normalized_payload["observed_findings"]["evidences"]
    assert ev_tokens[0]["question_en"] == "Do you have fever?"
    assert ev_tokens[0]["mapping_found"] is True
    assert ev_tokens[1]["value_label"] == "forehead"
    ref_labels = rec0.normalized_payload["reference_labels"]
    assert ref_labels["pathology_metadata"]["icd10_id"] == "J11"
    assert ref_labels["differential_diagnosis_mapped"][1]["icd10_id"] == "A90"
    assert any(i.code == "UNKNOWN_DDXPLUS_EVIDENCE_CODE" for i in res.records[2].issues)
    assert any(i.code == "UNKNOWN_DDXPLUS_DIFFERENTIAL_CONDITION" for i in res.records[4].issues)

    # 3. Verify duplicate_handling='skip' & 'quarantine'
    rep_skip = pipe.run_ddxplus_split_batches(
        "validate",
        ddxplus_dir=ddx_dir,
        batch_size=2,
        duplicate_handling="skip",
        storage_destination="jsonl_export",
        storage_path=tmp_path / "ddx_val.jsonl",
    )
    assert rep_skip.total_rows_read == 5
    assert rep_skip.emitted_records == 4
    assert rep_skip.duplicate_count == 1
    assert rep_skip.skipped_count == 1
    assert len((tmp_path / "ddx_val.jsonl").read_text(encoding="utf-8").splitlines()) == 4

    rep_q = pipe.run_ddxplus_split_batches(
        "validate",
        ddxplus_dir=ddx_dir,
        batch_size=5,
        duplicate_handling="quarantine",
        storage_destination="memory",
    )
    assert rep_q.quarantined_count == 1


def test_ddxplus_train_blocked_from_clinical_case_graph_by_default(tmp_path: Path) -> None:
    ddx_dir = tmp_path / "ddxplus"
    _write_synthetic_ddxplus(ddx_dir)
    clock = FixedClock(datetime(2026, 12, 19, 8, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    pipe = IngestionPipeline(clock=clock, id_factory=ids, emit_logs=False)

    train_res = pipe.run_ddxplus_split("train", ddxplus_dir=ddx_dir, limit=1)
    assert train_res.records[0].validation_status == ValidationStatus.ACCEPTED_WITH_WARNINGS

    store = SQLiteCaseGraphStore(":memory:")
    client = GraphClient("ingestion", "0.1.0", "DDX-ENC-TRAIN-0", store, clock=clock, id_factory=ids)
    adapter = IngestionGraphAdapter()
    with pytest.raises(InvalidGraphInputError):
        adapter.ingest_record_to_case(client, train_res.records[0], checkpoint_report=train_res.checkpoint_report)
    store.close()


def test_fhir_all_resource_types_explicit_skipped_and_unresolved_references(tmp_path: Path) -> None:
    clock = FixedClock(datetime(2026, 12, 19, 8, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    pipe = IngestionPipeline(clock=clock, id_factory=ids, emit_logs=False)

    fhir_dir = tmp_path / "fhir"
    fhir_dir.mkdir()
    # Infrastructure bundle with Organization
    (fhir_dir / "hospitalInformation001.json").write_text(
        json.dumps(
            {
                "resourceType": "Bundle",
                "type": "batch",
                "entry": [
                    {
                        "fullUrl": "urn:uuid:org-1",
                        "resource": {
                            "resourceType": "Organization",
                            "id": "org-1",
                            "identifier": [{"system": "https://synthea.example", "value": "ORG-1"}],
                            "name": "Synthetic Fever Clinic",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # Patient bundle covering diverse clinical types + billing Claim + unknown CustomResource + broken ref
    (fhir_dir / "patient001.json").write_text(
        json.dumps(
            {
                "resourceType": "Bundle",
                "type": "transaction",
                "entry": [
                    {
                        "fullUrl": "urn:uuid:pat-1",
                        "resource": {
                            "resourceType": "Patient",
                            "id": "pat-1",
                            "birthDate": "1985-03-10",
                            "gender": "male",
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:enc-1",
                        "resource": {
                            "resourceType": "Encounter",
                            "id": "enc-1",
                            "status": "finished",
                            "class": {"code": "AMB"},
                            "subject": {"reference": "urn:uuid:pat-1"},
                            "serviceProvider": {"reference": "Organization?identifier=https://synthea.example|ORG-1"},
                            "period": {"start": "2026-12-01T10:00:00Z"},
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:obs-1",
                        "resource": {
                            "resourceType": "Observation",
                            "id": "obs-1",
                            "status": "final",
                            "subject": {"reference": "urn:uuid:pat-1"},
                            "encounter": {"reference": "urn:uuid:enc-1"},
                            "code": {"coding": [{"system": "http://loinc.org", "code": "8310-5", "display": "Body temp"}]},
                            "valueQuantity": {"value": 39.2, "unit": "Cel"},
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:dr-1",
                        "resource": {
                            "resourceType": "DiagnosticReport",
                            "id": "dr-1",
                            "status": "final",
                            "subject": {"reference": "urn:uuid:pat-1"},
                            "encounter": {"reference": "urn:uuid:enc-1"},
                            "code": {"coding": [{"system": "http://loinc.org", "code": "58410-2", "display": "CBC panel"}]},
                            "result": [{"reference": "urn:uuid:obs-1"}],
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:med-1",
                        "resource": {
                            "resourceType": "Medication",
                            "id": "med-1",
                            "code": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "161", "display": "Acetaminophen"}]},
                            "status": "active",
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:mr-1",
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "mr-1",
                            "status": "completed",
                            "intent": "order",
                            "subject": {"reference": "urn:uuid:pat-1"},
                            "encounter": {"reference": "urn:uuid:enc-1"},
                            "medicationReference": {"reference": "urn:uuid:med-1"},
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:allergy-1",
                        "resource": {
                            "resourceType": "AllergyIntolerance",
                            "id": "allergy-1",
                            "code": {"coding": [{"system": "http://snomed.info/sct", "code": "91936005", "display": "Allergy to penicillin"}]},
                            "patient": {"reference": "urn:uuid:pat-1"},
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:imm-bad",
                        "resource": {
                            "resourceType": "Immunization",
                            "id": "imm-bad",
                            "status": "completed",
                            "vaccineCode": {"coding": [{"system": "http://hl7.org/fhir/sid/cvx", "code": "140", "display": "Influenza"}]},
                            "patient": {"reference": "urn:uuid:pat-1"},
                            "encounter": {"reference": "urn:uuid:enc-DOES-NOT-EXIST"},
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:claim-1",
                        "resource": {
                            "resourceType": "Claim",
                            "id": "claim-1",
                            "status": "active",
                            "patient": {"reference": "urn:uuid:pat-1"},
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:custom-1",
                        "resource": {
                            "resourceType": "UnsupportedCustomResource",
                            "id": "custom-1",
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    staging = IngestionStagingStore(":memory:")
    res = pipe.run_fhir_directory(
        fhir_dir,
        verify_references=True,
        fail_on_rejected=False,
        storage_destination="sqlite",
        staging_store=staging,
    )
    assert "Organization" in DIRECTORY_FHIR_RESOURCES
    assert "DiagnosticReport" in CLINICAL_FHIR_RESOURCES
    assert res.skipped_by_type == {"Claim": 1, "UnsupportedCustomResource": 1}
    assert set(res.unsupported_resource_types) == {"Claim", "UnsupportedCustomResource"}
    assert res.unresolved_reference_count == 1  # imm-bad -> enc-DOES-NOT-EXIST
    imm = next(r for r in res.records if r.original_record_id == "Immunization/imm-bad")
    assert imm.validation_status == ValidationStatus.REJECTED
    assert any(i.code == "UNRESOLVED_FHIR_REFERENCE" for i in imm.issues)

    # Valid clinical records persist to Case Graph idempotently (repeat run adds 0 duplicates)
    gstore = SQLiteCaseGraphStore(":memory:")
    adapter = IngestionGraphAdapter()
    client = GraphClient("ingestion", "0.1.0", "enc-1", gstore, clock=clock, id_factory=ids)
    for rec in res.passed_records():
        if rec.encounter_id == "enc-1":
            adapter.ingest_record_to_case(client, rec, checkpoint_report=res.checkpoint_report)
    view1 = client.view()
    assert view1.case.context.setting == "synthetic_fhir_evaluation"
    assert len(view1.finding_nodes) == 3  # Observation, DiagnosticReport, MedicationRequest
    # Repeat ingestion of same records must be idempotent
    for rec in res.passed_records():
        if rec.encounter_id == "enc-1":
            adapter.ingest_record_to_case(client, rec, checkpoint_report=res.checkpoint_report)
    assert len(client.view().finding_nodes) == 3

    staging.close()
    gstore.close()


def test_real_synthea_full_31_bundles_ingestion_and_staging_parity(
    project_root: Path, tmp_path: Path
) -> None:
    fhir_dir = project_root / "data sets" / "synthea" / "fhir"
    if not fhir_dir.exists():
        pytest.skip("Synthea FHIR directory not found.")

    clock = FixedClock(datetime(2026, 12, 19, 8, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    cfg = IngestionConfig(
        project_root=project_root,
        dataset_path=fhir_dir,
        dataset_type="fhir",
        validation_mode="lenient",
        storage_destination="sqlite",
        storage_path=tmp_path / "synthea_staging.sqlite3",
    )
    pipe = IngestionPipeline(config=cfg, clock=clock, id_factory=ids, emit_logs=False)
    staging = IngestionStagingStore(tmp_path / "synthea_staging.sqlite3")
    try:
        res = pipe.run_from_config(cfg, staging_store=staging)
        # 42,675 total resources - (3,353 Claim + 3,353 ExplanationOfBenefit) = 35,969 clinical+directory+provenance
        assert len(res.records) == 35969
        assert res.skipped_by_type == {"Claim": 3353, "ExplanationOfBenefit": 3353}
        assert res.unresolved_reference_count == 0
        assert res.audit_log.counts_by_status["REJECTED"] == 0
        assert res.stored_count == 35969
        assert staging.count_records(source_dataset="synthea_fhir_r4") == 35969

        # Repeat run is idempotent
        res2 = pipe.run_from_config(cfg, staging_store=staging)
        assert res2.stored_count == 0
        assert res2.existing_ignored_count == 35969
        assert staging.count_records(source_dataset="synthea_fhir_r4") == 35969
    finally:
        staging.close()


def test_ddxplus_batch_failure_isolation_and_offset_recovery(tmp_path: Path) -> None:
    ddx_dir = tmp_path / "ddxplus"
    _write_synthetic_ddxplus(ddx_dir)

    csv_lines = [
        "AGE,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE,DIFFERENTIAL_DIAGNOSIS",
        "28,F,Influenza,\"['E_1', 'E_2_@_V_1']\",E_1,\"[['Influenza', 0.9]]\"",
        "35,M,Influenza,\"['E_1']\",E_1,\"[['Influenza', 0.8]]\"",
        "42,F,Influenza,\"['E_2_@_V_1']\",E_2_@_V_1,\"[['Influenza', 0.85]]\"",
        "12,M,Influenza,\"['E_1']\",E_1,\"[['Influenza', 0.7]]\"",
        "51,F,Influenza,\"['E_1', 'E_2_@_V_1']\",E_1,\"[['Influenza', 0.95]]\"",
    ]
    with zipfile.ZipFile(ddx_dir / "release_train_patients.zip", "w") as zf:
        zf.writestr("release_train_patients.csv", "\n".join(csv_lines))

    clock = FixedClock(datetime(2026, 12, 19, 8, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    staging_path = tmp_path / "staging.sqlite3"
    staging = IngestionStagingStore(staging_path)
    orig_write = staging.write_records
    calls = {"n": 0}

    def flaky_write(records):
        idx = calls["n"]
        calls["n"] += 1
        if idx == 1:
            raise RuntimeError("transient disk failure")
        return orig_write(records)

    staging.write_records = flaky_write  # type: ignore[method-assign]
    pipe = IngestionPipeline(
        config=IngestionConfig(project_root=tmp_path),
        clock=clock,
        id_factory=ids,
        emit_logs=False,
    )
    try:
        rep = pipe.run_ddxplus_split_batches(
            "train",
            ddxplus_dir=ddx_dir,
            batch_size=2,
            validation_mode="lenient",
            duplicate_handling="preserve",
            storage_destination="sqlite",
            staging_store=staging,
            on_batch_error="record_and_continue",
        )
        assert rep.batches_processed == 3
        assert rep.total_rows_read == 5
        assert rep.failed_batches == 1
        assert rep.failed_records_count == 2
        assert len(rep.batch_errors) == 1
        assert "batch 1: RuntimeError: transient disk failure" in rep.batch_errors[0]
        assert rep.checkpoint_passed is False
        # Batches 0 (2 rows) and 2 (1 row) persisted; batch 1 (rows 2, 3) did not.
        assert rep.stored_count == 3
        assert staging.count_records(source_dataset="ddxplus_train") == 3

        summary = staging.get_run_summary(rep.run_id)
        assert summary is not None
        assert summary["summary"]["failed_batches"] == 1
        assert summary["summary"]["failed_records_count"] == 2

        # Recover failed batch using offset + limit after restoring write_records.
        staging.write_records = orig_write  # type: ignore[method-assign]
        rec_rep = pipe.run_ddxplus_split_batches(
            "train",
            ddxplus_dir=ddx_dir,
            batch_size=2,
            offset=2,
            limit=2,
            validation_mode="lenient",
            duplicate_handling="preserve",
            storage_destination="sqlite",
            staging_store=staging,
        )
        assert rec_rep.failed_batches == 0
        assert rec_rep.stored_count == 2
        assert staging.count_records(source_dataset="ddxplus_train") == 5
        status_counts = staging.counts_by_validation_status(source_dataset="ddxplus_train")
        assert status_counts["ACCEPTED_WITH_WARNINGS"] == 4
        assert status_counts["REJECTED"] == 1

        # Full idempotent re-run inserts 0 new records.
        rep2 = pipe.run_ddxplus_split_batches(
            "train",
            ddxplus_dir=ddx_dir,
            batch_size=2,
            validation_mode="lenient",
            duplicate_handling="preserve",
            storage_destination="sqlite",
            staging_store=staging,
        )
        assert rep2.stored_count == 0
        assert rep2.existing_ignored_count == 5
        assert staging.count_records(source_dataset="ddxplus_train") == 5
    finally:
        staging.close()


def test_ddxplus_duplicate_skip_and_provenance_isolation(tmp_path: Path) -> None:
    ddx_dir = tmp_path / "ddxplus"
    _write_synthetic_ddxplus(ddx_dir)

    csv_lines = [
        "AGE,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE,DIFFERENTIAL_DIAGNOSIS",
        "28,F,Influenza,\"['E_1', 'E_2_@_V_1']\",E_1,\"[['Influenza', 0.9]]\"",
        "28,F,Influenza,\"['E_1', 'E_2_@_V_1']\",E_1,\"[['Influenza', 0.9]]\"",
        "10,M,Influenza,\"['E_1']\",E_1,\"[['Influenza', 0.8]]\"",
    ]
    with zipfile.ZipFile(ddx_dir / "release_train_patients.zip", "w") as zf:
        zf.writestr("release_train_patients.csv", "\n".join(csv_lines))

    clock = FixedClock(datetime(2026, 12, 19, 8, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    pipe = IngestionPipeline(
        config=IngestionConfig(project_root=tmp_path),
        clock=clock,
        id_factory=ids,
        emit_logs=False,
    )
    staging = IngestionStagingStore(":memory:")
    try:
        rep = pipe.run_ddxplus_split_batches(
            "train",
            ddxplus_dir=ddx_dir,
            batch_size=10,
            duplicate_handling="skip",
            validation_mode="lenient",
            storage_destination="sqlite",
            staging_store=staging,
        )
        assert rep.total_rows_read == 3
        assert rep.duplicate_count == 1
        assert rep.skipped_count == 1
        assert rep.emitted_records == 2
        assert rep.adult_rows == 1
        assert rep.pediatric_rows == 1
        assert rep.stored_count == 2
        assert staging.count_records(source_dataset="ddxplus_train") == 2

        row = staging._conn.execute(
            "SELECT validation_status, is_synthetic, split, payload_json "
            "FROM ingested_records WHERE original_record_id = 'train:0';"
        ).fetchone()
        assert row is not None
        assert row[0] == "ACCEPTED_WITH_WARNINGS"
        assert row[1] == 1
        assert row[2] == "train"
        payload = json.loads(str(row[3]))
        assert payload["provenance"]["trust_tier"] == "T6"
        assert payload["provenance"]["terminology_mapping_status"] == "PROVISIONAL"
        assert payload["provenance"]["review_status"] == "PENDING_CLINICIAN_REVIEW"
        assert payload["provenance"]["clinically_approved"] is False
        assert payload["original_source_reference"]["split"] == "train"
        assert payload["normalized_payload"]["observed_findings"]["age"] == 28.0
    finally:
        staging.close()


def test_fhir_billing_opt_in_regression(tmp_path: Path) -> None:
    fhir_dir = tmp_path / "fhir"
    fhir_dir.mkdir(parents=True, exist_ok=True)
    (fhir_dir / "patient_billing.json").write_text(
        json.dumps(
            {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "fullUrl": "urn:uuid:pat-b",
                        "resource": {
                            "resourceType": "Patient",
                            "id": "pat-b",
                            "birthDate": "1985-04-10",
                            "gender": "female",
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:claim-b",
                        "resource": {
                            "resourceType": "Claim",
                            "id": "claim-b",
                            "status": "active",
                            "patient": {"reference": "urn:uuid:pat-b"},
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    clock = FixedClock(datetime(2026, 12, 19, 8, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    pipe = IngestionPipeline(
        config=IngestionConfig(project_root=tmp_path),
        clock=clock,
        id_factory=ids,
        emit_logs=False,
    )
    res_default = pipe.run_fhir_directory(
        fhir_dir,
        include_billing_resources=False,
        verify_references=True,
        fail_on_rejected=False,
    )
    assert len(res_default.records) == 1
    assert res_default.skipped_by_type == {"Claim": 1}

    res_opt_in = pipe.run_fhir_directory(
        fhir_dir,
        include_billing_resources=True,
        verify_references=True,
        fail_on_rejected=False,
    )
    assert len(res_opt_in.records) == 2
    assert res_opt_in.skipped_by_type == {}
    assert any(r.data_type == "fhir_claim" for r in res_opt_in.records)
