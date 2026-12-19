"""FHIR R4 ingester supporting local HAPI FHIR R4 REST API and Synthea FHIR Bundle files."""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from src.common.errors import MalformedInputError, SourceUnavailableError
from src.common.models import IngestedRecord
from src.common.types import IssueSeverity, MappingStatus, ReviewStatus, SourceType, TrustTier
from src.ingestion.base import BaseIngester
from src.ingestion.validators import (
    add_issue,
    apply_batch_integrity_checks,
    safe_float,
    validate_adult_age,
    validate_required_fields,
    validate_timestamp,
)

CLINICAL_FHIR_RESOURCES: tuple[str, ...] = (
    "Patient",
    "Encounter",
    "Observation",
    "Condition",
    "MedicationRequest",
    "Medication",
    "MedicationAdministration",
    "Procedure",
    "DiagnosticReport",
    "AllergyIntolerance",
    "Immunization",
    "CarePlan",
    "CareTeam",
    "Device",
    "DocumentReference",
    "ImagingStudy",
    "SupplyDelivery",
    "Provenance",
)

DIRECTORY_FHIR_RESOURCES: tuple[str, ...] = (
    "Organization",
    "Location",
    "Practitioner",
    "PractitionerRole",
)

BILLING_FHIR_RESOURCES: tuple[str, ...] = (
    "Claim",
    "ExplanationOfBenefit",
)

SUPPORTED_FHIR_RESOURCES: tuple[str, ...] = CLINICAL_FHIR_RESOURCES + DIRECTORY_FHIR_RESOURCES

_DATA_TYPE_MAP: dict[str, str] = {
    "Patient": "fhir_patient",
    "Encounter": "fhir_encounter",
    "Observation": "fhir_observation",
    "Condition": "fhir_condition",
    "MedicationRequest": "fhir_medication_request",
    "Medication": "fhir_medication",
    "MedicationAdministration": "fhir_medication_administration",
    "Procedure": "fhir_procedure",
    "DiagnosticReport": "fhir_diagnostic_report",
    "AllergyIntolerance": "fhir_allergy_intolerance",
    "Immunization": "fhir_immunization",
    "CarePlan": "fhir_care_plan",
    "CareTeam": "fhir_care_team",
    "Device": "fhir_device",
    "DocumentReference": "fhir_document_reference",
    "ImagingStudy": "fhir_imaging_study",
    "SupplyDelivery": "fhir_supply_delivery",
    "Provenance": "fhir_provenance",
    "Organization": "fhir_organization",
    "Location": "fhir_location",
    "Practitioner": "fhir_practitioner",
    "PractitionerRole": "fhir_practitioner_role",
    "Claim": "fhir_claim",
    "ExplanationOfBenefit": "fhir_explanation_of_benefit",
}

_T2_RESOURCE_TYPES = frozenset(
    {
        "Observation",
        "MedicationRequest",
        "Medication",
        "MedicationAdministration",
        "Procedure",
        "DiagnosticReport",
        "AllergyIntolerance",
        "Immunization",
        "ImagingStudy",
    }
)

_DIRECTORY_REF_FIELDS = frozenset(
    {"serviceProvider", "performer", "author", "custodian", "location", "requester", "managingOrganization"}
)

DuplicateHandlingMode = Literal["preserve", "flag_warning", "quarantine", "skip"]


@dataclass
class FHIRReferenceIndex:
    """In-memory index of FHIR fullUrls, ResourceType/id, and conditional identifiers."""

    direct_refs: set[str] = field(default_factory=set)
    conditional_identifiers: set[tuple[str, str, str]] = field(default_factory=set)
    has_directory_resources: bool = False

    def index_bundle(self, bundle: dict[str, Any]) -> None:
        for entry in bundle.get("entry") or []:
            if not isinstance(entry, dict):
                continue
            full_url = entry.get("fullUrl")
            if full_url:
                self.direct_refs.add(str(full_url))
            res = entry.get("resource")
            if not isinstance(res, dict):
                continue
            rtype = str(res.get("resourceType") or "")
            res_id = str(res.get("id") or "")
            if rtype and res_id:
                self.direct_refs.add(f"{rtype}/{res_id}")
            if rtype in DIRECTORY_FHIR_RESOURCES:
                self.has_directory_resources = True
            for ident in res.get("identifier") or []:
                if isinstance(ident, dict) and ident.get("system") and ident.get("value"):
                    self.conditional_identifiers.add(
                        (rtype, str(ident["system"]), str(ident["value"]))
                    )

    def resolves(self, ref: str, *, contained_ids: set[str] | None = None) -> bool:
        if not ref:
            return True
        if contained_ids and ref in contained_ids:
            return True
        if ref in self.direct_refs:
            return True
        if "?identifier=" in ref:
            target_rt, query = ref.split("?identifier=", 1)
            if "|" in query:
                sys_uri, val = query.split("|", 1)
                return (target_rt, sys_uri, val) in self.conditional_identifiers
        return False


@dataclass
class FHIRIngestionSummary:
    """Explicit accounting of ingested, skipped, duplicate, and unresolved FHIR resources."""

    bundles_processed: int = 0
    total_entries_seen: int = 0
    ingested_count: int = 0
    ingested_by_type: dict[str, int] = field(default_factory=dict)
    skipped_by_type: dict[str, int] = field(default_factory=dict)
    unsupported_resource_types: list[str] = field(default_factory=list)
    duplicate_count: int = 0
    skipped_duplicate_count: int = 0
    unresolved_reference_count: int = 0
    unresolved_references_by_field: dict[str, int] = field(default_factory=dict)


class FHIRIngester(BaseIngester):
    """Ingests FHIR R4 resources from a HAPI FHIR endpoint or FHIR Bundle JSON files."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.last_summary: FHIRIngestionSummary = FHIRIngestionSummary()

    def _allowed_resource_types(self, *, include_billing: bool | None = None) -> set[str]:
        use_billing = (
            self.config.include_billing_fhir_resources
            if include_billing is None
            else include_billing
        )
        allowed = set(SUPPORTED_FHIR_RESOURCES)
        if use_billing:
            allowed.update(BILLING_FHIR_RESOURCES)
        return allowed

    def ingest_from_server(
        self,
        *,
        run_id: str,
        resource_types: tuple[str, ...] = SUPPORTED_FHIR_RESOURCES,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        max_resources_per_type: int | None = None,
        verify_references: bool = False,
        source_dataset: str = "hapi_fhir_synthea_r4",
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
    ) -> list[IngestedRecord]:
        """Query local HAPI FHIR R4 with pagination and validate retrieved resources."""
        allowed = self._allowed_resource_types(include_billing=include_billing_resources)
        endpoint = (base_url or self.config.hapi_fhir_base_url).rstrip("/")
        owns_client = client is None
        http_client = client or httpx.Client(timeout=self.config.http_timeout_seconds)
        records: list[IngestedRecord] = []
        summary = FHIRIngestionSummary()

        try:
            for rtype in resource_types:
                if rtype not in allowed:
                    raise MalformedInputError(f"Unsupported FHIR resource type requested: {rtype}")

                next_url: str | None = f"{endpoint}/{rtype}?_count={self.config.fhir_page_size}"
                pages_fetched = 0
                fetched_for_type = 0
                visited_urls: set[str] = set()

                while next_url and pages_fetched < self.config.max_fhir_pages:
                    if next_url in visited_urls:
                        raise SourceUnavailableError(
                            f"Pagination cycle detected while fetching FHIR {rtype}: {next_url}"
                        )
                    visited_urls.add(next_url)
                    pages_fetched += 1

                    try:
                        resp = http_client.get(next_url, headers={"Accept": "application/fhir+json"})
                    except httpx.HTTPError as exc:
                        raise SourceUnavailableError(
                            f"Failed to connect to HAPI FHIR endpoint '{next_url}': {exc}"
                        ) from exc

                    if resp.status_code >= 400:
                        raise SourceUnavailableError(
                            f"HAPI FHIR returned HTTP {resp.status_code} for '{next_url}'."
                        )

                    try:
                        bundle = resp.json()
                    except ValueError as exc:
                        raise MalformedInputError(
                            f"Invalid JSON payload received from HAPI FHIR at '{next_url}'."
                        ) from exc

                    if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
                        raise MalformedInputError(
                            f"Expected FHIR Bundle from '{next_url}', got '{bundle.get('resourceType') if isinstance(bundle, dict) else type(bundle).__name__}'."
                        )

                    summary.bundles_processed += 1
                    entries = bundle.get("entry") or []
                    for idx, entry in enumerate(entries):
                        if max_resources_per_type is not None and fetched_for_type >= max_resources_per_type:
                            break
                        if not isinstance(entry, dict) or not isinstance(entry.get("resource"), dict):
                            continue
                        summary.total_entries_seen += 1
                        res_obj = entry["resource"]
                        entry_rtype = str(res_obj.get("resourceType") or "Unknown")
                        if entry_rtype not in allowed:
                            summary.skipped_by_type[entry_rtype] = summary.skipped_by_type.get(entry_rtype, 0) + 1
                            if entry_rtype not in summary.unsupported_resource_types:
                                summary.unsupported_resource_types.append(entry_rtype)
                            continue
                        rec = self._convert_resource(
                            resource=res_obj,
                            full_url=entry.get("fullUrl"),
                            run_id=run_id,
                            source_dataset=source_dataset,
                            source_system="hapi_fhir_r4",
                            source_endpoint=endpoint,
                            locator={
                                "endpoint": endpoint,
                                "page": pages_fetched,
                                "entry_index": idx,
                                "fullUrl": entry.get("fullUrl"),
                            },
                        )
                        records.append(rec)
                        summary.ingested_by_type[entry_rtype] = summary.ingested_by_type.get(entry_rtype, 0) + 1
                        fetched_for_type += 1

                    if max_resources_per_type is not None and fetched_for_type >= max_resources_per_type:
                        break
                    next_url = _extract_next_link(bundle)
        finally:
            if owns_client:
                http_client.close()

        dup_stats = apply_batch_integrity_checks(
            records,
            reject_on_duplicate_id=self.config.reject_on_duplicate_id,
            duplicate_handling=duplicate_handling or self.config.duplicate_handling,
            require_encounter_parent=verify_references,
        )
        summary.ingested_count = len(records)
        summary.duplicate_count = dup_stats["duplicate_count"]
        summary.skipped_duplicate_count = dup_stats["skipped_count"]
        self.last_summary = summary
        return records

    def ingest_bundle_file(
        self,
        bundle_path: Path | str,
        *,
        run_id: str,
        source_dataset: str = "synthea_fhir_r4",
        verify_references: bool = True,
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
        ref_index: FHIRReferenceIndex | None = None,
    ) -> list[IngestedRecord]:
        """Ingest a local Synthea or FHIR R4 Bundle JSON file without modifying it."""
        path = Path(bundle_path)
        if not path.exists():
            raise SourceUnavailableError(f"FHIR Bundle file not found: {path}")

        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise MalformedInputError(f"Malformed FHIR JSON file '{path.name}': {exc}") from exc

        return self.ingest_bundle_dict(
            doc,
            run_id=run_id,
            source_dataset=source_dataset,
            file_label=str(path),
            verify_references=verify_references,
            include_billing_resources=include_billing_resources,
            duplicate_handling=duplicate_handling,
            ref_index=ref_index,
        )

    def ingest_bundle_dict(
        self,
        bundle: dict[str, Any],
        *,
        run_id: str,
        source_dataset: str = "synthea_fhir_r4",
        file_label: str = "in_memory_bundle.json",
        verify_references: bool = True,
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
        ref_index: FHIRReferenceIndex | None = None,
        known_patient_ids: set[str] | None = None,
        known_encounter_ids: set[str] | None = None,
    ) -> list[IngestedRecord]:
        """Ingest an in-memory FHIR R4 Bundle dictionary with explicit skip & reference reporting."""
        if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
            raise MalformedInputError("Provided document is not a valid FHIR R4 Bundle.")

        allowed = self._allowed_resource_types(include_billing=include_billing_resources)
        active_index = ref_index or FHIRReferenceIndex()
        if ref_index is None:
            active_index.index_bundle(bundle)

        summary = FHIRIngestionSummary(bundles_processed=1)
        records: list[IngestedRecord] = []
        unresolved_by_field: Counter[str] = Counter()

        entries = bundle.get("entry") or []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance(entry.get("resource"), dict):
                continue
            resource = entry["resource"]
            rtype = str(resource.get("resourceType") or "Unknown")
            summary.total_entries_seen += 1
            if rtype not in allowed:
                summary.skipped_by_type[rtype] = summary.skipped_by_type.get(rtype, 0) + 1
                if rtype not in summary.unsupported_resource_types:
                    summary.unsupported_resource_types.append(rtype)
                continue

            rec = self._convert_resource(
                resource=resource,
                full_url=entry.get("fullUrl"),
                run_id=run_id,
                source_dataset=source_dataset,
                source_system="fhir_bundle_r4",
                source_endpoint=file_label,
                locator={
                    "file_path": file_label,
                    "entry_index": idx,
                    "fullUrl": entry.get("fullUrl"),
                },
            )
            if verify_references:
                self._validate_resource_references(
                    rec,
                    resource=resource,
                    ref_index=active_index,
                    unresolved_counter=unresolved_by_field,
                )
            records.append(rec)
            summary.ingested_by_type[rtype] = summary.ingested_by_type.get(rtype, 0) + 1

        dup_stats = apply_batch_integrity_checks(
            records,
            reject_on_duplicate_id=self.config.reject_on_duplicate_id,
            duplicate_handling=duplicate_handling or self.config.duplicate_handling,
            known_patient_ids=known_patient_ids,
            known_encounter_ids=known_encounter_ids,
            require_encounter_parent=verify_references,
        )
        summary.ingested_count = len(records)
        summary.duplicate_count = dup_stats["duplicate_count"]
        summary.skipped_duplicate_count = dup_stats["skipped_count"]
        summary.unresolved_references_by_field = dict(sorted(unresolved_by_field.items()))
        summary.unresolved_reference_count = sum(unresolved_by_field.values())
        self.last_summary = summary
        return records

    def iter_bundle_directory(
        self,
        directory: Path | str | None = None,
        *,
        run_id: str,
        source_dataset: str = "synthea_fhir_r4",
        verify_references: bool = True,
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
    ) -> Iterator[tuple[Path, list[IngestedRecord], FHIRIngestionSummary]]:
        """Stream all FHIR R4 bundle files in a directory with shared cross-bundle reference index."""
        dir_path = Path(directory) if directory else self.config.synthea_fhir_dir
        if not dir_path.exists():
            raise SourceUnavailableError(f"FHIR bundle directory not found: {dir_path}")

        bundle_paths = sorted(dir_path.glob("*.json"))
        # Index directory/infrastructure bundles first for deterministic conditional ref resolution.
        bundle_paths.sort(
            key=lambda p: (
                0 if p.name.startswith(("hospitalInformation", "practitionerInformation")) else 1,
                p.name,
            )
        )

        ref_index = FHIRReferenceIndex()
        loaded_docs: list[tuple[Path, dict[str, Any]]] = []
        for path in bundle_paths:
            try:
                doc = json.loads(path.read_text(encoding="utf-8-sig"))
            except json.JSONDecodeError as exc:
                raise MalformedInputError(f"Malformed FHIR JSON file '{path.name}': {exc}") from exc
            if not isinstance(doc, dict) or doc.get("resourceType") != "Bundle":
                raise MalformedInputError(f"File '{path.name}' is not a valid FHIR R4 Bundle.")
            ref_index.index_bundle(doc)
            loaded_docs.append((path, doc))

        known_patients: set[str] = set()
        known_encounters: set[str] = set()
        seen_ids: set[tuple[str, str, str]] = set()
        dup_mode = duplicate_handling or self.config.duplicate_handling

        for path, doc in loaded_docs:
            records = self.ingest_bundle_dict(
                doc,
                run_id=run_id,
                source_dataset=source_dataset,
                file_label=str(path),
                verify_references=verify_references,
                include_billing_resources=include_billing_resources,
                duplicate_handling=dup_mode,
                ref_index=ref_index,
                known_patient_ids=known_patients or None,
                known_encounter_ids=known_encounters or None,
            )
            bundle_summary = self.last_summary
            # Cross-bundle duplicate check on (data_type, original_record_id)
            filtered: list[IngestedRecord] = []
            for rec in records:
                if rec.data_type == "fhir_patient" and rec.patient_id:
                    known_patients.add(rec.patient_id)
                elif rec.data_type == "fhir_encounter" and rec.encounter_id:
                    known_encounters.add(rec.encounter_id)
                if rec.original_record_id:
                    key = (rec.source_dataset, rec.data_type, rec.original_record_id)
                    if key in seen_ids:
                        bundle_summary.duplicate_count += 1
                        if dup_mode == "skip":
                            bundle_summary.skipped_duplicate_count += 1
                            continue
                        is_q = dup_mode == "quarantine" or self.config.reject_on_duplicate_id
                        add_issue(
                            rec,
                            code="QUARANTINE_DUPLICATE_ID" if is_q else "DUPLICATE_RECORD_ID",
                            severity=IssueSeverity.ERROR if is_q else IssueSeverity.WARNING,
                            criterion="referential_integrity",
                            field="original_record_id",
                            message=f"Duplicate FHIR resource '{rec.original_record_id}' across bundles.",
                        )
                    else:
                        seen_ids.add(key)
                filtered.append(rec)
            bundle_summary.ingested_count = len(filtered)
            yield path, filtered, bundle_summary

    def ingest_bundle_directory(
        self,
        directory: Path | str | None = None,
        *,
        run_id: str,
        source_dataset: str = "synthea_fhir_r4",
        verify_references: bool = True,
        include_billing_resources: bool | None = None,
        duplicate_handling: DuplicateHandlingMode | None = None,
    ) -> list[IngestedRecord]:
        """Ingest all FHIR R4 bundles in a directory and aggregate summary metrics."""
        all_records: list[IngestedRecord] = []
        agg = FHIRIngestionSummary()
        for _path, recs, b_sum in self.iter_bundle_directory(
            directory,
            run_id=run_id,
            source_dataset=source_dataset,
            verify_references=verify_references,
            include_billing_resources=include_billing_resources,
            duplicate_handling=duplicate_handling,
        ):
            all_records.extend(recs)
            agg.bundles_processed += b_sum.bundles_processed
            agg.total_entries_seen += b_sum.total_entries_seen
            agg.ingested_count += b_sum.ingested_count
            agg.duplicate_count += b_sum.duplicate_count
            agg.skipped_duplicate_count += b_sum.skipped_duplicate_count
            agg.unresolved_reference_count += b_sum.unresolved_reference_count
            for k, v in b_sum.ingested_by_type.items():
                agg.ingested_by_type[k] = agg.ingested_by_type.get(k, 0) + v
            for k, v in b_sum.skipped_by_type.items():
                agg.skipped_by_type[k] = agg.skipped_by_type.get(k, 0) + v
            for rt in b_sum.unsupported_resource_types:
                if rt not in agg.unsupported_resource_types:
                    agg.unsupported_resource_types.append(rt)
            for k, v in b_sum.unresolved_references_by_field.items():
                agg.unresolved_references_by_field[k] = agg.unresolved_references_by_field.get(k, 0) + v
        self.last_summary = agg
        return all_records

    def _convert_resource(
        self,
        *,
        resource: dict[str, Any],
        full_url: str | None,
        run_id: str,
        source_dataset: str,
        source_system: str,
        source_endpoint: str,
        locator: dict[str, Any],
    ) -> IngestedRecord:
        rtype = str(resource.get("resourceType") or "Unknown")
        res_id = str(resource.get("id") or "")
        canonical_ref = f"{rtype}/{res_id}" if res_id else (full_url or f"{rtype}/missing-id")
        data_type = _DATA_TYPE_MAP.get(rtype, f"fhir_{rtype.lower()}")

        patient_id, encounter_id = _extract_fhir_refs(rtype, res_id, full_url, resource)
        source_ts = _extract_fhir_timestamp(rtype, resource)
        code_info = _extract_coding(resource)
        all_refs = _extract_all_references(resource)
        is_synthetic = "synthea" in source_dataset.lower() or "synthea" in json.dumps(
            resource.get("meta") or {}
        ).lower()

        normalized: dict[str, Any] = {
            "resourceType": rtype,
            "id": res_id or None,
            "fullUrl": full_url,
            "synthetic_record": is_synthetic,
            "subject_reference": _nested_get(resource, "subject", "reference")
            or _nested_get(resource, "patient", "reference"),
            "encounter_reference": _nested_get(resource, "encounter", "reference")
            or _nested_get(resource, "context", "reference"),
            "references": all_refs,
            "status": resource.get("status"),
            "coding": code_info,
            "source_timestamp": source_ts,
        }
        if rtype == "Patient":
            normalized["birthDate"] = resource.get("birthDate")
            normalized["gender"] = resource.get("gender")
            normalized["deceasedDateTime"] = resource.get("deceasedDateTime")
        elif rtype == "Encounter":
            normalized["class"] = resource.get("class")
            normalized["period"] = resource.get("period")
        elif rtype == "Observation":
            normalized["category"] = resource.get("category")
            normalized["valueQuantity"] = resource.get("valueQuantity")
            normalized["valueCodeableConcept"] = resource.get("valueCodeableConcept")
            normalized["valueString"] = resource.get("valueString")
            normalized["component"] = resource.get("component")
        elif rtype == "Condition":
            normalized["clinicalStatus"] = resource.get("clinicalStatus")
            normalized["verificationStatus"] = resource.get("verificationStatus")
        elif rtype == "MedicationRequest":
            normalized["intent"] = resource.get("intent")
            normalized["medicationCodeableConcept"] = resource.get("medicationCodeableConcept")
            normalized["medicationReference"] = resource.get("medicationReference")
        elif rtype == "Medication":
            normalized["code"] = resource.get("code")
        elif rtype == "MedicationAdministration":
            normalized["medicationCodeableConcept"] = resource.get("medicationCodeableConcept")
            normalized["context"] = resource.get("context")
        elif rtype == "DiagnosticReport":
            normalized["category"] = resource.get("category")
            normalized["result"] = resource.get("result")
            normalized["issued"] = resource.get("issued")
            normalized["presentedForm_count"] = len(resource.get("presentedForm") or [])
        elif rtype == "AllergyIntolerance":
            normalized["clinicalStatus"] = resource.get("clinicalStatus")
            normalized["verificationStatus"] = resource.get("verificationStatus")
            normalized["criticality"] = resource.get("criticality")
            normalized["category"] = resource.get("category")
        elif rtype == "Immunization":
            normalized["vaccineCode"] = resource.get("vaccineCode")
            normalized["occurrenceDateTime"] = resource.get("occurrenceDateTime")
        elif rtype == "DocumentReference":
            normalized["type"] = resource.get("type")
            normalized["category"] = resource.get("category")
            normalized["content_count"] = len(resource.get("content") or [])
        elif rtype == "ImagingStudy":
            normalized["procedureCode"] = resource.get("procedureCode")
            normalized["numberOfSeries"] = resource.get("numberOfSeries")
            normalized["numberOfInstances"] = resource.get("numberOfInstances")
        elif rtype == "Provenance":
            normalized["recorded"] = resource.get("recorded")
            normalized["target"] = resource.get("target")
        elif rtype in {"Organization", "Location", "Practitioner"}:
            normalized["name"] = resource.get("name")
            normalized["identifier"] = resource.get("identifier")

        version_id = _nested_get(resource, "meta", "versionId")
        mapping_status = MappingStatus.VERIFIED if code_info.get("code") else MappingStatus.UNKNOWN
        if rtype in {"Patient", "Encounter", "Organization", "Location", "Practitioner", "PractitionerRole", "Provenance", "DocumentReference", "CarePlan", "CareTeam"}:
            mapping_status = MappingStatus.VERIFIED

        trust_tier = TrustTier.T2 if rtype in _T2_RESOURCE_TYPES else TrustTier.T6
        uncertainty_flags = ["synthetic_fhir_r4_record"] if is_synthetic else []

        record = self.build_record(
            run_id=run_id,
            source_dataset=source_dataset,
            source_system=source_system,
            source_type=SourceType.FHIR,
            file_or_resource_id=canonical_ref,
            original_record_id=canonical_ref,
            patient_id=patient_id,
            encounter_id=encounter_id,
            data_type=data_type,
            schema_name=f"fhir.r4.{rtype}",
            schema_version=f"R4:{version_id}" if version_id else "R4",
            source_timestamp=source_ts,
            source_id=source_endpoint,
            extraction_method="fhir_r4_resource_mapper",
            raw_payload=resource,
            normalized_payload=normalized,
            original_source_reference=locator,
            review_status=ReviewStatus.PENDING_CLINICIAN_REVIEW,
            clinically_approved=False,
            terminology_mapping_status=mapping_status,
            trust_tier=trust_tier,
            uncertainty_flags=uncertainty_flags,
            metadata={
                "resourceType": rtype,
                "is_synthetic": is_synthetic,
                "fullUrl": full_url,
            },
        )

        self._validate_fhir_resource(record, rtype, resource)
        return record

    def _validate_resource_references(
        self,
        record: IngestedRecord,
        *,
        resource: dict[str, Any],
        ref_index: FHIRReferenceIndex,
        unresolved_counter: Counter[str],
    ) -> None:
        contained_ids = {
            f"#{c['id']}"
            for c in (resource.get("contained") or [])
            if isinstance(c, dict) and c.get("id")
        }
        refs_by_field: dict[str, list[str]] = record.normalized_payload.get("references") or {}
        for field_name, ref_list in refs_by_field.items():
            for ref in ref_list:
                if ref_index.resolves(ref, contained_ids=contained_ids):
                    continue
                unresolved_counter[f"{record.normalized_payload.get('resourceType')}.{field_name}"] += 1
                is_external_dir_ref = (
                    field_name in _DIRECTORY_REF_FIELDS
                    and "?identifier=" in ref
                    and not ref_index.has_directory_resources
                )
                add_issue(
                    record,
                    code=(
                        "UNRESOLVED_EXTERNAL_DIRECTORY_REFERENCE"
                        if is_external_dir_ref
                        else "UNRESOLVED_FHIR_REFERENCE"
                    ),
                    severity=IssueSeverity.WARNING if is_external_dir_ref else IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field=field_name,
                    message=f"FHIR reference '{ref}' in '{field_name}' did not resolve in bundle index.",
                )

    def _validate_fhir_resource(
        self,
        record: IngestedRecord,
        rtype: str,
        resource: dict[str, Any],
    ) -> None:
        now_utc = self.clock.now()

        if not resource.get("id"):
            add_issue(
                record,
                code="MISSING_FHIR_RESOURCE_ID",
                severity=IssueSeverity.ERROR,
                criterion="schema_validity",
                field="id",
                message=f"FHIR {rtype} resource is missing required 'id'.",
            )

        if rtype == "Patient":
            validate_adult_age(
                record,
                birth_date=resource.get("birthDate"),
                reference_date=now_utc.date(),
                bounds=self.config.bounds,
                enforce_adult=self.config.enforce_adult_cohort,
            )
            if not resource.get("birthDate"):
                add_issue(
                    record,
                    code="MISSING_BIRTHDATE",
                    severity=IssueSeverity.WARNING,
                    criterion="completeness",
                    field="birthDate",
                    message="FHIR Patient resource lacks birthDate; cannot verify adult age.",
                )
        elif rtype == "Encounter":
            validate_required_fields(record, resource, ("status",))
            if not resource.get("class"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="class",
                    message="FHIR Encounter missing mandatory R4 'class'.",
                )
            validate_timestamp(
                record,
                _nested_get(resource, "period", "start"),
                field="period.start",
                now_utc=now_utc,
                allow_missing=True,
            )
        elif rtype == "Observation":
            validate_required_fields(record, resource, ("status",))
            if not resource.get("code"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="code",
                    message="FHIR Observation missing mandatory R4 'code'.",
                )
            if not _nested_get(resource, "subject", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="subject.reference",
                    message="FHIR Observation missing 'subject.reference'.",
                )
            vq = resource.get("valueQuantity")
            if isinstance(vq, dict) and "value" in vq:
                if safe_float(vq.get("value")) is None:
                    add_issue(
                        record,
                        code="INVALID_NUMERIC_TYPE",
                        severity=IssueSeverity.ERROR,
                        criterion="type_correctness",
                        field="valueQuantity.value",
                        message="FHIR Observation valueQuantity.value is not numeric.",
                    )
            validate_timestamp(
                record,
                record.source_timestamp,
                field="effectiveDateTime",
                now_utc=now_utc,
                allow_missing=True,
            )
        elif rtype == "Condition":
            if not resource.get("code"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="code",
                    message="FHIR Condition missing 'code'.",
                )
            if not _nested_get(resource, "subject", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="subject.reference",
                    message="FHIR Condition missing 'subject.reference'.",
                )
        elif rtype == "MedicationRequest":
            validate_required_fields(record, resource, ("status", "intent"))
            if not _nested_get(resource, "subject", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="subject.reference",
                    message="FHIR MedicationRequest missing 'subject.reference'.",
                )
        elif rtype == "Medication":
            if not resource.get("code"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="code",
                    message="FHIR Medication missing 'code'.",
                )
        elif rtype == "MedicationAdministration":
            validate_required_fields(record, resource, ("status",))
            if not _nested_get(resource, "subject", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="subject.reference",
                    message="FHIR MedicationAdministration missing 'subject.reference'.",
                )
        elif rtype == "Procedure":
            validate_required_fields(record, resource, ("status",))
            if not _nested_get(resource, "subject", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="subject.reference",
                    message="FHIR Procedure missing 'subject.reference'.",
                )
        elif rtype == "DiagnosticReport":
            validate_required_fields(record, resource, ("status",))
            if not resource.get("code"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="code",
                    message="FHIR DiagnosticReport missing 'code'.",
                )
            if not _nested_get(resource, "subject", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="subject.reference",
                    message="FHIR DiagnosticReport missing 'subject.reference'.",
                )
        elif rtype == "AllergyIntolerance":
            if not resource.get("code"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="code",
                    message="FHIR AllergyIntolerance missing 'code'.",
                )
            if not _nested_get(resource, "patient", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="patient.reference",
                    message="FHIR AllergyIntolerance missing 'patient.reference'.",
                )
        elif rtype == "Immunization":
            validate_required_fields(record, resource, ("status",))
            if not resource.get("vaccineCode"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="vaccineCode",
                    message="FHIR Immunization missing 'vaccineCode'.",
                )
            if not _nested_get(resource, "patient", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="patient.reference",
                    message="FHIR Immunization missing 'patient.reference'.",
                )
        elif rtype in {"CarePlan", "CareTeam", "DocumentReference", "ImagingStudy"}:
            validate_required_fields(record, resource, ("status",))
            if not _nested_get(resource, "subject", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="subject.reference",
                    message=f"FHIR {rtype} missing 'subject.reference'.",
                )
        elif rtype in {"Device", "SupplyDelivery"}:
            if not _nested_get(resource, "patient", "reference"):
                add_issue(
                    record,
                    code="MISSING_PATIENT_REFERENCE",
                    severity=IssueSeverity.ERROR,
                    criterion="referential_integrity",
                    field="patient.reference",
                    message=f"FHIR {rtype} missing 'patient.reference'.",
                )
        elif rtype == "Provenance":
            if not resource.get("target"):
                add_issue(
                    record,
                    code="MISSING_REQUIRED_FIELD",
                    severity=IssueSeverity.ERROR,
                    criterion="completeness",
                    field="target",
                    message="FHIR Provenance missing 'target'.",
                )


def _extract_next_link(bundle: dict[str, Any]) -> str | None:
    for link in bundle.get("link") or []:
        if isinstance(link, dict) and link.get("relation") == "next" and link.get("url"):
            return str(link["url"])
    return None


def _nested_get(obj: dict[str, Any], *keys: str) -> Any:
    cur: Any = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _strip_ref_prefix(ref: str | None) -> str | None:
    if not ref:
        return None
    if ref.startswith("urn:uuid:"):
        return ref[len("urn:uuid:") :]
    if "/" in ref:
        return ref.split("/")[-1]
    return ref


def _extract_all_references(resource: dict[str, Any]) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}

    def _add(field_key: str, obj: Any) -> None:
        if isinstance(obj, dict) and isinstance(obj.get("reference"), str) and obj["reference"].strip():
            refs.setdefault(field_key, []).append(obj["reference"].strip())

    for key, val in resource.items():
        if key in {"text", "contained"}:
            continue
        if isinstance(val, dict):
            _add(key, val)
            if key == "context":
                for ckey, cval in val.items():
                    if isinstance(cval, dict):
                        _add(f"context.{ckey}", cval)
                    elif isinstance(cval, list):
                        for item in cval:
                            _add(f"context.{ckey}", item)
        elif isinstance(val, list):
            for item in val:
                _add(key, item)
    return refs


def _extract_fhir_refs(
    rtype: str,
    res_id: str,
    full_url: str | None,
    resource: dict[str, Any],
) -> tuple[str | None, str | None]:
    if rtype == "Patient":
        pid = res_id or _strip_ref_prefix(full_url)
        return pid, None
    subject_ref = _nested_get(resource, "subject", "reference") or _nested_get(
        resource, "patient", "reference"
    )
    enc_ref = _nested_get(resource, "encounter", "reference") or _nested_get(
        resource, "context", "reference"
    )
    if not enc_ref and rtype == "DocumentReference":
        ctx_encs = _nested_get(resource, "context", "encounter")
        if isinstance(ctx_encs, list) and ctx_encs and isinstance(ctx_encs[0], dict):
            enc_ref = ctx_encs[0].get("reference")
    if rtype == "Encounter":
        eid = res_id or _strip_ref_prefix(full_url)
        return _strip_ref_prefix(subject_ref), eid
    if rtype == "Provenance" and not subject_ref:
        targets = resource.get("target") or []
        if isinstance(targets, list) and targets and isinstance(targets[0], dict):
            subject_ref = targets[0].get("reference")
    return _strip_ref_prefix(subject_ref), _strip_ref_prefix(enc_ref)


def _extract_fhir_timestamp(rtype: str, resource: dict[str, Any]) -> str | None:
    if rtype == "Patient":
        return _opt_str(resource.get("birthDate"))
    if rtype == "Encounter":
        return _opt_str(_nested_get(resource, "period", "start"))
    if rtype == "Observation":
        return _opt_str(
            resource.get("effectiveDateTime")
            or _nested_get(resource, "effectivePeriod", "start")
            or resource.get("issued")
        )
    if rtype == "Condition":
        return _opt_str(resource.get("onsetDateTime") or resource.get("recordedDate"))
    if rtype == "MedicationRequest":
        return _opt_str(resource.get("authoredOn"))
    if rtype == "MedicationAdministration":
        return _opt_str(
            resource.get("effectiveDateTime") or _nested_get(resource, "effectivePeriod", "start")
        )
    if rtype == "Procedure":
        return _opt_str(
            resource.get("performedDateTime") or _nested_get(resource, "performedPeriod", "start")
        )
    if rtype == "DiagnosticReport":
        return _opt_str(resource.get("effectiveDateTime") or resource.get("issued"))
    if rtype == "AllergyIntolerance":
        return _opt_str(resource.get("recordedDate") or resource.get("onsetDateTime"))
    if rtype == "Immunization":
        return _opt_str(resource.get("occurrenceDateTime"))
    if rtype == "DocumentReference":
        return _opt_str(resource.get("date"))
    if rtype == "ImagingStudy":
        return _opt_str(resource.get("started"))
    if rtype == "SupplyDelivery":
        return _opt_str(resource.get("occurrenceDateTime"))
    if rtype == "Provenance":
        return _opt_str(resource.get("recorded"))
    return None


def _extract_coding(resource: dict[str, Any]) -> dict[str, Any]:
    concept = (
        resource.get("code")
        or resource.get("medicationCodeableConcept")
        or resource.get("vaccineCode")
        or resource.get("type")
    )
    if isinstance(concept, list) and concept:
        concept = concept[0]
    if not isinstance(concept, dict):
        return {}
    codings = concept.get("coding") or []
    first = codings[0] if codings and isinstance(codings[0], dict) else {}
    return {
        "system": first.get("system"),
        "code": first.get("code"),
        "display": first.get("display") or concept.get("text"),
    }


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None
