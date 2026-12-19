"""Adapter converting Checkpoint 1-validated IngestedRecords into Case Graph structures."""

import hashlib
from typing import Any

from src.common.errors import InvalidGraphInputError
from src.common.models import (
    Checkpoint1Report,
    Concept,
    Finding,
    FindingConfirmation,
    FindingNode,
    IngestedRecord,
    IngestedTraceability,
    PatientCase,
    PatientContext,
    Provenance,
    ReferenceRange,
)
from src.common.types import (
    Assertion,
    ConfirmationStatus,
    ExtractionMethod,
    FindingInterpretation,
    FindingKind,
    ProvenanceSourceType,
    TrustTier,
    ValidationStatus,
)
from src.graph.client import GraphClient


class IngestionGraphAdapter:
    """Translates validated IngestedRecord batches into connected Case Graph nodes/edges.

    Rejects REJECTED/QUARANTINED records, blocks DDXPlus training rows from live clinical
    Case Graphs unless explicitly allowed, preserves synthetic markers, and never fabricates values.
    """

    def __init__(self, *, allow_ddxplus_train_in_case_graph: bool = False) -> None:
        self.allow_ddxplus_train_in_case_graph = allow_ddxplus_train_in_case_graph

    def assert_valid_for_graph(
        self,
        record: IngestedRecord,
        checkpoint_report: Checkpoint1Report | None = None,
    ) -> None:
        """Enforce Checkpoint 1 admission and dataset-isolation rules before any Case Graph write."""
        allowed = {ValidationStatus.ACCEPTED, ValidationStatus.ACCEPTED_WITH_WARNINGS}
        if record.validation_status not in allowed:
            raise InvalidGraphInputError(
                f"Cannot admit record '{record.ingestion_record_id}' with validation_status="
                f"'{record.validation_status.value}' into Case Graph."
            )
        if checkpoint_report is not None:
            decision = checkpoint_report.record_decisions.get(record.ingestion_record_id)
            if decision not in allowed:
                raise InvalidGraphInputError(
                    f"Record '{record.ingestion_record_id}' was not cleared by Checkpoint 1 report."
                )
        split = record.metadata.get("split") or record.normalized_payload.get("split")
        if (
            not self.allow_ddxplus_train_in_case_graph
            and record.data_type == "ddxplus_patient"
            and split == "train"
        ):
            raise InvalidGraphInputError(
                "DDXPlus 'train' split records cannot be persisted into clinical Case Graph by default; "
                "use IngestionStagingStore or opt into isolated benchmark evaluation explicitly."
            )

    def build_traceability(self, record: IngestedRecord) -> IngestedTraceability:
        """Preserve original ingestion provenance, validation status, and governance flags."""
        return IngestedTraceability(
            source_dataset=record.source_dataset,
            source_system=record.source_system,
            original_source_id=record.provenance.source_id,
            original_record_id=record.original_record_id,
            ingestion_record_id=record.ingestion_record_id,
            run_id=record.run_id,
            validation_status=record.validation_status,
            review_status=record.provenance.review_status,
            clinically_approved=record.provenance.clinically_approved,
            mapping_status=record.provenance.terminology_mapping_status,
            source_timestamp=record.source_timestamp,
            uncertainty_flags=list(record.provenance.uncertainty_flags),
        )

    def ensure_case_from_record(
        self,
        client: GraphClient,
        record: IngestedRecord,
        *,
        patient_id: str | None = None,
        context: PatientContext | None = None,
        checkpoint_report: Checkpoint1Report | None = None,
    ) -> PatientCase:
        """Create the encounter's PatientCase node from a validated record if not already present."""
        self.assert_valid_for_graph(record, checkpoint_report=checkpoint_report)
        if client.store.case_exists(client.encounter_id):
            return client.view().case

        resolved_pid = patient_id or record.patient_id or "UNKNOWN_PATIENT"
        ctx = context or _extract_context(record)
        return client.create_case(
            resolved_pid,
            context=ctx,
            traceability=self.build_traceability(record),
        )

    def ingest_record_to_case(
        self,
        client: GraphClient,
        record: IngestedRecord,
        *,
        checkpoint_report: Checkpoint1Report | None = None,
    ) -> list[FindingNode]:
        """Convert one validated clinical IngestedRecord into Case Graph Finding + Concept + Source."""
        self.assert_valid_for_graph(record, checkpoint_report=checkpoint_report)

        if not client.store.case_exists(client.encounter_id):
            self.ensure_case_from_record(client, record, checkpoint_report=checkpoint_report)

        if record.data_type in {"patient", "encounter", "fhir_patient", "fhir_encounter"}:
            return []

        candidates = self._record_to_findings(client.encounter_id, record)
        if not candidates:
            return []

        source_node = client.ensure_source(
            source_id=record.provenance.source_id,
            source_dataset=record.source_dataset,
            source_system=record.source_system,
            file_or_resource_id=record.file_or_resource_id,
            original_record_id=record.original_record_id,
            ingestion_record_id=record.ingestion_record_id,
            run_id=record.run_id,
            locator=record.original_source_reference,
        )

        created: list[FindingNode] = []
        base_trace = self.build_traceability(record)
        existing_finding_ids = {fn.id for fn in client.view().finding_nodes}
        for idx, (finding, missing_fields) in enumerate(candidates):
            if finding.id in existing_finding_ids:
                continue
            # Per-finding suffix ensures multi-vital rows retain distinct dedup keys.
            trace_copy = (
                base_trace
                if len(candidates) == 1
                else base_trace.model_copy(
                    update={
                        "ingestion_record_id": f"{record.ingestion_record_id}#v{idx}",
                    }
                )
            )
            fnode = client.add_finding(
                finding,
                trace_copy,
                missing_fields=missing_fields,
                source=source_node,
            )
            existing_finding_ids.add(finding.id)
            if missing_fields or finding.assertion == Assertion.UNKNOWN:
                ev = client.add_evidence(
                    evidence_kind="missing_evidence",
                    citation_or_ref=f"{record.file_or_resource_id}:{finding.id}",
                    source_id=record.provenance.source_id,
                    is_missing=True,
                    uncertainty_note=f"Missing/unknown fields preserved explicitly: {missing_fields or ['assertion=unknown']}",
                    review_status=record.provenance.review_status,
                    clinically_approved=False,
                )
                client.link_finding_to_evidence(fnode.id, ev.id, contradicts=False)
            created.append(fnode)
        return created

    def _record_to_findings(
        self,
        encounter_id: str,
        record: IngestedRecord,
    ) -> list[tuple[Finding, list[str]]]:
        dt = record.data_type
        norm = record.normalized_payload

        if dt == "symptom":
            return [self._map_symptom(encounter_id, record, norm)]
        if dt == "lab_result":
            return [self._map_lab_result(encounter_id, record, norm)]
        if dt == "vital":
            return self._map_vitals(encounter_id, record, norm)
        if dt == "fhir_observation":
            return [self._map_fhir_observation(encounter_id, record, norm)]
        if dt == "fhir_condition":
            return [self._map_fhir_condition(encounter_id, record, norm)]
        if dt in {
            "fhir_medication_request",
            "fhir_medication_administration",
            "fhir_immunization",
        }:
            return [self._map_fhir_coded_event(encounter_id, record, norm, FindingKind.MEDICATION_EFFECT, "fhirmed")]
        if dt == "fhir_procedure":
            return [self._map_fhir_coded_event(encounter_id, record, norm, FindingKind.HISTORY, "fhirproc")]
        if dt == "fhir_diagnostic_report":
            return [self._map_fhir_coded_event(encounter_id, record, norm, FindingKind.LAB, "fhirdr")]
        if dt == "fhir_allergy_intolerance":
            return [self._map_fhir_coded_event(encounter_id, record, norm, FindingKind.HISTORY, "fhirall")]
        if dt == "fhir_imaging_study":
            return [self._map_fhir_coded_event(encounter_id, record, norm, FindingKind.IMAGING, "fhirimg")]
        if dt == "ddxplus_patient":
            return self._map_ddxplus_patient(encounter_id, record, norm)
        if dt == "medical_history":
            return [self._map_history_item(encounter_id, record, norm, FindingKind.HISTORY)]
        if dt == "medication":
            return [self._map_history_item(encounter_id, record, norm, FindingKind.MEDICATION_EFFECT)]
        return []

    def _map_symptom(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
    ) -> tuple[Finding, list[str]]:
        snomed = _opt_str(norm.get("snomed_concept_id"))
        local_code = _opt_str(norm.get("concept_code")) or "LOCAL-SYM"
        display = _opt_str(norm.get("snomed_display_name")) or _opt_str(norm.get("concept")) or local_code
        code = Concept(
            system="SNOMED-CT" if snomed else "LOCAL",
            code=snomed or local_code,
            display=display,
        )
        duration = _to_float_or_none(norm.get("duration_days"))
        missing_fields = ["duration_days"] if duration is None else []
        severity_val = _opt_str(norm.get("severity"))
        src_type = _parse_provenance_source_type(
            norm.get("provenance_source_type"), default=ProvenanceSourceType.INTAKE_FORM
        )
        speaker = _parse_speaker(norm.get("speaker"))

        finding = Finding(
            id=_finding_id(record, "sym"),
            encounter_id=encounter_id,
            kind=FindingKind.SYMPTOM,
            code=code,
            original_text=_opt_str(norm.get("concept")) or display,
            value=severity_val,
            duration_days=duration,
            assertion=_parse_assertion(norm.get("assertion")),
            provenance=Provenance(
                source_id=record.provenance.source_id,
                source_type=src_type,
                speaker=speaker,
                timestamp_in_source=_opt_str(norm.get("timestamp_in_source")) or record.source_timestamp,
                extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                method=ExtractionMethod.FIELD_MAPPING,
            ),
            trust_tier=record.provenance.trust_tier,
            confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
        )
        return finding, missing_fields

    def _map_lab_result(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
    ) -> tuple[Finding, list[str]]:
        loinc = _opt_str(norm.get("loinc_num"))
        test_name = _opt_str(norm.get("test_name")) or "Unknown Lab"
        code = Concept(
            system="LOINC" if loinc else "LOCAL",
            code=loinc or f"LOCAL-{_short_hash(test_name)}",
            display=_opt_str(norm.get("loinc_long_common_name")) or test_name,
        )
        raw_val = norm.get("value")
        num_val = _to_float_or_none(raw_val)
        value: float | str | None = num_val if num_val is not None else _opt_str(raw_val)
        low = _to_float_or_none(norm.get("reference_low"))
        high = _to_float_or_none(norm.get("reference_high"))
        ref_range = ReferenceRange(low=low, high=high, source="local-lab") if (low is not None or high is not None) else None

        interp = _infer_interpretation(num_val, low, high)
        missing_fields = []
        if value is None:
            missing_fields.append("value")
        if not _opt_str(norm.get("ucum_unit") or norm.get("unit")):
            missing_fields.append("unit")

        src_type = _parse_provenance_source_type(
            norm.get("provenance_source_type"), default=ProvenanceSourceType.LAB_LIS
        )
        speaker = _parse_speaker(norm.get("speaker"))
        finding = Finding(
            id=_finding_id(record, "lab"),
            encounter_id=encounter_id,
            kind=FindingKind.LAB,
            code=code,
            original_text=test_name,
            value=value,
            unit=_opt_str(norm.get("ucum_unit") or norm.get("unit")),
            reference_range=ref_range,
            interpretation=interp,
            assertion=Assertion.PRESENT if value is not None else Assertion.UNKNOWN,
            provenance=Provenance(
                source_id=record.provenance.source_id,
                source_type=src_type,
                speaker=speaker,
                timestamp_in_source=_opt_str(norm.get("observation_datetime")) or record.source_timestamp,
                extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                method=ExtractionMethod.FIELD_MAPPING,
            ),
            trust_tier=record.provenance.trust_tier,
            confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
        )
        return finding, missing_fields

    def _map_vitals(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
    ) -> list[tuple[Finding, list[str]]]:
        vital_specs = [
            ("temperature_c", "8310-5", "Body temperature", "Cel"),
            ("pulse_bpm", "8867-4", "Heart rate", "/min"),
            ("systolic_bp_mmhg", "8480-6", "Systolic blood pressure", "mm[Hg]"),
            ("diastolic_bp_mmhg", "8462-4", "Diastolic blood pressure", "mm[Hg]"),
            ("respiratory_rate_min", "9279-1", "Respiratory rate", "/min"),
            ("spo2_percent", "2708-6", "Oxygen saturation in Arterial blood", "%"),
        ]
        results: list[tuple[Finding, list[str]]] = []
        for col, loinc_code, display, ucum in vital_specs:
            val = _to_float_or_none(norm.get(col))
            if val is None:
                continue
            finding = Finding(
                id=_finding_id(record, f"vit-{col}"),
                encounter_id=encounter_id,
                kind=FindingKind.VITAL,
                code=Concept(system="LOINC", code=loinc_code, display=display),
                original_text=f"{col}={val}",
                value=val,
                unit=ucum,
                assertion=Assertion.PRESENT,
                provenance=Provenance(
                    source_id=record.provenance.source_id,
                    source_type=ProvenanceSourceType.VITALS_FORM,
                    extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                    method=ExtractionMethod.FIELD_MAPPING,
                ),
                trust_tier=record.provenance.trust_tier,
                confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
            )
            results.append((finding, []))
        return results

    def _map_fhir_observation(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
    ) -> tuple[Finding, list[str]]:
        coding = norm.get("coding") or {}
        sys_raw = str(coding.get("system") or "")
        sys_name: Any = "LOINC" if "loinc" in sys_raw.lower() else ("SNOMED-CT" if "snomed" in sys_raw.lower() else "LOCAL")
        vq = norm.get("valueQuantity") if isinstance(norm.get("valueQuantity"), dict) else {}
        val = _to_float_or_none(vq.get("value")) if vq else _opt_str(norm.get("valueString"))
        unit = _opt_str(vq.get("unit") or vq.get("code")) if vq else None
        missing_fields = ["value"] if val is None else []

        finding = Finding(
            id=_finding_id(record, "fhirob"),
            encounter_id=encounter_id,
            kind=FindingKind.LAB if unit else FindingKind.SIGN,
            code=Concept(
                system=sys_name,
                code=str(coding.get("code") or "UNKNOWN"),
                display=str(coding.get("display") or "FHIR Observation"),
            ),
            value=val,
            unit=unit,
            assertion=Assertion.PRESENT if val is not None else Assertion.UNKNOWN,
            provenance=Provenance(
                source_id=record.provenance.source_id,
                source_type=ProvenanceSourceType.EHR_FEED,
                fhir_resource=record.file_or_resource_id,
                extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                method=ExtractionMethod.FIELD_MAPPING,
            ),
            trust_tier=record.provenance.trust_tier,
            confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
        )
        return finding, missing_fields

    def _map_fhir_condition(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
    ) -> tuple[Finding, list[str]]:
        coding = norm.get("coding") or {}
        sys_raw = str(coding.get("system") or "")
        sys_name: Any = "SNOMED-CT" if "snomed" in sys_raw.lower() else "LOCAL"
        finding = Finding(
            id=_finding_id(record, "fhircnd"),
            encounter_id=encounter_id,
            kind=FindingKind.HISTORY,
            code=Concept(
                system=sys_name,
                code=str(coding.get("code") or "UNKNOWN"),
                display=str(coding.get("display") or "FHIR Condition"),
            ),
            assertion=Assertion.PRESENT,
            provenance=Provenance(
                source_id=record.provenance.source_id,
                source_type=ProvenanceSourceType.EHR_FEED,
                fhir_resource=record.file_or_resource_id,
                extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                method=ExtractionMethod.FIELD_MAPPING,
            ),
            trust_tier=record.provenance.trust_tier,
            confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
        )
        return finding, []

    def _map_fhir_coded_event(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
        kind: FindingKind,
        tag: str,
    ) -> tuple[Finding, list[str]]:
        coding = norm.get("coding") or {}
        sys_raw = str(coding.get("system") or "")
        sys_name: Any = (
            "LOINC"
            if "loinc" in sys_raw.lower()
            else ("SNOMED-CT" if "snomed" in sys_raw.lower() else "LOCAL")
        )
        rtype = str(norm.get("resourceType") or record.data_type)
        finding = Finding(
            id=_finding_id(record, tag),
            encounter_id=encounter_id,
            kind=kind,
            code=Concept(
                system=sys_name,
                code=str(coding.get("code") or f"LOCAL-{_short_hash(record.file_or_resource_id)}"),
                display=str(coding.get("display") or rtype),
            ),
            value=_opt_str(norm.get("status")),
            assertion=Assertion.PRESENT,
            provenance=Provenance(
                source_id=record.provenance.source_id,
                source_type=ProvenanceSourceType.EHR_FEED,
                fhir_resource=record.file_or_resource_id,
                timestamp_in_source=record.source_timestamp,
                extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                method=ExtractionMethod.FIELD_MAPPING,
            ),
            trust_tier=record.provenance.trust_tier,
            confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
        )
        return finding, []

    def _map_history_item(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
        kind: FindingKind,
    ) -> tuple[Finding, list[str]]:
        label = (
            _opt_str(norm.get("concept"))
            or _opt_str(norm.get("medication_or_plan"))
            or _opt_str(norm.get("past_medical_history"))
            or "Unspecified history item"
        )
        category = _opt_str(norm.get("history_category")) or kind.value
        code = Concept(
            system="SNOMED-CT" if _opt_str(norm.get("snomed_concept_id")) else "LOCAL",
            code=_opt_str(norm.get("snomed_concept_id")) or f"LOCAL-{_short_hash(f'{category}:{label}')}",
            display=label,
        )
        src_type = _parse_provenance_source_type(
            norm.get("provenance_source_type"), default=ProvenanceSourceType.INTAKE_FORM
        )
        finding = Finding(
            id=_finding_id(record, f"hx-{category}"),
            encounter_id=encounter_id,
            kind=kind,
            code=code,
            original_text=_opt_str(norm.get("original_text")) or label,
            value=_opt_str(norm.get("details")),
            assertion=_parse_assertion(norm.get("assertion")) if norm.get("assertion") else Assertion.HISTORICAL,
            provenance=Provenance(
                source_id=record.provenance.source_id,
                source_type=src_type,
                speaker=_parse_speaker(norm.get("speaker")),
                timestamp_in_source=record.source_timestamp,
                extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                method=ExtractionMethod.FIELD_MAPPING,
            ),
            trust_tier=record.provenance.trust_tier,
            confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
        )
        return finding, []

    def _map_ddxplus_patient(
        self,
        encounter_id: str,
        record: IngestedRecord,
        norm: dict[str, Any],
    ) -> list[tuple[Finding, list[str]]]:
        obs = norm.get("observed_findings") or {}
        evidences = obs.get("evidences") or []
        results: list[tuple[Finding, list[str]]] = []
        for idx, tok in enumerate(evidences):
            if not isinstance(tok, dict):
                continue
            code_str = str(tok.get("code") or f"E_{idx}")
            val_code = tok.get("value_code")
            finding = Finding(
                id=_finding_id(record, f"ddx-{idx}-{code_str}"),
                encounter_id=encounter_id,
                kind=FindingKind.SYMPTOM,
                code=Concept(system="LOCAL", code=code_str, display=code_str),
                original_text=str(tok.get("raw") or code_str),
                value=str(val_code) if val_code is not None else None,
                assertion=Assertion.PRESENT,
                provenance=Provenance(
                    source_id=record.provenance.source_id,
                    source_type=ProvenanceSourceType.INTAKE_FORM,
                    extractor=f"ingestion_adapter:{record.provenance.extraction_method}",
                    method=ExtractionMethod.FIELD_MAPPING,
                ),
                trust_tier=TrustTier.T6,
                confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
            )
            results.append((finding, []))
        return results


def _extract_context(record: IngestedRecord) -> PatientContext:
    norm = record.normalized_payload
    if record.data_type == "ddxplus_patient":
        obs = norm.get("observed_findings") or {}
        split = norm.get("split") or "benchmark"
        return PatientContext(
            age_years=_to_float_or_none(obs.get("age")),
            sex=_opt_str(obs.get("sex")),
            setting=f"synthetic_ddxplus_{split}",
        )
    is_syn_fhir = record.data_type.startswith("fhir_") and (
        bool(norm.get("synthetic_record")) or "synthea" in record.source_dataset.lower()
    )
    default_setting = "synthetic_fhir_evaluation" if is_syn_fhir else None
    return PatientContext(
        age_years=_to_float_or_none(norm.get("age_years") or norm.get("age")),
        sex=_opt_str(norm.get("sex") or norm.get("gender")),
        setting=_opt_str(norm.get("department") or norm.get("encounter_type")) or default_setting,
        day_0_date=_opt_str(norm.get("encounter_date") or record.source_timestamp),
    )


def _parse_assertion(raw: Any) -> Assertion:
    val = str(raw or "").strip().lower()
    try:
        return Assertion(val)
    except ValueError:
        return Assertion.UNKNOWN


def _parse_provenance_source_type(
    raw: Any, *, default: ProvenanceSourceType
) -> ProvenanceSourceType:
    val = str(raw or "").strip().lower()
    if not val:
        return default
    try:
        return ProvenanceSourceType(val)
    except ValueError:
        return default


def _parse_speaker(raw: Any) -> Any:
    val = str(raw or "").strip().lower()
    if val in {"patient", "doctor", "nurse", "attendant", "unknown"}:
        return val
    return None


def _infer_interpretation(
    val: float | None, low: float | None, high: float | None
) -> FindingInterpretation | None:
    if val is None or (low is None and high is None):
        return None
    if low is not None and val < low:
        return FindingInterpretation.LOW
    if high is not None and val > high:
        return FindingInterpretation.HIGH
    return FindingInterpretation.NORMAL


def _finding_id(record: IngestedRecord, tag: str) -> str:
    anchor = (
        f"{record.source_dataset}::{record.data_type}::{record.original_record_id}"
        if record.original_record_id
        else record.ingestion_record_id
    )
    digest = _short_hash(f"{anchor}::{tag}")
    return f"f-{digest}"


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _to_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None
