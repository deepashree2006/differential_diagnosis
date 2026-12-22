"""Canonical Pydantic data models for MedAgents ingestion, Case Graph, and shared boundaries."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.common.types import (
    Assertion,
    Band,
    ClaimType,
    ConfirmationStatus,
    EdgeType,
    EventType,
    ExtractionMethod,
    FindingInterpretation,
    FindingKind,
    FindingTrend,
    HypothesisStatus,
    IssueSeverity,
    MappingStatus,
    ProvenanceSourceType,
    ReviewStatus,
    SourceType,
    TrustTier,
    UnverifiableReason,
    ValidationStatus,
    VerdictResult,
)


class Span(BaseModel):
    """Character span grounding an extracted finding in raw text."""

    model_config = ConfigDict(extra="forbid")

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


class Concept(BaseModel):
    """Coded terminology concept aligned with schemas/finding.schema.json."""

    model_config = ConfigDict(extra="forbid")

    system: Literal["SNOMED-CT", "LOINC", "LOCAL"]
    code: str
    display: str


class ReferenceRange(BaseModel):
    """Reference interval aligned with schemas/finding.schema.json."""

    model_config = ConfigDict(extra="forbid")

    low: float | None = None
    high: float | None = None
    source: Literal["local-lab", "kb-default"]


class Provenance(BaseModel):
    """Provenance metadata aligned strictly with schemas/finding.schema.json."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    source_type: ProvenanceSourceType
    fhir_resource: str | None = None
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    quote: str | None = None
    speaker: Literal["patient", "doctor", "nurse", "attendant", "unknown"] | None = None
    timestamp_in_source: str | None = None
    extractor: str
    method: ExtractionMethod


class FindingConfirmation(BaseModel):
    """Clinician confirmation envelope aligned strictly with schemas/finding.schema.json."""

    model_config = ConfigDict(extra="forbid")

    status: ConfirmationStatus = ConfirmationStatus.PENDING
    by: str | None = None
    at: datetime | None = None
    original_value: Any = None


class Finding(BaseModel):
    """Clinical finding schema compatible 1:1 with schemas/finding.schema.json."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    kind: FindingKind
    code: Concept
    original_text: str | None = None
    value: float | int | str | bool | None = None
    unit: str | None = None
    reference_range: ReferenceRange | None = None
    interpretation: FindingInterpretation | None = None
    assertion: Assertion
    onset_day: int | None = None
    duration_days: float | None = None
    trend: FindingTrend | None = None
    finding_group: str | None = None
    provenance: Provenance
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    trust_tier: TrustTier
    confirmation: FindingConfirmation = Field(default_factory=FindingConfirmation)

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize strictly for validation against schemas/finding.schema.json."""
        data = self.model_dump(mode="json", exclude_none=True)
        # Preserve nullable fields explicitly present when desired only on schema-nullable keys.
        return data


class ValidationIssue(BaseModel):
    """Structured diagnostic emitted during validation or Checkpoint 1 verification."""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: IssueSeverity
    criterion: str
    field: str | None = None
    message: str


class TrustProvenance(BaseModel):
    """Provenance, attribution, terminology, and governance metadata attached to every record."""

    model_config = ConfigDict(extra="forbid")

    source_dataset: str
    source_system: str
    source_file_or_endpoint: str
    source_id: str
    license: str | None = None
    attribution: str | None = None
    extraction_method: str
    review_status: ReviewStatus = ReviewStatus.UNREVIEWED
    clinically_approved: bool = False
    terminology_mapping_status: MappingStatus = MappingStatus.UNKNOWN
    trust_tier: TrustTier = TrustTier.T6
    uncertainty_flags: list[str] = Field(default_factory=list)


class IngestedRecord(BaseModel):
    """Canonical internal representation produced by all MedAgents data ingesters."""

    model_config = ConfigDict(extra="forbid")

    ingestion_record_id: str
    run_id: str
    source_dataset: str
    source_system: str
    source_type: SourceType
    file_or_resource_id: str
    original_record_id: str | None = None
    patient_id: str | None = None
    encounter_id: str | None = None
    data_type: str
    schema_name: str
    schema_version: str
    ingestion_timestamp: datetime
    source_timestamp: str | None = None
    validation_status: ValidationStatus = ValidationStatus.ACCEPTED
    issues: list[ValidationIssue] = Field(default_factory=list)
    provenance: TrustProvenance
    original_source_reference: dict[str, Any] = Field(default_factory=dict)
    raw_payload: Any
    normalized_payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CriterionResult(BaseModel):
    """Evaluation result for one Checkpoint 1 quality or trust criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    name: str
    passed: bool
    severity: IssueSeverity
    checked_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    details: str


class Checkpoint1Report(BaseModel):
    """Structured output of Checkpoint 1 data-quality and trust verification."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    checkpoint_name: str = "checkpoint_1"
    evaluated_at: datetime
    passed: bool
    total_records: int = Field(ge=0)
    counts_by_status: dict[str, int] = Field(default_factory=dict)
    blocking_reasons: list[str] = Field(default_factory=list)
    criteria: list[CriterionResult] = Field(default_factory=list)
    record_decisions: dict[str, ValidationStatus] = Field(default_factory=dict)


class IngestionAuditLog(BaseModel):
    """Safe, PII-free structured audit summary for an ingestion run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    source_name: str
    source_type: SourceType
    started_at: datetime
    ended_at: datetime
    duration_ms: float = Field(ge=0)
    total_records: int = Field(ge=0)
    counts_by_status: dict[str, int] = Field(default_factory=dict)
    error_summary: dict[str, int] = Field(default_factory=dict)
    sample_record_ids_by_status: dict[str, list[str]] = Field(default_factory=dict)
    checkpoint_passed: bool | None = None


# ---------------------------------------------------------------------------
# Case Graph shared models (docs/04-case-graph.md & docs/INTERFACES.md)
# ---------------------------------------------------------------------------


class PatientContext(BaseModel):
    """Patient and encounter baseline context represented on a Case Graph case node."""

    model_config = ConfigDict(extra="forbid")

    age_years: float | None = Field(default=None, ge=0, le=120)
    sex: str | None = None
    setting: str | None = None
    presenting_complaint: str | None = None
    region: str | None = None
    season: str | None = None
    day_0_date: str | None = None
    pregnancy_status: str | None = None
    occupation: str | None = None
    comorbidities: list[str] = Field(default_factory=list)


class IngestedTraceability(BaseModel):
    """Non-clinical ingestion/governance metadata carried per Case Graph node."""

    model_config = ConfigDict(extra="forbid")

    source_dataset: str
    source_system: str
    original_source_id: str
    original_record_id: str | None = None
    ingestion_record_id: str | None = None
    run_id: str | None = None
    validation_status: ValidationStatus = ValidationStatus.ACCEPTED
    review_status: ReviewStatus = ReviewStatus.PENDING_CLINICIAN_REVIEW
    clinically_approved: bool = False
    mapping_status: MappingStatus = MappingStatus.UNKNOWN
    source_timestamp: str | None = None
    uncertainty_flags: list[str] = Field(default_factory=list)


class PatientCase(BaseModel):
    """Root PatientCase node representing a single isolated adult patient encounter."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    patient_id: str
    context: PatientContext = Field(default_factory=PatientContext)
    traceability: IngestedTraceability | None = None
    version: int = Field(default=1, ge=1)
    created_at: datetime


class FindingNode(BaseModel):
    """Case Graph wrapper pairing schema-strict Finding with governance traceability."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    finding: Finding
    traceability: IngestedTraceability
    missing_fields: list[str] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)


class ConceptNode(BaseModel):
    """Coded clinical concept node inside an encounter Case Graph."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    system: Literal["SNOMED-CT", "LOINC", "LOCAL", "DDXPLUS"]
    code: str
    display: str
    mapping_status: MappingStatus = MappingStatus.UNKNOWN
    version: int = Field(default=1, ge=1)


class SourceNode(BaseModel):
    """Source provenance anchor node pointing back to original dataset/FHIR/document IDs."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    source_id: str
    source_dataset: str
    source_system: str
    file_or_resource_id: str
    original_record_id: str | None = None
    ingestion_record_id: str | None = None
    run_id: str | None = None
    locator: dict[str, Any] = Field(default_factory=dict)
    version: int = Field(default=1, ge=1)


class EvidenceNode(BaseModel):
    """Traceable supporting, contradicting, or explicitly missing evidence item."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    evidence_kind: Literal["literature_lr", "clinical_record", "fhir_resource", "document_span", "missing_evidence"]
    citation_or_ref: str
    kb_entry_id: str | None = None
    source_id: str | None = None
    span: Span | None = None
    quote: str | None = None
    is_missing: bool = False
    uncertainty_note: str | None = None
    review_status: ReviewStatus = ReviewStatus.PENDING_CLINICIAN_REVIEW
    clinically_approved: bool = False
    version: int = Field(default=1, ge=1)


class Edge(BaseModel):
    """Directed Case Graph relationship with provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    type: EdgeType
    src: str
    dst: str
    data: dict[str, Any] = Field(default_factory=dict)
    version: int = Field(default=1, ge=1)


class GraphEvent(BaseModel):
    """Append-only event-log entry supporting full graph replay and auditability."""

    model_config = ConfigDict(extra="forbid")

    seq: int | None = None
    event_id: str
    encounter_id: str
    at: datetime
    actor: str
    type: EventType
    target_id: str
    expected_version: int | None = None
    new_version: int = Field(ge=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class HypothesisCode(BaseModel):
    """SNOMED CT concept for a Hypothesis aligned with schemas/hypothesis.schema.json."""

    model_config = ConfigDict(extra="forbid")

    system: Literal["SNOMED-CT"] = "SNOMED-CT"
    code: str
    display: str


class LRTrailEntry(BaseModel):
    """One LR step recorded on a Hypothesis for audit and 'why?' explanation."""

    model_config = ConfigDict(extra="forbid")

    finding_or_group: str
    lr: float = Field(gt=0.0)
    kb_entry: str
    verdict_id: str


class Claim(BaseModel):
    """Proposed clinical or evidence link claim matching docs/INTERFACES.md §2 and schemas/claim.schema.json."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    encounter_id: str
    type: ClaimType
    finding_id: str | None = None
    hypothesis_id: str | None = None
    test_code: str | None = None
    proposed_relation: Literal["supports", "refutes"] | None = None
    proposed_by: str
    round: int = Field(default=0, ge=0)

    def to_schema_dict(self) -> dict:
        """Serialize strictly for validation against schemas/claim.schema.json."""
        return self.model_dump(mode="json")


class Citation(BaseModel):
    """Exact source passage citation matching schemas/verdict.schema.json."""

    model_config = ConfigDict(extra="forbid")

    source: str
    chunk_id: str
    quote: str


class Verdict(BaseModel):
    """Verifier output strictly aligned with schemas/verdict.schema.json."""

    model_config = ConfigDict(extra="forbid")

    verdict_id: str
    claim_id: str
    claim_type: ClaimType | None = None
    result: VerdictResult
    kb_entry: str | None = None
    rule_id: str | None = None
    citation: Citation | None = None
    deterministic: bool
    verifier: str
    model: str | None = None
    reason: str
    unverifiable_reason: UnverifiableReason | None = None
    latency_ms: int = Field(default=0, ge=0)

    def to_schema_dict(self) -> dict:
        """Serialize strictly for validation against schemas/verdict.schema.json."""
        return self.model_dump(mode="json", exclude_none=True)


class Hypothesis(BaseModel):
    """Candidate diagnosis and its scores aligned with schemas/hypothesis.schema.json."""

    model_config = ConfigDict(extra="forbid")

    id: str
    encounter_id: str
    code: HypothesisCode | None = None
    icd10: str | None = None
    name: str
    origin: list[Literal["KB", "MNM", "LLM", "DRUG_CHECKER", "CLINICIAN"]] = Field(min_length=1)
    must_not_miss: bool
    rationale: str | None = None
    prior: float | None = Field(default=None, ge=0.0, le=1.0)
    p_raw: float | None = Field(default=None, ge=0.0, le=1.0)
    p_calibrated: float | None = Field(default=None, ge=0.0, le=1.0)
    band: Band = Band.UNSCORED
    lr_trail: list[LRTrailEntry] = Field(default_factory=list)
    status: HypothesisStatus = HypothesisStatus.ACTIVE
    ruled_out_by: str | None = None
    kb_version: str | None = None
    calibration_version: str | None = None
    round: int = Field(default=0, ge=0)

    @field_validator("origin")
    @classmethod
    def _validate_unique_origin(
        cls,
        value: list[Literal["KB", "MNM", "LLM", "DRUG_CHECKER", "CLINICIAN"]],
    ) -> list[Literal["KB", "MNM", "LLM", "DRUG_CHECKER", "CLINICIAN"]]:
        if len(value) != len(set(value)):
            raise ValueError("Hypothesis.origin entries must be unique.")
        return value

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize strictly for validation against schemas/hypothesis.schema.json."""
        return self.model_dump(mode="json")


class CaseView(BaseModel):
    """Immutable snapshot of one patient encounter's Case Graph."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    encounter_id: str
    patient_id: str
    version: int
    case: PatientCase
    finding_nodes: list[FindingNode] = Field(default_factory=list)
    concepts: list[ConceptNode] = Field(default_factory=list)
    sources: list[SourceNode] = Field(default_factory=list)
    evidence: list[EvidenceNode] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    verdicts: list[Verdict] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)

    @property
    def context(self) -> PatientContext:
        return self.case.context

    @property
    def findings(self) -> list[Finding]:
        return [fn.finding for fn in self.finding_nodes]

    def verdict_for(self, claim_id: str) -> Verdict | None:
        """Return the latest Verdict recorded for `claim_id`, if any."""
        for v in reversed(self.verdicts):
            if v.claim_id == claim_id:
                return v
        return None

    def top_hypotheses(self, k: int = 5) -> list[Hypothesis]:
        """Return top-k active hypotheses sorted by p_calibrated (then p_raw) descending."""
        active = [h for h in self.hypotheses if h.status == HypothesisStatus.ACTIVE]
        ranked = sorted(
            active,
            key=lambda h: (
                h.p_calibrated is not None,
                h.p_calibrated if h.p_calibrated is not None else -1.0,
                h.p_raw is not None,
                h.p_raw if h.p_raw is not None else -1.0,
            ),
            reverse=True,
        )
        return ranked[:k]

    def confirmed_findings(self) -> list[Finding]:
        """Return findings in trusted tiers T1–T5 that are not rejected."""
        trusted = {TrustTier.T1, TrustTier.T2, TrustTier.T3, TrustTier.T4, TrustTier.T5}
        return [
            fn.finding
            for fn in self.finding_nodes
            if fn.finding.trust_tier in trusted
            and fn.finding.confirmation.status != ConfirmationStatus.REJECTED
        ]

    def uncertain_or_missing_findings(self) -> list[FindingNode]:
        """Return findings with missing values, unknown assertion, T6 tier, or rejected/pending confirmation."""
        return [
            fn
            for fn in self.finding_nodes
            if fn.missing_fields
            or fn.finding.assertion == Assertion.UNKNOWN
            or fn.finding.trust_tier == TrustTier.T6
            or fn.traceability.uncertainty_flags
        ]

    def contradiction_edges(self) -> list[Edge]:
        """Return all `contradicts` and `contradicted_by` edges inside this encounter."""
        return [
            e
            for e in self.edges
            if e.type in {EdgeType.CONTRADICTS, EdgeType.CONTRADICTED_BY}
        ]
