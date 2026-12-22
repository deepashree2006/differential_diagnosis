"""Pydantic models and contracts for the MedAgents Bayesian Reasoning Engine (P1-3)."""

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.common.models import Concept
from src.common.types import Assertion, TrustTier


class ReasoningStatus(str, Enum):
    """Execution status of Bayesian posterior calculation for a condition."""

    SCORED = "SCORED"
    SCORED_WITH_LIMITATIONS = "SCORED_WITH_LIMITATIONS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class NormalizationMode(str, Enum):
    """Probability normalization mode across conditions."""

    NONE = "NONE"
    MUTUALLY_EXCLUSIVE = "MUTUALLY_EXCLUSIVE"


class EvidenceDirection(str, Enum):
    """Optional expected direction constraint for LR agreement checks."""

    SUPPORT = "SUPPORT"
    REFUTE = "REFUTE"
    UNSPECIFIED = "UNSPECIFIED"


class ExclusionReason(str, Enum):
    """Explicit auditable reasons why a finding or KB entry did not enter Bayes math."""

    CHECKPOINT_1_NOT_CLEARED = "CHECKPOINT_1_NOT_CLEARED"
    UNCONFIRMED_T6_FINDING = "UNCONFIRMED_T6_FINDING"
    REJECTED_FINDING = "REJECTED_FINDING"
    UNKNOWN_ASSERTION = "UNKNOWN_ASSERTION"
    UNSUPPORTED_ASSERTION_POLARITY = "UNSUPPORTED_ASSERTION_POLARITY"
    CONTRADICTORY_EVIDENCE_UNRESOLVED = "CONTRADICTORY_EVIDENCE_UNRESOLVED"
    NO_KB_LR_ENTRY = "NO_KB_LR_ENTRY"
    NULL_LR_NOT_ESTIMATED = "NULL_LR_NOT_ESTIMATED"
    UNAPPROVED_KB_EVIDENCE = "UNAPPROVED_KB_EVIDENCE"
    OUTSIDE_VALID_ILLNESS_WINDOW = "OUTSIDE_VALID_ILLNESS_WINDOW"
    DIRECTION_DISAGREEMENT = "DIRECTION_DISAGREEMENT"
    DEDUPLICATED_INTO_GROUP_COMBINED = "DEDUPLICATED_INTO_GROUP_COMBINED"
    CORRELATED_FINDING_GROUP_SUPPRESSED = "CORRELATED_FINDING_GROUP_SUPPRESSED"
    DUPLICATE_CONCEPT_EVIDENCE_SUPPRESSED = "DUPLICATE_CONCEPT_EVIDENCE_SUPPRESSED"


class SourceMetadata(BaseModel):
    """Joined source and study-level applicability metadata from the KB."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    title: str | None = None
    citation: str
    doi: str | None = None
    population_studied: str | None = None
    geographic_setting: str | None = None
    clinical_setting: str | None = None
    confidence_intervals: str | None = None
    limitations: str | None = None
    verification_status: str = "SOURCE_VERIFIED"
    clinically_approved: bool = False


class ConditionDefinition(BaseModel):
    """Read-only KB condition metadata loaded from kb/conditions/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    condition_id: str
    name: str
    snomed_ct: str
    icd10_code: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    clinically_approved: bool = False


class PriorEntry(BaseModel):
    """Condition prior probability entry anchored to population context and source."""

    model_config = ConfigDict(extra="forbid")

    condition_id: str
    disease_code: str | None = None
    complaint: str = "acute_fever"
    age_band: str = "adult"
    season: str = "any"
    region: str = "india"
    clinical_setting: str = "OPD"
    prior: float | None = Field(default=None, gt=0.0, lt=1.0)
    source_id: str
    citation: str
    clinically_approved: bool = False
    version: str = "kb-0.1"


class IllnessDayWindow(BaseModel):
    """Inclusive illness day window over which an LR entry is valid."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_day: int = Field(alias="from")
    to_day: int = Field(alias="to")


class KBLikelihoodRatio(BaseModel):
    """Read-only likelihood ratio entry enriched with study and provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    id: str
    disease: Concept
    finding: Concept
    finding_group: str | None = None
    is_group_combined: bool = False
    lr_positive: float | None = Field(default=None, gt=0.0)
    lr_negative: float | None = Field(default=None, gt=0.0)
    sensitivity: float | None = Field(default=None, ge=0.0, le=1.0)
    specificity: float | None = Field(default=None, ge=0.0, le=1.0)
    valid_illness_days: IllnessDayWindow | None = None
    population: str
    source_id: str | None = None
    source_type: str
    citation: str
    doi: str | None = None
    quality: Literal["high", "moderate", "low", "expert-opinion"]
    reviewed_by: list[str] = Field(default_factory=list)
    clinically_approved: bool = False
    version: str = "kb-0.1"
    notes: str | None = None
    confidence_intervals: str | None = None
    geographic_setting: str | None = None
    clinical_setting: str | None = None
    limitations: str | None = None
    expected_direction: EvidenceDirection = EvidenceDirection.UNSPECIFIED


class SourceCitationSummary(BaseModel):
    """Provenance and applicability summary attached to Bayesian reasoning output."""

    model_config = ConfigDict(extra="forbid")

    lr_entry_id: str | None = None
    source_id: str | None = None
    citation: str
    doi: str | None = None
    population: str | None = None
    geographic_setting: str | None = None
    clinical_setting: str | None = None
    is_indian_evidence: bool | None = None
    setting_matches_patient: bool | None = None
    confidence_intervals: str | None = None
    limitations: str | None = None
    quality: str | None = None
    clinically_approved: bool = False


class UsedEvidenceItem(BaseModel):
    """One finding or dependency-grouped unit included in Bayesian updating."""

    model_config = ConfigDict(extra="forbid")

    finding_ids: list[str]
    concept: Concept
    assertion: Assertion
    trust_tier: TrustTier
    finding_group: str | None = None
    is_group_combined: bool = False
    lr_entry_id: str
    lr_kind: Literal["LR+", "LR-", "GROUP_COMBINED_LR+", "GROUP_COMBINED_LR-"]
    lr_raw: float
    lr_effective: float
    clipped: bool = False
    clip_note: str | None = None
    source_id: str | None = None
    citation: str
    clinically_approved: bool = False


class ExcludedEvidenceItem(BaseModel):
    """One finding or KB entry excluded from mathematical updating, with explicit reason."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    concept: Concept | None = None
    lr_entry_id: str | None = None
    reason: ExclusionReason
    detail: str


class CalculationStep(BaseModel):
    """Single deterministic step in sequential log-odds Bayesian calculation."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=1)
    description: str
    finding_ids: list[str]
    finding_group: str | None = None
    lr_entry_id: str
    lr_raw: float
    lr_effective: float
    log_lr: float
    prior_odds_before: float
    posterior_odds_after: float
    log_odds_before: float
    log_odds_after: float
    probability_before: float
    probability_after: float
    clipped: bool = False
    source_ids: list[str] = Field(default_factory=list)


class FindingGroupDefinition(BaseModel):
    """Correlated finding group definition loaded from kb/finding_groups.yaml."""

    model_config = ConfigDict(extra="forbid")

    group_id: str
    description: str = ""
    target_conditions: list[str] = Field(default_factory=list)
    member_findings: list[str] = Field(default_factory=list)
    combined_lr_available: bool = False
    rule: str = "max_single_lr"
    notes: str | None = None


class KBTestEntry(BaseModel):
    """Diagnostic test catalogue row loaded from kb/tests.csv."""

    model_config = ConfigDict(extra="forbid")

    test_code: str
    test_name: str
    target_condition_id: str
    target_disease: str
    sensitivity: float | None = Field(default=None, ge=0.0, le=1.0)
    specificity: float | None = Field(default=None, ge=0.0, le=1.0)
    valid_days: str | None = None
    cost_inr: float | None = Field(default=None, ge=0.0)
    invasiveness: str | None = None
    turnaround_hours: float | None = Field(default=None, ge=0.0)
    available_here: bool | None = None
    source_id: str | None = None
    citation: str = ""
    clinically_approved: bool = False
    version: str = "kb-0.1"


class KBLocalLabRange(BaseModel):
    """Read-only hospital lab reference and critical range row from kb/local_lab_ranges.csv."""

    model_config = ConfigDict(extra="forbid")

    loinc_num: str
    test_code: str = ""
    test_name: str
    ucum_unit: str | None = None
    age_band: str = "adult_ge_18"
    sex: str = "any"
    ref_low: float | None = None
    ref_high: float | None = None
    critical_low: float | None = None
    critical_high: float | None = None
    source: str = ""
    review_status: str = "NEEDS_LOCAL_LAB_CALIBRATION"
    clinically_approved: bool = False
    version: str = "kb-0.1"
    notes: str | None = None


class BayesianConditionResult(BaseModel):
    """Structured Bayesian output for one condition; never a clinical diagnostic verdict."""

    model_config = ConfigDict(extra="forbid")

    encounter_id: str
    condition_id: str
    condition_name: str
    disease_code: str
    status: ReasoningStatus
    insufficient_evidence_reasons: list[str] = Field(default_factory=list)
    prior_probability: float | None = None
    prior_status: Literal["AVAILABLE", "UNAVAILABLE"] = "UNAVAILABLE"
    prior_source_id: str | None = None
    prior_citation: str | None = None
    prior_odds: float | None = None
    log_odds_prior: float | None = None
    evidence_used: list[UsedEvidenceItem] = Field(default_factory=list)
    likelihood_ratios_used: list[UsedEvidenceItem] = Field(default_factory=list)
    posterior_probability: float | None = None
    normalized_probability: float | None = None
    normalization_applied: NormalizationMode = NormalizationMode.NONE
    posterior_odds: float | None = None
    log_odds_posterior: float | None = None
    excluded_evidence: list[ExcludedEvidenceItem] = Field(default_factory=list)
    source_references: list[SourceCitationSummary] = Field(default_factory=list)
    calculation_trace: list[CalculationStep] = Field(default_factory=list)
    uncertainty_and_limitations: list[str] = Field(default_factory=list)
    contains_unapproved_evidence: bool = False
    dependency_assumption_note: str = ""
    is_diagnostic_verdict: Literal[False] = False
    kb_version: str
    engine_version: str
    timestamp: datetime


class BayesianCohortResult(BaseModel):
    """Batch evaluation result across multiple candidate conditions for one encounter."""

    model_config = ConfigDict(extra="forbid")

    encounter_id: str
    kb_version: str
    engine_version: str
    timestamp: datetime
    normalization_mode: NormalizationMode
    normalization_sum_check: float | None = None
    results: dict[str, BayesianConditionResult] = Field(default_factory=dict)
    scored_conditions: list[str] = Field(default_factory=list)
    insufficient_evidence_conditions: list[str] = Field(default_factory=list)
    is_diagnostic_verdict: Literal[False] = False
