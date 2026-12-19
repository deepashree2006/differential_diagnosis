"""Pydantic request and response models for the MedAgents Phase 1 Backend API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SymptomInput(BaseModel):
    """Structured symptom or clinical finding submitted to POST /api/encounters."""

    model_config = ConfigDict(extra="forbid")

    code: str
    system: Literal["SNOMED-CT", "LOINC", "LOCAL"] = "SNOMED-CT"
    display: str
    assertion: Literal["present", "absent", "unknown"] = "present"
    trust_tier: Literal["T1", "T2", "T3", "T4", "T6"] = "T1"
    original_text: str | None = None


class LabInput(BaseModel):
    """Structured laboratory result submitted to POST /api/encounters."""

    model_config = ConfigDict(extra="forbid")

    loinc_code: str
    display: str
    value: float
    unit: str
    flag: Literal["low", "normal", "high", "critical_low", "critical_high"] = "normal"
    trust_tier: Literal["T2", "T4", "T6"] = "T2"


class CreateEncounterRequest(BaseModel):
    """Create and run an encounter through the deterministic orchestrator."""

    model_config = ConfigDict(extra="forbid")

    encounter_id: str | None = None
    patient_id: str = "P-API-001"
    age_years: float = Field(default=32.0, ge=18.0, le=120.0)
    sex: str = "M"
    region: str = "south_india"
    season: str = "monsoon"
    setting: str = "OPD"
    illness_day: int = Field(default=4, ge=1)
    temperature_c: float | None = 39.1
    systolic_bp_mmhg: float | None = 112.0
    diastolic_bp_mmhg: float | None = 74.0
    respiratory_rate_min: float | None = 18.0
    spo2_percent: float | None = 98.0
    symptoms: list[SymptomInput] = Field(default_factory=list)
    labs: list[LabInput] = Field(default_factory=list)
    pause_for_checkpoint_1: bool = True


class ConfirmFindingsRequest(BaseModel):
    """Clinician Checkpoint 1 confirmation decisions for T6 findings."""

    model_config = ConfigDict(extra="forbid")

    clinician_id: str = "clin-api-01"
    confirm_finding_ids: list[str] = Field(default_factory=list)
    reject_finding_ids: list[str] = Field(default_factory=list)
    confirm_all_pending: bool = True


class ClinicianDecisionRequest(BaseModel):
    """Clinician Checkpoint 2 decision recorded on an encounter."""

    model_config = ConfigDict(extra="forbid")

    clinician_id: str = "clin-api-01"
    action: Literal["accept", "modify", "reject"]
    reason_code: Literal[
        "clinical_judgement",
        "data_wrong",
        "missing_context",
        "test_unavailable",
        "patient_preference",
        "kb_error",
        "system_error",
        "other",
    ] = "clinical_judgement"
    notes: str = ""


class ClinicianDecisionResponse(BaseModel):
    """Persisted clinician Checkpoint 2 decision confirmation."""

    model_config = ConfigDict(extra="forbid")

    encounter_id: str
    clinician_id: str
    action: str
    reason_code: str
    notes: str
    recorded_at: str
