"""Configuration and clinical plausibility bounds for MedAgents ingestion."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PlausibilityBounds(BaseModel):
    """Physical and biological bounds from docs/02-ingestion.md and adult cohort rules."""

    model_config = ConfigDict(extra="forbid")

    min_adult_age: int = 18
    max_human_age: int = 120
    temp_c_min: float = 30.0
    temp_c_max: float = 45.0
    pulse_bpm_min: float = 20.0
    pulse_bpm_max: float = 260.0
    sbp_mmhg_min: float = 40.0
    sbp_mmhg_max: float = 300.0
    dbp_mmhg_min: float = 20.0
    dbp_mmhg_max: float = 200.0
    rr_min: float = 4.0
    rr_max: float = 80.0
    spo2_min: float = 30.0
    spo2_max: float = 100.0
    platelets_max_x10_3_ul: float = 2000.0
    max_duration_days: float = 3650.0


class IngestionConfig(BaseModel):
    """Path, HTTP, batch, duplicate, storage, and validation configuration for all MedAgents ingesters."""

    model_config = ConfigDict(extra="forbid")

    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )
    dataset_path: Path | None = None
    dataset_type: Literal["csv", "json", "jsonl", "fhir", "ddxplus", "kb"] | None = None
    dataset_split: Literal["train", "validate", "test"] | None = None
    batch_size: int = Field(default=1000, ge=1)
    validation_mode: Literal["strict", "lenient"] = "strict"
    duplicate_handling: Literal["preserve", "flag_warning", "quarantine", "skip"] = "preserve"
    storage_destination: Literal["memory", "sqlite", "jsonl_export", "case_graph"] = "memory"
    storage_path: Path | None = None
    include_billing_fhir_resources: bool = False
    hapi_fhir_base_url: str = "http://127.0.0.1:8080/fhir"
    http_timeout_seconds: float = 10.0
    fhir_page_size: int = 50
    max_fhir_pages: int = 100
    enforce_adult_cohort: bool = True
    reject_on_duplicate_id: bool = False
    bounds: PlausibilityBounds = Field(default_factory=PlausibilityBounds)
    default_schema_version: str = "1.0.0"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data sets"

    @property
    def cleaned_adult_dir(self) -> Path:
        return self.data_dir / "cleaned_adult_only"

    @property
    def mappings_dir(self) -> Path:
        return self.data_dir / "mappings"

    @property
    def ddxplus_dir(self) -> Path:
        return self.data_dir / "ddxplus"

    @property
    def synthea_fhir_dir(self) -> Path:
        return self.data_dir / "synthea" / "fhir"

    @property
    def kb_dir(self) -> Path:
        return self.project_root / "kb"

    @property
    def schemas_dir(self) -> Path:
        return self.project_root / "schemas"

    def schema_path(self, name: Literal["finding", "likelihood-ratio", "hypothesis", "verdict"]) -> Path:
        return self.schemas_dir / f"{name}.schema.json"
