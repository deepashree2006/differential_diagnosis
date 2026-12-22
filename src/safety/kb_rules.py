"""Read-only loader for kb/must_not_miss/acute_fever.yaml and documented deterministic rules."""

from pathlib import Path
from typing import Any

import yaml

from src.common.errors import SchemaValidationError, SourceUnavailableError
from src.safety.models import MustNotMissConditionRule, RedFlagRule

# Documented deterministic mappings strictly reflecting thresholds written in kb/must_not_miss/acute_fever.yaml.
_DOCUMENTED_RULES_BY_MNM_ID: dict[str, list[RedFlagRule]] = {
    "mnm-sepsis": [
        RedFlagRule(
            rule_id="MNM-SEPSIS-SBP",
            description="Hypotension (SBP < 90 mmHg)",
            concept_codes=["8480-6", "45007003"],
            numeric_op="lt",
            numeric_threshold=90.0,
            unit_hint="mm[Hg]",
            source_ids=["SRC-SSC-2021"],
        ),
        RedFlagRule(
            rule_id="MNM-SEPSIS-RR",
            description="Tachypnea (RR >= 22 breaths/min)",
            concept_codes=["9279-1", "271823003"],
            numeric_op="gte",
            numeric_threshold=22.0,
            unit_hint="/min",
            source_ids=["SRC-SSC-2021", "SRC-FERNANDO-2018"],
        ),
        RedFlagRule(
            rule_id="MNM-SEPSIS-SPO2",
            description="Hypoxemia (SpO2 < 92% on room air)",
            concept_codes=["2708-6", "59408-5", "389087006"],
            numeric_op="lt",
            numeric_threshold=92.0,
            unit_hint="%",
            source_ids=["SRC-SSC-2021"],
        ),
        RedFlagRule(
            rule_id="MNM-SEPSIS-AMS",
            description="Altered mental status / acute confusion (GCS < 15)",
            concept_codes=["419284004", "40917007", "9269-2"],
            numeric_op="lt",
            numeric_threshold=15.0,
            source_ids=["SRC-SSC-2021", "SRC-FERNANDO-2018"],
        ),
        RedFlagRule(
            rule_id="MNM-SEPSIS-LACTATE",
            description="Elevated serum lactate (>= 2.0 mmol/L)",
            concept_codes=["2524-7", "32693-4"],
            numeric_op="gte",
            numeric_threshold=2.0,
            unit_hint="mmol/L",
            source_ids=["SRC-SSC-2021"],
        ),
        RedFlagRule(
            rule_id="MNM-SEPSIS-OLIGURIA",
            description="Oliguria / acute kidney injury",
            concept_codes=["83128009", "14669001"],
            source_ids=["SRC-SSC-2021"],
        ),
    ],
    "mnm-meningitis": [
        RedFlagRule(
            rule_id="MNM-MEN-NECK-STIFF",
            description="Neck stiffness (nuchal rigidity)",
            concept_codes=["161882006"],
            source_ids=["SRC-ATTIA-1999"],
        ),
        RedFlagRule(
            rule_id="MNM-MEN-AMS",
            description="Altered mental status / GCS < 15 / lethargy",
            concept_codes=["419284004", "214264003", "9269-2"],
            numeric_op="lt",
            numeric_threshold=15.0,
            source_ids=["SRC-ATTIA-1999"],
        ),
        RedFlagRule(
            rule_id="MNM-MEN-SEIZURE",
            description="New-onset seizures",
            concept_codes=["91175000"],
            source_ids=["SRC-ATTIA-1999"],
        ),
        RedFlagRule(
            rule_id="MNM-MEN-HEADACHE-RASH",
            description="Severe headache with photophobia or petechial/purpuric rash",
            concept_codes=["409668002", "271813007", "25064002"],
            source_ids=["SRC-ATTIA-1999"],
        ),
        RedFlagRule(
            rule_id="MNM-MEN-FOCAL-NEURO",
            description="Focal neurological deficit",
            concept_codes=["246556002"],
            source_ids=["SRC-ATTIA-1999"],
        ),
    ],
    "mnm-severe-malaria": [
        RedFlagRule(
            rule_id="MNM-MAL-GCS",
            description="Impaired consciousness (GCS < 11 in adults) or multiple convulsions",
            concept_codes=["9269-2", "419284004", "91175000"],
            numeric_op="lt",
            numeric_threshold=11.0,
            source_ids=["SRC-WHO-MAL-2023"],
        ),
        RedFlagRule(
            rule_id="MNM-MAL-PROSTRATION",
            description="Prostration (unable to sit/stand/walk unassisted)",
            concept_codes=["248279007"],
            source_ids=["SRC-WHO-MAL-2023"],
        ),
        RedFlagRule(
            rule_id="MNM-MAL-HYPOXIA",
            description="Acidotic breathing / pulmonary edema / SpO2 < 92%",
            concept_codes=["2708-6", "59408-5"],
            numeric_op="lt",
            numeric_threshold=92.0,
            unit_hint="%",
            source_ids=["SRC-WHO-MAL-2023"],
        ),
        RedFlagRule(
            rule_id="MNM-MAL-SHOCK",
            description="Shock (SBP < 80 mmHg in adults)",
            concept_codes=["8480-6", "45007003"],
            numeric_op="lt",
            numeric_threshold=80.0,
            unit_hint="mm[Hg]",
            source_ids=["SRC-WHO-MAL-2023"],
        ),
        RedFlagRule(
            rule_id="MNM-MAL-HB",
            description="Severe anemia (Hb < 7 g/dL)",
            concept_codes=["718-7"],
            numeric_op="lt",
            numeric_threshold=7.0,
            unit_hint="g/dL",
            source_ids=["SRC-WHO-MAL-2023"],
        ),
        RedFlagRule(
            rule_id="MNM-MAL-GLUCOSE",
            description="Hypoglycemia (glucose < 40 mg/dL)",
            concept_codes=["2345-7", "2339-0"],
            numeric_op="lt",
            numeric_threshold=40.0,
            unit_hint="mg/dL",
            source_ids=["SRC-WHO-MAL-2023"],
        ),
        RedFlagRule(
            rule_id="MNM-MAL-CREATININE",
            description="Renal impairment (creatinine > 3 mg/dL)",
            concept_codes=["2160-0"],
            numeric_op="gt",
            numeric_threshold=3.0,
            unit_hint="mg/dL",
            source_ids=["SRC-WHO-MAL-2023"],
        ),
        RedFlagRule(
            rule_id="MNM-MAL-BILIRUBIN",
            description="Clinical jaundice (bilirubin > 3 mg/dL)",
            concept_codes=["1975-2", "18165001"],
            numeric_op="gt",
            numeric_threshold=3.0,
            unit_hint="mg/dL",
            source_ids=["SRC-WHO-MAL-2023"],
        ),
    ],
    "mnm-severe-dengue": [
        RedFlagRule(
            rule_id="MNM-DEN-ABDO-PAIN",
            description="Severe abdominal pain or tenderness",
            concept_codes=["21522001"],
            source_ids=["SRC-WHO-DEN-2009"],
        ),
        RedFlagRule(
            rule_id="MNM-DEN-VOMITING",
            description="Persistent vomiting",
            concept_codes=["422400008"],
            source_ids=["SRC-WHO-DEN-2009"],
        ),
        RedFlagRule(
            rule_id="MNM-DEN-FLUID",
            description="Clinical fluid accumulation (ascites / pleural effusion)",
            concept_codes=["389026000", "60046008"],
            source_ids=["SRC-WHO-DEN-2009"],
        ),
        RedFlagRule(
            rule_id="MNM-DEN-BLEEDING",
            description="Mucosal or severe bleeding",
            concept_codes=["131148009", "67406007"],
            source_ids=["SRC-WHO-DEN-2009"],
        ),
        RedFlagRule(
            rule_id="MNM-DEN-LETHARGY",
            description="Lethargy / restlessness / impaired consciousness",
            concept_codes=["214264003", "419284004"],
            source_ids=["SRC-WHO-DEN-2009"],
        ),
        RedFlagRule(
            rule_id="MNM-DEN-HEPATOMEGALY",
            description="Hepatomegaly > 2 cm",
            concept_codes=["80515008"],
            numeric_op="gt",
            numeric_threshold=2.0,
            unit_hint="cm",
            source_ids=["SRC-WHO-DEN-2009"],
        ),
        RedFlagRule(
            rule_id="MNM-DEN-PULSE-PRESSURE",
            description="Dengue shock syndrome (narrow pulse pressure <= 20 mmHg)",
            concept_codes=["8480-6", "8462-4"],
            derived_metric="pulse_pressure_lte_20",
            source_ids=["SRC-WHO-DEN-2009"],
        ),
        RedFlagRule(
            rule_id="MNM-DEN-TRANSAMINASES",
            description="Severe liver impairment (AST or ALT >= 1000 U/L)",
            concept_codes=["1920-8", "1742-6"],
            numeric_op="gte",
            numeric_threshold=1000.0,
            unit_hint="U/L",
            source_ids=["SRC-WHO-DEN-2009"],
        ),
    ],
}


class MustNotMissRuleSet:
    """Read-only must-not-miss safety rule collection."""

    def __init__(
        self,
        *,
        version: str,
        rules: list[MustNotMissConditionRule],
        presenting_complaint: str | None = None,
    ) -> None:
        self.version = version
        self.presenting_complaint = presenting_complaint
        self._rules_by_id: dict[str, MustNotMissConditionRule] = {
            r.condition_id: r for r in rules
        }

    @classmethod
    def from_fixtures(
        cls,
        *,
        version: str = "synthetic-safety-0.1",
        rules: list[MustNotMissConditionRule],
        presenting_complaint: str | None = None,
    ) -> "MustNotMissRuleSet":
        """Create a synthetic safety rule set strictly for unit/integration testing."""
        return cls(
            version=version,
            rules=rules,
            presenting_complaint=presenting_complaint,
        )

    @classmethod
    def load(cls, mnm_yaml_path: Path | str) -> "MustNotMissRuleSet":
        """Load kb/must_not_miss/acute_fever.yaml read-only without fabricating thresholds or approval."""
        path = Path(mnm_yaml_path)
        if not path.exists():
            raise SourceUnavailableError(f"Must-not-miss KB file not found: {path}")

        doc: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not isinstance(doc.get("conditions"), list):
            raise SchemaValidationError(
                f"Must-not-miss YAML '{path.name}' missing required 'conditions' list."
            )

        top_review = str(doc.get("review_status") or "NEEDS_CLINICAL_REVIEW").strip()
        version = str(doc.get("version") or "kb-0.1")
        complaint_raw = doc.get("presenting_complaint")
        presenting_complaint = (
            str(complaint_raw).strip() if complaint_raw is not None and str(complaint_raw).strip() else None
        )
        parsed_rules: list[MustNotMissConditionRule] = []

        for entry in doc["conditions"]:
            if not isinstance(entry, dict):
                continue
            cid = str(entry["id"])
            entry_review = str(entry.get("review_status") or top_review).strip()
            approved = entry_review.upper() == "CLINICALLY_APPROVED"
            parsed_rules.append(
                MustNotMissConditionRule(
                    condition_id=cid,
                    name=str(entry["name"]),
                    snomed_code=str(entry["snomed_code"]),
                    icd10_code=entry.get("icd10_code"),
                    why_dangerous=str(entry.get("why_dangerous") or ""),
                    red_flag_descriptions=[str(x) for x in (entry.get("red_flag_findings") or [])],
                    deterministic_rules=list(_DOCUMENTED_RULES_BY_MNM_ID.get(cid, [])),
                    rule_out_criteria=[str(x) for x in (entry.get("rule_out_criteria") or [])],
                    immediate_workup=[
                        str(x) for x in (entry.get("immediate_rule_out_or_workup") or [])
                    ],
                    alert_threshold_p_calibrated=entry.get("alert_threshold_p_calibrated"),
                    alert_threshold_note=entry.get("alert_threshold_note"),
                    escalation_action=str(
                        entry.get("escalation_action") or "IMMEDIATE_EMERGENCY_CLINICIAN_NOTIFICATION"
                    ),
                    sources=[str(s) for s in (entry.get("sources") or [])],
                    review_status=entry_review,
                    clinically_approved=approved,
                )
            )

        return cls(
            version=version,
            rules=parsed_rules,
            presenting_complaint=presenting_complaint,
        )

    def list_rules(self) -> list[MustNotMissConditionRule]:
        return list(self._rules_by_id.values())

    def get_rule(self, condition_id: str) -> MustNotMissConditionRule | None:
        return self._rules_by_id.get(condition_id)
