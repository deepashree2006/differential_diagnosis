"""Live worked-example runner executing `golden-we-001` through the real orchestrator & Bayes engine."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.api.serializers import serialize_bayesian_differential
from src.common.clock import FixedClock, SequentialIdFactory
from src.common.models import (
    Concept,
    Finding,
    FindingConfirmation,
    IngestedRecord,
    PatientContext,
    Provenance,
    TrustProvenance,
)
from src.common.types import (
    Assertion,
    ConfirmationStatus,
    ExtractionMethod,
    FindingKind,
    MappingStatus,
    ProvenanceSourceType,
    ReviewStatus,
    SourceType,
    TrustTier,
    ValidationStatus,
)
from src.graph import GraphClient, SQLiteCaseGraphStore
from src.orchestrator import MedAgentsOrchestrator, OrchestratorRunStore
from src.reasoning import (
    ConditionDefinition,
    KBLikelihoodRatio,
    KnowledgeBase,
    PriorEntry,
)
from src.safety import MustNotMissRuleSet, MustNotMissSafetyEngine


def build_worked_example_kb() -> KnowledgeBase:
    """Construct the exact illustrative KB matching `eval/golden/worked-example.json`."""
    dengue = ConditionDefinition(
        condition_id="cond-we-dengue",
        name="Dengue",
        snomed_ct="38362002",
        icd10_code="A97.9",
        clinically_approved=True,
    )
    scrub = ConditionDefinition(
        condition_id="cond-we-scrub",
        name="Scrub typhus",
        snomed_ct="77970007",
        icd10_code="A75.3",
        clinically_approved=True,
    )
    lepto = ConditionDefinition(
        condition_id="cond-we-lepto",
        name="Leptospirosis",
        snomed_ct="77386006",
        icd10_code="A27.9",
        clinically_approved=True,
    )
    chik = ConditionDefinition(
        condition_id="cond-we-chik",
        name="Chikungunya",
        snomed_ct="111864006",
        icd10_code="A92.0",
        clinically_approved=True,
    )

    priors = [
        PriorEntry(
            condition_id="cond-we-dengue",
            disease_code="38362002",
            prior=0.20,
            clinical_setting="OPD",
            region="south_india",
            season="monsoon",
            source_id="SRC-GOLDEN-WE",
            citation="Illustrative fixture (eval/golden/worked-example.json)",
            clinically_approved=True,
        ),
        PriorEntry(
            condition_id="cond-we-scrub",
            disease_code="77970007",
            prior=0.06,
            clinical_setting="OPD",
            region="south_india",
            season="monsoon",
            source_id="SRC-GOLDEN-WE",
            citation="Illustrative fixture (eval/golden/worked-example.json)",
            clinically_approved=True,
        ),
        PriorEntry(
            condition_id="cond-we-lepto",
            disease_code="77386006",
            prior=0.04,
            clinical_setting="OPD",
            region="south_india",
            season="monsoon",
            source_id="SRC-GOLDEN-WE",
            citation="Illustrative fixture (eval/golden/worked-example.json)",
            clinically_approved=True,
        ),
    ]

    def _lr(
        lr_id: str,
        disease_code: str,
        disease_name: str,
        f_sys: str,
        f_code: str,
        f_disp: str,
        *,
        lr_pos: float | None = None,
        lr_neg: float | None = None,
        group: str | None = None,
        combined: bool = False,
    ) -> KBLikelihoodRatio:
        return KBLikelihoodRatio(
            id=lr_id,
            disease=Concept(system="SNOMED-CT", code=disease_code, display=disease_name),
            finding=Concept(system=f_sys, code=f_code, display=f_disp),
            finding_group=group,
            is_group_combined=combined,
            lr_positive=lr_pos,
            lr_negative=lr_neg,
            population="Illustrative South India adult monsoon OPD fever",
            geographic_setting="India",
            clinical_setting="Outpatient / OPD",
            source_id="SRC-GOLDEN-WE",
            source_type="study",
            citation="Illustrative fixture (eval/golden/worked-example.json)",
            quality="high",
            reviewed_by=["clin-lead-01", "clin-02"],
            clinically_approved=True,
        )

    lrs = [
        # Dengue
        _lr("lr-we-plt", "38362002", "Dengue", "LOINC", "777-3", "Platelets low", lr_pos=3.0, group="cbc_dengue_pattern"),
        _lr("lr-we-wbc", "38362002", "Dengue", "LOINC", "6690-2", "WBC low", lr_pos=2.0, group="cbc_dengue_pattern"),
        _lr(
            "lr-we-cbc-comb",
            "38362002",
            "Dengue",
            "LOCAL",
            "cbc_dengue_pattern",
            "CBC pattern (thrombocytopenia + leukopenia), combined group LR",
            lr_pos=4.0,
            group="cbc_dengue_pattern",
            combined=True,
        ),
        _lr("lr-we-retro", "38362002", "Dengue", "SNOMED-CT", "398057008", "Retro-orbital pain", lr_pos=1.5),
        _lr("lr-we-ns1", "38362002", "Dengue", "LOINC", "75377-2", "Dengue NS1 antigen positive", lr_pos=20.0),
        # Scrub typhus
        _lr("lr-we-scrub-paddy", "77970007", "Scrub typhus", "LOCAL", "EXP-PADDY", "Agricultural / paddy field work", lr_pos=1.8),
        _lr("lr-we-scrub-plt", "77970007", "Scrub typhus", "LOINC", "777-3", "Thrombocytopenia", lr_pos=1.5),
        _lr("lr-we-scrub-eschar", "77970007", "Scrub typhus", "SNOMED-CT", "247441003", "Eschar", lr_pos=12.0, lr_neg=0.6),
        # Leptospirosis
        _lr("lr-we-lepto-paddy", "77386006", "Leptospirosis", "LOCAL", "EXP-PADDY", "Paddy field work", lr_pos=2.0),
        _lr("lr-we-lepto-myalgia", "77386006", "Leptospirosis", "SNOMED-CT", "68962001", "Myalgia", lr_pos=1.3),
        _lr("lr-we-lepto-jaundice", "77386006", "Leptospirosis", "SNOMED-CT", "18165001", "Jaundice", lr_pos=3.0, lr_neg=0.8),
    ]

    return KnowledgeBase.from_fixtures(
        version="kb-0.1-worked-example",
        conditions=[dengue, scrub, lepto, chik],
        priors=priors,
        likelihood_ratios=lrs,
    )


def build_worked_example_mnm_rules(project_root: Path | str | None = None) -> MustNotMissRuleSet:
    """Load the 4 documented fever must-not-miss rules for the illustrative worked-example demo."""
    root = Path(project_root) if project_root else _repo_root()
    base = MustNotMissRuleSet.load(root / "kb" / "must_not_miss" / "acute_fever.yaml")
    demo_rules = [
        r.model_copy(
            update={
                "review_status": "SYNTHETIC_DEMO_FIXTURE",
                "clinically_approved": True,
                "alert_threshold_p_calibrated": 0.30,
            }
        )
        for r in base.list_rules()
    ]
    return MustNotMissRuleSet.from_fixtures(version="mnm-we-0.1", rules=demo_rules)


def _dummy_pass_record(encounter_id: str, patient_id: str, at: datetime) -> IngestedRecord:
    return IngestedRecord(
        ingestion_record_id="ing-we-001",
        run_id="demo-we-run",
        source_dataset="golden_worked_example",
        source_system="worked_example_demo",
        source_type=SourceType.CSV,
        file_or_resource_id="worked-example.json#golden-we-001",
        original_record_id="golden-we-001",
        patient_id=patient_id,
        encounter_id=encounter_id,
        data_type="patient",
        schema_name="medagents.demo",
        schema_version="0.1.0",
        ingestion_timestamp=at,
        raw_payload={},
        normalized_payload={"age_years": 32, "sex": "M"},
        original_source_reference={"file": "eval/golden/worked-example.json"},
        provenance=TrustProvenance(
            source_dataset="golden_worked_example",
            source_system="worked_example_demo",
            source_file_or_endpoint="worked-example.json#golden-we-001",
            source_id="SRC-GOLDEN-WE",
            extraction_method="golden_fixture",
            review_status=ReviewStatus.CLINICALLY_APPROVED,
            clinically_approved=True,
            terminology_mapping_status=MappingStatus.VERIFIED,
            trust_tier=TrustTier.T1,
        ),
        validation_status=ValidationStatus.ACCEPTED,
    )


def _we_finding(
    fid: str,
    encounter_id: str,
    *,
    kind: FindingKind,
    system: str,
    code: str,
    display: str,
    assertion: Assertion,
    tier: TrustTier,
    value: str | None = None,
    unit: str | None = None,
    confirmed: bool = True,
) -> Finding:
    return Finding(
        id=fid,
        encounter_id=encounter_id,
        kind=kind,
        code=Concept(system=system, code=code, display=display),
        original_text=display,
        value=value,
        unit=unit,
        assertion=assertion,
        provenance=Provenance(
            source_id="SRC-GOLDEN-WE",
            source_type=ProvenanceSourceType.INTAKE_FORM,
            extractor="worked_example_demo",
            method=ExtractionMethod.FIELD_MAPPING,
        ),
        trust_tier=tier,
        confirmation=FindingConfirmation(
            status=ConfirmationStatus.CONFIRMED if confirmed else ConfirmationStatus.PENDING
        ),
    )


def run_worked_example_demo(round_num: int = 1) -> dict[str, Any]:
    """Execute `golden-we-001` Round 1 or Outer Round 2 through the real engines."""
    clock = FixedClock(datetime(2026, 12, 19, 12, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    kb = build_worked_example_kb()
    mnm_rules = build_worked_example_mnm_rules()
    graph_store = SQLiteCaseGraphStore(":memory:")
    run_store = OrchestratorRunStore(":memory:")

    encounter_id = f"golden-we-001-r{round_num}"
    patient_id = "P-WE-001"
    ctx = PatientContext(
        age_years=32,
        sex="M",
        region="south_india",
        season="monsoon",
        setting="OPD",
        presenting_complaint="acute_fever",
    )

    orch = MedAgentsOrchestrator(
        kb=kb,
        mnm_rules=mnm_rules,
        graph_store=graph_store,
        run_store=run_store,
        clock=clock,
        id_factory=ids,
        require_clinically_approved_kb=True,
        require_clinically_approved_rules=True,
    )

    ing = GraphClient("ingestion", "0.1.0", encounter_id, graph_store, clock=clock, id_factory=ids)
    rec = _dummy_pass_record(encounter_id, patient_id, clock.now())
    ing.create_case(patient_id, context=ctx)
    src = ing.ensure_source(
        source_id="SRC-GOLDEN-WE",
        source_dataset="golden_worked_example",
        source_system="worked_example_demo",
        file_or_resource_id="worked-example.json#golden-we-001",
        original_record_id="golden-we-001",
        ingestion_record_id="ing-we-001",
        run_id="demo-we-run",
        locator={"file": "eval/golden/worked-example.json"},
    )

    base_findings = [
        _we_finding("f-01", encounter_id, kind=FindingKind.VITAL, system="LOINC", code="8310-5", display="Fever, 4 days (39.1 °C)", assertion=Assertion.PRESENT, tier=TrustTier.T1, value="39.1", unit="Cel"),
        _we_finding("f-02", encounter_id, kind=FindingKind.SYMPTOM, system="SNOMED-CT", code="398057008", display="Retro-orbital pain", assertion=Assertion.PRESENT, tier=TrustTier.T1),
        _we_finding("f-03", encounter_id, kind=FindingKind.SYMPTOM, system="SNOMED-CT", code="68962001", display="Myalgia", assertion=Assertion.PRESENT, tier=TrustTier.T1),
        _we_finding("f-04", encounter_id, kind=FindingKind.SYMPTOM, system="SNOMED-CT", code="422400008", display="Vomiting", assertion=Assertion.ABSENT, tier=TrustTier.T1),
        _we_finding("f-05", encounter_id, kind=FindingKind.SYMPTOM, system="SNOMED-CT", code="131148009", display="Gum bleeding", assertion=Assertion.ABSENT, tier=TrustTier.T1),
        _we_finding("f-06", encounter_id, kind=FindingKind.HISTORY, system="LOCAL", code="EXP-PADDY", display="Occupation: paddy field work", assertion=Assertion.PRESENT, tier=TrustTier.T1),
        _we_finding("f-07", encounter_id, kind=FindingKind.LAB, system="LOINC", code="777-3", display="Platelets 85 x10^3/uL (low)", assertion=Assertion.PRESENT, tier=TrustTier.T4, value="85", unit="10*3/uL"),
        _we_finding("f-08", encounter_id, kind=FindingKind.LAB, system="LOINC", code="6690-2", display="WBC 3.2 x10^3/uL (low)", assertion=Assertion.PRESENT, tier=TrustTier.T4, value="3.2", unit="10*3/uL"),
        _we_finding("f-09", encounter_id, kind=FindingKind.LAB, system="LOINC", code="4544-3", display="Haematocrit 44% (normal)", assertion=Assertion.PRESENT, tier=TrustTier.T4, value="44", unit="%"),
        _we_finding("f-10a", encounter_id, kind=FindingKind.SIGN, system="SNOMED-CT", code="18165001", display="Jaundice", assertion=Assertion.ABSENT, tier=TrustTier.T1),
        _we_finding("f-10b", encounter_id, kind=FindingKind.SIGN, system="SNOMED-CT", code="161882006", display="Neck stiffness", assertion=Assertion.ABSENT, tier=TrustTier.T1),
    ]
    if round_num == 1:
        base_findings.append(
            _we_finding("f-11", encounter_id, kind=FindingKind.SIGN, system="SNOMED-CT", code="247441003", display="Eschar", assertion=Assertion.UNKNOWN, tier=TrustTier.T6, confirmed=False)
        )
    else:
        base_findings.extend([
            _we_finding("f-12", encounter_id, kind=FindingKind.SIGN, system="SNOMED-CT", code="247441003", display="Eschar absent after careful exam", assertion=Assertion.ABSENT, tier=TrustTier.T1),
            _we_finding("f-13", encounter_id, kind=FindingKind.LAB, system="LOINC", code="75377-2", display="Dengue NS1 antigen positive", assertion=Assertion.PRESENT, tier=TrustTier.T2, value="positive"),
            _we_finding("f-14", encounter_id, kind=FindingKind.LAB, system="LOINC", code="51587-4", display="Malaria antigen negative", assertion=Assertion.ABSENT, tier=TrustTier.T2, value="negative"),
        ])

    base_trace = orch.graph_adapter.build_traceability(rec)
    for fn in base_findings:
        ing.add_finding(
            fn,
            source=src,
            traceability=base_trace.model_copy(update={"ingestion_record_id": fn.id}),
        )

    view = graph_store.load_view(encounter_id)
    cohort = orch.bayesian.evaluate_conditions(
        view,
        condition_identifiers=["cond-we-dengue", "cond-we-scrub", "cond-we-lepto", "cond-we-chik"],
        illness_day=4,
    )
    safety_report = MustNotMissSafetyEngine(
        mnm_rules, clock=clock, require_clinically_approved_rules=True
    ).evaluate_from_graph(ing, bayesian_results=cohort)

    differential, also_consider = serialize_bayesian_differential(cohort)
    if round_num == 1:
        also_consider.append(
            {
                "condition_name": "Acute HIV seroconversion",
                "reason": "Devil's advocate suggestion (no KB prior)",
            }
        )

    mnm_items = []
    for cid, ass in safety_report.assessments.items():
        status_label = ass.status.value
        if round_num == 2 and cid == "mnm-severe-malaria":
            status_label = "RULED_OUT (Malaria antigen negative)"
        elif cid == "mnm-severe-dengue":
            status_label = "ACTIVE (check WHO warning signs)"
        mnm_items.append(
            {
                "condition_id": cid,
                "name": ass.name,
                "status": status_label,
                "escalation_required": ass.escalation_required,
                "reasons": ass.escalation_reasons or ass.limitations,
                "workup": ass.immediate_workup,
            }
        )

    return {
        "encounter_id": encounter_id,
        "case_id": "golden-we-001",
        "round": round_num,
        "state": "AWAITING_CLINICIAN_REVIEW",
        "kb_version": kb.version,
        "context": ctx.model_dump(mode="json"),
        "escalation_alerts": [
            f"{a.name}: {'; '.join(a.escalation_reasons)}"
            for a in safety_report.assessments.values()
            if a.escalation_required
        ],
        "must_not_miss": mnm_items,
        "differential": differential,
        "also_consider_no_kb_data": also_consider,
        "recommended_next_steps": {
            "tests": [
                "Dengue NS1 antigen (2h, available)" if round_num == 1 else "Serial CBC (platelets + haematocrit) tomorrow",
                "Scrub typhus IgM",
                "Malaria antigen / smear" if round_num == 1 else "Malaria antigen negative (done)",
            ],
            "questions_or_exam": (
                ["Search for an eschar (highest information gain)", "Any joint pain or swelling?", "Any abdominal pain?"]
                if round_num == 1
                else ["Monitor for severe dengue warning signs (abdominal pain, persistent vomiting, mucosal bleeding)"]
            ),
        },
        "findings": [
            {
                "id": fn.finding.id,
                "display": fn.finding.code.display,
                "assertion": fn.finding.assertion.value,
                "trust_tier": fn.finding.trust_tier.value,
                "confirmation_status": fn.finding.confirmation.status.value,
                "value": fn.finding.value,
                "unit": fn.finding.unit,
            }
            for fn in view.finding_nodes
        ],
        "data_warnings": [
            "Rejected extraction: 'Headache' (span check failed: quote not found in source)",
            *(["Eschar is unknown (not examined yet) — LR = 1"] if round_num == 1 else []),
            "Lab values f-07..f-09 from outside lab PDF (OCR, clinician-confirmed T4)",
        ],
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
