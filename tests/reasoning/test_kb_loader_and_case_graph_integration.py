"""Tests verifying read-only KB loading, Checkpoint 1 blocking, and non-mutating Case Graph integration."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.common.clock import FixedClock, SequentialIdFactory
from src.common.errors import SchemaValidationError
from src.common.models import (
    Concept,
    Finding,
    FindingConfirmation,
    IngestedTraceability,
    PatientContext,
    Provenance,
)
from src.common.types import (
    Assertion,
    ConfirmationStatus,
    ExtractionMethod,
    FindingKind,
    MappingStatus,
    ProvenanceSourceType,
    ReviewStatus,
    TrustTier,
    ValidationStatus,
)
from src.graph import GraphClient, SQLiteCaseGraphStore
from src.reasoning import (
    BayesianReasoningEngine,
    ExclusionReason,
    KBLikelihoodRatio,
    KnowledgeBase,
    ReasoningStatus,
)


def test_real_fever_kb_returns_insufficient_evidence_without_inventing_priors_or_lrs(
    project_root: Path,
) -> None:
    kb_dir = project_root / "kb"
    if not kb_dir.exists():
        pytest.skip("Fever KB directory not present.")

    kb = KnowledgeBase.load(kb_dir, schema_path=project_root / "schemas" / "likelihood-ratio.schema.json")
    assert len(kb.list_conditions()) == 13
    # Real KB must remain unapproved until clinical review completes
    assert all(not c.clinically_approved for c in kb.list_conditions())

    store = SQLiteCaseGraphStore(":memory:")
    clock = FixedClock(datetime(2026, 12, 6, 14, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    ing = GraphClient("ingestion", "0.1.0", "enc-real-kb", store, clock=clock, id_factory=ids)
    scorer = GraphClient("scorer", "0.1.0", "enc-real-kb", store, clock=clock, id_factory=ids)

    ing.create_case("pat-kb", context=PatientContext(age_years=34, sex="M", setting="OPD"))
    f_dysuria = Finding(
        id="f-dysuria",
        encounter_id="enc-real-kb",
        kind=FindingKind.SYMPTOM,
        code=Concept(system="SNOMED-CT", code="49650001", display="Dysuria"),
        assertion=Assertion.PRESENT,
        provenance=Provenance(
            source_id="SRC-TEST",
            source_type=ProvenanceSourceType.INTAKE_FORM,
            extractor="test@0.1",
            method=ExtractionMethod.FIELD_MAPPING,
        ),
        trust_tier=TrustTier.T1,
        confirmation=FindingConfirmation(status=ConfirmationStatus.CONFIRMED),
    )
    ing.add_finding(
        f_dysuria,
        IngestedTraceability(
            source_dataset="synthetic",
            source_system="synthetic",
            original_source_id="SRC-TEST",
            ingestion_record_id="ing-dysuria",
            validation_status=ValidationStatus.ACCEPTED,
            review_status=ReviewStatus.CLINICALLY_APPROVED,
            clinically_approved=True,
            mapping_status=MappingStatus.VERIFIED,
        ),
    )

    events_before = len(scorer.events())
    ver_before = scorer.view().version

    engine = BayesianReasoningEngine(kb, clock=clock, require_clinically_approved_kb=True)
    res_uti = engine.evaluate_from_graph(scorer, "cond-uti")
    assert res_uti.status == ReasoningStatus.INSUFFICIENT_EVIDENCE
    assert res_uti.prior_status == "UNAVAILABLE"
    assert res_uti.prior_probability is None
    assert res_uti.posterior_probability is None

    # Reasoning must NEVER modify Case Graph database or events
    assert len(scorer.events()) == events_before
    assert scorer.view().version == ver_before
    store.close()


def test_kb_group_of_and_tests_helpers(project_root: Path) -> None:
    kb = KnowledgeBase.load(
        project_root / "kb",
        schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
    )
    assert kb.group_of(Concept(system="LOCAL", code="LAB-MALARIA-HRP2-RDT", display="HRP2 RDT")) == "malaria_rdt"
    assert kb.group_of("LAB-THROMBOCYTOPENIA") == "cbc_dengue_pattern"
    assert kb.group_of("NON_EXISTENT_CODE") is None

    dengue_tests = kb.tests("cond-dengue")
    assert len(dengue_tests) >= 2
    ns1 = next(t for t in dengue_tests if t.test_code == "LAB-DENGUE-NS1")
    assert ns1.sensitivity == pytest.approx(0.66)
    assert ns1.specificity == pytest.approx(0.979)
    assert not ns1.clinically_approved
    # Lookup by disease name also works
    assert len(kb.tests("Dengue")) == len(dengue_tests)


def test_reasoning_blocks_non_checkpoint1_finding_node_even_if_forced_into_store() -> None:
    from tests.reasoning.test_bayesian_engine import (
        _build_synthetic_fixture_kb,
        _syn_finding,
        _syn_trace,
    )

    kb = _build_synthetic_fixture_kb()
    clock = FixedClock()
    ids = SequentialIdFactory()
    store = SQLiteCaseGraphStore(":memory:")
    ing = GraphClient("ingestion", "0.1.0", "enc-bypass", store, clock=clock, id_factory=ids)
    scorer = GraphClient("scorer", "0.1.0", "enc-bypass", store, clock=clock, id_factory=ids)

    ing.create_case("pat-b", context=PatientContext(age_years=29, sex="F", setting="OPD"))
    f_bad = _syn_finding(
        fid="f-rejected-ing",
        enc_id="enc-bypass",
        system="LOCAL",
        code="LAB-NS1",
        display="NS1",
        trust_tier=TrustTier.T2,
        kind=FindingKind.LAB,
    )
    ing.add_finding(
        f_bad,
        _syn_trace(
            ing_id="ing-rejected",
            validation_status=ValidationStatus.REJECTED,
            clinically_approved=False,
        ),
    )

    engine = BayesianReasoningEngine(kb, clock=clock)
    res = engine.evaluate_from_graph(scorer, "cond-syn-dengue")
    assert res.posterior_probability == pytest.approx(0.20, abs=1e-9)
    assert any(
        ex.reason == ExclusionReason.CHECKPOINT_1_NOT_CLEARED
        for ex in res.excluded_evidence
    )
    store.close()


def test_kb_must_not_miss_reuses_ruleset_and_matches_complaints(project_root: Path) -> None:
    kb = KnowledgeBase.load(
        project_root / "kb",
        schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
    )
    rules_exact = kb.must_not_miss("acute_undifferentiated_fever_adult")
    rules_stem = kb.must_not_miss("acute_fever")
    rules_token = kb.must_not_miss("fever")

    assert [r.condition_id for r in rules_exact] == [
        "mnm-sepsis",
        "mnm-meningitis",
        "mnm-severe-malaria",
        "mnm-severe-dengue",
    ]
    assert [r.condition_id for r in rules_stem] == [r.condition_id for r in rules_exact]
    assert [r.condition_id for r in rules_token] == [r.condition_id for r in rules_exact]
    assert all(not r.clinically_approved for r in rules_exact)
    assert all(r.alert_threshold_p_calibrated is None for r in rules_exact)
    assert kb.must_not_miss("chest_pain") == []
    assert kb.must_not_miss("   ") == []


def test_kb_likelihood_ratio_model_and_yaml_negative_validation(
    tmp_path: Path, project_root: Path
) -> None:
    disease = Concept(system="SNOMED-CT", code="38362002", display="Dengue")
    finding = Concept(system="SNOMED-CT", code="404684003", display="Retro-orbital pain")

    # Pydantic model rejects non-positive LRs, out-of-range sensitivity/specificity, and unknown quality
    with pytest.raises(ValidationError):
        KBLikelihoodRatio(
            id="lr-bad-pos",
            disease=disease,
            finding=finding,
            lr_positive=0.0,
            population="adult",
            source_type="cohort",
            citation="Test",
            quality="moderate",
        )
    with pytest.raises(ValidationError):
        KBLikelihoodRatio(
            id="lr-bad-neg",
            disease=disease,
            finding=finding,
            lr_negative=-0.5,
            population="adult",
            source_type="cohort",
            citation="Test",
            quality="moderate",
        )
    with pytest.raises(ValidationError):
        KBLikelihoodRatio(
            id="lr-bad-sens",
            disease=disease,
            finding=finding,
            sensitivity=1.5,
            population="adult",
            source_type="cohort",
            citation="Test",
            quality="moderate",
        )
    with pytest.raises(ValidationError):
        KBLikelihoodRatio(
            id="lr-bad-quality",
            disease=disease,
            finding=finding,
            lr_positive=2.0,
            population="adult",
            source_type="cohort",
            citation="Test",
            quality="invalid-tier",  # type: ignore[arg-type]
        )

    # KnowledgeBase.load enforces schemas/likelihood-ratio.schema.json on YAML files
    bad_kb = tmp_path / "bad_kb"
    (bad_kb / "evidence").mkdir(parents=True)
    (bad_kb / "evidence" / "likelihood_ratios.yaml").write_text(
        '- id: lr-schema-bad\n'
        '  disease: {system: SNOMED-CT, code: "38362002", display: Dengue}\n'
        '  finding: {system: SNOMED-CT, code: "404684003", display: Retro-orbital pain}\n'
        '  lr_positive: 0\n'
        '  population: "Indian adults"\n'
        '  source: {type: cohort, citation: "Test 2026"}\n'
        '  quality: moderate\n'
        '  reviewed_by: []\n'
        '  version: "kb-0.1"\n',
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError):
        KnowledgeBase.load(
            bad_kb,
            schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
        )
