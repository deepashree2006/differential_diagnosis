"""Synthetic unit tests for deterministic & optional LLM evidence verifiers (P1-4)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import jsonschema
import pytest

from src.common.clock import FixedClock, SequentialIdFactory
from src.common.errors import PermissionDenied
from src.common.models import (
    CaseView,
    Concept,
    Finding,
    FindingConfirmation,
    FindingNode,
    Hypothesis,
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
    FindingTrend,
    HypothesisStatus,
    ProvenanceSourceType,
    TrustTier,
    ValidationStatus,
)
from src.graph import GraphClient, SQLiteCaseGraphStore
from src.reasoning import KBLocalLabRange, KnowledgeBase
from src.safety import (
    MustNotMissConditionRule,
    MustNotMissRuleSet,
    MustNotMissSafetyEngine,
    RedFlagRule,
    SafetyAssessmentStatus,
)
from src.verifiers import (
    Citation,
    Claim,
    ClaimType,
    EvidenceVerificationEngine,
    KBLinkChecker,
    LabInterpreterVerifier,
    MNMStatusVerifier,
    OptionalCitationJudge,
    UnverifiableReason,
    VerdictResult,
)
from tests.reasoning.test_bayesian_engine import (
    _build_synthetic_fixture_kb,
    _syn_finding,
    _syn_trace,
)


class _MockLLMJudgeBackend:
    model_name = "mock-judge-model@1.0"

    def __init__(self, result: VerdictResult, quote: str) -> None:
        self._result = result
        self._quote = quote

    def judge_citation(self, claim: Claim, corpus_text: str) -> tuple[VerdictResult, Citation | None, str]:
        return (
            self._result,
            Citation(source="mock-corpus@1.0", chunk_id="chunk-1", quote=self._quote),
            "Mock judge rationale",
        )


def test_provenance_missing_source_checkpoint1_duplicates_and_t1_t6_tiers() -> None:
    kb = _build_synthetic_fixture_kb()
    clock = FixedClock(datetime(2026, 12, 6, 16, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    engine = EvidenceVerificationEngine(kb, clock=clock, id_factory=ids)

    # Construct CaseView directly to test missing provenance, missing source ref, T1-T6, duplicates, CP1 rejection
    case = PatientCase(
        id="case-enc-v1",
        encounter_id="enc-v1",
        patient_id="pat-v1",
        context=PatientContext(age_years=30, sex="M", setting="OPD"),
        created_at=clock.now(),
    )

    # 1. Valid T1 clinically approved finding with traceable source
    fn_valid = FindingNode(
        id="f-t1-ok",
        encounter_id="enc-v1",
        finding=_syn_finding(fid="f-t1-ok", enc_id="enc-v1", system="SNOMED-CT", code="404684003", display="Retro-orbital pain", trust_tier=TrustTier.T1),
        traceability=_syn_trace(ing_id="ing-1", clinically_approved=True),
    )
    # 2. Duplicate of f-t1-ok
    fn_dup = FindingNode(
        id="f-t1-dup",
        encounter_id="enc-v1",
        finding=_syn_finding(fid="f-t1-dup", enc_id="enc-v1", system="SNOMED-CT", code="404684003", display="Retro-orbital pain", trust_tier=TrustTier.T1),
        traceability=_syn_trace(ing_id="ing-2", clinically_approved=True),
    )
    # 3. T6 unconfirmed finding (valid provenance, not clinically approved)
    fn_t6 = FindingNode(
        id="f-t6-unconf",
        encounter_id="enc-v1",
        finding=_syn_finding(fid="f-t6-unconf", enc_id="enc-v1", system="LOCAL", code="LAB-NS1", display="Dengue NS1", trust_tier=TrustTier.T6),
        traceability=_syn_trace(ing_id="ing-3", clinically_approved=False),
    )
    # 4. Checkpoint 1 rejected finding
    fn_cp1_rej = FindingNode(
        id="f-cp1-rej",
        encounter_id="enc-v1",
        finding=_syn_finding(fid="f-cp1-rej", enc_id="enc-v1", system="LOINC", code="777-3", display="Platelets", trust_tier=TrustTier.T2),
        traceability=_syn_trace(ing_id="ing-4", validation_status=ValidationStatus.REJECTED, clinically_approved=False),
    )
    # 5. Missing source_id provenance & missing source traceability
    bad_prov_finding = Finding(
        id="f-no-src",
        encounter_id="enc-v1",
        kind=FindingKind.SYMPTOM,
        code=Concept(system="LOCAL", code="SYM-X", display="Sym X"),
        assertion=Assertion.PRESENT,
        provenance=Provenance(
            source_id="",
            source_type=ProvenanceSourceType.INTAKE_FORM,
            extractor="",
            method=ExtractionMethod.FIELD_MAPPING,
        ),
        trust_tier=TrustTier.T1,
        confirmation=FindingConfirmation(status=ConfirmationStatus.CONFIRMED),
    )
    fn_no_src = FindingNode(
        id="f-no-src",
        encounter_id="enc-v1",
        finding=bad_prov_finding,
        traceability=IngestedTraceability(
            source_dataset="syn",
            source_system="syn",
            original_source_id="",
            ingestion_record_id=None,
            validation_status=ValidationStatus.ACCEPTED,
            clinically_approved=False,
        ),
    )

    view = CaseView(
        encounter_id="enc-v1",
        patient_id="pat-v1",
        version=1,
        case=case,
        finding_nodes=[fn_valid, fn_dup, fn_t6, fn_cp1_rej, fn_no_src],
    )
    report = engine.verify_case(view)

    assert report.is_final_diagnostic_verdict is False
    assert "f-t1-ok" in report.verified_finding_ids
    assert "f-t1-dup" in report.duplicate_finding_ids
    assert "f-t6-unconf" in report.unverified_finding_ids
    assert "f-cp1-rej" in report.rejected_finding_ids
    assert "f-no-src" in report.rejected_finding_ids
    assert report.contains_unapproved_evidence is True

    # Ensure unapproved T6 finding NEVER gets promoted to clinically_approved=True
    t6_audit = next(a for a in report.finding_audits if a.finding_id == "f-t6-unconf")
    assert t6_audit.clinically_approved is False
    assert t6_audit.is_observed_finding is True
    assert t6_audit.is_reference_label is False


def test_contradictions_unsupported_claims_lab_interpreter_and_verdict_schema(
    project_root: Path,
) -> None:
    kb = _build_synthetic_fixture_kb()
    clock = FixedClock()
    ids = SequentialIdFactory()
    store = SQLiteCaseGraphStore(":memory:")
    ing = GraphClient("ingestion", "0.1.0", "enc-v2", store, clock=clock, id_factory=ids)
    ver_client = GraphClient("verifiers", "0.1.0", "enc-v2", store, clock=clock, id_factory=ids)

    ing.create_case("pat-v2", context=PatientContext(age_years=40, sex="F"))
    ing.add_finding(
        _syn_finding(fid="f-p1", enc_id="enc-v2", system="SNOMED-CT", code="404684003", display="Retro-orbital pain", assertion=Assertion.PRESENT, trust_tier=TrustTier.T1),
        _syn_trace(ing_id="i1", clinically_approved=True),
    )
    ing.add_finding(
        _syn_finding(fid="f-p2", enc_id="enc-v2", system="SNOMED-CT", code="404684003", display="Retro-orbital pain", assertion=Assertion.ABSENT, trust_tier=TrustTier.T1),
        _syn_trace(ing_id="i2", clinically_approved=True),
    )
    f_lab_bad_interp = Finding(
        id="f-lab-mismatch",
        encounter_id="enc-v2",
        kind=FindingKind.LAB,
        code=Concept(system="LOINC", code="777-3", display="Platelets"),
        value=80.0,
        unit="10*3/uL",
        reference_range=ReferenceRange(low=150.0, high=450.0, source="local-lab"),
        interpretation=FindingInterpretation.NORMAL,  # Contradicts 80 < 150!
        assertion=Assertion.PRESENT,
        provenance=Provenance(
            source_id="SRC-LIS",
            source_type=ProvenanceSourceType.LAB_LIS,
            extractor="test@0.1",
            method=ExtractionMethod.FIELD_MAPPING,
        ),
        trust_tier=TrustTier.T2,
        confirmation=FindingConfirmation(status=ConfirmationStatus.CONFIRMED),
    )
    ing.add_finding(f_lab_bad_interp, _syn_trace(ing_id="i3", clinically_approved=True))

    claims = [
        Claim(
            claim_id="c-supported",
            encounter_id="enc-v2",
            type=ClaimType.FINDING_DISEASE_LINK,
            finding_id="f-lab-mismatch",
            hypothesis_id="cond-syn-dengue",
            proposed_relation="supports",
            proposed_by="synthetic_proposer@0.1",
        ),
        Claim(
            claim_id="c-unsupported-missing-finding",
            encounter_id="enc-v2",
            type=ClaimType.FINDING_DISEASE_LINK,
            finding_id="f-does-not-exist",
            hypothesis_id="cond-syn-dengue",
            proposed_relation="supports",
            proposed_by="synthetic_proposer@0.1",
        ),
        Claim(
            claim_id="c-consistency-conflict",
            encounter_id="enc-v2",
            type=ClaimType.FACT_CONSISTENCY,
            finding_id="f-p1",
            proposed_by="synthetic_checker@0.1",
        ),
        Claim(
            claim_id="c-lab-mismatch",
            encounter_id="enc-v2",
            type=ClaimType.LAB_INTERPRETATION,
            finding_id="f-lab-mismatch",
            proposed_by="synthetic_lab@0.1",
        ),
    ]

    engine = EvidenceVerificationEngine(kb, clock=clock, id_factory=ids)
    report = engine.verify_from_graph(ver_client, claims=claims)

    assert "f-p1" in report.contradicted_finding_ids
    assert "f-p2" in report.contradicted_finding_ids
    assert "c-unsupported-missing-finding" in report.unsupported_claims

    verdicts_by_claim = {v.claim_id: v for v in report.claim_verdicts}
    assert verdicts_by_claim["c-supported"].result == VerdictResult.SUPPORT
    assert verdicts_by_claim["c-supported"].kb_entry == "lr-syn-plt"
    assert verdicts_by_claim["c-unsupported-missing-finding"].result == VerdictResult.UNVERIFIABLE
    assert verdicts_by_claim["c-consistency-conflict"].result == VerdictResult.REFUTE
    assert verdicts_by_claim["c-lab-mismatch"].result == VerdictResult.REFUTE

    # Verify every emitted Verdict passes schemas/verdict.schema.json strictly
    verdict_schema = json.loads((project_root / "schemas" / "verdict.schema.json").read_text(encoding="utf-8"))
    for v in report.claim_verdicts:
        jsonschema.validate(instance=v.to_schema_dict(), schema=verdict_schema)

    # Permission check: verifier GraphClient cannot add findings
    with pytest.raises(PermissionDenied):
        ver_client.add_finding(f_lab_bad_interp, _syn_trace(ing_id="i4"))
    store.close()


def test_optional_llm_judge_span_guard_and_deterministic_wins() -> None:
    kb = _build_synthetic_fixture_kb()
    view = CaseView(
        encounter_id="enc-llm",
        patient_id="pat-llm",
        version=1,
        case=PatientCase(
            id="case-enc-llm",
            encounter_id="enc-llm",
            patient_id="pat-llm",
            context=PatientContext(age_years=28, sex="F"),
            created_at=datetime(2026, 12, 6, tzinfo=UTC),
        ),
        finding_nodes=[
            FindingNode(
                id="f-plt",
                encounter_id="enc-llm",
                finding=_syn_finding(fid="f-plt", enc_id="enc-llm", system="LOINC", code="777-3", display="Platelets", trust_tier=TrustTier.T2),
                traceability=_syn_trace(ing_id="ing-llm", clinically_approved=True),
            )
        ],
    )
    claim = Claim(
        claim_id="c-llm",
        encounter_id="enc-llm",
        type=ClaimType.FINDING_DISEASE_LINK,
        finding_id="f-plt",
        hypothesis_id="cond-syn-dengue",
        proposed_relation="refutes",  # Deliberately wrong: LR+ is 3.0 (>1), so KBLinkChecker REFUTEs
        proposed_by="proposer@0.1",
    )

    # 1. No backend -> UNVERIFIABLE(tool_unavailable)
    no_backend = OptionalCitationJudge()
    v_unavail = no_backend.verify(claim, view, kb)
    assert v_unavail.result == VerdictResult.UNVERIFIABLE
    assert v_unavail.deterministic is False

    # 2. Hallucinated quote not in corpus -> rejected to UNVERIFIABLE
    bad_quote_judge = OptionalCitationJudge(
        backend=_MockLLMJudgeBackend(VerdictResult.SUPPORT, "invented quote"),
        corpus_lookup={"cond-syn-dengue": "Thrombocytopenia supports dengue in acute fever."},
    )
    v_bad = bad_quote_judge.verify(claim, view, kb)
    assert v_bad.result == VerdictResult.UNVERIFIABLE

    # 3. Deterministic KBLinkChecker wins over LLM judge SUPPORT
    valid_quote_judge = OptionalCitationJudge(
        backend=_MockLLMJudgeBackend(VerdictResult.SUPPORT, "Thrombocytopenia supports dengue"),
        corpus_lookup={"cond-syn-dengue": "Thrombocytopenia supports dengue in acute fever."},
    )
    engine = EvidenceVerificationEngine(
        kb,
        verifiers=[KBLinkChecker(), valid_quote_judge],
    )
    verdicts = engine.verify_claim(claim, view)
    assert len(verdicts) == 1
    assert len(verdicts) == 1
    assert verdicts[0].deterministic is True
    assert verdicts[0].result == VerdictResult.REFUTE


def _lab_case_view(findings: list[Finding]) -> CaseView:
    now = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)
    return CaseView(
        encounter_id="enc-lab-t2",
        patient_id="pat-lab-t2",
        version=1,
        case=PatientCase(
            id="case-enc-lab-t2",
            encounter_id="enc-lab-t2",
            patient_id="pat-lab-t2",
            context=PatientContext(age_years=35, sex="M", setting="ED"),
            created_at=now,
        ),
        finding_nodes=[
            FindingNode(
                id=f.id,
                encounter_id="enc-lab-t2",
                finding=f,
                traceability=_syn_trace(ing_id=f"ing-{f.id}", clinically_approved=True),
            )
            for f in findings
        ],
    )


def _make_lab(
    *,
    fid: str,
    code: str = "777-3",
    display: str = "Platelets",
    value: float | None = 220.0,
    unit: str | None = "10*3/uL",
    ref_low: float | None = None,
    ref_high: float | None = None,
    interpretation: FindingInterpretation | None = None,
    trend: FindingTrend | None = None,
    onset_day: int | None = None,
) -> Finding:
    ref = (
        ReferenceRange(low=ref_low, high=ref_high, source="local-lab")
        if (ref_low is not None or ref_high is not None)
        else None
    )
    return Finding(
        id=fid,
        encounter_id="enc-lab-t2",
        kind=FindingKind.LAB,
        code=Concept(system="LOINC", code=code, display=display),
        value=value,
        unit=unit,
        reference_range=ref,
        interpretation=interpretation,
        assertion=Assertion.PRESENT,
        trend=trend,
        onset_day=onset_day,
        provenance=Provenance(
            source_id="SRC-LIS-T2",
            source_type=ProvenanceSourceType.LAB_LIS,
            extractor="lab_test@0.1",
            method=ExtractionMethod.FIELD_MAPPING,
        ),
        trust_tier=TrustTier.T2,
        confirmation=FindingConfirmation(status=ConfirmationStatus.CONFIRMED),
    )


def test_lab_interpreter_normal_abnormal_and_missing_range_cases() -> None:
    kb = _build_synthetic_fixture_kb()
    verifier = LabInterpreterVerifier()

    f_norm = _make_lab(
        fid="f-plt-norm", value=220.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.NORMAL
    )
    f_low = _make_lab(
        fid="f-plt-low", value=85.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.LOW
    )
    f_high = _make_lab(
        fid="f-plt-high", value=520.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.ABNORMAL
    )
    f_missing_range = _make_lab(fid="f-plt-norng", value=120.0, interpretation=FindingInterpretation.LOW)
    f_neg = _make_lab(fid="f-plt-neg", value=-12.0, ref_low=150.0, ref_high=450.0)
    view = _lab_case_view([f_norm, f_low, f_high, f_missing_range, f_neg])

    def _claim(fid: str) -> Claim:
        return Claim(
            claim_id=f"c-{fid}",
            encounter_id="enc-lab-t2",
            type=ClaimType.LAB_INTERPRETATION,
            finding_id=fid,
            proposed_by="lab_test@0.1",
        )

    v_norm = verifier.verify(_claim("f-plt-norm"), view, kb)
    assert v_norm.result == VerdictResult.SUPPORT
    assert v_norm.rule_id == "RULE-LAB-RANGE-CHECK"

    v_low = verifier.verify(_claim("f-plt-low"), view, kb)
    assert v_low.result == VerdictResult.SUPPORT

    v_high = verifier.verify(_claim("f-plt-high"), view, kb)
    assert v_high.result == VerdictResult.SUPPORT

    v_missing = verifier.verify(_claim("f-plt-norng"), view, kb)
    assert v_missing.result == VerdictResult.UNVERIFIABLE
    assert v_missing.unverifiable_reason == UnverifiableReason.NO_SOURCE_FOUND

    v_neg = verifier.verify(_claim("f-plt-neg"), view, kb)
    assert v_neg.result == VerdictResult.REFUTE
    assert v_neg.rule_id == "RULE-LAB-PLAUSIBILITY"


def test_lab_interpreter_optional_hospital_kb_ranges_and_governance(project_root: Path) -> None:
    real_kb = KnowledgeBase.load(
        project_root / "kb",
        schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
    )
    verifier_strict = LabInterpreterVerifier(require_clinically_approved_kb=True)

    # Real kb/local_lab_ranges.csv has null bounds + NEEDS_LOCAL_LAB_CALIBRATION -> never invented/approved
    f_no_attached = _make_lab(
        fid="f-lac-real", code="2524-7", display="Serum lactate", value=3.2, unit="mmol/L", interpretation=FindingInterpretation.HIGH
    )
    view_real = _lab_case_view([f_no_attached])
    claim_real = Claim(
        claim_id="c-lac-real",
        encounter_id="enc-lab-t2",
        type=ClaimType.LAB_INTERPRETATION,
        finding_id="f-lac-real",
        proposed_by="lab_test@0.1",
    )
    v_real = verifier_strict.verify(claim_real, view_real, real_kb)
    assert v_real.result == VerdictResult.UNVERIFIABLE
    assert v_real.unverifiable_reason == UnverifiableReason.NO_SOURCE_FOUND
    assert "unapproved" in v_real.reason.lower()

    # Approved synthetic hospital KB ranges apply when attached reference_range is missing
    synth_kb = KnowledgeBase.from_fixtures(
        conditions=[],
        priors=[],
        likelihood_ratios=[],
        local_lab_ranges=[
            KBLocalLabRange(
                loinc_num="777-3",
                test_code="platelets",
                test_name="Platelets",
                ucum_unit="10*3/uL",
                ref_low=150.0,
                ref_high=450.0,
                critical_low=50.0,
                review_status="CLINICALLY_APPROVED",
                clinically_approved=True,
            ),
            KBLocalLabRange(
                loinc_num="2524-7",
                test_code="lactate",
                test_name="Serum lactate",
                ucum_unit="mmol/L",
                ref_low=0.5,
                ref_high=2.0,
                critical_high=4.0,
                review_status="NEEDS_LOCAL_LAB_CALIBRATION",
                clinically_approved=False,
            ),
        ],
    )
    f_local_crit = _make_lab(
        fid="f-plt-crit",
        value=35.0,
        unit="10*3/uL",
        interpretation=FindingInterpretation.CRITICAL_LOW,
    )
    f_local_wrong = _make_lab(
        fid="f-plt-bad",
        value=90.0,
        unit="10*3/uL",
        interpretation=FindingInterpretation.NORMAL,
    )
    f_unit_bad = _make_lab(
        fid="f-plt-unit",
        value=200.0,
        unit="g/dL",
        interpretation=FindingInterpretation.NORMAL,
    )
    view_kb = _lab_case_view([f_local_crit, f_local_wrong, f_unit_bad, f_no_attached])

    v_crit = verifier_strict.verify(
        Claim(claim_id="c-1", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id="f-plt-crit", proposed_by="t"),
        view_kb,
        synth_kb,
    )
    assert v_crit.result == VerdictResult.SUPPORT
    assert v_crit.rule_id == "RULE-LAB-LOCAL-RANGE-CHECK"

    v_wrong = verifier_strict.verify(
        Claim(claim_id="c-2", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id="f-plt-bad", proposed_by="t"),
        view_kb,
        synth_kb,
    )
    assert v_wrong.result == VerdictResult.REFUTE
    assert v_wrong.rule_id == "RULE-LAB-INTERPRETATION-MISMATCH"

    v_unit = verifier_strict.verify(
        Claim(claim_id="c-3", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id="f-plt-unit", proposed_by="t"),
        view_kb,
        synth_kb,
    )
    assert v_unit.result == VerdictResult.REFUTE
    assert v_unit.rule_id == "RULE-LAB-UNIT-MISMATCH"

    # Unapproved KB entry with populated bounds is still blocked when require_clinically_approved_kb=True
    v_unapp = verifier_strict.verify(
        Claim(claim_id="c-4", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id="f-lac-real", proposed_by="t"),
        view_kb,
        synth_kb,
    )
    assert v_unapp.result == VerdictResult.UNVERIFIABLE


def test_lab_interpreter_trend_consistency_checks() -> None:
    kb = _build_synthetic_fixture_kb()
    verifier = LabInterpreterVerifier()

    # Platelets falling cleanly: day -2 (220) -> day 0 (95, FALLING) => SUPPORT
    f_d_minus2 = _make_lab(
        fid="f-plt-d2", value=220.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.NORMAL, onset_day=-2
    )
    f_d0_falling_ok = _make_lab(
        fid="f-plt-d0-ok", value=95.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.LOW, trend=FindingTrend.FALLING, onset_day=0
    )
    view_ok = _lab_case_view([f_d_minus2, f_d0_falling_ok])
    v_fall_ok = verifier.verify(
        Claim(claim_id="c-tr-1", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id="f-plt-d0-ok", proposed_by="t"),
        view_ok,
        kb,
    )
    assert v_fall_ok.result == VerdictResult.SUPPORT

    # Platelets dropped 220 -> 95 but tagged RISING or STABLE or SINGLE_VALUE => REFUTE
    f_bad_rising = _make_lab(
        fid="f-plt-bad-rise", value=95.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.LOW, trend=FindingTrend.RISING, onset_day=0
    )
    f_bad_stable = _make_lab(
        fid="f-plt-bad-stable", value=95.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.LOW, trend=FindingTrend.STABLE, onset_day=0
    )
    f_bad_single = _make_lab(
        fid="f-plt-bad-single", value=95.0, ref_low=150.0, ref_high=450.0, interpretation=FindingInterpretation.LOW, trend=FindingTrend.SINGLE_VALUE, onset_day=0
    )
    for bad_node in (f_bad_rising, f_bad_stable, f_bad_single):
        v_bad = verifier.verify(
            Claim(claim_id=f"c-{bad_node.id}", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id=bad_node.id, proposed_by="t"),
            _lab_case_view([f_d_minus2, bad_node]),
            kb,
        )
        assert v_bad.result == VerdictResult.REFUTE
        assert v_bad.rule_id == "RULE-LAB-TREND-MISMATCH"

    # Consistent RISING (160 -> 280, RISING) and minor-variation STABLE (200 -> 204, STABLE) => SUPPORT
    f_base = _make_lab(fid="f-wbc-1", code="6690-2", display="WBC", value=6.0, ref_low=4.0, ref_high=11.0, interpretation=FindingInterpretation.NORMAL, onset_day=-1)
    f_rise_ok = _make_lab(fid="f-wbc-2", code="6690-2", display="WBC", value=9.5, ref_low=4.0, ref_high=11.0, interpretation=FindingInterpretation.NORMAL, trend=FindingTrend.RISING, onset_day=0)
    f_stable_ok = _make_lab(fid="f-wbc-3", code="6690-2", display="WBC", value=6.2, ref_low=4.0, ref_high=11.0, interpretation=FindingInterpretation.NORMAL, trend=FindingTrend.STABLE, onset_day=0)

    v_rise_ok = verifier.verify(
        Claim(claim_id="c-wbc-rise", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id="f-wbc-2", proposed_by="t"),
        _lab_case_view([f_base, f_rise_ok]),
        kb,
    )
    assert v_rise_ok.result == VerdictResult.SUPPORT

    v_stable_ok = verifier.verify(
        Claim(claim_id="c-wbc-stable", encounter_id="enc-lab-t2", type=ClaimType.LAB_INTERPRETATION, finding_id="f-wbc-3", proposed_by="t"),
        _lab_case_view([f_base, f_stable_ok]),
        kb,
    )
    assert v_stable_ok.result == VerdictResult.SUPPORT


def test_lab_interpreter_trend_isolation_by_encounter_code_and_units() -> None:
    kb = _build_synthetic_fixture_kb()
    verifier = LabInterpreterVerifier()

    # Target: Platelets rising (220.0 -> only compare against compatible encounter, code, and unit)
    f_target = _make_lab(
        fid="f-plt-target",
        code="777-3",
        display="Platelets",
        value=220.0,
        unit="10*3/uL",
        ref_low=150.0,
        ref_high=450.0,
        interpretation=FindingInterpretation.NORMAL,
        trend=FindingTrend.RISING,
        onset_day=0,
    )

    # 1. Different encounter_id injected manually into the same CaseView (higher value 500.0) must be ignored
    f_other_enc = Finding(
        id="f-plt-other-enc",
        encounter_id="enc-other-patient",
        kind=FindingKind.LAB,
        code=Concept(system="LOINC", code="777-3", display="Platelets"),
        value=500.0,
        unit="10*3/uL",
        reference_range=ReferenceRange(low=150.0, high=450.0, source="local-lab"),
        interpretation=FindingInterpretation.HIGH,
        assertion=Assertion.PRESENT,
        onset_day=-1,
        provenance=Provenance(
            source_id="SRC-LIS-T2",
            source_type=ProvenanceSourceType.LAB_LIS,
            extractor="lab_test@0.1",
            method=ExtractionMethod.FIELD_MAPPING,
        ),
        trust_tier=TrustTier.T2,
        confirmation=FindingConfirmation(status=ConfirmationStatus.CONFIRMED),
    )

    # 2. Different lab code (WBC 999.0) must not be compared with Platelets
    f_other_code = _make_lab(
        fid="f-wbc-high",
        code="6690-2",
        display="WBC",
        value=999.0,
        unit="10*3/uL",
        ref_low=4.0,
        ref_high=11.0,
        interpretation=FindingInterpretation.HIGH,
        onset_day=-1,
    )

    # 3. Incompatible unit ("cells/mm3" vs "10*3/uL") must not be compared
    f_incompat_unit = _make_lab(
        fid="f-plt-incompat",
        code="777-3",
        display="Platelets",
        value=250000.0,
        unit="cells/mm3",
        ref_low=150000.0,
        ref_high=450000.0,
        interpretation=FindingInterpretation.NORMAL,
        onset_day=-1,
    )

    # 4. Missing unit (unit=None) vs specified unit ("10*3/uL") must NOT be assumed compatible
    f_missing_unit = _make_lab(
        fid="f-plt-nounit",
        code="777-3",
        display="Platelets",
        value=400.0,
        unit=None,
        ref_low=150.0,
        ref_high=450.0,
        interpretation=FindingInterpretation.NORMAL,
        onset_day=-1,
    )

    manual_view = CaseView(
        encounter_id="enc-lab-t2",
        patient_id="pat-lab-t2",
        version=1,
        case=PatientCase(
            id="case-enc-lab-t2",
            encounter_id="enc-lab-t2",
            patient_id="pat-lab-t2",
            context=PatientContext(age_years=35, sex="M", setting="ED"),
            created_at=datetime(2026, 12, 22, 10, 0, tzinfo=UTC),
        ),
        finding_nodes=[
            FindingNode(
                id=fn.id,
                encounter_id=fn.encounter_id,
                finding=fn,
                traceability=_syn_trace(ing_id=f"ing-{fn.id}", clinically_approved=True),
            )
            for fn in (f_other_enc, f_other_code, f_incompat_unit, f_missing_unit, f_target)
        ],
    )

    # If any of the 4 non-comparable readings were compared against f_target (220.0), RISING would REFUTE.
    # Because all 4 are cleanly excluded, the range check succeeds with SUPPORT.
    verdict = verifier.verify(
        Claim(
            claim_id="c-isolation",
            encounter_id="enc-lab-t2",
            type=ClaimType.LAB_INTERPRETATION,
            finding_id="f-plt-target",
            proposed_by="t",
        ),
        manual_view,
        kb,
    )
    assert verdict.result == VerdictResult.SUPPORT
    assert verdict.rule_id == "RULE-LAB-RANGE-CHECK"

    # Also verify that with one valid historical reading (180.0 at day -2) plus those 4 invalid comparators at day -1,
    # trend comparison uses ONLY the valid matching reading (180 -> 220 RISING => SUPPORT).
    f_valid_prev = _make_lab(
        fid="f-plt-valid-prev",
        code="777-3",
        display="Platelets",
        value=180.0,
        unit="10*3/uL",
        ref_low=150.0,
        ref_high=450.0,
        interpretation=FindingInterpretation.NORMAL,
        onset_day=-2,
    )
    view_with_valid_prev = manual_view.model_copy(
        update={
            "finding_nodes": [
                FindingNode(
                    id=f_valid_prev.id,
                    encounter_id=f_valid_prev.encounter_id,
                    finding=f_valid_prev,
                    traceability=_syn_trace(ing_id="ing-valid-prev", clinically_approved=True),
                ),
                *manual_view.finding_nodes,
            ]
        }
    )
    verdict_with_valid = verifier.verify(
        Claim(
            claim_id="c-isolation-with-prev",
            encounter_id="enc-lab-t2",
            type=ClaimType.LAB_INTERPRETATION,
            finding_id="f-plt-target",
            proposed_by="t",
        ),
        view_with_valid_prev,
        kb,
    )
    assert verdict_with_valid.result == VerdictResult.SUPPORT
    assert verdict_with_valid.rule_id == "RULE-LAB-RANGE-CHECK"

    # Also verify one-missing-unit vs specified-unit hospital KB range triggers RULE-LAB-UNIT-MISMATCH
    synth_kb = KnowledgeBase.from_fixtures(
        conditions=[],
        priors=[],
        likelihood_ratios=[],
        local_lab_ranges=[
            KBLocalLabRange(
                loinc_num="777-3",
                test_code="platelets",
                test_name="Platelets",
                ucum_unit="10*3/uL",
                ref_low=150.0,
                ref_high=450.0,
                review_status="CLINICALLY_APPROVED",
                clinically_approved=True,
            )
        ],
    )
    f_no_attached_no_unit = _make_lab(
        fid="f-plt-missing-unit-kb",
        code="777-3",
        display="Platelets",
        value=200.0,
        unit=None,
        interpretation=FindingInterpretation.NORMAL,
    )
    verdict_kb = verifier.verify(
        Claim(
            claim_id="c-unit-missing-kb",
            encounter_id="enc-lab-t2",
            type=ClaimType.LAB_INTERPRETATION,
            finding_id="f-plt-missing-unit-kb",
            proposed_by="t",
        ),
        _lab_case_view([f_no_attached_no_unit]),
        synth_kb,
    )
    assert verdict_kb.result == VerdictResult.REFUTE
    assert verdict_kb.rule_id == "RULE-LAB-UNIT-MISMATCH"


def test_mnm_status_verifier_support_refute_and_unverifiable_verdicts(project_root: Path) -> None:
    from tests.safety.test_must_not_miss_safety_engine import _make_approved_synthetic_mnm_ruleset

    approved_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    real_kb = KnowledgeBase.load(
        project_root / "kb",
        schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
    )
    verifier = MNMStatusVerifier(mnm_rules=approved_rules, require_clinically_approved_rules=True)
    now = datetime(2026, 12, 22, 11, 0, tzinfo=UTC)

    # 1. Confirmed hypotension (SBP = 82) triggers sepsis escalation -> SUPPORT, dismissing -> REFUTE
    f_low_sbp = Finding(
        id="f-sbp-low",
        encounter_id="enc-mnm-v",
        kind=FindingKind.VITAL,
        code=Concept(system="LOINC", code="8480-6", display="SBP"),
        value=82.0,
        unit="mm[Hg]",
        assertion=Assertion.PRESENT,
        provenance=Provenance(
            source_id="SRC-VIT",
            source_type=ProvenanceSourceType.VITALS_FORM,
            extractor="mnm_test@0.1",
            method=ExtractionMethod.FIELD_MAPPING,
        ),
        trust_tier=TrustTier.T1,
        confirmation=FindingConfirmation(status=ConfirmationStatus.CONFIRMED),
    )
    f_t6_neck = Finding(
        id="f-t6-neck",
        encounter_id="enc-mnm-v",
        kind=FindingKind.SIGN,
        code=Concept(system="SNOMED-CT", code="161882006", display="Neck stiffness"),
        assertion=Assertion.PRESENT,
        provenance=Provenance(
            source_id="SRC-NOTE",
            source_type=ProvenanceSourceType.CLINICAL_NOTE,
            extractor="mnm_test@0.1",
            method=ExtractionMethod.LLM,
        ),
        trust_tier=TrustTier.T6,
        confirmation=FindingConfirmation(status=ConfirmationStatus.PENDING),
    )
    f_abd_pos = _syn_finding(
        fid="f-abd-pos",
        enc_id="enc-mnm-v",
        system="SNOMED-CT",
        code="21522001",
        display="Abdominal pain",
        assertion=Assertion.PRESENT,
        trust_tier=TrustTier.T1,
    )
    f_abd_neg = _syn_finding(
        fid="f-abd-neg",
        enc_id="enc-mnm-v",
        system="SNOMED-CT",
        code="21522001",
        display="Abdominal pain",
        assertion=Assertion.ABSENT,
        trust_tier=TrustTier.T1,
    )
    view_hypo = CaseView(
        encounter_id="enc-mnm-v",
        patient_id="pat-mnm-v",
        version=1,
        case=PatientCase(
            id="case-mnm-v",
            encounter_id="enc-mnm-v",
            patient_id="pat-mnm-v",
            context=PatientContext(age_years=40, sex="M", setting="ED"),
            created_at=now,
        ),
        finding_nodes=[
            FindingNode(
                id=fn.id,
                encounter_id="enc-mnm-v",
                finding=fn,
                traceability=_syn_trace(ing_id=f"ing-{fn.id}", clinically_approved=True),
            )
            for fn in (f_low_sbp, f_t6_neck, f_abd_pos, f_abd_neg)
        ],
    )

    v_case_sup = verifier.verify(
        Claim(
            claim_id="c-mnm-1",
            encounter_id="enc-mnm-v",
            type=ClaimType.MNM_STATUS,
            hypothesis_id="mnm-sepsis",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        view_hypo,
        real_kb,
    )
    assert v_case_sup.result == VerdictResult.SUPPORT
    assert v_case_sup.kb_entry == "mnm-sepsis"
    assert v_case_sup.rule_id == "MNM-SEPSIS-SBP"

    v_find_sup = verifier.verify(
        Claim(
            claim_id="c-mnm-2",
            encounter_id="enc-mnm-v",
            type=ClaimType.MNM_STATUS,
            finding_id="f-sbp-low",
            hypothesis_id="mnm-sepsis",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        view_hypo,
        real_kb,
    )
    assert v_find_sup.result == VerdictResult.SUPPORT
    assert v_find_sup.rule_id == "MNM-SEPSIS-SBP"

    v_dismiss_bad = verifier.verify(
        Claim(
            claim_id="c-mnm-3",
            encounter_id="enc-mnm-v",
            type=ClaimType.MNM_STATUS,
            hypothesis_id="mnm-sepsis",
            proposed_relation="refutes",
            proposed_by="proposer@0.1",
        ),
        view_hypo,
        real_kb,
    )
    assert v_dismiss_bad.result == VerdictResult.REFUTE
    assert v_dismiss_bad.rule_id == "MNM-SEPSIS-SBP"

    # 2. T6 signal, contradictory signal, unknown hypothesis, and missing rule escalation -> UNVERIFIABLE
    v_t6 = verifier.verify(
        Claim(
            claim_id="c-mnm-t6",
            encounter_id="enc-mnm-v",
            type=ClaimType.MNM_STATUS,
            finding_id="f-t6-neck",
            hypothesis_id="mnm-meningitis",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        view_hypo,
        real_kb,
    )
    assert v_t6.result == VerdictResult.UNVERIFIABLE

    v_conflict = verifier.verify(
        Claim(
            claim_id="c-mnm-conf",
            encounter_id="enc-mnm-v",
            type=ClaimType.MNM_STATUS,
            finding_id="f-abd-pos",
            hypothesis_id="mnm-severe-dengue",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        view_hypo,
        real_kb,
    )
    assert v_conflict.result == VerdictResult.UNVERIFIABLE
    assert v_conflict.unverifiable_reason == UnverifiableReason.CONFLICTING_SOURCES

    v_unknown_hyp = verifier.verify(
        Claim(
            claim_id="c-mnm-unk",
            encounter_id="enc-mnm-v",
            type=ClaimType.MNM_STATUS,
            hypothesis_id="cond-unknown",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        view_hypo,
        real_kb,
    )
    assert v_unknown_hyp.result == VerdictResult.UNVERIFIABLE

    # 3. Attempting to refute/dismiss when SBP is normal (120) OR data missing is REFUTE;
    #    only verified absent red flags + explicit RULED_OUT hypothesis returns SUPPORT.
    single_rule_set = MustNotMissRuleSet.from_fixtures(
        version="syn-mnm-ruleout-0.1",
        rules=[
            MustNotMissConditionRule(
                condition_id="mnm-sepsis",
                name="Sepsis / Septic shock",
                snomed_code="91302008",
                why_dangerous="Shock",
                deterministic_rules=[
                    RedFlagRule(
                        rule_id="MNM-SEPSIS-SBP",
                        description="Hypotension (SBP < 90 mmHg)",
                        concept_codes=["8480-6"],
                        numeric_op="lt",
                        numeric_threshold=90.0,
                        source_ids=["SRC-SSC-2021"],
                    )
                ],
                clinically_approved=True,
                review_status="CLINICALLY_APPROVED",
                escalation_action="IMMEDIATE_EMERGENCY_CLINICIAN_NOTIFICATION",
            )
        ],
    )
    f_ok_sbp = f_low_sbp.model_copy(update={"id": "f-sbp-ok", "value": 120.0})
    view_ok_not_ruled_out = CaseView(
        encounter_id="enc-mnm-v2",
        patient_id="pat-mnm-v2",
        version=1,
        case=PatientCase(
            id="case-mnm-v2",
            encounter_id="enc-mnm-v2",
            patient_id="pat-mnm-v2",
            context=PatientContext(age_years=40, sex="M", setting="ED"),
            created_at=now,
        ),
        finding_nodes=[
            FindingNode(
                id=f_ok_sbp.id,
                encounter_id="enc-mnm-v2",
                finding=f_ok_sbp.model_copy(update={"encounter_id": "enc-mnm-v2"}),
                traceability=_syn_trace(ing_id="ing-sbp-ok", clinically_approved=True),
            )
        ],
    )
    v_single = MNMStatusVerifier(mnm_rules=single_rule_set, require_clinically_approved_rules=True)

    # Normal SBP cannot trigger escalation -> proposing "supports" on that finding REFUTEs
    v_abs_refute = v_single.verify(
        Claim(
            claim_id="c-abs-bad",
            encounter_id="enc-mnm-v2",
            type=ClaimType.MNM_STATUS,
            finding_id="f-sbp-ok",
            hypothesis_id="mnm-sepsis",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        view_ok_not_ruled_out,
        real_kb,
    )
    assert v_abs_refute.result == VerdictResult.REFUTE

    # Even with normal SBP, case-level "refutes" is BLOCKED without explicit RULED_OUT provenance
    v_block_silent_drop = v_single.verify(
        Claim(
            claim_id="c-drop-blocked",
            encounter_id="enc-mnm-v2",
            type=ClaimType.MNM_STATUS,
            hypothesis_id="mnm-sepsis",
            proposed_relation="refutes",
            proposed_by="proposer@0.1",
        ),
        view_ok_not_ruled_out,
        real_kb,
    )
    assert v_block_silent_drop.result == VerdictResult.REFUTE
    assert v_block_silent_drop.rule_id == "MNM-RULE-OUT-BLOCKED-MNM-SEPSIS"

    # Once explicitly RULED_OUT with ruled_out_by + no positive red flags -> SUPPORT
    view_ruled_out = view_ok_not_ruled_out.model_copy(
        update={
            "hypotheses": [
                Hypothesis(
                    id="mnm-sepsis",
                    encounter_id="enc-mnm-v2",
                    name="Sepsis / Septic shock",
                    origin=["MNM"],
                    must_not_miss=True,
                    status=HypothesisStatus.RULED_OUT,
                    ruled_out_by="clin-dec-1",
                )
            ]
        }
    )
    v_rule_out_ok = v_single.verify(
        Claim(
            claim_id="c-drop-ok",
            encounter_id="enc-mnm-v2",
            type=ClaimType.MNM_STATUS,
            hypothesis_id="mnm-sepsis",
            proposed_relation="refutes",
            proposed_by="proposer@0.1",
        ),
        view_ruled_out,
        real_kb,
    )
    assert v_rule_out_ok.result == VerdictResult.SUPPORT
    assert v_rule_out_ok.rule_id == "MNM-RULE-OUT-VERIFIED-MNM-SEPSIS"

    # 4. Real unapproved acute_fever.yaml via kb.must_not_miss -> UNVERIFIABLE
    v_real_unapp = MNMStatusVerifier(require_clinically_approved_rules=True).verify(
        Claim(
            claim_id="c-mnm-real",
            encounter_id="enc-mnm-v",
            type=ClaimType.MNM_STATUS,
            hypothesis_id="mnm-sepsis",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        view_hypo,
        real_kb,
    )
    assert v_real_unapp.result == VerdictResult.UNVERIFIABLE
    assert v_real_unapp.kb_entry == "mnm-sepsis"


def test_mnm_status_verifier_integrated_in_evidence_verification_engine(project_root: Path) -> None:
    from tests.safety.test_must_not_miss_safety_engine import _make_approved_synthetic_mnm_ruleset

    approved_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    real_kb = KnowledgeBase.load(
        project_root / "kb",
        schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
    )
    clock = FixedClock(datetime(2026, 12, 22, 12, 0, tzinfo=UTC))
    ids = SequentialIdFactory()

    f_neck = _syn_finding(
        fid="f-neck",
        enc_id="enc-mnm-eng",
        system="SNOMED-CT",
        code="161882006",
        display="Neck stiffness",
        assertion=Assertion.PRESENT,
        trust_tier=TrustTier.T1,
    )
    view = CaseView(
        encounter_id="enc-mnm-eng",
        patient_id="pat-mnm-eng",
        version=1,
        case=PatientCase(
            id="case-mnm-eng",
            encounter_id="enc-mnm-eng",
            patient_id="pat-mnm-eng",
            context=PatientContext(age_years=31, sex="F", setting="ED"),
            created_at=clock.now(),
        ),
        finding_nodes=[
            FindingNode(
                id="f-neck",
                encounter_id="enc-mnm-eng",
                finding=f_neck,
                traceability=_syn_trace(ing_id="ing-neck", clinically_approved=True),
            )
        ],
    )

    claims = [
        Claim(
            claim_id="c-men-sup",
            encounter_id="enc-mnm-eng",
            type=ClaimType.MNM_STATUS,
            finding_id="f-neck",
            hypothesis_id="mnm-meningitis",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        ),
        Claim(
            claim_id="c-men-ref",
            encounter_id="enc-mnm-eng",
            type=ClaimType.MNM_STATUS,
            hypothesis_id="mnm-meningitis",
            proposed_relation="refutes",
            proposed_by="proposer@0.1",
        ),
    ]

    ver_engine = EvidenceVerificationEngine(
        real_kb,
        mnm_rules=approved_rules,
        clock=clock,
        id_factory=ids,
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
    )
    ver_report = ver_engine.verify_case(view, claims=claims)
    verdicts_by_id = {v.claim_id: v for v in ver_report.claim_verdicts}
    assert verdicts_by_id["c-men-sup"].result == VerdictResult.SUPPORT
    assert verdicts_by_id["c-men-ref"].result == VerdictResult.REFUTE
    assert "c-men-ref" in ver_report.unsupported_claims

    verdict_schema = json.loads((project_root / "schemas" / "verdict.schema.json").read_text(encoding="utf-8"))
    for v in ver_report.claim_verdicts:
        jsonschema.validate(instance=v.to_schema_dict(), schema=verdict_schema)

    # Confirm MustNotMissSafetyEngine remains the main authoritative escalation gate
    safety_report = MustNotMissSafetyEngine(approved_rules, clock=clock).evaluate_case(
        view,
        verification_report=ver_report,
    )
    assert safety_report.any_escalation_required is True
    assert "mnm-meningitis" in safety_report.escalated_conditions
    assert safety_report.assessments["mnm-meningitis"].status == SafetyAssessmentStatus.ESCALATE_IMMEDIATELY
