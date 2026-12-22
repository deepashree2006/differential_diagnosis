"""Comprehensive synthetic tests for the MedAgents Orchestrator State Machine (P1-5)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.common.clock import FixedClock, SequentialIdFactory
from src.common.errors import SourceUnavailableError
from src.common.models import PatientContext
from src.common.types import EventType, FindingKind, TrustTier, ValidationStatus
from src.graph import GraphClient, SQLiteCaseGraphStore
from src.ingestion.config import IngestionConfig
from src.ingestion.pipeline import IngestionPipeline
from src.orchestrator import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    ClinicianReviewBundle,
    InvalidStateTransitionError,
    MedAgentsOrchestrator,
    OrchestratorRunStore,
    OrchestratorState,
    PatientInputPayload,
    validate_transition,
)
from src.reasoning import KnowledgeBase
from src.safety import MustNotMissRuleSet, SafetyAssessmentStatus
from src.verifiers import Claim, ClaimType, VerdictResult
from tests.reasoning.test_bayesian_engine import (
    _build_synthetic_fixture_kb,
    _syn_finding,
    _syn_trace,
)
from tests.safety.test_must_not_miss_safety_engine import _make_approved_synthetic_mnm_ruleset


def _make_orchestrator(
    tmp_path: Path,
    *,
    kb: KnowledgeBase,
    mnm_rules: MustNotMissRuleSet,
    project_root: Path,
    max_retries: int = 2,
    strict_checkpoint_1: bool = True,
    require_clinically_approved_kb: bool = True,
    require_clinically_approved_rules: bool = True,
    ingestion_pipeline: IngestionPipeline | None = None,
) -> tuple[MedAgentsOrchestrator, SQLiteCaseGraphStore, OrchestratorRunStore]:
    clock = FixedClock(datetime(2026, 12, 7, 10, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    graph_store = SQLiteCaseGraphStore(tmp_path / "case_graph.db")
    run_store = OrchestratorRunStore(tmp_path / "orchestrator_runs.db")
    pipe = ingestion_pipeline or IngestionPipeline(
        config=IngestionConfig(project_root=project_root),
        clock=clock,
        id_factory=ids,
        emit_logs=False,
    )
    orch = MedAgentsOrchestrator(
        kb=kb,
        mnm_rules=mnm_rules,
        graph_store=graph_store,
        run_store=run_store,
        ingestion_pipeline=pipe,
        clock=clock,
        id_factory=ids,
        max_retries=max_retries,
        strict_checkpoint_1=strict_checkpoint_1,
        require_clinically_approved_kb=require_clinically_approved_kb,
        require_clinically_approved_rules=require_clinically_approved_rules,
    )
    return orch, graph_store, run_store


def _write_valid_dengue_csvs(tmp_path: Path, *, sbp: float = 116.0, dbp: float = 74.0) -> list[Path]:
    vitals_csv = tmp_path / "vitals.csv"
    vitals_csv.write_text(
        "patient_id,encounter_id,temperature_c,pulse_bpm,systolic_bp_mmhg,diastolic_bp_mmhg,respiratory_rate_min,spo2_percent,measurement_date,source_id\n"
        f"P-ORCH-1,E-ORCH-1,39.2,102,{sbp},{dbp},18,98,2026-12-07T08:00:00Z,SRC-VIT-ORCH\n",
        encoding="utf-8",
    )
    symptoms_csv = tmp_path / "symptoms_normalized.csv"
    symptoms_csv.write_text(
        "patient_id,encounter_id,concept,concept_code,snomed_concept_id,snomed_display_name,mapping_status,assertion,temporality,duration_days,certainty,source_id,normalized_by\n"
        "P-ORCH-1,E-ORCH-1,Retro-orbital pain,SYM-0014,404684003,Retro-orbital pain,VERIFIED,present,current,3,certain,SRC-SYM-ORCH,rule_v1\n",
        encoding="utf-8",
    )
    return [vitals_csv, symptoms_csv]


def test_successful_end_to_end_workflow_and_checkpoint1_pause_resume(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
    )
    try:
        csvs = _write_valid_dengue_csvs(tmp_path)
        payload = PatientInputPayload(
            encounter_id="E-ORCH-1",
            patient_id="P-ORCH-1",
            context=PatientContext(age_years=31, sex="F", setting="OPD", region="karnataka"),
            csv_files=csvs,
            condition_identifiers=["cond-syn-dengue", "cond-syn-malaria"],
            illness_day=3,
            pause_for_checkpoint_1_confirmation=True,
        )

        paused_run = orch.run_to_completion(payload)
        assert paused_run.state == OrchestratorState.CONFIRM_PAUSE
        assert paused_run.paused_reason == "checkpoint_1"
        assert paused_run.checkpoint_report is not None
        assert paused_run.checkpoint_report.passed is True

        # Calling step() while paused does not bypass CONFIRM_PAUSE
        still_paused = orch.step(paused_run, payload)
        assert still_paused.state == OrchestratorState.CONFIRM_PAUSE

        completed = orch.resume_after_checkpoint_1(
            paused_run,
            payload,
            confirm_after_graph=True,
            clinician_id="dr-test-1",
        )
        assert completed.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        assert completed.clinician_bundle is not None
        bundle: ClinicianReviewBundle = completed.clinician_bundle
        assert bundle.clinician_review_required is True
        assert bundle.is_autonomous_diagnosis is False
        assert bundle.is_final_diagnostic_verdict is False
        assert bundle.total_findings_in_graph >= 7
        assert bundle.escalation_alerts == []
        assert bundle.bayesian_results is not None
        assert "cond-syn-dengue" in bundle.bayesian_results.scored_conditions

        reloaded = run_store.load(completed.run_id)
        assert reloaded is not None
        assert reloaded.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        assert [e.to_state for e in reloaded.audit_trail] == [
            OrchestratorState.INGEST_AND_CHECKPOINT_1,
            OrchestratorState.CONFIRM_PAUSE,
            OrchestratorState.UPDATE_GRAPH,
            OrchestratorState.VERIFY,
            OrchestratorState.SCORE,
            OrchestratorState.SAFETY_CHECK,
            OrchestratorState.PREPARE_OUTPUT,
            OrchestratorState.AWAITING_CLINICIAN_REVIEW,
        ]
    finally:
        graph_store.close()
        run_store.close()


def test_rejected_ingestion_blocks_graph_and_terminates_in_rejected(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
    )
    try:
        bad_patients_csv = tmp_path / "patients.csv"
        bad_patients_csv.write_text(
            "patient_id,synthetic_name,age_years,sex,synthetic_record,dataset_version\n"
            "P-MINOR,Synth Minor,12,M,true,1.0\n",
            encoding="utf-8",
        )
        payload = PatientInputPayload(
            encounter_id="E-ORCH-REJ",
            patient_id="P-MINOR",
            csv_files=[bad_patients_csv],
        )
        run = orch.run_to_completion(payload)
        assert run.state == OrchestratorState.REJECTED
        assert run.checkpoint_report is not None
        assert run.checkpoint_report.passed is False
        assert run.passed_records == []
        assert not graph_store.case_exists("E-ORCH-REJ")
        assert run.audit_trail[-1].status == "BLOCKED"
        assert run.audit_trail[-1].to_state == OrchestratorState.REJECTED
    finally:
        graph_store.close()
        run_store.close()


def test_missing_clinical_evidence_at_intake_and_after_graph_update(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
    )
    try:
        # 1. Missing sources at INTAKE -> FAILED
        no_src_payload = PatientInputPayload(
            encounter_id="E-NOSRC",
            patient_id="P-NOSRC",
        )
        run_fail = orch.run_to_completion(no_src_payload)
        assert run_fail.state == OrchestratorState.FAILED
        assert "No patient input data sources" in (run_fail.error_message or "")

        # 2. Only patient demographic record (0 clinical findings) -> INSUFFICIENT_EVIDENCE
        patients_csv = tmp_path / "patients.csv"
        patients_csv.write_text(
            "patient_id,synthetic_name,age_years,sex,synthetic_record,dataset_version\n"
            "P-ADULT-ONLY,Synth Adult,34,M,true,1.0\n",
            encoding="utf-8",
        )
        no_findings_payload = PatientInputPayload(
            encounter_id="E-NOFIND",
            patient_id="P-ADULT-ONLY",
            csv_files=[patients_csv],
        )
        run_insuff = orch.run_to_completion(no_findings_payload)
        assert run_insuff.state == OrchestratorState.INSUFFICIENT_EVIDENCE
        assert "No clinical findings available" in (run_insuff.error_message or "")
    finally:
        graph_store.close()
        run_store.close()


def test_verifier_rejection_and_unverified_evidence_cannot_influence_reasoning(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
    )
    try:
        # Pre-populate Case Graph with an unverified T6 finding that has a high-LR concept
        ing = GraphClient(
            "ingestion",
            "0.1.0",
            "E-ORCH-VER",
            graph_store,
            clock=orch.clock,
            id_factory=orch.id_factory,
        )
        ing.create_case("P-ORCH-VER", context=PatientContext(age_years=29, sex="M", setting="OPD"))
        ing.add_finding(
            _syn_finding(
                fid="f-t6-retro",
                enc_id="E-ORCH-VER",
                system="SNOMED-CT",
                code="404684003",
                display="Retro-orbital pain",
                trust_tier=TrustTier.T6,
            ),
            _syn_trace(ing_id="ing-t6", clinically_approved=False),
        )

        # Also provide a valid temperature vital via CSV so Checkpoint 1 passes
        vitals_csv = tmp_path / "vitals.csv"
        vitals_csv.write_text(
            "patient_id,encounter_id,temperature_c,pulse_bpm,systolic_bp_mmhg,diastolic_bp_mmhg,respiratory_rate_min,spo2_percent,measurement_date,source_id\n"
            "P-ORCH-VER,E-ORCH-VER,38.9,96,118,76,18,98,2026-12-07T08:00:00Z,SRC-VIT-VER\n",
            encoding="utf-8",
        )
        claims = [
            Claim(
                claim_id="c-t6-retro",
                encounter_id="E-ORCH-VER",
                type=ClaimType.FINDING_DISEASE_LINK,
                finding_id="f-t6-retro",
                hypothesis_id="cond-syn-dengue",
                proposed_relation="supports",
                proposed_by="proposer@0.1",
            )
        ]
        payload = PatientInputPayload(
            encounter_id="E-ORCH-VER",
            patient_id="P-ORCH-VER",
            csv_files=[vitals_csv],
            claims=claims,
            condition_identifiers=["cond-syn-dengue"],
        )

        run = orch.run_to_completion(payload)
        assert run.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        assert run.verification_report is not None
        assert "f-t6-retro" in run.verification_report.unverified_finding_ids
        verdicts = {v.claim_id: v for v in run.verification_report.claim_verdicts}
        assert verdicts["c-t6-retro"].result == VerdictResult.UNVERIFIABLE

        # Bayesian reasoning MUST NOT apply the T6 finding
        assert run.bayesian_results is not None
        dengue_res = run.bayesian_results.results["cond-syn-dengue"]
        assert all(ev.finding_id != "f-t6-retro" for ev in dengue_res.evidence_used)
        assert any(ex.finding_id == "f-t6-retro" for ex in dengue_res.excluded_evidence)

        assert run.clinician_bundle is not None
        assert run.clinician_bundle.contains_unapproved_evidence is True
        assert run.clinician_bundle.unconfirmed_or_missing_count >= 1
    finally:
        graph_store.close()
        run_store.close()


def test_real_unapproved_kb_returns_insufficient_evidence_without_invention(
    tmp_path: Path, project_root: Path
) -> None:
    real_kb = KnowledgeBase.load(
        project_root / "kb",
        schema_path=project_root / "schemas" / "likelihood-ratio.schema.json",
    )
    real_mnm = MustNotMissRuleSet.load(project_root / "kb" / "must_not_miss" / "acute_fever.yaml")
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=real_kb,
        mnm_rules=real_mnm,
        project_root=project_root,
        require_clinically_approved_kb=True,
        require_clinically_approved_rules=True,
    )
    try:
        csvs = _write_valid_dengue_csvs(tmp_path)
        payload = PatientInputPayload(
            encounter_id="E-ORCH-1",
            patient_id="P-ORCH-1",
            csv_files=csvs,
            condition_identifiers=["cond-dengue", "cond-malaria"],
        )
        run = orch.run_to_completion(payload)
        assert run.state == OrchestratorState.INSUFFICIENT_EVIDENCE
        assert run.bayesian_results is not None
        assert run.bayesian_results.scored_conditions == []
        assert set(run.bayesian_results.insufficient_evidence_conditions) == {
            "cond-dengue",
            "cond-malaria",
        }
        assert run.safety_report is not None
        assert run.safety_report.any_escalation_required is False
        assert run.safety_report.unresolved_unapproved_conditions != []
        assert run.clinician_bundle is not None
        assert run.clinician_bundle.terminal_state == OrchestratorState.INSUFFICIENT_EVIDENCE
        assert run.clinician_bundle.contains_unapproved_evidence is True
    finally:
        graph_store.close()
        run_store.close()


def test_must_not_miss_escalation_and_non_suppression_by_high_bayesian_posterior(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
    )
    try:
        # Pre-seed a confirmed LAB-NS1 finding (LR+=20.0) so Dengue has >0.80 posterior,
        # while SBP=82 in CSV still triggers MNM-SEPSIS-SBP.
        ing = GraphClient(
            "ingestion",
            "0.1.0",
            "E-ORCH-1",
            graph_store,
            clock=orch.clock,
            id_factory=orch.id_factory,
        )
        ing.create_case("P-ORCH-1", context=PatientContext(age_years=31, sex="F", setting="OPD"))
        ing.add_finding(
            _syn_finding(
                fid="f-ns1-high",
                enc_id="E-ORCH-1",
                system="LOCAL",
                code="LAB-NS1",
                display="Dengue NS1",
                trust_tier=TrustTier.T1,
            ),
            _syn_trace(ing_id="ing-ns1-high", clinically_approved=True),
        )

        # SBP=82 triggers MNM-SEPSIS-SBP even though NS1 + Retro-orbital pain give Dengue >0.80 posterior
        csvs = _write_valid_dengue_csvs(tmp_path, sbp=82.0, dbp=54.0)
        payload = PatientInputPayload(
            encounter_id="E-ORCH-1",
            patient_id="P-ORCH-1",
            csv_files=csvs,
            condition_identifiers=["cond-syn-dengue", "cond-syn-malaria"],
            illness_day=3,
        )
        run = orch.run_to_completion(payload)
        assert run.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW

        # Verify ESCALATE state was explicitly traversed in audit trail
        states_visited = [e.to_state for e in run.audit_trail]
        assert OrchestratorState.ESCALATE in states_visited

        # High posterior (>0.80) for Dengue must NOT suppress Sepsis safety escalation
        assert run.bayesian_results is not None
        dengue_posterior = run.bayesian_results.results["cond-syn-dengue"].posterior_probability
        assert dengue_posterior is not None and dengue_posterior > 0.80

        assert run.safety_report is not None
        assert run.safety_report.any_escalation_required is True
        assert "mnm-sepsis" in run.safety_report.escalated_conditions
        sepsis_ass = run.safety_report.assessments["mnm-sepsis"]
        assert sepsis_ass.status == SafetyAssessmentStatus.ESCALATE_IMMEDIATELY
        assert sepsis_ass.suppressed_by_bayesian_ranking is False

        assert run.clinician_bundle is not None
        assert any("Sepsis" in alert for alert in run.clinician_bundle.escalation_alerts)
        assert run.clinician_bundle.clinician_review_required is True
        assert run.clinician_bundle.is_autonomous_diagnosis is False
    finally:
        graph_store.close()
        run_store.close()


def test_state_transition_validation_and_unauthorized_transition_prevention(
    tmp_path: Path, project_root: Path
) -> None:
    # 1. Valid transitions succeed
    for src_state, targets in ALLOWED_TRANSITIONS.items():
        for dst_state in targets:
            validate_transition(src_state, dst_state)

    # 2. Unauthorized Checkpoint 1 bypasses raise InvalidStateTransitionError
    for illegal_dst in (
        OrchestratorState.UPDATE_GRAPH,
        OrchestratorState.VERIFY,
        OrchestratorState.SCORE,
        OrchestratorState.SAFETY_CHECK,
        OrchestratorState.AWAITING_CLINICIAN_REVIEW,
    ):
        with pytest.raises(InvalidStateTransitionError):
            validate_transition(OrchestratorState.INTAKE, illegal_dst)

    with pytest.raises(InvalidStateTransitionError):
        validate_transition(OrchestratorState.INGEST_AND_CHECKPOINT_1, OrchestratorState.SCORE)

    # 3. Terminal states cannot transition anywhere
    for term_state in TERMINAL_STATES:
        for dst in OrchestratorState:
            with pytest.raises(InvalidStateTransitionError):
                validate_transition(term_state, dst)

    # 4. Orchestrator.transition() enforces validate_transition
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path, kb=kb, mnm_rules=mnm_rules, project_root=project_root
    )
    try:
        run = orch.start_run(PatientInputPayload(encounter_id="E-AUTH", patient_id="P-AUTH"))
        with pytest.raises(InvalidStateTransitionError):
            orch.transition(
                run,
                OrchestratorState.SCORE,
                action="illegal_bypass",
                details="Attempted to bypass Checkpoint 1",
            )
    finally:
        graph_store.close()
        run_store.close()


class _FlakyIngestionPipeline(IngestionPipeline):
    """Test double raising SourceUnavailableError a configurable number of times."""

    def __init__(self, fail_times: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.fail_times = fail_times
        self.calls = 0

    def run_csv_file(self, path: Path, *, fail_on_rejected: bool = False):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise SourceUnavailableError(f"Transient I/O error #{self.calls}")
        return super().run_csv_file(path, fail_on_rejected=fail_on_rejected)


def test_retry_recovery_and_failure_handling_on_exhausted_retries(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    clock = FixedClock(datetime(2026, 12, 7, 10, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    csvs = _write_valid_dengue_csvs(tmp_path)

    # Case A: Fails once, succeeds on retry 2 (within max_retries=2)
    flaky_ok = _FlakyIngestionPipeline(
        fail_times=1,
        config=IngestionConfig(project_root=project_root),
        clock=clock,
        id_factory=ids,
        emit_logs=False,
    )
    orch_ok, gs1, rs1 = _make_orchestrator(
        tmp_path / "ok",
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
        max_retries=2,
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
        ingestion_pipeline=flaky_ok,
    )
    try:
        run_ok = orch_ok.run_to_completion(
            PatientInputPayload(
                encounter_id="E-ORCH-1",
                patient_id="P-ORCH-1",
                csv_files=csvs,
                condition_identifiers=["cond-syn-dengue"],
            )
        )
        assert run_ok.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        assert run_ok.attempt_counts[OrchestratorState.INGEST_AND_CHECKPOINT_1.value] == 2
        retry_events = [e for e in run_ok.audit_trail if e.status == "RETRY"]
        assert len(retry_events) == 1
        assert retry_events[0].attempt == 1
    finally:
        gs1.close()
        rs1.close()

    # Case B: Fails 5 times (> max_retries=2) -> FAILED terminal state
    flaky_fail = _FlakyIngestionPipeline(
        fail_times=5,
        config=IngestionConfig(project_root=project_root),
        clock=clock,
        id_factory=ids,
        emit_logs=False,
    )
    orch_fail, gs2, rs2 = _make_orchestrator(
        tmp_path / "fail",
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
        max_retries=2,
        ingestion_pipeline=flaky_fail,
    )
    try:
        run_fail = orch_fail.run_to_completion(
            PatientInputPayload(
                encounter_id="E-ORCH-1",
                patient_id="P-ORCH-1",
                csv_files=csvs,
            )
        )
        assert run_fail.state == OrchestratorState.FAILED
        assert run_fail.attempt_counts[OrchestratorState.INGEST_AND_CHECKPOINT_1.value] == 3
        assert "Ingestion failed after retries" in (run_fail.error_message or "")
        assert run_fail.audit_trail[-1].status == "FAILED"
        assert run_fail.audit_trail[-1].to_state == OrchestratorState.FAILED
    finally:
        gs2.close()
        rs2.close()


def test_audit_and_provenance_preservation_end_to_end(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
    )
    try:
        csvs = _write_valid_dengue_csvs(tmp_path)
        run = orch.run_to_completion(
            PatientInputPayload(
                encounter_id="E-ORCH-1",
                patient_id="P-ORCH-1",
                csv_files=csvs,
                condition_identifiers=["cond-syn-dengue"],
            )
        )
        assert run.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        assert len(run.audit_trail) >= 6
        for ev in run.audit_trail:
            assert ev.run_id == run.run_id
            assert ev.encounter_id == "E-ORCH-1"
            assert "orchestrator" in ev.versions
            assert "kb" in ev.versions
            assert "safety" in ev.versions

        view = graph_store.load_view("E-ORCH-1")
        assert len(view.finding_nodes) >= 7
        for fn in view.finding_nodes:
            assert fn.finding.provenance.source_id in {"SRC-VIT-ORCH", "SRC-SYM-ORCH"}
            assert fn.traceability.validation_status in {
                ValidationStatus.ACCEPTED,
                ValidationStatus.ACCEPTED_WITH_WARNINGS,
            }
    finally:
        graph_store.close()
        run_store.close()


def test_auto_claim_and_verdict_linkage_with_empty_payload_claims(
    tmp_path: Path, project_root: Path
) -> None:
    """Normal patient inputs with empty payload.claims auto-generate Claim/Verdict trails."""
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    orch, graph_store, run_store = _make_orchestrator(
        tmp_path,
        kb=kb,
        mnm_rules=mnm_rules,
        project_root=project_root,
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
    )
    try:
        ing = GraphClient(
            "ingestion",
            "0.1.0",
            "E-AUTO-1",
            graph_store,
            clock=orch.clock,
            id_factory=orch.id_factory,
        )
        ing.create_case("P-AUTO-1", context=PatientContext(age_years=30, sex="F", setting="OPD"))
        # Confirmed KB-matched findings: Retro-orbital pain (SNOMED 404684003) + Platelets (LOINC 777-3)
        ing.add_finding(
            _syn_finding(
                fid="f-retro-auto",
                enc_id="E-AUTO-1",
                system="SNOMED-CT",
                code="404684003",
                display="Retro-orbital pain",
                trust_tier=TrustTier.T1,
            ),
            _syn_trace(ing_id="ing-auto-1", clinically_approved=True),
        )
        ing.add_finding(
            _syn_finding(
                fid="f-plt-auto",
                enc_id="E-AUTO-1",
                system="LOINC",
                code="777-3",
                display="Platelets",
                kind=FindingKind.LAB,
                trust_tier=TrustTier.T2,
            ),
            _syn_trace(ing_id="ing-auto-2", clinically_approved=True),
        )
        # Unconfirmed T6 finding must NOT generate claims or influence Bayesian scoring
        ing.add_finding(
            _syn_finding(
                fid="f-ns1-t6-auto",
                enc_id="E-AUTO-1",
                system="LOCAL",
                code="LAB-NS1",
                display="Dengue NS1",
                kind=FindingKind.LAB,
                trust_tier=TrustTier.T6,
            ),
            _syn_trace(ing_id="ing-auto-3", clinically_approved=False),
        )

        csvs = _write_valid_dengue_csvs(tmp_path)
        payload = PatientInputPayload(
            encounter_id="E-AUTO-1",
            patient_id="P-AUTO-1",
            csv_files=[csvs[0]],  # vitals only; claims deliberately empty
            claims=[],
            condition_identifiers=["cond-syn-dengue", "cond-syn-malaria"],
            persist_graph_artifacts=True,
        )
        run = orch.run_to_completion(payload)
        assert run.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        assert run.verification_report is not None

        view = graph_store.load_view("E-AUTO-1")
        # Exactly 2 deterministic FINDING_DISEASE_LINK claims for the 2 verified KB findings
        assert len(view.claims) == 2
        assert {(c.finding_id, c.hypothesis_id) for c in view.claims} == {
            ("f-plt-auto", "cond-syn-dengue"),
            ("f-retro-auto", "cond-syn-dengue"),
        }
        assert all(c.finding_id != "f-ns1-t6-auto" for c in view.claims)
        assert len(view.verdicts) == 2
        for cl in view.claims:
            vd = view.verdict_for(cl.claim_id)
            assert vd is not None
            assert vd.result == VerdictResult.SUPPORT
            assert vd.deterministic is True

        # Hypothesis.lr_trail & HYPOTHESIS_RESCORED.because must cite the persisted SUPPORT verdicts
        dengue_hyp = next(h for h in view.hypotheses if h.id == "cond-syn-dengue")
        assert dengue_hyp.p_raw is not None and dengue_hyp.p_raw > 0.20
        assert len(dengue_hyp.lr_trail) == 2
        verdict_ids = {v.verdict_id for v in view.verdicts}
        assert all(entry.verdict_id in verdict_ids for entry in dengue_hyp.lr_trail)

        rescored_events = [
            e
            for e in graph_store.load_events("E-AUTO-1")
            if e.type == EventType.HYPOTHESIS_RESCORED and e.target_id == "cond-syn-dengue"
        ]
        assert len(rescored_events) == 1
        because = rescored_events[0].payload.get("because", [])
        assert set(because) == verdict_ids

        # Calling _build_kb_claims again with existing CaseView claims produces zero duplicates
        assert orch._build_kb_claims(view, payload) == []

        # Also test no-duplicate behavior when one claim is manually supplied in payload.claims
        manual_claim = Claim(
            claim_id="cl-manual-retro",
            encounter_id="E-AUTO-2",
            type=ClaimType.FINDING_DISEASE_LINK,
            finding_id="f-retro-auto-2",
            hypothesis_id="cond-syn-dengue",
            proposed_relation="supports",
            proposed_by="proposer@0.1",
        )
        ing2 = GraphClient(
            "ingestion",
            "0.1.0",
            "E-AUTO-2",
            graph_store,
            clock=orch.clock,
            id_factory=orch.id_factory,
        )
        ing2.create_case("P-AUTO-2", context=PatientContext(age_years=30, sex="F", setting="OPD"))
        ing2.add_finding(
            _syn_finding(
                fid="f-retro-auto-2",
                enc_id="E-AUTO-2",
                system="SNOMED-CT",
                code="404684003",
                display="Retro-orbital pain",
                trust_tier=TrustTier.T1,
            ),
            _syn_trace(ing_id="ing-auto-4", clinically_approved=True),
        )
        ing2.add_finding(
            _syn_finding(
                fid="f-plt-auto-2",
                enc_id="E-AUTO-2",
                system="LOINC",
                code="777-3",
                display="Platelets",
                kind=FindingKind.LAB,
                trust_tier=TrustTier.T2,
            ),
            _syn_trace(ing_id="ing-auto-5", clinically_approved=True),
        )
        run2 = orch.run_to_completion(
            PatientInputPayload(
                encounter_id="E-AUTO-2",
                patient_id="P-AUTO-2",
                csv_files=[csvs[0]],
                claims=[manual_claim],
                condition_identifiers=["cond-syn-dengue"],
                persist_graph_artifacts=True,
            )
        )
        assert run2.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        view2 = graph_store.load_view("E-AUTO-2")
        assert len(view2.claims) == 2
        assert any(c.claim_id == "cl-manual-retro" for c in view2.claims)
        assert sum(1 for c in view2.claims if c.finding_id == "f-retro-auto-2") == 1
    finally:
        graph_store.close()
        run_store.close()
