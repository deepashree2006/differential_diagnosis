"""Deterministic orchestration and Case Graph event-log replay regression tests (Task 5)."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.common.clock import FixedClock, SequentialIdFactory, UuidIdFactory
from src.common.models import CaseView, PatientContext
from src.common.types import FindingKind, TrustTier
from src.graph import (
    GraphClient,
    SQLiteCaseGraphStore,
)
from src.graph.store import reconstruct_view_from_events
from src.ingestion.config import IngestionConfig
from src.ingestion.pipeline import IngestionPipeline
from src.orchestrator import (
    MedAgentsOrchestrator,
    OrchestratorRun,
    OrchestratorRunStore,
    OrchestratorState,
    PatientInputPayload,
)
from tests.reasoning.test_bayesian_engine import (
    _build_synthetic_fixture_kb,
    _syn_finding,
    _syn_trace,
)
from tests.safety.test_must_not_miss_safety_engine import _make_approved_synthetic_mnm_ruleset


def _setup_case_inputs(
    tmp_path: Path,
    *,
    tag: str,
    clock,
    ids,
    graph_store: SQLiteCaseGraphStore,
    include_mnm_red_flag: bool = True,
) -> tuple[PatientInputPayload, Path]:
    """Create identical patient CSV + trusted Case Graph findings for reproducible runs."""
    case_dir = tmp_path / tag
    case_dir.mkdir(parents=True, exist_ok=True)

    sbp = 82 if include_mnm_red_flag else 118
    vitals_csv = case_dir / "vitals.csv"
    vitals_csv.write_text(
        "patient_id,encounter_id,temperature_c,pulse_bpm,systolic_bp_mmhg,diastolic_bp_mmhg,"
        "respiratory_rate_min,spo2_percent,measurement_date,source_id\n"
        f"P-DET-1,E-DET-1,39.2,110,{sbp},58,24,96,2026-12-22T09:00:00Z,SRC-VIT-DET\n",
        encoding="utf-8",
    )
    symptoms_csv = case_dir / "symptoms_normalized.csv"
    symptoms_csv.write_text(
        "patient_id,encounter_id,concept,concept_code,snomed_concept_id,snomed_display_name,"
        "mapping_status,assertion,temporality,duration_days,certainty,source_id,normalized_by\n"
        "P-DET-1,E-DET-1,Retro-orbital pain,SYM-0014,404684003,Retro-orbital pain,"
        "VERIFIED,present,current,3,certain,SRC-SYM-DET,rule_v1\n",
        encoding="utf-8",
    )

    ing = GraphClient("ingestion", "0.1.0", "E-DET-1", graph_store, clock=clock, id_factory=ids)
    ing.create_case("P-DET-1", context=PatientContext(age_years=34, sex="F", setting="ED"))
    ing.add_finding(
        _syn_finding(
            fid="f-det-plt",
            enc_id="E-DET-1",
            system="LOINC",
            code="777-3",
            display="Platelets",
            kind=FindingKind.LAB,
            trust_tier=TrustTier.T2,
        ),
        _syn_trace(ing_id="ing-det-plt", clinically_approved=True),
    )
    ing.add_finding(
        _syn_finding(
            fid="f-det-wbc",
            enc_id="E-DET-1",
            system="LOINC",
            code="6690-2",
            display="WBC",
            kind=FindingKind.LAB,
            trust_tier=TrustTier.T2,
        ),
        _syn_trace(ing_id="ing-det-wbc", clinically_approved=True),
    )

    payload = PatientInputPayload(
        encounter_id="E-DET-1",
        patient_id="P-DET-1",
        context=PatientContext(age_years=34, sex="F", setting="ED"),
        csv_files=[vitals_csv, symptoms_csv],
        claims=[],  # Empty claims -> exercises auto Claim/Verdict linkage deterministically
        condition_identifiers=["cond-syn-dengue", "cond-syn-scrub", "cond-syn-lepto"],
        illness_day=3,
        pause_for_checkpoint_1_confirmation=True,
        persist_graph_artifacts=True,
    )
    return payload, case_dir


def _normalize_clinical_snapshot(
    run: OrchestratorRun,
    view: CaseView,
) -> dict[str, Any]:
    """Normalize only run-specific IDs and timestamps while keeping all clinical outputs exact."""
    finding_key_by_id: dict[str, tuple[str, str, str, str]] = {
        fn.id: (
            fn.finding.code.system,
            fn.finding.code.code,
            fn.finding.assertion.value,
            str(fn.finding.value),
        )
        for fn in view.finding_nodes
    }

    verdict_by_id = {v.verdict_id: v for v in view.verdicts}
    claim_by_id = {c.claim_id: c for c in view.claims}

    def _verdict_sig(vid: str) -> tuple[Any, ...]:
        vd = verdict_by_id[vid]
        cl = claim_by_id[vd.claim_id]
        fkey = finding_key_by_id.get(cl.finding_id or "")
        return (
            cl.type.value,
            fkey,
            cl.hypothesis_id,
            cl.proposed_relation,
            vd.result.value,
            vd.kb_entry,
            vd.rule_id,
            vd.deterministic,
            vd.verifier,
            vd.reason,
        )

    hypotheses_norm = [
        {
            "id": h.id,
            "name": h.name,
            "origin": h.origin,
            "must_not_miss": h.must_not_miss,
            "prior": h.prior,
            "p_raw": h.p_raw,
            "p_calibrated": h.p_calibrated,
            "band": h.band.value,
            "status": h.status.value,
            "lr_trail": [
                {
                    "finding_or_group": t.finding_or_group,
                    "lr": t.lr,
                    "kb_entry": t.kb_entry,
                    "verdict_sig": _verdict_sig(t.verdict_id),
                }
                for t in h.lr_trail
            ],
        }
        for h in sorted(view.hypotheses, key=lambda x: x.id)
    ]

    bayes = run.bayesian_results
    assert bayes is not None
    bayes_norm = {
        "scored_conditions": bayes.scored_conditions,
        "insufficient_evidence_conditions": bayes.insufficient_evidence_conditions,
        "results": {
            cid: {
                "status": cr.status.value,
                "prior_probability": cr.prior_probability,
                "posterior_probability": cr.posterior_probability,
                "posterior_odds": cr.posterior_odds,
                "steps": [
                    (
                        s.step_index,
                        s.lr_entry_id,
                        s.lr_raw,
                        s.lr_effective,
                        s.log_lr,
                        s.probability_before,
                        s.probability_after,
                    )
                    for s in cr.calculation_trace
                ],
            }
            for cid, cr in sorted(bayes.results.items())
        },
    }

    safety = run.safety_report
    assert safety is not None
    safety_norm = {
        "any_escalation_required": safety.any_escalation_required,
        "escalated_conditions": safety.escalated_conditions,
        "unresolved_unapproved_conditions": safety.unresolved_unapproved_conditions,
        "assessments": {
            cid: {
                "status": ass.status.value,
                "escalation_required": ass.escalation_required,
                "escalation_reasons": ass.escalation_reasons,
                "positive_rules": [(s.rule_id, s.observed_value) for s in ass.positive_red_flags],
                "missing_rules": [(m.rule_id, m.reason) for m in ass.missing_safety_items],
            }
            for cid, ass in sorted(safety.assessments.items())
        },
    }

    claims_norm = sorted(
        (
            c.type.value,
            finding_key_by_id.get(c.finding_id or ""),
            c.hypothesis_id,
            c.proposed_relation,
            c.proposed_by,
        )
        for c in view.claims
    )
    verdicts_norm = sorted(
        _verdict_sig(v.verdict_id)
        for v in view.verdicts
    )
    audit_norm = [
        (ev.from_state.value, ev.to_state.value, ev.attempt, ev.action, ev.status, ev.details)
        for ev in run.audit_trail
    ]
    return {
        "terminal_state": run.state.value,
        "hypotheses": hypotheses_norm,
        "bayesian": bayes_norm,
        "safety": safety_norm,
        "claims": claims_norm,
        "verdicts": verdicts_norm,
        "audit_trail": audit_norm,
    }


def _run_orchestrator_once(
    tmp_path: Path,
    project_root: Path,
    *,
    tag: str,
    clock,
    ids,
) -> tuple[OrchestratorRun, CaseView, SQLiteCaseGraphStore, list]:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    graph_store = SQLiteCaseGraphStore(":memory:")
    run_store = OrchestratorRunStore(":memory:")
    try:
        orch = MedAgentsOrchestrator(
            kb=kb,
            mnm_rules=mnm_rules,
            graph_store=graph_store,
            run_store=run_store,
            ingestion_pipeline=IngestionPipeline(
                config=IngestionConfig(project_root=project_root),
                clock=clock,
                id_factory=ids,
                emit_logs=False,
            ),
            clock=clock,
            id_factory=ids,
            strict_checkpoint_1=True,
            require_clinically_approved_kb=False,
            require_clinically_approved_rules=True,
        )
        payload, _ = _setup_case_inputs(
            tmp_path,
            tag=tag,
            clock=clock,
            ids=ids,
            graph_store=graph_store,
            include_mnm_red_flag=True,
        )
        paused = orch.run_to_completion(payload)
        assert paused.state == OrchestratorState.CONFIRM_PAUSE
        completed = orch.resume_after_checkpoint_1(
            paused,
            payload,
            confirm_after_graph=True,
            clinician_id="dr-determinism-1",
        )
        assert completed.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        view = graph_store.load_view("E-DET-1")
        events = graph_store.load_events("E-DET-1")
        replayed = graph_store.reconstruct_view("E-DET-1")
        assert replayed == view
        return completed, view, graph_store, events
    finally:
        run_store.close()


def test_orchestrator_twice_identical_inputs_bit_for_bit_and_event_replay(
    tmp_path: Path, project_root: Path
) -> None:
    """Identical initial clock + ID stream produces bit-for-bit identical runs, graphs, and replays."""
    fixed_dt = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    run_a, view_a, store_a, events_a = _run_orchestrator_once(
        tmp_path,
        project_root,
        tag="shared_inputs",
        clock=FixedClock(fixed_dt),
        ids=SequentialIdFactory(),
    )
    run_b, view_b, store_b, events_b = _run_orchestrator_once(
        tmp_path,
        project_root,
        tag="shared_inputs",
        clock=FixedClock(fixed_dt),
        ids=SequentialIdFactory(),
    )
    try:
        # 1. Exact run/audit/clinical output parity without stripping any metadata
        assert run_a.state == run_b.state
        assert run_a.bayesian_results == run_b.bayesian_results
        assert run_a.safety_report == run_b.safety_report
        assert run_a.verification_report == run_b.verification_report
        assert run_a.audit_trail == run_b.audit_trail
        assert run_a.clinician_bundle == run_b.clinician_bundle

        # 2. Exact Case Graph parity (hypotheses, p_raw, lr_trail, claims, verdicts)
        assert view_a == view_b
        assert events_a == events_b

        dengue_a = next(h for h in view_a.hypotheses if h.id == "cond-syn-dengue")
        assert dengue_a.p_raw is not None and dengue_a.p_raw > 0.20
        assert len(dengue_a.lr_trail) >= 2
        assert run_a.safety_report is not None
        assert "mnm-sepsis" in run_a.safety_report.escalated_conditions

        # 3. Repeated event-log replay produces exact same state without duplicating anything
        replay_1 = reconstruct_view_from_events("E-DET-1", events_a)
        replay_2 = reconstruct_view_from_events("E-DET-1", events_a)
        assert replay_1 == view_a
        assert replay_2 == replay_1
        assert len(replay_2.claims) == len(view_a.claims)
        assert len(replay_2.verdicts) == len(view_a.verdicts)
        assert len(replay_2.hypotheses) == len(view_a.hypotheses)
    finally:
        store_a.close()
        store_b.close()


def test_orchestrator_deterministic_across_distinct_clocks_and_uuid_factories(
    tmp_path: Path, project_root: Path
) -> None:
    """Clinical outputs stay identical even when clocks and random UUIDs differ across runs."""
    run_1, view_1, store_1, _ = _run_orchestrator_once(
        tmp_path,
        project_root,
        tag="shared_uuid_inputs",
        clock=FixedClock(datetime(2026, 12, 22, 9, 0, tzinfo=UTC)),
        ids=UuidIdFactory(),
    )
    run_2, view_2, store_2, _ = _run_orchestrator_once(
        tmp_path,
        project_root,
        tag="shared_uuid_inputs",
        clock=FixedClock(datetime(2026, 12, 22, 16, 45, tzinfo=UTC)),
        ids=UuidIdFactory(),
    )
    try:
        # Run IDs & timestamps legitimately differ across runs
        assert run_1.run_id != run_2.run_id
        assert run_1.started_at != run_2.started_at

        # All clinical results (p_raw, lr_trail, safety reports, claims, verdicts, audit steps) match 1:1
        norm_1 = _normalize_clinical_snapshot(run_1, view_1)
        norm_2 = _normalize_clinical_snapshot(run_2, view_2)
        assert norm_1 == norm_2
    finally:
        store_1.close()
        store_2.close()


def test_reverification_does_not_duplicate_claims_verdicts_or_events(
    tmp_path: Path, project_root: Path
) -> None:
    """Re-running verification on an already-verified encounter creates zero duplicate claims/verdicts."""
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    graph_store = SQLiteCaseGraphStore(":memory:")
    run_store = OrchestratorRunStore(":memory:")
    clock = FixedClock(datetime(2026, 12, 22, 13, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    try:
        orch = MedAgentsOrchestrator(
            kb=kb,
            mnm_rules=mnm_rules,
            graph_store=graph_store,
            run_store=run_store,
            ingestion_pipeline=IngestionPipeline(
                config=IngestionConfig(project_root=project_root),
                clock=clock,
                id_factory=ids,
                emit_logs=False,
            ),
            clock=clock,
            id_factory=ids,
            require_clinically_approved_kb=False,
            require_clinically_approved_rules=True,
        )
        payload, _ = _setup_case_inputs(
            tmp_path,
            tag="no_dup_replay",
            clock=clock,
            ids=ids,
            graph_store=graph_store,
            include_mnm_red_flag=False,
        )
        run = orch.run_to_completion(payload)
        run = orch.resume_after_checkpoint_1(
            run,
            payload,
            confirm_after_graph=True,
            clinician_id="dr-nodup",
        )
        view_before = graph_store.load_view("E-DET-1")
        events_before = graph_store.load_events("E-DET-1")

        # Re-invoke _step_verify against a cloned non-terminal VERIFY snapshot of the same encounter
        verify_rerun = run.model_copy(update={"state": OrchestratorState.VERIFY})
        orch._step_verify(verify_rerun, payload)

        view_after = graph_store.load_view("E-DET-1")
        events_after = graph_store.load_events("E-DET-1")
        assert len(view_after.claims) == len(view_before.claims)
        assert len(view_after.verdicts) == len(view_before.verdicts)
        assert len(events_after) == len(events_before)
        assert reconstruct_view_from_events("E-DET-1", events_after) == view_after
    finally:
        graph_store.close()
        run_store.close()
