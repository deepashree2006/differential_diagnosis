"""Synthetic tests for Case Graph schema and persistence extensions (P0-2 / P1-2)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.common.clock import FixedClock, SequentialIdFactory
from src.common.errors import (
    DuplicateNodeError,
    InvalidGraphInputError,
    PermissionDenied,
    ReferentialIntegrityError,
    SchemaValidationError,
    StaleVersion,
)
from src.common.models import (
    Hypothesis,
    HypothesisCode,
    LRTrailEntry,
    PatientContext,
)
from src.common.types import (
    Band,
    EventType,
    HypothesisStatus,
    TrustTier,
)
from src.graph import GraphClient, GraphSchemaValidator, SQLiteCaseGraphStore
from src.ingestion.config import IngestionConfig
from src.ingestion.pipeline import IngestionPipeline
from src.orchestrator import (
    MedAgentsOrchestrator,
    OrchestratorRunStore,
    OrchestratorState,
    PatientInputPayload,
)
from src.verifiers import Claim, ClaimType, Verdict, VerdictResult
from tests.reasoning.test_bayesian_engine import (
    _build_synthetic_fixture_kb,
    _syn_finding,
    _syn_trace,
)
from tests.safety.test_must_not_miss_safety_engine import _make_approved_synthetic_mnm_ruleset


def _make_hypothesis(
    *,
    hid: str = "h-dengue",
    enc_id: str = "enc-ext-1",
    name: str = "Synthetic Dengue",
    must_not_miss: bool = False,
) -> Hypothesis:
    return Hypothesis(
        id=hid,
        encounter_id=enc_id,
        code=HypothesisCode(code="38362002", display=name),
        icd10="A90",
        name=name,
        origin=["KB"],
        must_not_miss=must_not_miss,
        prior=0.20,
        p_raw=0.20,
        p_calibrated=None,
        band=Band.UNSCORED,
        status=HypothesisStatus.ACTIVE,
        kb_version="kb-syn-0.1",
        round=0,
    )


def test_claim_schema_validation_accepts_valid_and_rejects_invalid() -> None:
    validator = GraphSchemaValidator()
    valid_claim = Claim(
        claim_id="cl-1",
        encounter_id="enc-ext-1",
        type=ClaimType.FINDING_DISEASE_LINK,
        finding_id="f-1",
        hypothesis_id="h-dengue",
        proposed_relation="supports",
        proposed_by="proposer@0.1.0",
        round=0,
    )
    validator.validate_claim(valid_claim)

    # Empty claim_id fails schemas/claim.schema.json minLength=1
    bad_claim = valid_claim.model_copy(update={"claim_id": ""})
    with pytest.raises(SchemaValidationError):
        validator.validate_claim(bad_claim)

    # Additional undocumented properties rejected by schema
    with pytest.raises(SchemaValidationError):
        validator._validate_instance(
            {**valid_claim.to_schema_dict(), "undocumented_field": 123},
            validator._claim_schema,
            "Claim",
        )


def test_hypothesis_claim_verdict_scores_status_and_event_reconstruction() -> None:
    clock = FixedClock(datetime(2026, 12, 8, 10, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    store = SQLiteCaseGraphStore(":memory:")
    try:
        ing = GraphClient("ingestion", "0.1.0", "enc-ext-1", store, clock=clock, id_factory=ids)
        kb_client = GraphClient("kb_lookup", "0.1.0", "enc-ext-1", store, clock=clock, id_factory=ids)
        proposer = GraphClient("proposer", "0.1.0", "enc-ext-1", store, clock=clock, id_factory=ids)
        verifier = GraphClient("verifiers", "0.1.0", "enc-ext-1", store, clock=clock, id_factory=ids)
        scorer = GraphClient("scorer", "0.1.0", "enc-ext-1", store, clock=clock, id_factory=ids)
        clinician = GraphClient("clinician", "0.1.0", "enc-ext-1", store, clock=clock, id_factory=ids)

        ing.create_case("pat-ext-1", context=PatientContext(age_years=34, sex="F", setting="OPD"))
        ing.add_finding(
            _syn_finding(
                fid="f-retro",
                enc_id="enc-ext-1",
                system="SNOMED-CT",
                code="404684003",
                display="Retro-orbital pain",
                trust_tier=TrustTier.T1,
            ),
            _syn_trace(ing_id="ing-1", clinically_approved=True),
        )

        hyp = _make_hypothesis(hid="h-dengue", enc_id="enc-ext-1")
        kb_client.add_hypothesis(hyp)

        # Duplicate hypothesis rejected
        with pytest.raises(DuplicateNodeError):
            kb_client.add_hypothesis(hyp)

        claim = Claim(
            claim_id="cl-retro",
            encounter_id="enc-ext-1",
            type=ClaimType.FINDING_DISEASE_LINK,
            finding_id="f-retro",
            hypothesis_id="h-dengue",
            proposed_relation="supports",
            proposed_by="proposer@0.1.0",
            round=0,
        )
        proposer.add_claim(claim)

        verdict = Verdict(
            verdict_id="vd-retro",
            claim_id="cl-retro",
            claim_type=ClaimType.FINDING_DISEASE_LINK,
            result=VerdictResult.SUPPORT,
            kb_entry="lr-syn-retro",
            deterministic=True,
            verifier="kb_link_checker@0.1.0",
            reason="Matched KB LR entry lr-syn-retro.",
        )
        verifier.add_verdict(verdict)

        # Score update with optimistic concurrency & verdict provenance
        expected_v = scorer.view().version
        scored = scorer.update_scores(
            "h-dengue",
            prior=0.20,
            p_raw=0.2727,
            p_calibrated=0.27,
            band=Band.MODERATE,
            lr_trail=[
                LRTrailEntry(
                    finding_or_group="Retro-orbital pain",
                    lr=1.5,
                    kb_entry="lr-syn-retro",
                    verdict_id="vd-retro",
                )
            ],
            because=["vd-retro"],
            expected_version=expected_v,
            kb_version="kb-syn-0.1",
            round_num=1,
        )
        assert scored.band == Band.MODERATE
        assert scored.p_calibrated == 0.27

        # Stale version rejected
        with pytest.raises(StaleVersion):
            scorer.update_scores(
                "h-dengue",
                prior=0.20,
                p_raw=0.30,
                p_calibrated=0.30,
                band=Band.MODERATE,
                lr_trail=[],
                because=[],
                expected_version=expected_v,
            )

        view_before_rule_out = scorer.view()
        assert view_before_rule_out.verdict_for("cl-retro") == verdict
        assert [h.id for h in view_before_rule_out.top_hypotheses(5)] == ["h-dengue"]

        # Status transition: active -> ruled_out
        ruled_out = clinician.set_hypothesis_status(
            "h-dengue",
            HypothesisStatus.RULED_OUT,
            "Negative dengue NS1 + PCR",
            ruled_out_by="test-ns1-neg",
        )
        assert ruled_out.status == HypothesisStatus.RULED_OUT
        assert ruled_out.ruled_out_by == "test-ns1-neg"

        # Unauthorized transition out of terminal status rejected
        with pytest.raises(InvalidGraphInputError):
            clinician.set_hypothesis_status(
                "h-dengue",
                HypothesisStatus.ACTIVE,
                "Attempt to reopen",
            )

        # Event-log reconstruction parity
        assert clinician.verify_parity() is True
        event_types = [e.type for e in clinician.events()]
        assert EventType.HYPOTHESIS_ADDED in event_types
        assert EventType.CLAIM_ADDED in event_types
        assert EventType.VERDICT_ADDED in event_types
        assert EventType.HYPOTHESIS_RESCORED in event_types
        assert EventType.HYPOTHESIS_STATUS_CHANGED in event_types
    finally:
        store.close()


def test_permission_restrictions_referential_integrity_and_rollback() -> None:
    clock = FixedClock(datetime(2026, 12, 8, 10, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    store = SQLiteCaseGraphStore(":memory:")
    try:
        ing = GraphClient("ingestion", "0.1.0", "enc-perm", store, clock=clock, id_factory=ids)
        proposer = GraphClient("proposer", "0.1.0", "enc-perm", store, clock=clock, id_factory=ids)
        verifier = GraphClient("verifiers", "0.1.0", "enc-perm", store, clock=clock, id_factory=ids)
        scorer = GraphClient("scorer", "0.1.0", "enc-perm", store, clock=clock, id_factory=ids)
        kb_client = GraphClient("kb_lookup", "0.1.0", "enc-perm", store, clock=clock, id_factory=ids)

        ing.create_case("pat-perm", context=PatientContext(age_years=30, sex="M", setting="OPD"))
        hyp = _make_hypothesis(hid="h-perm", enc_id="enc-perm")
        kb_client.add_hypothesis(hyp)

        # Permission matrix checks
        with pytest.raises(PermissionDenied):
            ing.add_hypothesis(hyp)
        with pytest.raises(PermissionDenied):
            proposer.add_verdict(
                Verdict(
                    verdict_id="v-x",
                    claim_id="c-x",
                    result=VerdictResult.UNVERIFIABLE,
                    deterministic=True,
                    verifier="v@0.1",
                    reason="no",
                )
            )
        with pytest.raises(PermissionDenied):
            verifier.add_claim(
                Claim(
                    claim_id="c-x",
                    encounter_id="enc-perm",
                    type=ClaimType.FACT_CONSISTENCY,
                    proposed_by="ver@0.1",
                )
            )
        with pytest.raises(PermissionDenied):
            scorer.set_hypothesis_status("h-perm", HypothesisStatus.RULED_OUT, "not allowed")

        # Referential integrity: Claim referencing missing Finding or Hypothesis
        with pytest.raises(ReferentialIntegrityError):
            proposer.add_claim(
                Claim(
                    claim_id="c-missing-f",
                    encounter_id="enc-perm",
                    type=ClaimType.FINDING_DISEASE_LINK,
                    finding_id="f-nonexistent",
                    hypothesis_id="h-perm",
                    proposed_by="proposer@0.1",
                )
            )

        # Referential integrity: Verdict referencing missing Claim
        with pytest.raises(ReferentialIntegrityError):
            verifier.add_verdict(
                Verdict(
                    verdict_id="v-missing-c",
                    claim_id="c-nonexistent",
                    result=VerdictResult.UNVERIFIABLE,
                    deterministic=True,
                    verifier="kb@0.1",
                    reason="missing claim",
                )
            )

        # Referential integrity: update_scores referencing missing Verdict in `because`
        ver_before = scorer.view().version
        events_before = len(scorer.events())
        with pytest.raises(ReferentialIntegrityError):
            scorer.update_scores(
                "h-perm",
                prior=0.2,
                p_raw=0.2,
                p_calibrated=None,
                band=Band.UNSCORED,
                lr_trail=[],
                because=["v-does-not-exist"],
                expected_version=ver_before,
            )

        # Transaction rollback: failed multi-op transaction rolls back earlier writes
        with pytest.raises(InvalidGraphInputError):
            with store.transaction():
                proposer.add_claim(
                    Claim(
                        claim_id="c-tx-1",
                        encounter_id="enc-perm",
                        type=ClaimType.MNM_STATUS,
                        hypothesis_id="h-perm",
                        proposed_by="proposer@0.1",
                    )
                )
                # Invalid status transition / empty reason triggers rollback
                GraphClient(
                    "clinician", "0.1.0", "enc-perm", store, clock=clock, id_factory=ids
                ).set_hypothesis_status("h-perm", HypothesisStatus.RULED_OUT, "   ")

        assert scorer.view().version == ver_before
        assert len(scorer.events()) == events_before
        assert scorer.view().claims == []
    finally:
        store.close()


def test_orchestrator_integration_persists_hypotheses_claims_verdicts_and_scores(
    tmp_path: Path, project_root: Path
) -> None:
    kb = _build_synthetic_fixture_kb()
    mnm_rules = _make_approved_synthetic_mnm_ruleset(project_root)
    clock = FixedClock(datetime(2026, 12, 8, 10, 0, tzinfo=UTC))
    ids = SequentialIdFactory()
    graph_store = SQLiteCaseGraphStore(tmp_path / "orch_ext.db")
    run_store = OrchestratorRunStore(tmp_path / "orch_runs.db")
    pipe = IngestionPipeline(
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
        require_clinically_approved_kb=False,
        require_clinically_approved_rules=True,
    )
    try:
        # Pre-seed a confirmed finding and a matching claim
        ing = GraphClient("ingestion", "0.1.0", "E-EXT-ORCH", graph_store, clock=clock, id_factory=ids)
        ing.create_case("P-EXT-ORCH", context=PatientContext(age_years=33, sex="F", setting="OPD"))
        ing.add_finding(
            _syn_finding(
                fid="f-retro-ext",
                enc_id="E-EXT-ORCH",
                system="SNOMED-CT",
                code="404684003",
                display="Retro-orbital pain",
                trust_tier=TrustTier.T1,
            ),
            _syn_trace(ing_id="ing-ext", clinically_approved=True),
        )
        vitals_csv = tmp_path / "vitals.csv"
        vitals_csv.write_text(
            "patient_id,encounter_id,temperature_c,pulse_bpm,systolic_bp_mmhg,diastolic_bp_mmhg,respiratory_rate_min,spo2_percent,measurement_date,source_id\n"
            "P-EXT-ORCH,E-EXT-ORCH,39.1,100,118,74,18,98,2026-12-08T08:00:00Z,SRC-EXT-VIT\n",
            encoding="utf-8",
        )
        claim = Claim(
            claim_id="cl-ext-retro",
            encounter_id="E-EXT-ORCH",
            type=ClaimType.FINDING_DISEASE_LINK,
            finding_id="f-retro-ext",
            hypothesis_id="cond-syn-dengue",
            proposed_relation="supports",
            proposed_by="proposer@0.1.0",
            round=0,
        )
        run = orch.run_to_completion(
            PatientInputPayload(
                encounter_id="E-EXT-ORCH",
                patient_id="P-EXT-ORCH",
                csv_files=[vitals_csv],
                claims=[claim],
                condition_identifiers=["cond-syn-dengue", "cond-syn-malaria"],
                persist_graph_artifacts=True,
            )
        )
        assert run.state == OrchestratorState.AWAITING_CLINICIAN_REVIEW
        view = graph_store.load_view("E-EXT-ORCH")
        assert {h.id for h in view.hypotheses} == {"cond-syn-dengue", "cond-syn-malaria"}
        assert [c.claim_id for c in view.claims] == ["cl-ext-retro"]
        assert len(view.verdicts) == 1
        assert view.verdict_for("cl-ext-retro") is not None
        assert view.verdict_for("cl-ext-retro").result == VerdictResult.SUPPORT

        dengue_hyp = next(h for h in view.hypotheses if h.id == "cond-syn-dengue")
        assert dengue_hyp.prior == 0.20
        assert dengue_hyp.p_raw is not None and dengue_hyp.p_raw > 0.20
        assert len(dengue_hyp.lr_trail) == 1
        assert dengue_hyp.lr_trail[0].verdict_id == view.verdict_for("cl-ext-retro").verdict_id

        assert ing.verify_parity() is True
    finally:
        graph_store.close()
        run_store.close()


def test_hypothesis_model_and_schema_negative_validation() -> None:
    validator = GraphSchemaValidator()
    base = _make_hypothesis(hid="h-neg-1", enc_id="enc-neg")
    validator.validate_hypothesis(base)

    # Duplicate entries in origin must fail both Pydantic validation and JSON Schema
    with pytest.raises(ValidationError):
        Hypothesis(
            id="h-dup-origin",
            encounter_id="enc-neg",
            name="Synthetic Dengue",
            origin=["KB", "KB"],
            must_not_miss=False,
        )

    with pytest.raises(ValidationError):
        Hypothesis(
            id="h-empty-origin",
            encounter_id="enc-neg",
            name="Synthetic Dengue",
            origin=[],
            must_not_miss=False,
        )

    # Out-of-bounds probabilities and negative round must fail
    with pytest.raises(ValidationError):
        Hypothesis(
            id="h-bad-prior",
            encounter_id="enc-neg",
            name="Synthetic Dengue",
            origin=["KB"],
            must_not_miss=False,
            prior=1.2,
        )
    with pytest.raises(ValidationError):
        Hypothesis(
            id="h-bad-round",
            encounter_id="enc-neg",
            name="Synthetic Dengue",
            origin=["KB"],
            must_not_miss=False,
            round=-1,
        )

    # Non-positive LR in lr_trail must fail
    with pytest.raises(ValidationError):
        LRTrailEntry(
            finding_or_group="Platelets",
            lr=0.0,
            kb_entry="lr-0001",
            verdict_id="vd-1",
        )

    # Invalid extra properties / invalid schema payload rejected by GraphSchemaValidator
    bad_payload = {**base.to_schema_dict(), "origin": ["KB", "KB"]}
    with pytest.raises(SchemaValidationError):
        validator._validate_instance(bad_payload, validator._hypothesis_schema, "Hypothesis")
    with pytest.raises(SchemaValidationError):
        validator._validate_instance(
            {**base.to_schema_dict(), "band": "INVALID_BAND"},
            validator._hypothesis_schema,
            "Hypothesis",
        )
