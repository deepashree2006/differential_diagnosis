"""Lightweight pure-Python HTTP Backend API for MedAgents Phase 1 (serves API + ui/)."""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from src.api.demo import (
    build_worked_example_kb,
    build_worked_example_mnm_rules,
    run_worked_example_demo,
)
from src.api.models import (
    ClinicianDecisionRequest,
    ClinicianDecisionResponse,
    ConfirmFindingsRequest,
    CreateEncounterRequest,
)
from src.api.serializers import serialize_bayesian_differential
from src.common.clock import SequentialIdFactory, SystemClock
from src.common.models import (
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
from src.orchestrator import (
    MedAgentsOrchestrator,
    OrchestratorRun,
    OrchestratorRunStore,
    OrchestratorState,
    PatientInputPayload,
)
from src.reasoning import KnowledgeBase
from src.safety import MustNotMissRuleSet


class MedAgentsAPIApp:
    """In-process and HTTP-servable MedAgents Phase 1 backend application."""

    def __init__(self, *, project_root: Path | str | None = None, use_worked_example_kb: bool = True) -> None:
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
        self.ui_dir = self.project_root / "ui"
        self.clock = SystemClock()
        self.id_factory = SequentialIdFactory()
        self.graph_store = SQLiteCaseGraphStore(":memory:")
        self.run_store = OrchestratorRunStore(":memory:")

        if use_worked_example_kb:
            self.kb = build_worked_example_kb()
            self.mnm_rules = build_worked_example_mnm_rules(self.project_root)
        else:
            self.kb = KnowledgeBase.load(
                self.project_root / "kb",
                schema_path=self.project_root / "schemas" / "likelihood-ratio.schema.json",
            )
            self.mnm_rules = MustNotMissRuleSet.load(
                self.project_root / "kb" / "must_not_miss" / "acute_fever.yaml"
            )

        self.orchestrator = MedAgentsOrchestrator(
            kb=self.kb,
            mnm_rules=self.mnm_rules,
            graph_store=self.graph_store,
            run_store=self.run_store,
            clock=self.clock,
            id_factory=self.id_factory,
            require_clinically_approved_kb=False,
            require_clinically_approved_rules=False,
        )
        self._runs: dict[str, OrchestratorRun] = {}
        self._payloads: dict[str, PatientInputPayload] = {}
        self._decisions: dict[str, list[ClinicianDecisionResponse]] = {}

    def handle_request(
        self, method: str, raw_path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, str, bytes]:
        """Dispatch an HTTP-style request and return `(status_code, content_type, body_bytes)`."""
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if method == "GET" and path in {"/", "/index.html"}:
            index_file = self.ui_dir / "index.html"
            if not index_file.exists():
                return self._json(404, {"error": "ui/index.html not found"})
            return 200, "text/html; charset=utf-8", index_file.read_bytes()

        if method == "GET" and path == "/health":
            return self._json(
                200,
                {
                    "status": "ok",
                    "kb_version": self.kb.version,
                    "orchestrator_version": self.orchestrator.orchestrator_version,
                },
            )

        if method == "GET" and path == "/api/demo/worked-example":
            round_raw = (query.get("round") or ["1"])[0]
            round_num = 2 if round_raw in {"2", "outer-2"} else 1
            return self._json(200, run_worked_example_demo(round_num))

        if method == "POST" and path == "/api/encounters":
            return self._create_encounter(body or {})

        m_get = re.fullmatch(r"/api/encounters/([^/]+)", path)
        if method == "GET" and m_get:
            return self._get_encounter(m_get.group(1))

        m_conf = re.fullmatch(r"/api/encounters/([^/]+)/confirm", path)
        if method == "POST" and m_conf:
            return self._confirm_encounter(m_conf.group(1), body or {})

        m_dec = re.fullmatch(r"/api/encounters/([^/]+)/decision", path)
        if method == "POST" and m_dec:
            return self._record_decision(m_dec.group(1), body or {})

        return self._json(404, {"error": f"Route not found: {method} {path}"})

    def _create_encounter(self, raw_body: dict[str, Any]) -> tuple[int, str, bytes]:
        try:
            req = CreateEncounterRequest.model_validate(raw_body)
        except ValidationError as exc:
            return self._json(422, {"error": "Validation error", "details": exc.errors()})

        encounter_id = req.encounter_id or self.id_factory.new_id("enc")
        ctx = PatientContext(
            age_years=req.age_years,
            sex=req.sex,
            region=req.region,
            season=req.season,
            setting=req.setting,
            presenting_complaint="acute_fever",
        )
        base_rec = IngestedRecord(
            ingestion_record_id=self.id_factory.new_id("ing"),
            run_id="api-intake",
            source_dataset="api_encounter",
            source_system="medagents_api",
            source_type=SourceType.CSV,
            file_or_resource_id=f"api:{encounter_id}",
            original_record_id=encounter_id,
            patient_id=req.patient_id,
            encounter_id=encounter_id,
            data_type="patient",
            schema_name="medagents.api.encounter",
            schema_version="0.1.0",
            ingestion_timestamp=self.clock.now(),
            raw_payload=raw_body,
            normalized_payload={"age_years": req.age_years, "sex": req.sex},
            original_source_reference={"endpoint": "/api/encounters"},
            provenance=TrustProvenance(
                source_dataset="api_encounter",
                source_system="medagents_api",
                source_file_or_endpoint=f"api:{encounter_id}",
                source_id="SRC-API-INTAKE",
                extraction_method="api_json_intake",
                review_status=ReviewStatus.CLINICALLY_APPROVED,
                clinically_approved=True,
                terminology_mapping_status=MappingStatus.VERIFIED,
                trust_tier=TrustTier.T1,
            ),
            validation_status=ValidationStatus.ACCEPTED,
        )

        # Build Finding payloads via GraphClient after orchestrator initializes or pre-populate findings
        payload = PatientInputPayload(
            encounter_id=encounter_id,
            patient_id=req.patient_id,
            context=ctx,
            pre_ingested_records=[base_rec],
            illness_day=req.illness_day,
            pause_for_checkpoint_1_confirmation=False,
        )

        # Create case and add structured vitals, symptoms, and labs cleanly before running verify/score
        ing = GraphClient(
            "ingestion", "0.1.0", encounter_id, self.graph_store, clock=self.clock, id_factory=self.id_factory
        )
        ing.create_case(req.patient_id, context=ctx)
        src = ing.ensure_source(
            source_id="SRC-API-INTAKE",
            source_dataset="api_encounter",
            source_system="medagents_api",
            file_or_resource_id=f"api:{encounter_id}",
            original_record_id=encounter_id,
            ingestion_record_id=base_rec.ingestion_record_id,
            run_id="api-intake",
            locator={"endpoint": "/api/encounters"},
        )
        trace = self.orchestrator.graph_adapter.build_traceability(base_rec)

        def _add(
            kind: FindingKind,
            system: str,
            code: str,
            display: str,
            assertion: Assertion,
            tier: TrustTier,
            value: str | None = None,
            unit: str | None = None,
        ) -> None:
            confirmed = tier != TrustTier.T6
            fid = self.id_factory.new_id("f")
            ing.add_finding(
                Finding(
                    id=fid,
                    encounter_id=encounter_id,
                    kind=kind,
                    code={"system": system, "code": code, "display": display},
                    original_text=display,
                    value=value,
                    unit=unit,
                    assertion=assertion,
                    provenance=Provenance(
                        source_id="SRC-API-INTAKE",
                        source_type=ProvenanceSourceType.INTAKE_FORM,
                        extractor="medagents_api",
                        method=ExtractionMethod.FIELD_MAPPING,
                    ),
                    trust_tier=tier,
                    confirmation=FindingConfirmation(
                        status=ConfirmationStatus.CONFIRMED if confirmed else ConfirmationStatus.PENDING
                    ),
                ),
                source=src,
                traceability=trace.model_copy(update={"ingestion_record_id": fid}),
            )

        if req.temperature_c is not None:
            _add(FindingKind.VITAL, "LOINC", "8310-5", f"Body temperature ({req.temperature_c} °C)", Assertion.PRESENT, TrustTier.T1, str(req.temperature_c), "Cel")
        if req.systolic_bp_mmhg is not None:
            _add(FindingKind.VITAL, "LOINC", "8480-6", f"Systolic BP ({req.systolic_bp_mmhg} mmHg)", Assertion.PRESENT, TrustTier.T1, str(req.systolic_bp_mmhg), "mm[Hg]")
        if req.respiratory_rate_min is not None:
            _add(FindingKind.VITAL, "LOINC", "9279-1", f"Respiratory rate ({req.respiratory_rate_min}/min)", Assertion.PRESENT, TrustTier.T1, str(req.respiratory_rate_min), "/min")
        if req.spo2_percent is not None:
            _add(FindingKind.VITAL, "LOINC", "2708-6", f"SpO2 ({req.spo2_percent}%)", Assertion.PRESENT, TrustTier.T1, str(req.spo2_percent), "%")

        for sym in req.symptoms:
            _add(
                FindingKind.SYMPTOM,
                sym.system,
                sym.code,
                sym.display,
                Assertion(sym.assertion),
                TrustTier(sym.trust_tier),
            )
        for lab in req.labs:
            _add(
                FindingKind.LAB,
                "LOINC",
                lab.loinc_code,
                lab.display,
                Assertion.PRESENT,
                TrustTier(lab.trust_tier),
                str(lab.value),
                lab.unit,
            )

        has_t6 = any(fn.finding.trust_tier == TrustTier.T6 for fn in ing.view().finding_nodes)
        payload.pause_for_checkpoint_1_confirmation = bool(req.pause_for_checkpoint_1 and has_t6)

        run = self.orchestrator.run_to_completion(payload)
        self._runs[encounter_id] = run
        self._payloads[encounter_id] = payload
        return self._json(201, self._serialize_encounter(encounter_id))

    def _get_encounter(self, encounter_id: str) -> tuple[int, str, bytes]:
        if encounter_id not in self._runs:
            return self._json(404, {"error": f"Encounter '{encounter_id}' not found."})
        return self._json(200, self._serialize_encounter(encounter_id))

    def _confirm_encounter(
        self, encounter_id: str, raw_body: dict[str, Any]
    ) -> tuple[int, str, bytes]:
        if encounter_id not in self._runs:
            return self._json(404, {"error": f"Encounter '{encounter_id}' not found."})
        try:
            req = ConfirmFindingsRequest.model_validate(raw_body)
        except ValidationError as exc:
            return self._json(422, {"error": "Validation error", "details": exc.errors()})

        cp1 = GraphClient(
            "checkpoint_1", "0.1.0", encounter_id, self.graph_store, clock=self.clock, id_factory=self.id_factory
        )
        for fn in cp1.view().finding_nodes:
            if fn.id in req.reject_finding_ids:
                cp1.confirm_finding(fn.id, by=req.clinician_id, status=ConfirmationStatus.REJECTED)
            elif fn.id in req.confirm_finding_ids or (
                req.confirm_all_pending and fn.finding.trust_tier == TrustTier.T6
            ):
                new_tier = TrustTier.T4 if fn.finding.kind == FindingKind.LAB else TrustTier.T1
                cp1.confirm_finding(
                    fn.id,
                    by=req.clinician_id,
                    status=ConfirmationStatus.CONFIRMED,
                    new_trust_tier=new_tier,
                )

        run = self._runs[encounter_id]
        payload = self._payloads[encounter_id]
        if run.state == OrchestratorState.CONFIRM_PAUSE:
            run = self.orchestrator.resume_after_checkpoint_1(
                run, payload, confirm_after_graph=False, clinician_id=req.clinician_id
            )
            self._runs[encounter_id] = run

        return self._json(200, self._serialize_encounter(encounter_id))

    def _record_decision(
        self, encounter_id: str, raw_body: dict[str, Any]
    ) -> tuple[int, str, bytes]:
        try:
            req = ClinicianDecisionRequest.model_validate(raw_body)
        except ValidationError as exc:
            return self._json(422, {"error": "Validation error", "details": exc.errors()})

        record = ClinicianDecisionResponse(
            encounter_id=encounter_id,
            clinician_id=req.clinician_id,
            action=req.action,
            reason_code=req.reason_code,
            notes=req.notes,
            recorded_at=datetime.now(UTC).isoformat(),
        )
        self._decisions.setdefault(encounter_id, []).append(record)
        return self._json(201, record.model_dump(mode="json"))

    def _serialize_encounter(self, encounter_id: str) -> dict[str, Any]:
        run = self._runs[encounter_id]
        view = self.graph_store.load_view(encounter_id)
        bundle = run.clinician_bundle

        differential, also_consider = serialize_bayesian_differential(
            bundle.bayesian_results if bundle else None
        )

        mnm_items = []
        if bundle and bundle.safety_report:
            for cid, ass in bundle.safety_report.assessments.items():
                mnm_items.append(
                    {
                        "condition_id": cid,
                        "name": ass.name,
                        "status": ass.status.value,
                        "escalation_required": ass.escalation_required,
                        "reasons": ass.escalation_reasons or ass.limitations,
                        "workup": ass.immediate_workup,
                    }
                )

        return {
            "encounter_id": encounter_id,
            "run_id": run.run_id,
            "state": run.state.value,
            "paused_reason": run.paused_reason,
            "kb_version": self.kb.version,
            "context": view.case.context.model_dump(mode="json"),
            "escalation_alerts": bundle.escalation_alerts if bundle else [],
            "must_not_miss": mnm_items,
            "differential": differential,
            "also_consider_no_kb_data": also_consider,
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
            "data_warnings": bundle.uncertainty_and_limitations if bundle else [],
            "decisions": [d.model_dump(mode="json") for d in self._decisions.get(encounter_id, [])],
        }

    @staticmethod
    def _json(status: int, payload: dict[str, Any]) -> tuple[int, str, bytes]:
        return status, "application/json; charset=utf-8", json.dumps(payload, indent=2).encode("utf-8")


def create_app(*, project_root: Path | str | None = None, use_worked_example_kb: bool = True) -> MedAgentsAPIApp:
    """Create a configured MedAgentsAPIApp instance."""
    return MedAgentsAPIApp(project_root=project_root, use_worked_example_kb=use_worked_example_kb)


def serve(host: str = "127.0.0.1", port: int = 8000, *, use_worked_example_kb: bool = True) -> None:
    """Start the local HTTP server serving the API and ui/index.html."""
    app = create_app(use_worked_example_kb=use_worked_example_kb)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, ctype, data = app.handle_request("GET", self.path)
            self._write_response(status, ctype, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                status, ctype, data = app._json(400, {"error": "Invalid JSON body"})
                self._write_response(status, ctype, data)
                return
            status, ctype, data = app.handle_request("POST", self.path, body)
            self._write_response(status, ctype, data)

        def _write_response(self, status: int, ctype: str, data: bytes) -> None:
            self.send_response(HTTPStatus(status))
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"MedAgents UI & API running at http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MedAgents Phase 1 API + Clinician UI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
