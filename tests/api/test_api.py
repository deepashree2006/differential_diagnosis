"""Tests for MedAgents Phase 1 Backend API and Minimal Clinician UI."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx

from src.api.app import create_app


def test_worked_example_demo_matches_golden_json(project_root: Path) -> None:
    golden = json.loads(
        (project_root / "eval" / "golden" / "worked-example.json").read_text(encoding="utf-8")
    )
    tol = float(golden["tolerance"])
    app = create_app(project_root=project_root)

    # Round 1 check
    status1, _, body1 = app.handle_request("GET", "/api/demo/worked-example?round=1")
    assert status1 == 200
    d1 = json.loads(body1)
    by_name1 = {h["condition_name"]: h for h in d1["differential"]}
    assert abs(by_name1["Dengue"]["posterior_probability"] - 0.600) <= tol
    assert abs(by_name1["Dengue"]["posterior_odds"] - 1.500) <= tol
    assert by_name1["Dengue"]["band"] == "High"
    assert abs(by_name1["Scrub typhus"]["posterior_probability"] - 0.147) <= tol
    assert abs(by_name1["Leptospirosis"]["posterior_probability"] - 0.080) <= tol
    assert any(a["condition_name"] == "Chikungunya" for a in d1["also_consider_no_kb_data"])
    assert len(d1["must_not_miss"]) == 4

    # Outer Round 2 check
    status2, _, body2 = app.handle_request("GET", "/api/demo/worked-example?round=2")
    assert status2 == 200
    d2 = json.loads(body2)
    by_name2 = {h["condition_name"]: h for h in d2["differential"]}
    assert abs(by_name2["Dengue"]["posterior_probability"] - 0.968) <= tol
    assert abs(by_name2["Dengue"]["posterior_odds"] - 30.0) <= tol
    assert abs(by_name2["Scrub typhus"]["posterior_probability"] - 0.094) <= tol
    mnm2 = {m["condition_id"]: m for m in d2["must_not_miss"]}
    assert "RULED_OUT" in mnm2["mnm-severe-malaria"]["status"]
    assert "ACTIVE" in mnm2["mnm-severe-dengue"]["status"]


def test_encounter_checkpoint1_pause_confirm_and_decision_flow(project_root: Path) -> None:
    app = create_app(project_root=project_root)

    # Create encounter with a T6 unconfirmed platelet count -> pauses at CONFIRM_PAUSE
    status, _, raw = app.handle_request(
        "POST",
        "/api/encounters",
        {
            "encounter_id": "ENC-API-TEST-1",
            "patient_id": "PAT-API-TEST-1",
            "age_years": 32,
            "sex": "M",
            "symptoms": [
                {
                    "system": "SNOMED-CT",
                    "code": "398057008",
                    "display": "Retro-orbital pain",
                    "assertion": "present",
                    "trust_tier": "T1",
                }
            ],
            "labs": [
                {
                    "loinc_code": "777-3",
                    "display": "Platelets low",
                    "value": 85.0,
                    "unit": "10*3/uL",
                    "flag": "low",
                    "trust_tier": "T6",
                }
            ],
            "pause_for_checkpoint_1": True,
        },
    )
    assert status == 201
    created = json.loads(raw)
    assert created["state"] == "CONFIRM_PAUSE"
    assert created["differential"] == []

    # Confirm pending T6 finding -> completes scoring
    status_c, _, raw_c = app.handle_request(
        "POST",
        "/api/encounters/ENC-API-TEST-1/confirm",
        {"clinician_id": "clin-test", "confirm_all_pending": True},
    )
    assert status_c == 200
    confirmed = json.loads(raw_c)
    assert confirmed["state"] == "AWAITING_CLINICIAN_REVIEW"
    by_name = {h["condition_name"]: h for h in confirmed["differential"]}
    assert by_name["Dengue"]["posterior_probability"] > 0.50

    # Record Checkpoint 2 decision
    status_d, _, raw_d = app.handle_request(
        "POST",
        "/api/encounters/ENC-API-TEST-1/decision",
        {
            "clinician_id": "clin-test",
            "action": "accept",
            "reason_code": "clinical_judgement",
            "notes": "Proceed with Dengue NS1",
        },
    )
    assert status_d == 201
    decision = json.loads(raw_d)
    assert decision["action"] == "accept"
    assert decision["reason_code"] == "clinical_judgement"


def test_http_server_serves_ui_and_health(project_root: Path) -> None:
    from http import HTTPStatus
    from http.server import BaseHTTPRequestHandler

    app = create_app(project_root=project_root)

    class _TestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            st, ct, data = app.handle_request("GET", self.path)
            self.send_response(HTTPStatus(st))
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        r_ui = httpx.get(f"{base}/", timeout=5.0)
        assert r_ui.status_code == 200
        assert "MedAgents" in r_ui.text
        r_health = httpx.get(f"{base}/health", timeout=5.0)
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
