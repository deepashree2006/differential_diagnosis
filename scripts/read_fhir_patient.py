"""Phase 0 helper: read back one patient's Observations and Conditions from HAPI FHIR R4."""

from __future__ import annotations

import argparse
import os
import sys

import httpx


def _format_obs_value(obs: dict) -> tuple[str, str]:
    if "valueQuantity" in obs:
        vq = obs["valueQuantity"]
        val = vq.get("value", "")
        unit = vq.get("unit") or vq.get("code") or ""
        return str(val), str(unit)
    if "valueCodeableConcept" in obs:
        vcc = obs["valueCodeableConcept"]
        text = vcc.get("text") or (vcc.get("coding") or [{}])[0].get("display") or ""
        return str(text), ""
    if "valueString" in obs:
        return str(obs["valueString"]), ""
    if "component" in obs and obs["component"]:
        parts = []
        for comp in obs["component"]:
            c_name = (comp.get("code", {}).get("coding") or [{}])[0].get("display") or ""
            c_vq = comp.get("valueQuantity") or {}
            if "value" in c_vq:
                parts.append(f"{c_name}={c_vq['value']} {c_vq.get('unit', '')}".strip())
        return "; ".join(parts), ""
    return "(no value)", ""


def _coding_label(resource: dict) -> tuple[str, str]:
    coding = (resource.get("code") or {}).get("coding") or []
    if coding:
        code = str(coding[0].get("code") or "")
        display = str(coding[0].get("display") or resource.get("code", {}).get("text") or "")
        return code, display
    return "", str((resource.get("code") or {}).get("text") or "")


def fetch_patient_summary(base_url: str, patient_id: str | None = None, limit: int = 20) -> None:
    base = base_url.rstrip("/")
    with httpx.Client(timeout=15.0) as client:
        if not patient_id:
            resp = client.get(f"{base}/Patient", params={"_count": 1})
            resp.raise_for_status()
            entries = resp.json().get("entry") or []
            if not entries:
                print("No Patient resources found on HAPI FHIR server.")
                return
            patient = entries[0]["resource"]
            patient_id = patient["id"]
        else:
            resp = client.get(f"{base}/Patient/{patient_id}")
            resp.raise_for_status()
            patient = resp.json()

        print(
            f"Patient/{patient_id} | gender={patient.get('gender')} | "
            f"birthDate={patient.get('birthDate')}"
        )

        obs_resp = client.get(
            f"{base}/Observation",
            params={"patient": patient_id, "_count": limit},
        )
        obs_resp.raise_for_status()
        obs_entries = obs_resp.json().get("entry") or []
        print(f"\nObservations (showing up to {limit}, returned {len(obs_entries)}):")
        for entry in obs_entries:
            obs = entry["resource"]
            code, display = _coding_label(obs)
            val, unit = _format_obs_value(obs)
            date = obs.get("effectiveDateTime") or obs.get("issued") or "n/a"
            print(f"  - [{code}] {display}: {val} {unit} (date: {date})".strip())

        cond_resp = client.get(
            f"{base}/Condition",
            params={"patient": patient_id, "_count": limit},
        )
        cond_resp.raise_for_status()
        cond_entries = cond_resp.json().get("entry") or []
        print(f"\nConditions (showing up to {limit}, returned {len(cond_entries)}):")
        for entry in cond_entries:
            cond = entry["resource"]
            code, display = _coding_label(cond)
            onset = cond.get("onsetDateTime") or cond.get("recordedDate") or "n/a"
            status = (
                ((cond.get("clinicalStatus") or {}).get("coding") or [{}])[0].get("code")
                or "unknown"
            )
            print(f"  - [{code}] {display} (status: {status}, onset: {onset})")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read one patient's Observations and Conditions from local HAPI FHIR R4."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("FHIR_BASE_URL", "http://localhost:8080/fhir"),
        help="HAPI FHIR R4 base URL (default: $FHIR_BASE_URL or http://localhost:8080/fhir)",
    )
    parser.add_argument("--patient-id", default=None, help="Specific Patient resource ID")
    parser.add_argument("--limit", type=int, default=20, help="Max Observations/Conditions to show")
    args = parser.parse_args()

    try:
        fetch_patient_summary(args.base_url, patient_id=args.patient_id, limit=args.limit)
    except httpx.HTTPError as exc:
        print(f"Failed to query HAPI FHIR at {args.base_url}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
