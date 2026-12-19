# Phase 1 review: The core without an LLM

Date: 2026-12-20  
Present: Deepa (solo Phase 1 lead completion on top of Poojitha's backend)  
Release tag reviewed: phase-1-core     KB version: kb-0.1 / ddxplus-synth-0.1

## 1. Demo
What was shown running from `main`:
- Local clinician screen (`ui/index.html`) served by `src/api/app.py`, showing the worked example (`golden-we-001` Round 1 & Outer Round 2) with exact Bayesian calculation trails, must-not-miss panel, Checkpoint 1 confirmation (`T6 -> T4/T1`), and Checkpoint 2 decisions.
- Evaluation Harness v0 (`scripts/run_eval_v0.py`) producing `Top-1=91.0%`, `Top-3=99.0%`, `Top-5=100.0%`, `MRR=0.9520` on 100 adult DDXPlus validation encounters (`eval/reports/eval_v0_report.md`).

## 2. Exit criteria (from ROADMAP)
| Criterion | Met? | Evidence (link to test, report or PR) |
|---|---|---|
| The worked example reproduces the exact numbers in an automated test | Yes | [`tests/reasoning/test_bayesian_engine.py`](../../tests/reasoning/test_bayesian_engine.py), [`tests/eval/test_eval_harness_v0.py`](../../tests/eval/test_eval_harness_v0.py), [`tests/api/test_api.py`](../../tests/api/test_api.py) |
| Top-k accuracy is measured on a DDXPlus sample | Yes | [`eval/reports/eval_v0_report.md`](../../eval/reports/eval_v0_report.md) (`n=100`: Top-1 0.910, Top-3 0.990, Top-5 1.000, MRR 0.9520) |
| Event-log replay gives identical results | Yes | [`tests/graph/test_case_graph_persistence.py`](../../tests/graph/test_case_graph_persistence.py), [`tests/orchestrator/test_orchestrator_state_machine.py`](../../tests/orchestrator/test_orchestrator_state_machine.py) |
| Every must-not-miss unit test passes | Yes | [`tests/safety/test_must_not_miss_safety_engine.py`](../../tests/safety/test_must_not_miss_safety_engine.py) |

## 3. Extra Phase 1 checks (from PHASE-REVIEW)
- [x] Golden worked example test passes (`8/8` checks in `eval/golden/worked-example.json`)
- [x] Replay gives identical event logs (SQLite store verified; PostgreSQL parity tests skipped when local Postgres container is not running)
- [x] Forbidden graph writes are rejected (`tests/graph/test_case_graph_extensions.py`)

## 4. Records
- [x] Hazard log present (`docs/HAZARD-LOG.md`)
- [x] Decision records present (`docs/decisions/0002-llm-shortlist.md`)
- [x] Design documents match what was built (`README.md`)
- [ ] Clinical Lead sign-off on real `kb/priors.csv` and `kb/must_not_miss/acute_fever.yaml` thresholds (pending offline review)

## 5. Decision
- [x] **Pass with actions:** Phase 1 software exit criteria met; proceed to Phase 2 (complete offline Clinical Lead KB sign-off & run live PostgreSQL parity tests when Docker is active).
