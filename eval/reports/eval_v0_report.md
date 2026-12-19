# MedAgents Phase 1 — Evaluation Harness v0 Report

- **Generated at:** `2026-12-19T18:34:34.992937+00:00`
- **DDXPlus Split:** `validate` (adults $\ge 18$ only)
- **Cases Evaluated:** `100` (skipped/failed: `0`)

## 1. Ranking Metrics

| Metric | Value |
|---|---:|
| **Top-1 Accuracy** | 0.9100 (91.0%) |
| **Top-3 Accuracy** | 0.9900 (99.0%) |
| **Top-5 Accuracy** | 1.0000 (100.0%) |
| **Mean Reciprocal Rank (MRR)** | 0.9520 |

## 2. Golden Worked-Example Regression

- **Checks Passed:** `8/8` (`eval/golden/worked-example.json`)

## 3. Component Versions

- `bayesian`: `bayesian-engine@0.1.0`
- `kb`: `ddxplus-synth-0.1`
- `mnm_rules`: `synthetic-ddxplus-safety-0.1`
- `orchestrator`: `orchestrator@0.1.0`
- `safety`: `mnm-safety-engine@0.1.0`
- `verifier`: `evidence-verifier@0.1.0`
