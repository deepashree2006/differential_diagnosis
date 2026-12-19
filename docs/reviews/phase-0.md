# Phase 0 review: Learn and set up

Date: 2026-12-19  
Present: <fill in team members, senior mentor, clinical lead at review>  
Release tag reviewed: phase-0-ready     KB version: kb-0.1

## 1. Demo
What was shown running from `main`:
- Local Docker Compose stacks (`docker-compose.yml` for HAPI FHIR R4 + `docker-compose.casegraph.yml` for PostgreSQL 17 Case Graph).
- `scripts/read_fhir_patient.py` reading Observations & Conditions for a synthetic Synthea patient from HAPI FHIR.
- `notebooks/worked_example.ipynb` reproducing `eval/golden/worked-example.json` numbers within `0.001`.
- `notebooks/ddxplus_exploration.ipynb` + `docs/ddxplus-summary.md` inspecting the 49 conditions and 223 evidence types.
- Deterministic backend ingestion, Case Graph, Bayesian scoring, verifier, safety, and orchestrator test suites.

## 2. Exit criteria (from ROADMAP)
| Criterion | Met? | Evidence (link to test, report or PR) |
|---|---|---|
| CI is green | Partly (workflow configured; verify live GitHub Actions run & local `.venv` run) | [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) |
| Every team member can explain prior, LR, posterior and calibration in their own words | Pending (offline whiteboard check) | See Section 4 below |
| The must-not-miss draft exists | Yes | [`kb/must_not_miss/acute_fever.yaml`](../../kb/must_not_miss/acute_fever.yaml) |

## 3. Tasks (from TEAM-PLAN section 5)
| Person | Tasks done | Tasks not done, and why | Pull requests |
|---|---|---|---|
| Everyone | Worked example recomputation notebook (`notebooks/worked_example.ipynb`) added | Whiteboard understanding check pending meeting | — |
| Poojitha | HAPI FHIR Docker + 31 Synthea bundles imported (`reports/HAPI_FHIR_IMPORT_VERIFICATION_REPORT.md`); DDXPlus downloaded/audited (`reports/DDXPLUS_DATASET_DOWNLOAD_AND_VALIDATION_REPORT.md`), exploration notebook (`notebooks/ddxplus_exploration.ipynb`), 1-page summary (`docs/ddxplus-summary.md`), standalone read-back script (`scripts/read_fhir_patient.py`) | — | Commits `9304a5e`, `278e50b`, `45dfaec` |
| Deepa | `kb/` structure, 41 sources (`kb/sources/source_registry.csv`), 30 LRs (`kb/evidence/likelihood_ratios.yaml`), `kb/README.md`, `kb/finding_groups.yaml` | Clinical Lead sign-off & OPD priors (`kb/priors.csv` still `null`) | — |
| Hema | Two-family LLM shortlist (`docs/decisions/0002-llm-shortlist.md`, `registry/models.yaml`); verifier interface & deterministic verifiers (`src/verifiers/`) | Hardware/licence sign-off at Phase 2 deployment | — |
| Kusuma | Repo layout, `.gitignore`, CI (`ci.yml`), `.github/CODEOWNERS`, PR/issue templates, wireframe sketch (`docs/ui-sketch.md`) | **Offline 2-doctor feedback on `docs/ui-sketch.md` pending**; every member merging a PR pending | — |

## 4. Understanding check
| Person | Questions asked | Answered well | Gaps found | Learning task for next phase |
|---|---|---|---|---|
| Poojitha | `PENDING` | | | |
| Deepa | `PENDING` | | | |
| Hema | `PENDING` | | | |
| Kusuma | `PENDING` | | | |

## 5. Records
- [x] Hazard log present (`docs/HAZARD-LOG.md`)
- [x] Decision records updated for choices made this phase (`docs/decisions/0002-llm-shortlist.md`)
- [x] Model registry updated with Phase 0 candidate models (`registry/models.yaml`)
- [x] Design documents match what was built (`README.md` updated)
- [ ] Regression suite green on the release tag (run `pytest` & `ruff check .` locally in Python 3.12 `.venv` and confirm GitHub Actions CI green)
- [ ] Offline checks complete: 2-doctor UI sketch feedback (`docs/ui-sketch.md`) & Clinical Lead sign-off on Phase 0 drafts

## 6. Decision
- [ ] **Pass:** start Phase 1 (after completing the unchecked offline items in Section 5)
- [ ] **Pass with actions:** start Phase 1; actions must close within 2 weeks
- [ ] **Not yet:** stay in Phase 0; review again on YYYY-MM-DD

Signed off by: `<senior mentor>`, `<clinical lead>`
