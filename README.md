# Agentic Differential Diagnosis System

A design for software that helps a doctor build a **differential diagnosis**: a ranked list of the conditions that could explain a patient's illness, with the evidence for and against each one and the next tests worth ordering.

> **Status:** **Phase 0 & Phase 1 Core (without LLM) completed & verified** (Data Ingestion, Case Graph SQLite + PostgreSQL, Read-Only Knowledge Base, Bayesian Scoring, Verifiers, Must-Not-Miss Safety, Deterministic Orchestrator, Clinician API/UI, and Eval Harness v0). See [docs/DATA_INGESTION_AUDIT.md](docs/DATA_INGESTION_AUDIT.md) and [Phase 1 Verification Results](#verification-results-phase-1-core--eval--api) below.
> **Safety & Clinical Governance:** This is a research and decision-support software implementation. It is **not** approved for real clinical use. All real clinical Knowledge Base entries remain unapproved (`clinically_approved=False`) pending offline Clinical Lead sign-off, and a qualified clinician makes every decision.

![Architecture](architecture.svg)

Open `architecture.svg` in a web browser to see the full diagram.

---

## The system in one paragraph

Patient data (conversation, vitals, exam, notes, labs, medicines, images) is **collected**. It is converted into clean, coded facts (**ingestion**), and each fact remembers exactly where it came from. A **clinician confirms** the facts that are uncertain or critical. The confirmed facts go into a shared **case graph**. Specialist **imaging models** add their findings to the graph as lower-trust evidence. A **reasoning loop** then works through the case:

1. **Generate** candidate diagnoses from the knowledge base and from an LLM. A fixed list of dangerous "must-not-miss" diagnoses is always included.
2. **Verify** every proposed evidence link with tools.
3. **Score** each candidate using Bayes' rule with published likelihood ratios. Only verified links count.

The loop repeats until the list is stable. The system then **plans next steps** (the most useful tests and history questions) and **presents** the result. The **clinician decides**. New results start the next round.

## Read the documents in this order

| # | File | What you learn |
|---|------|----------------|
| 0 | [docs/GLOSSARY.md](docs/GLOSSARY.md) | Every technical word used here, in plain language. **Start here if you are new.** |
| 1 | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | The whole system, its rules and how data flows end to end |
| 2 | [docs/WORKED-EXAMPLE.md](docs/WORKED-EXAMPLE.md) | One fever patient followed through every step, with numbers |
| 3 | [docs/01-data-collection.md](docs/01-data-collection.md) | What data we collect per patient, and which datasets we use to build and test |
| 4 | [docs/02-ingestion.md](docs/02-ingestion.md) | Turning messy input into trusted, coded facts |
| 5 | [docs/03-privacy-security.md](docs/03-privacy-security.md) | Keeping patient data safe, the laws involved, prompt injection |
| 6 | [docs/04-case-graph.md](docs/04-case-graph.md) | The shared memory: node types, edges, trust tiers, versioning |
| 7 | [docs/05-knowledge-base.md](docs/05-knowledge-base.md) | Priors, likelihood ratios, must-not-miss lists, guidelines |
| 8 | [docs/06-imaging.md](docs/06-imaging.md) | Using X-ray, skin and eye models safely |
| 9 | [docs/07-reasoning-and-scoring.md](docs/07-reasoning-and-scoring.md) | How candidates are generated and how probabilities are calculated |
| 10 | [docs/08-verification.md](docs/08-verification.md) | The verifiers: what each checks and how verdicts change scores |
| 11 | [docs/09-orchestrator.md](docs/09-orchestrator.md) | The state machine that runs everything, with stop and escalation rules |
| 12 | [docs/10-output-and-clinician.md](docs/10-output-and-clinician.md) | Test recommendations, the screen the doctor sees, avoiding over-trust |
| 13 | [docs/11-evaluation.md](docs/11-evaluation.md) | How we prove it works, with metrics and test phases |
| 14 | [docs/12-regulatory.md](docs/12-regulatory.md) | Why this is likely a regulated medical device and what that means |
| 15 | [docs/ROADMAP.md](docs/ROADMAP.md) | The build plan in phases, with exit criteria and first tasks |
| 16 | [docs/TEAM-PLAN.md](docs/TEAM-PLAN.md) | Who owns what, tasks per person per phase, review partners. Personal guides in [docs/team/](docs/team/) |
| 17 | [docs/COLLABORATION.md](docs/COLLABORATION.md) | How the team works together on GitHub: issues, branches, pull requests, reviews |
| 18 | [docs/SETUP.md](docs/SETUP.md) | Setting up your laptop: Python, Docker, PostgreSQL, HAPI FHIR, running the checks |
| 19 | [docs/INTERFACES.md](docs/INTERFACES.md) | How the modules call each other: function signatures, shared types, errors |
| 20 | [docs/CODING-STANDARDS.md](docs/CODING-STANDARDS.md) | How we write code, and the definition of done |
| 21 | [docs/COMMON-MISTAKES.md](docs/COMMON-MISTAKES.md) | Mistakes that make the system unsafe or the results untrustworthy |
| 22 | [docs/decisions/](docs/decisions/README.md) | Decision records: what we chose, why, and what is still open |
| 23 | [docs/HAZARD-LOG.md](docs/HAZARD-LOG.md) | Living list of hazards, controls and the tests that verify them |
| 24 | [docs/PHASE-REVIEW.md](docs/PHASE-REVIEW.md) | How each phase is reviewed and signed off |
| 25 | [docs/REFERENCES.md](docs/REFERENCES.md) | Papers, guidelines and tools cited |

**New team members:** read 0, 1 and 2, then your own guide in [docs/team/](docs/team/), then 18 to 21 before writing any code.

Data formats live in [`schemas/`](schemas/) as JSON Schema files. The worked example's numbers, used by the tests, are in [`eval/golden/worked-example.json`](eval/golden/worked-example.json). The model registry template is [`registry/models.yaml`](registry/models.yaml).

## Seven design rules

1. **Patient data stays inside the hospital trust boundary.** Models run on-premise or in a private cloud. Anything that must leave is pseudonymised and minimised.
2. **Every fact has a source.** Each fact links back to the exact document, text span or image it came from. Facts without a source are rejected.
3. **Only confirmed facts move scores.** Unconfirmed LLM extractions are shown but do not change any probability.
4. **The LLM proposes, it never calculates.** Probabilities come from Bayes' rule using likelihood ratios from the knowledge base, not from numbers the LLM writes.
5. **Dangerous diagnoses are never dropped.** The must-not-miss list stays visible until each item is ruled out.
6. **Verifiers use tools first and are honest about it.** Each verifier is labelled *deterministic* or *LLM-judged*. LLM judges run on a different model from the proposer.
7. **The clinician decides.** The system never orders, prescribes or diagnoses on its own.

## First project scope

**Adult acute undifferentiated fever** in an outpatient or emergency setting in India.

Why start here:
- It is very common.
- Its causes are well studied: dengue, malaria, enteric fever, scrub typhus, leptospirosis, UTI, pneumonia, TB and viral fevers.
- It has clear must-not-miss conditions: sepsis, meningitis, severe malaria and severe dengue.
- It relies mostly on history and labs, so the first version can be built **without imaging**.

Imaging (chest X-ray) comes in a later phase. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Proposed folder layout (when code starts)

```
medagents/
  README.md
  architecture.svg
  docs/                 design documents
    team/               one guide per team member
    decisions/          decision records
    reviews/            filled-in phase review forms
  schemas/              JSON Schemas for facts, hypotheses, verdicts, KB entries
  kb/                   knowledge base tables (CSV/YAML), versioned, clinician reviewed
  prompts/              versioned LLM prompts, one folder per prompt
  registry/             model registry (models.yaml)
  src/
    common/             shared models, enums, errors, span check, LLM client
    ingestion/          extractors, normalisers, coders
    graph/              case graph storage and queries
    reasoning/          candidate generation, scoring, calibration
    verifiers/          one module per verifier
    imaging/            router, model wrappers, OOD gate
    orchestrator/       state machine
    planner/            test recommender, question generator
    api/                backend for the clinician screen
  ui/                   clinician screen
  eval/                 golden cases, metrics, reports
    golden/             worked-example.json and other golden cases
  tests/                unit and integration tests
    fakes/              shared fakes for testing against interfaces
```

## Proposed technology (check current versions before you pin them)

| Need | Suggested tool | Note |
|------|----------------|------|
| Language | Python | Most of the clinical NLP and imaging tools are in Python |
| Clinical data store | HAPI FHIR server (Docker) | Standard place for Observations, Conditions, etc. |
| FHIR in Python | `fhir.resources` | Pydantic models; check which FHIR release is the default in your version |
| Case graph | PostgreSQL tables (nodes, edges, events) | Simple and reliable; a graph DB is optional later |
| Negation / context in text | `medspacy` (ConText) | Marks findings as present, absent, possible, family history |
| De-identification | Microsoft Presidio (`presidio-analyzer`, `presidio-anonymizer`, `presidio-image-redactor`) | No tool finds 100% of identifiers; measure recall on our own data |
| DICOM | `pydicom` | Header reading; burned-in pixel text needs a separate step |
| Speech to text | AI4Bharat IndicConformer (22 Indian languages) or Whisper | Run inside the trust boundary |
| Chest X-ray research models | `torchxrayvision` | Research only; its authors say "not for medical use" |
| Imaging framework | MONAI | For training or fine-tuning our own models |
| Orchestration | Plain Python state machine first; LangGraph optional | LangGraph has checkpointers and `interrupt()` for human-in-the-loop |
| Practice data | DDXPlus (synthetic), Synthea (synthetic FHIR) | No real patients, safe for learning |

## Who does what

| Person | Owns |
|--------|------|
| Clinical lead (senior doctor) | Must-not-miss lists, KB review, ground truth adjudication, final sign-off |
| Poojitha | Data path: collection, ingestion, case graph, privacy and security |
| Deepa | Knowledge base, scoring, calibration, test recommender |
| Hema | Candidate generation, verifiers, imaging models, model registry |
| Kusuma | Orchestrator, clinician screen, evaluation, repository and release |

Tasks for each person in each phase are in [docs/TEAM-PLAN.md](docs/TEAM-PLAN.md).

---

## Completed Module: Data Ingestion Layer

Full audit details and handover commands live in [docs/DATA_INGESTION_AUDIT.md](docs/DATA_INGESTION_AUDIT.md).

### DDXPlus Ingestion (`src/ingestion/ddxplus_ingester.py`)
- **Split coverage & exact verified counts** (split-isolated, adult rule `age >= 18` rejecting pediatric rows):
  - **Train:** `1,025,602` total (`837,465` adult `ACCEPTED_WITH_WARNINGS`, `188,137` pediatric `REJECTED`, `10,162` within-split duplicates) — persisted end-to-end in gitignored `data/runtime/ingestion_staging.sqlite3`.
  - **Validation:** `132,448` total (`108,372` adult `ACCEPTED_WITH_WARNINGS`, `24,076` pediatric `REJECTED`, `75` within-split duplicates) — verified via in-memory SQLite staging.
  - **Test:** `134,529` total (`109,938` adult `ACCEPTED_WITH_WARNINGS`, `24,591` pediatric `REJECTED`, `101` within-split duplicates) — verified via in-memory SQLite staging.
- **Bounded-memory streaming & governance:** Streams ZIP archives batch-by-batch (`iter_split_batches`, `run_ddxplus_split_batches`), supports configurable `duplicate_handling` (`preserve`, `flag_warning`, `quarantine`, `skip`), preserves `PROVISIONAL` terminology mappings with `0` unknown evidence/condition codes, and retains `T6` synthetic provenance (`clinically_approved=False`).

### Synthea FHIR R4 Ingestion (`src/ingestion/fhir_ingester.py`)
- **31 FHIR bundles verified:**
  - **Default mode (`include_billing_resources=False`):** `35,969` accepted records across `22` supported clinical and directory FHIR resource types, with `0` unresolved references.
  - **Explicit billing exclusion:** `Claim` (`3,353`) and `ExplanationOfBenefit` (`3,353`) are skipped and explicitly reported by default.
  - **Optional billing mode (`include_billing_resources=True`):** `42,675` total emitted records with `0` unresolved references.

### Storage, Reliability & Case Graph Safety (`src/ingestion/storage.py`, `src/ingestion/pipeline.py`, `src/graph/adapter.py`)
- **SQLite staging:** `IngestionStagingStore` uses WAL mode, bulk `executemany()` inserts, and query helpers (`count_records`, `counts_by_validation_status`, `counts_by_data_type`, `get_run_summary`).
- **Idempotency & recovery:** `INSERT OR IGNORE` over `(source_dataset, data_type, original_record_id)` produces `0` duplicate inserts on repeat runs; `run_ddxplus_split_batches` supports `on_batch_error="record_and_continue"` and `offset`-based batch recovery.
- **Case Graph isolation & trust preservation:** `IngestionGraphAdapter` preserves source provenance, review status (`PENDING_CLINICIAN_REVIEW`), and trust tier (`T6` synthetic), blocks `REJECTED`/`QUARANTINED` records, and blocks `ddxplus_train` from entering clinical Case Graphs by default (`allow_ddxplus_train_in_case_graph=False`).

### Phase 0 & Phase 1 Quickstart (PostgreSQL, HAPI FHIR, Notebooks & Local Checks)

1. **Install Python 3.12+ environment and tools:**
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -e ".[dev]"
   ```
2. **Start Case Graph PostgreSQL (`127.0.0.1:5433`) and/or HAPI FHIR R4 (`127.0.0.1:8080`) in Docker:**
   ```bash
   # Case Graph PostgreSQL (copy .env.example to .env and set MEDAGENTS_PG_PASSWORD):
   docker compose -f docker-compose.casegraph.yml up -d --wait

   # Optional HAPI FHIR R4 server (http://localhost:8080/fhir/metadata -> HTTP 200):
   docker compose up -d
   python scripts/read_fhir_patient.py
   ```
3. **Run Phase 0 notebooks:**
   - [`notebooks/worked_example.ipynb`](notebooks/worked_example.ipynb) — recomputes `eval/golden/worked-example.json`
   - [`notebooks/ddxplus_exploration.ipynb`](notebooks/ddxplus_exploration.ipynb) — explores DDXPlus conditions and evidence types (summary in [`docs/ddxplus-summary.md`](docs/ddxplus-summary.md))
4. **Run Phase 1 Eval Harness v0 (DDXPlus synthetic benchmark + golden check):**
   ```bash
   python scripts/run_eval_v0.py --train-limit 5000 --sample-size 100 --split validate
   ```
   Archived sample report: [`eval/reports/eval_v0_report.md`](eval/reports/eval_v0_report.md).
5. **Start the Phase 1 Clinician UI & Backend API:**
   ```bash
   python -m src.api.app --host 127.0.0.1 --port 8000
   ```
   Then open `http://127.0.0.1:8000/` to view the must-not-miss panel, ranked differential with probability bands, "Why?" calculation trail (`eval/golden/worked-example.json` Round 1 & Outer Round 2), Checkpoint 1 confirmation, and Checkpoint 2 decision capture.
6. **Run lint and tests locally:**
   ```bash
   python -m ruff check .
   python -m pytest -v
   ```

### Verification Results (Phase 1 Core + Eval + API)

#### Completed Phase 1 Capabilities
- **Data Models & Schemas (`src/common/models.py`, `src/reasoning/models.py`, `schemas/*.json`):** Pydantic models aligned with JSON Schemas, including `Hypothesis.origin` uniqueness validation and negative validation tests for `Hypothesis` and `KBLikelihoodRatio`.
- **Read-Only Knowledge Base (`src/reasoning/kb.py`):** Loads conditions, priors, likelihood ratios (validated via `schemas/likelihood-ratio.schema.json`), sources, finding groups (`group_of`), diagnostic tests (`tests`), local hospital lab ranges (`lab_range`), and must-not-miss rules (`must_not_miss`) via `MustNotMissRuleSet`.
- **Bayesian Scoring Engine (`src/reasoning/`):** Log-odds prior & LR+ / LR- updates, expert-opinion LR clipping (`[0.5, 2.0]`), anti-double-counting via `finding_group` combined LRs or strongest-signal selection across initial and sequential rounds, Checkpoint 1 & `T1`–`T5` gating, and full `calculation_trace` provenance.
- **Must-Not-Miss Safety Engine (`src/safety/`):** Deterministic safety evaluation across Sepsis, Meningitis, Severe Malaria, and Severe Dengue (including dengue narrow pulse pressure `<= 20 mmHg`), non-suppression by higher Bayesian posteriors, explicit handling of missing/unknown/contradictory/`T6` data, and blocked silent rule-outs.
- **Deterministic Verifiers & Orchestrator (`src/verifiers/`, `src/orchestrator/`):** `KBLinkChecker`, `ConsistencyAndProvenanceChecker`, `LabInterpreterVerifier` (attached ranges, optional approved hospital KB ranges, unit checks, serial lab trend checks with encounter/code/unit isolation), and `MNMStatusVerifier` (`ClaimType.MNM_STATUS`), integrated into the 10-state `MedAgentsOrchestrator` with automatic KB `Claim`/`Verdict` linkage (`Hypothesis.lr_trail`, `HYPOTHESIS_RESCORED.because`), zero duplicate claim/verdict persistence, and deterministic SQLite event-log replay (`reconstruct_view_from_events`).

#### Latest Test & Integration Results
- **Ruff lint (`python -m ruff check .`):** `All checks passed!` (`0` errors).
- **Local Pytest suite (without external Docker services):** **`96 passed, 6 skipped`** (`102` collected tests):
  - `4` skipped in `tests/graph/test_postgres_case_graph.py` when PostgreSQL was not running locally.
  - `1` skipped in `tests/ingestion/test_fhir_ingester.py` when live HAPI FHIR was unreachable.
  - `1` skipped in `tests/ingestion/test_csv_and_json.py` when external `data sets/cleaned_adult_only` CSV was absent.
- **PostgreSQL Case Graph Integration (`tests/graph/test_postgres_case_graph.py` with Docker `docker-compose.casegraph.yml` on `127.0.0.1:5433`):** **`7/7` passed** (`4.51s`), verifying migrations, CRUD/FK/concurrency/permissions, atomic rollback, SQLite↔PostgreSQL event-log replay parity, and end-to-end orchestrator execution on PostgreSQL.
- **HAPI FHIR R4 Live Integration (`tests/ingestion/test_fhir_ingester.py::test_live_local_hapi_fhir_r4_non_destructive_ingestion`):** **Pending** — postponed locally because Docker Desktop's local `desktop-containerd` storage hit a `read-only file system` error while pulling `hapiproject/hapi:v8.12.0-2` (mocked FHIR HTTP tests and local 31-bundle Synthea tests pass).

#### Golden & Synthetic Benchmark Results (Not Clinical Validation)
- **Golden Worked Example (`eval/golden/worked-example.json`):** **`8/8` checks passed** (tolerance `0.001`).
- **DDXPlus Synthetic Benchmark (`ddxplus-synth-0.1` built from `train` split only; `adult_train_rows_used=8,086`, `47` conditions, `1,645` LRs):**
  - `validate` split (`n=200` adults, `0` skipped/failed): **Top-1 = `0.8250` (`82.5%`)**, **Top-3 = `0.9850` (`98.5%`)**, **Top-5 = `0.9950` (`99.5%`)**, **MRR = `0.9074`**.
  - `test` held-out split (`n=200` adults, `0` skipped/failed): **Top-1 = `0.8700` (`87.0%`)**, **Top-3 = `0.9900` (`99.0%`)**, **Top-5 = `0.9950` (`99.5%`)**, **MRR = `0.9320`**.
  - *(Older archived `validate` `n=100` report before Tasks 1–5 hardening is preserved in [eval/reports/eval_v0_report.md](eval/reports/eval_v0_report.md): Top-1 `91.0%`, Top-3 `99.0%`, Top-5 `100.0%`, MRR `0.9520`.)*
  - **Important disclaimer:** These metrics come from synthetic DDXPlus patient records and a synthetic `train`-derived KB (`clinically_approved=False`). They verify software pipeline behavior only and **do not constitute clinical validation or real-world diagnostic accuracy**.

#### Clinical Governance Limitations (Not Approved for Clinical Use)
- **Zero clinical approvals:** All `13` acute-fever condition definitions, `30` real LR entries (`kb/evidence/likelihood_ratios.yaml`), `4` must-not-miss rule definitions (`kb/must_not_miss/acute_fever.yaml`, `alert_threshold_p_calibrated=null`), `13` priors (`kb/priors.csv`, `prior=null`), `17` hospital lab range rows (`kb/local_lab_ranges.csv`, `null` bounds), `6` drug-effect rows (`kb/drug_effects.csv`), `90` terminology mappings (`data sets/mappings/*.csv`), and `22` items in `kb/review/clinical_review_queue.csv` remain `PENDING` / `clinically_approved=False`.
- **Safe default behavior:** Under `require_clinically_approved_kb=True` and `require_clinically_approved_rules=True`, the real KB cleanly yields `INSUFFICIENT_EVIDENCE` / `UNRESOLVED_UNAPPROVED_RULES` rather than inventing numbers or bypassing clinician governance.
- **Remaining downstream phases:** Phase 2 (`prompts/`, LLM proposer/judges), Phase 3 (unstructured NLP/OCR/ASR), Phase 4+ (`src/planner/` info-gain recommender, probability calibration, `src/imaging/`).
