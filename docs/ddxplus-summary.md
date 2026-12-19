# DDXPlus Dataset Summary & Mapping to `Finding` Records (Phase 0)

**Purpose:** One-page summary for the KB & scoring track ([`docs/team/poojitha.md`](team/poojitha.md) Phase 0 task 3), supported by [`notebooks/ddxplus_exploration.ipynb`](../notebooks/ddxplus_exploration.ipynb) and detailed audits in `reports/`.

---

## 1. What DDXPlus Has
- **Volume & splits:** `1,292,579` synthetic patient encounters across `release_train_patients.zip` (`1,025,602`), `release_validate_patients.zip` (`132,448`), and `release_test_patients.zip` (`134,529`) in `data sets/ddxplus/`. Filtering to adults ($\text{AGE} \ge 18$) leaves `1,055,775` encounters (`81.68%`).
- **Pathologies (`release_conditions.json`):** `49` total conditions (`47` appear in adults; `Bronchiolitis` and `Croup` are pediatric-only).
- **Evidences (`release_evidences.json`):** `223` structured evidence definitions:
  - `208` binary (`B`) symptoms/antecedents (e.g., `E_91` fever)
  - `10` categorical/ordinal (`C`) attributes (e.g., `E_56` pain intensity `0–10`)
  - `5` multi-choice (`M`) attributes (e.g., `E_55` pain location `E_55_@_V_89`)
- **Fields per encounter:** `AGE`, `SEX`, `INITIAL_EVIDENCE`, `EVIDENCES`, plus ground-truth labels `PATHOLOGY` and `DIFFERENTIAL_DIAGNOSIS`.

---

## 2. What DDXPlus Does NOT Have (Scope Gaps)
1. **No Indian tropical fever diseases:** Dengue, malaria, enteric fever (typhoid), scrub typhus, leptospirosis, UTI, sepsis, meningitis, severe malaria, and severe dengue are **absent** from DDXPlus. Only `Pneumonia`, `Tuberculosis`, `Influenza`, `URTI`, and `Viral pharyngitis` overlap with acute febrile presentations.
2. **No free-text clinical notes or transcripts:** All inputs are pre-encoded `E_*` / `V_*` tokens, so DDXPlus cannot test NLP extraction, span grounding, or negation (`medspaCy` ConText).
3. **No laboratory measurements or units:** There are no CBC platelets, WBC, haematocrit, NS1, LOINC codes, or UCUM units.
4. **Non-Indian synthetic priors:** Simulator frequencies (Canadian-style synthetic graphical model) cannot be used as real Indian OPD/ED priors or published likelihood ratios.

---

## 3. How a DDXPlus Patient Maps to MedAgents `Finding` Records
Implemented in [`src/ingestion/ddxplus_ingester.py`](../src/ingestion/ddxplus_ingester.py) and [`src/graph/adapter.py`](../src/graph/adapter.py):
- **`PatientContext` / `Encounter`:** Populated from `AGE` ($\ge 18$ enforced) and `SEX`.
- **`Finding` records (`EVIDENCES` & `INITIAL_EVIDENCE`):**
  - Binary (`B`) codes become `Finding` nodes with `assertion: present` (and `value: True`).
  - Categorical/multi-choice (`C` / `M`) `E_code_@_V_code` tokens are enriched with `release_evidences.json` question/value labels (`value_meaning`) and mapped to `Finding` nodes with `assertion: present` (excluding default `NA`/`nowhere` values).
  - Ground-truth `PATHOLOGY` and `DIFFERENTIAL_DIAGNOSIS` are stored **only as reference labels** (`reference_labels`), never as observed `Finding`s.
  - Provenance records synthetic origin (`source_dataset: ddxplus_*`, `is_synthetic: True`) and `trust_tier` / review status are preserved explicitly so synthetic test data never mixes with clinical records.
