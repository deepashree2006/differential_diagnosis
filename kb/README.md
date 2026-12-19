# MedAgents Knowledge Base (`kb/`)

> **CLINICAL SAFETY WARNING:** This knowledge base (`kb-0.1`) is a **research draft** (`0` clinically approved entries). Several fields (`kb/priors.csv`, `kb/local_lab_ranges.csv`, and `alert_threshold_p_calibrated` in `kb/must_not_miss/acute_fever.yaml`) are intentionally `null` pending Clinical Lead review and local facility calibration. **Do not use these files for clinical care.**

---

## Directory & File Guide

| File / Folder | Purpose | Key Columns / Fields |
|---|---|---|
| `priors.csv` | Starting pre-test probabilities by condition, complaint, age band, season, and region. | `condition_id`, `disease_snomed`, `disease_name`, `complaint`, `age_band`, `season`, `region`, `clinical_setting`, `prior` (currently `null` until Clinical Lead calibration), `inpatient_reference_proportion`, `source`, `citation`, `review_status`, `reviewed_by`, `reviewed_on`, `version`, `limitations` |
| `evidence/likelihood_ratios.yaml` | Schema-validated (`schemas/likelihood-ratio.schema.json`) diagnostic accuracy & LR entries (`lr-0001`..`lr-0030`). | `id`, `disease`, `finding`, `finding_group`, `is_group_combined`, `lr_positive`, `lr_negative`, `sensitivity`, `specificity`, `valid_illness_days`, `population`, `source`, `quality`, `reviewed_by`, `version`, `notes` |
| `evidence/lr_study_details.csv` | Study-level metadata, confidence intervals, geographic/clinical setting, and limitations per `lr_id`. | `lr_id`, `source_id`, `confidence_intervals`, `geographic_setting`, `clinical_setting`, `limitations`, `review_status` |
| `evidence/missing_lr_gaps.yaml` | Explicit tracking of missing LRs (`null` values) needed for the Indian acute fever scope. | Condition/finding pairs awaiting literature extraction |
| `finding_groups.yaml` | Groups of correlated findings that must use one combined LR (or max single LR) so naive Bayes does not double-count dependent evidence. | `group_id`, `description`, `target_conditions`, `member_findings`, `combined_lr_available`, `rule` |
| `must_not_miss/acute_fever.yaml` | Dangerous diagnoses that must stay visible until explicitly ruled out (`mnm-sepsis`, `mnm-meningitis`, `mnm-severe-malaria`, `mnm-severe-dengue`). | `id`, `name`, `snomed_code`, `icd10_code`, `red_flag_findings`, `rule_out_criteria`, `immediate_rule_out_or_workup`, `alert_threshold_p_calibrated`, `escalation_action`, `sources` |
| `tests.csv` | Diagnostic test catalogue for the test recommender and timeline checker. | `test_code`, `test_name`, `target_condition_id`, `target_disease`, `sensitivity`, `specificity`, `valid_days`, `cost_inr`, `invasiveness`, `turnaround_hours`, `available_here`, `source_id`, `citation`, `review_status`, `version` |
| `local_lab_ranges.csv` | Local hospital reference and critical ranges per analyte (currently `null` pending lab calibration). | `analyte_code`, `analyte_name`, `unit`, `age_band`, `sex`, `ref_low`, `ref_high`, `critical_low`, `critical_high`, `review_status` |
| `drug_effects.csv` | Source-cited drug/test interaction and ADR notes. | Drug/condition/effect entries with citations |
| `conditions/*.yaml` | Detailed per-condition clinical definitions for all 13 target fever & must-not-miss conditions. | `condition_id`, `condition_identification`, `review_status`, `source_ids` |
| `sources/source_registry.csv` | Verified bibliography (`41` sources) cited across `kb/`. | `source_id`, `title`, `organization_or_authors`, `publication_year`, `url_or_doi`, `population_studied`, `verification_status` |
| `sources/indian_regional_epidemiology.csv` | Reference proportions from Indian hospitalized AFI/AUFI cohorts (not used directly as OPD priors). | Study proportions, regions, caveats |
| `review/clinical_review_queue.csv` & `clinical_review_workflow.md` | Governance queue and two-clinician sign-off procedure. | `review_id`, `item_type`, `status`, `notes` |

---

## Rules
1. **Read-only at runtime:** `src/reasoning/kb.py` validates entries against `schemas/likelihood-ratio.schema.json` on load.
2. **No invented numbers:** Unreported priors, LRs, or local ranges remain `null` until extracted from a cited study or approved by the Clinical Lead and a second clinical reviewer.
3. **Illustrative worked example:** Golden test math for `docs/WORKED-EXAMPLE.md` lives in `eval/golden/worked-example.json` and `tests/reasoning/test_bayesian_engine.py`, kept separate from the cited clinical KB tables here.
