# Clinician Screen Sketch & Feedback Log (Phase 0)

Design reference: [`docs/10-output-and-clinician.md`](10-output-and-clinician.md) Part B1–B3 (`docs/team/kusuma.md` Phase 0 task 3).

---

## 1. Initial Screen Sketch (Phase 0 Wireframe)

```text
+--------------------------------------------------------------------------------+
| ESCALATION BANNER (only shown when red flag / threshold / critical lab fires)  |
|  [!] ALERT: Check severe dengue warning signs / urgent clinical review needed   |
+--------------------------------------------------------------------------------+
| PATIENT CONTEXT: 32 M | South India | Monsoon | OPD | Acute fever (Day 4)      |
+--------------------------------------------------------------------------------+
| MUST-NOT-MISS PANEL (Always visible until explicitly ruled out)                |
|  - Severe dengue       [ACTIVE]     Warning signs: check abd pain, vomiting    |
|  - Sepsis              [NO FLAGS]   Vitals stable; rule-out pending if worsens |
|  - Severe malaria      [PENDING]    Rule-out test: Malaria RDT / smear         |
|  - Bacterial meningitis[NO FLAGS]   No neck stiffness, GCS 15                  |
+--------------------------------------------------------------------------------+
| DIFFERENTIAL DIAGNOSIS (Bands, not raw decimals by default)                    |
|  1. Dengue             [HIGH]       [Why?] -> CBC pattern (LR 4.0), retro-orb  |
|  2. Scrub typhus       [MODERATE]   [Why?] -> Paddy work (LR 1.8), platelets   |
|  3. Enteric fever      [LOW]        [Why?] -> ...                              |
|  4. Leptospirosis      [LOW]        [Why?] -> Paddy work, myalgia, no jaundice |
|  Also consider (no KB data): Chikungunya, Acute HIV seroconversion             |
+--------------------------------------------------------------------------------+
| "WHY?" DRAWER (expands per hypothesis)                                         |
|  - Supporting findings (LR, exact source quote / lab value, verifier verdict)  |
|  - Refuting / pertinent negative findings                                      |
|  - Calculation trail: prior -> LRs -> p_raw -> p_calibrated (KB version)       |
+--------------------------------------------------------------------------------+
| RECOMMENDED NEXT STEPS                                                         |
|  Tests:     Dengue NS1 (2 h, available) | Scrub typhus IgM | Malaria RDT/smear |
|  Ask/exam:  Search for eschar | Flood water exposure | Abdominal pain          |
+--------------------------------------------------------------------------------+
| DATA WARNINGS                                                                  |
|  - Eschar: unknown (not examined) | Lab values: OCR confirmed (T4)             |
|  - Unconfirmed T6 facts (if any): 0 used in score                              |
+--------------------------------------------------------------------------------+
| CLINICIAN DECISION                                                             |
|  [Accept]  [Modify]  [Reject]      Reason code: [clinical_judgement v]         |
+--------------------------------------------------------------------------------+
```

---

## 2. Two-Doctor Feedback Log (Offline Review Required Before Phase 0 Sign-Off)

| Reviewer | Role / Setting | What they looked at first | What was missing | What they would ignore / simplify | Changes made to sketch |
|---|---|---|---|---|---|
| Doctor 1 (`PENDING`) | OPD / ED physician | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Doctor 2 (`PENDING`) | OPD / ED physician | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
