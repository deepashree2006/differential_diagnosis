# 0002. Shortlist of On-Premise / Private-Cloud LLMs (Phase 0)

Date: 2026-12-19  
Status: Proposed (Candidate shortlist for Phase 2 deployment; hardware & licence sign-off before deployment)  
Owner: Hema (with Poojitha for hardware/serving, Clinical Lead for clinical research review)

---

## Context
Per `docs/ARCHITECTURE.md` (Principles P1, P7) and `docs/team/hema.md` (Phase 0 task 2):
- Patient data must remain inside the hospital trust boundary (on-premise or private cloud under contract).
- The **Proposer** and the **LLM Judges** must come from **different model families** so self-verification bias is minimized (Huang et al., ICLR 2024).
- Both models must support structured JSON output, run on local GPU hardware (e.g., via `vLLM` or `Ollama`), and carry licences allowing hospital research / clinical decision-support evaluation.

---

## Shortlisted Candidate Models (Different Families)

| Role | Candidate Model & Version | Model Family | Licence (Verify Full Text Before Use) | Approximate VRAM (4-bit / FP16) | Context Length | Structured JSON Support | Medical Text & Notes |
|---|---|---|---|---:|---:|---|---|
| **Proposer (Primary)** | `Qwen/Qwen2.5-7B-Instruct` (or `Qwen2.5-14B-Instruct` if >= 24 GB VRAM available) | **Qwen2.5** (Alibaba) | Apache-2.0 (permissive; allows commercial/hospital research) | ~6 GB (Q4) / ~16 GB (FP16) for 7B; ~10 GB (Q4) / ~28 GB (FP16) for 14B | 32k–128k tokens | Strong native JSON schema / guided decoding in vLLM & Ollama | Strong instruction following and multilingual/English reasoning; keeps outputs schema-compliant when constrained. |
| **Judge (Primary)** | `mistralai/Mistral-7B-Instruct-v0.3` | **Mistral** (Mistral AI) | Apache-2.0 (permissive; no special clinical restriction clause) | ~6 GB (Q4) / ~16 GB (FP16) | 32k tokens | Good JSON mode via vLLM guided decoding (`outlines` / `xgrammar`) | Distinct model family from Qwen2.5; concise entailment/contradiction behaviour when given retrieved passages and span-check guardrails. |
| **Judge (Alternative)** | `meta-llama/Llama-3.1-8B-Instruct` | **Llama 3.1** (Meta) | Llama 3.1 Community License (requires attribution & acceptable-use review) | ~6.5 GB (Q4) / ~17 GB (FP16) | 128k tokens | Strong JSON / tool-calling support | Distinct family from Qwen2.5; widely benchmarked in clinical NLP/NLI tasks. Requires accepting Meta community licence terms. |
| **Judge / Medical Alt.** | `google/medgemma-4b-it` (or `gemma-2-9b-it`) | **Gemma** (Google) | Gemma Terms of Use / Health AI Developer Foundations terms (verify clinical research terms) | ~4–8 GB (Q4) / ~9–19 GB (FP16) | 8k–128k tokens | Supported via guided JSON decoding | Domain-adapted medical variant (`MedGemma`); licence terms require explicit review before hospital deployment. |

---

## Decision (Phase 0 Shortlist)
- **Recommended Phase 2 Pair:**
  - **Proposer:** `Qwen/Qwen2.5-7B-Instruct` (or `14B` if a 24–48 GB GPU is provisioned) — **Qwen** family, Apache-2.0.
  - **Judge:** `mistralai/Mistral-7B-Instruct-v0.3` — **Mistral** family, Apache-2.0 (or `Llama-3.1-8B-Instruct` if Meta licence is approved by legal/clinical lead).
- **Why this pair:**
  1. Strictly **different model families** (`Qwen` vs `Mistral`/`Llama`).
  2. Both run on a single workstation/hospital GPU (`16–24 GB` VRAM in 4-bit quantization for both models, or `40–48 GB` in FP16) inside the trust boundary using `vLLM`.
  3. Permissive Apache-2.0 licences avoid downstream hospital-use blockers (still verify exact model card/licence text at download time per `registry/models.yaml`).

---

## Consequences & Next Steps (Phase 2)
- Models remain `status: candidate` in `registry/models.yaml` until Phase 2 hardware is provisioned, weights are downloaded inside the boundary, and exact `sha256` checksums + prompt versions are recorded.
- Neither model generates probabilities (`ARCHITECTURE.md` Principle P4); all scoring remains deterministic in `src/reasoning/`.
