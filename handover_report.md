# Project Handover Report: Support Triage Agent

This report provides a complete technical state-of-the-union for a new agent taking over the **HackerRank Orchestrate** challenge.

---

## 1. Project Objective
Build a terminal-based RAG agent to triage 29 support tickets across three domains: **HackerRank**, **Claude**, and **Visa**. Output must include `status` (replied/escalated), `product_area`, `response`, `justification`, and `request_type`.

## 2. Technical Architecture
The system is built as a modular Python pipeline (`code/` directory):
- **`main.py`**: CLI Entry point and CSV I/O.
- **`retriever.py`**: Local embedding engine using `sentence-transformers` (`all-MiniLM-L6-v2`) and **ChromaDB**. Features heading-aware markdown chunking.
- **`safety.py`**: Three-layer validation:
    1. Hard-coded regex escalation patterns (Billing, Fraud, PII).
    2. Adversarial/Prompt-injection detection.
    3. Retrieval confidence thresholding (using cosine distance).
- **`llm.py`**: Abstraction for **Groq** and **Gemini** with automated retry/fallback logic.
- **`config.py`**: Centralized taxonomy mapping (`PRODUCT_AREA_MAP`) and model params.

---

## 3. What is DONE ✅

### Infrastructure
- [x] Full codebase implemented from scratch.
- [x] Local embedding migration (bypassed Gemini API rate limits for bulk indexing).
- [x] Case-insensitive CSV header normalization.
- [x] Multi-provider fallback (Gemini ↔ Groq).

### Logic & Safety
- [x] Implemented domain-aware retrieval (scoping search to specific company sub-folders).
- [x] High-risk escalation triggers (Identity theft, fraud, refunds).
- [x] Adversarial refusal logic (e.g., handles "delete all files" requests).
- [x] **Product Area Normalization**: Added logic to clean messy LLM labels into snake_case identifiers (e.g., `lost_stolen_cards`).

### Execution
- [x] Processed the initial batch of 29 tickets.
- [x] Optimized prompts to fit within Groq's **6,000 TPM** free-tier limit.

---

## 4. Current State & Known Issues ⚠️

### The "Stale Output" Problem
The existing `support_tickets/output.csv` was generated *before* the latest `product_area` normalization and `sentence-transformers` fixes. **It needs a fresh run.**

### Model Downgrade
Due to **100K TPD (Tokens Per Day)** limits on Groq's 70B model, the system is currently using `llama-3.1-8b-instant`.
- **Side Effect**: Reasoning depth is lower.
- **Hallucinations**: 8B has been observed "guessing" advice for vague tickets or hallucinating settings (e.g., Ticket 10 regarding Screen Sharing).

### Retrieval Constraint
To stay under the **6,000 TPM** limit, `TOP_K_RETRIEVAL` is set to **2**. This limits the context available to the model.

---

## 5. What is LEFT TO DO 🛠️ (Prioritized)

### High Priority (Submission Critical)
1. **Re-run Production Batch**: Run `python code/main.py` to regenerate `output.csv` with the new normalization logic.
2. **Git Commit**: The repository is "dirty." Run `git add .` and `git commit -m "Final submission build"` to secure the state.
3. **Verify Dependencies**: Ensure `requirements.txt` is fully inclusive (just added `sentence-transformers`).

### Medium Priority (Score Optimization)
4. **Model Re-Upgrade**: If the Groq quota has reset, change `config.py` back to `llama-3.3-70b-versatile` and `TOP_K_RETRIEVAL = 6` for a final accuracy pass.
5. **Backfill log.txt**: Append a detailed summary of the rate-limit troubleshooting to the global log to prove "AI Fluency."
6. **Vague Ticket Escaltion**: Tune `agent.py` to escalate `company=None` tickets that are too short/vague to retrieve meaningful data.

### Low Priority
7. **README Polish**: Double-check the `code/README.md` for any remaining typos (fixed the "30" vs "29" count).

---

## 6. How to Run
```bash
# In the repo root
pip install -r requirements.txt
python code/main.py --reindex  # To ensure fresh embeddings
python code/main.py           # To generate final output.csv
```
