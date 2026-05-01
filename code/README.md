# Support Triage Agent — Code Documentation

## Architecture

```
main.py          → CLI entry point, CSV I/O, orchestration loop
├── config.py    → Environment variables, paths, constants, taxonomy
├── agent.py     → Per-ticket processing pipeline
│   ├── safety.py    → Escalation rules, adversarial detection, risk scoring
│   ├── retriever.py → Corpus loading, chunking, embeddings, ChromaDB vector store
│   ├── llm.py       → Gemini + Groq API abstraction with retry/fallback
│   └── prompts.py   → All prompt templates (system, few-shot, routing)
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up API Keys
```bash
cp .env.example .env
# Edit .env with your actual API keys:
#   GOOGLE_API_KEY  → https://aistudio.google.com/
#   GROQ_API_KEY    → https://console.groq.com/
```

### 3. Run Calibration (Sample Tickets)
```bash
cd code
python main.py --sample --reindex
```
This processes the 10 labeled sample tickets and writes `sample_output.csv`.

### 4. Run Production (Full Tickets)
```bash
cd code
python main.py
```
This processes all 29 tickets from `support_tickets.csv` and writes `output.csv`.

### 5. Force Re-Index
```bash
python main.py --reindex
```
Rebuilds the corpus vector index from scratch.

## Design Decisions

- **No LangChain / LlamaIndex** — Direct API calls for transparency and debuggability.
- **Heading-aware chunking** — Splits markdown on `##` headings, preserving section context.
- **Domain-filtered retrieval** — When the company is known, search is scoped to that corpus only.
- **Three-layer safety** — Hard escalation patterns → adversarial detection → retrieval confidence check.
- **Automatic fallback** — If Gemini fails, falls back to Groq; if Groq fails, falls back to Gemini.
- **Deterministic** — Temperature=0 for all LLM calls.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | Yes | Google AI Studio API key for Gemini models + embeddings |
| `GROQ_API_KEY` | Yes | Groq API key for Llama fallback/utility models |
