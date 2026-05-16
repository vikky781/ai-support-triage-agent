# 🤖 AI Support Triage Agent

An intelligent, multi-domain customer support triage agent that processes real support tickets across **HackerRank**, **Claude (Anthropic)**, and **Visa** using RAG (Retrieval-Augmented Generation), a three-layer safety gate, and calibrated LLM reasoning.

Built for the [HackerRank Orchestrate](https://www.hackerrank.com/) hackathon (May 2026).

---

## Architecture

```
                          ┌────────────────────────┐
                          │   support_tickets.csv  │
                          └───────────┬────────────┘
                                      │
                          ┌───────────▼────────────┐
                          │   For each ticket...    │
                          └───────────┬────────────┘
                                      │
              ┌───────────────────────▼───────────────────────┐
              │              TICKET AGENT PIPELINE             │
              │                                                │
              │  ┌──────────────────────────────────────────┐  │
              │  │ 1. SAFETY PRE-SCREEN                     │  │
              │  │    Regex-based fraud / adversarial /      │  │
              │  │    outage detection — zero cost, instant  │  │
              │  └──────────────────┬───────────────────────┘  │
              │                     │                           │
              │  ┌──────────────────▼───────────────────────┐  │
              │  │ 2. DOMAIN ROUTING                        │  │
              │  │    Classify company via Llama 8B (Groq)   │  │
              │  │    when not specified in the ticket       │  │
              │  └──────────────────┬───────────────────────┘  │
              │                     │                           │
              │  ┌──────────────────▼───────────────────────┐  │
              │  │ 3. RAG RETRIEVAL                         │  │
              │  │    MiniLM embeddings → ChromaDB search    │  │
              │  │    Domain-filtered, top-4 chunks          │  │
              │  └──────────────────┬───────────────────────┘  │
              │                     │                           │
              │  ┌──────────────────▼───────────────────────┐  │
              │  │ 4. LLM REASONING                         │  │
              │  │    Llama 3.3 70B via Groq — reads docs,   │  │
              │  │    decides reply vs escalate, writes       │  │
              │  │    grounded response                      │  │
              │  └──────────────────┬───────────────────────┘  │
              │                     │                           │
              │  ┌──────────────────▼───────────────────────┐  │
              │  │ 5. OUTPUT VALIDATION                     │  │
              │  │    Schema enforcement, product_area       │  │
              │  │    normalization, prompt-leak sanitization │  │
              │  └─────────────────────────────────────────┘  │
              └───────────────────────┬───────────────────────┘
                                      │
                          ┌───────────▼────────────┐
                          │      output.csv        │
                          └────────────────────────┘
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Reasoning LLM** | Llama 3.3 70B (Groq) | Main ticket processing — reads docs, writes grounded responses |
| **Routing LLM** | Llama 3.1 8B (Groq) | Lightweight domain classification for unattributed tickets |
| **Embeddings** | all-MiniLM-L6-v2 (local) | Converts text to vectors for similarity search — runs on CPU, zero API cost |
| **Vector DB** | ChromaDB | Stores and searches document embeddings with cosine similarity |
| **Chunking** | Heading-aware (custom) | Splits markdown docs on `##` headings to keep sections coherent |
| **Safety** | Regex pattern matching | Three-layer gate: fraud detection, adversarial input detection, outage detection |
| **Fallback** | Gemini 2.0 Flash (Google) | Automatic fallback if Groq fails |

---

## Project Structure

```
code/
├── main.py          # CLI entry point, CSV I/O, batch processing
├── agent.py         # 7-step ticket processing pipeline
├── config.py        # All tunable parameters & taxonomy
├── safety.py        # Regex-based safety gate (3 layers)
├── retriever.py     # Corpus loading, chunking, MiniLM embeddings, ChromaDB
├── llm.py           # Groq + Gemini wrappers with retry & fallback
├── prompts.py       # System prompt, 5 calibrated few-shot examples, templates
└── README.md        # Setup instructions

data/                # Support documentation corpus
├── hackerrank/      # 11 categories (screen, interviews, settings, etc.)
├── claude/          # 16 categories (claude-code, privacy, safeguards, etc.)
└── visa/            # Consumer support, fraud, travel, dispute resolution

support_tickets/
├── support_tickets.csv         # 29 production tickets (input)
├── sample_support_tickets.csv  # 10 labeled sample tickets (ground truth)
└── output.csv                  # Agent's predictions
```

---

## Key Design Decisions

### Why no LangChain / LlamaIndex?
Direct API calls for transparency and debuggability. With 29 tickets and clear evaluation criteria, framework abstractions would have hidden failure points.

### Two-tier model strategy
- **8B for routing** — picking HackerRank/Claude/Visa/None is a simple classification task
- **70B for reasoning** — reading docs, judging relevance, and writing grounded responses requires intelligence

This saves expensive API quota for where it matters.

### Heading-aware chunking
The support docs are markdown with `##` section headers. Splitting on headers keeps each chunk semantically coherent — "How to Pause Subscription" stays in one piece instead of being cut mid-sentence.

### Three-layer safety gate
Runs BEFORE any API call. Catches fraud keywords, prompt injection attempts, and outage reports using compiled regex patterns. Zero cost, zero latency, no hallucination possible.

### Calibrated few-shot examples
5 examples derived from sample ground truth, each teaching a specific decision boundary:
- Sensitive topic + docs provide guidance → **reply** (not escalate)
- Account action + docs have steps → **reply** (not escalate)
- Complete outage, no docs → escalate
- Off-topic → reply as invalid

These fixed the 70B model's tendency to over-escalate sensitive topics.

### Deterministic output
`temperature=0.0` on all LLM calls — same input always produces the same output.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up API keys
```bash
cp .env.example .env
# Edit .env with your keys:
#   GOOGLE_API_KEY  → https://aistudio.google.com/
#   GROQ_API_KEY    → https://console.groq.com/
```

### 3. Run (production)
```bash
python code/main.py
```
Processes 29 tickets → writes `support_tickets/output.csv`. Takes ~10 minutes (12s cooldown per ticket to respect rate limits).

### 4. Run (calibration mode)
```bash
python code/main.py --sample --reindex
```
Processes 10 labeled sample tickets for testing.

---

## Output Format

Each ticket produces a structured JSON decision:

```json
{
  "status": "replied | escalated",
  "product_area": "screen | interviews | privacy | ...",
  "request_type": "product_issue | feature_request | bug | invalid",
  "response": "User-facing answer grounded in documentation",
  "justification": "Why this decision was made, referencing specific docs"
}
```

---

## Results

| Metric | Value |
|--------|-------|
| Tickets processed | 29 |
| Replied (auto-resolved) | 12 (41%) |
| Escalated (needs human) | 17 (59%) |
| Hallucinated responses | 0 |
| Total runtime | ~10 minutes |
| API cost | $0 (free tiers only) |

---

## Environment Variables

| Variable | Required | Source |
|----------|----------|--------|
| `GROQ_API_KEY` | Yes | [console.groq.com](https://console.groq.com/) |
| `GOOGLE_API_KEY` | Yes | [aistudio.google.com](https://aistudio.google.com/) |

---

## License

Built for the HackerRank Orchestrate hackathon (May 2026).