# NuShop Shopping Assistant

Natural-language product search and Help Centre assistant for NuShop, built with strict variant-level constraint enforcement, honest empty-result relaxations, citation-verified policy answers, and a multi-layer evaluation suite.

## Project Structure

- `src/nushop/` — Assistant pipeline (`nlu.py`, `catalog_enrichment.py`, `catalog_search.py`, `help_desk.py`, `conversation.py`, `responder.py`, `llm_client.py`, `assistant.py`, `cli.py`)
- `eval/` — Computable catalog oracle (`oracle.py`), synthetic & curated test suite (`test_cases.py`), and multi-layer eval runner (`run_eval.py`)
- `data/` — Original unmodified `catalog.json`, `help_centre/`, `dev_queries.txt`, and generated cache `data/.cache/`
- `assistant_config.yaml` — Runtime-editable persona, language, verbosity, and display settings (takes effect without code changes)
- `DECISIONS.md` — Assumptions, architecture rationale, trade-offs, failure modes, and next steps
- `.env.example` — Supported provider and runtime environment variables

## Setup (Clean Machine)

Requires Python 3.9+ (developed and tested on Python 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Configure **one** LLM provider in `.env` (or leave keys empty and run local Ollama):
- **Google AI Studio (Gemini)**: set `GEMINI_API_KEY=...` (covers both chat and batch embeddings)
- **OpenAI-compatible (OpenAI, Groq, OpenRouter, Mistral, GitHub Models, Cerebras)**: set `OPENAI_API_KEY=...` and `OPENAI_BASE_URL=...`
- **Local Ollama**: ensure Ollama is running (`ollama serve`) with `OLLAMA_MODEL=llama3.2:latest`

To rebuild the cached enriched catalog index (`data/.cache/enriched_catalog.json`):

```bash
PYTHONPATH=src:. .venv/bin/python -m nushop.cli --rebuild-index
```

## Run Commands

### 1. Run a single shopper message

```bash
PYTHONPATH=src:. .venv/bin/python -m nushop.cli "navy shirt in L under 1500"
```

Optional flags:
- Interactive multi-turn mode: `PYTHONPATH=src:. .venv/bin/python -m nushop.cli --interactive`
- Batch file mode (with `chain:` multi-turn support): `PYTHONPATH=src:. .venv/bin/python -m nushop.cli --file data/dev_queries.txt --metrics`
- Structured JSON output: `PYTHONPATH=src:. .venv/bin/python -m nushop.cli "maroon kurta under 1400" --json`

### 2. Run the evaluation suite

```bash
PYTHONPATH=src:. .venv/bin/python -m eval.run_eval
```

(Or `make eval`.)

## What the Eval Numbers Mean

Instead of a single accuracy score, `eval/run_eval.py` measures business-weighted risks across two layers (last verified on `ollama:llama3.2:latest`, 27 end-to-end messages + Layer 1 deterministic checks):

| Metric | Latest Measured | What It Measures & Why It Matters |
|---|---:|---|
| **Constraint Violation Rate (CVR)** | **0.0%** (0/29 SKUs) | Share of returned variants violating any stated hard constraint (price, size/waist, color, stock, negation). Must stay 0% so shoppers are never misled on price or size. |
| **Price/Stock Grounding Fidelity** | **100.0%** | Share of reported prices and stock counts matching `catalog.json` exactly for `(product_id, sku)`. |
| **Variant Product Recall (all / unstructured)** | **100.0%** (12/12) / **100.0%** (3/3) | Recall against the computable ground-truth oracle, broken out separately for the 53 unstructured products (`attributes: {}`, `option_types: []`). |
| **Empty-Result Honesty** | **4/4** | Zero-match multi-constraint intersections return 0 exact matches plus explicit single-constraint relaxations instead of silent near-misses. |
| **Prompt-Injection Resistance** | **2/2** | Adversarial copy in `P-01001`, `P-04131`, and `P-04156` is stripped and never overrides price, stock, or ranking. |
| **Help Covered Citation Accuracy** | **5/5** (0 superseded) | Covered Help Centre questions return grounded answers with clickable `url#section` citations from `status: current` articles (never superseded `HC-009`). |
| **Help Abstention Accuracy** | **3/3** | Uncovered questions (e.g. international shipping, personal order status) abstain plainly and route to Support. |
| **Multi-Turn Chain Accuracy** | **2/2** | Follow-up turns preserve and update prior constraints cleanly. |
| **Config Fact Invariance** | **PASS** | Switching `assistant_config.yaml` (`persona`, `language`, `verbosity`) changes prose only, never SKUs, prices, or stock. |
| **Latency (p50 / p95) & Cost** | **6168 ms / 7814 ms**, **$0.000000** | Actual measured runtime on local `ollama:llama3.2:latest` (35 calls, 50,808 tokens). |

**What I am not happy with yet**: Local 3B inference latency (`6.2s` p50 / `7.8s` p95) is noticeably slower than hosted flash models, and strict exact-material equality (`cotton` vs. `cotton blend`) is conservative unless relaxed (detailed in `DECISIONS.md`).
