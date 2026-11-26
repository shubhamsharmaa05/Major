# GraphRAG vs Vector RAG: Comparative Retrieval and Evaluation Platform

A full-stack software platform built on top of the HotpotQA comparative retrieval research pipeline (`GraphRAG_Full_Pipeline.ipynb` / `graphrag_full.py`). It preserves the original research algorithms verbatim while providing a production-style **FastAPI** backend, an interactive five-page **Streamlit** research dashboard, interactive **NetworkX + PyVis** knowledge graph exploration, and an automated **Pytest** integration and edge-case suite.

---

## Project Overview

Multi-hop question answering datasets such as **HotpotQA** (200 sampled questions: 100 `bridge` + 100 `comparison`, split into 20 `dev` and 180 `test`) require chaining evidence across multiple documents. This platform compares:

1. **Vector RAG (`baseline`)**: Dense paragraph similarity search (`all-MiniLM-L6-v2` with TF-IDF fallback) returning top-`k` paragraphs fitted to a fixed 450-word budget.
2. **GraphRAG Experimental (`graph_experimental` / `graph_standalone`)**: Entity linking + multi-hop sentence co-mention graph traversal (1–3 hops) without vector fallback.
3. **GraphRAG Production (`graph_production` / `graph_fallback`)**: Multi-hop graph traversal that automatically falls back to Vector RAG when entity linking fails or fewer than `min_units` graph sentences are retrieved.

---

## Architecture

- **Preserved Research Core (`graphrag_full.py` & `app/core/`)**: Keeps `CFG`, `KG`, `Retriever`, `fit_budget`, `build_prompt`, `parse_output`, `is_correct`, `faithfulness`, `sfr`, `stats_table`, `ablation_table`, and `categorize` logically unchanged.
- **Compatible Index Loading (`app/core/graph.py`)**: Includes `_CompatibleIndexUnpickler` so `index.pkl` built directly via `python graphrag_full.py build` (`__main__.KG` / `__main__.Embedder`) loads cleanly inside FastAPI, Streamlit, and Pytest.
- **FastAPI Backend (`app/main.py`, `app/api/`)**: Exposes `/health`, `/query`, `/metrics`, `/metrics/history`, `/dataset/questions`, `/graph/stats`, `/graph/search`, `/graph/subgraph`, `/graph/path`, and `/evaluation/summary` with strict input validation, timeout handling, missing-index handling, and mock LLM mode by default.
- **Streamlit Research Dashboard (`app/dashboard/`)**: Five-page dark-theme UI communicating with the FastAPI backend via HTTP.

---

## Technology Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn, Pydantic
- **Frontend**: Streamlit, Plotly, PyVis
- **AI & Graph**: Sentence Transformers (`all-MiniLM-L6-v2`), NetworkX, spaCy (`en_core_web_sm`), scikit-learn, SciPy
- **Data & Serialization**: Pandas, JSON, Pickle
- **Testing**: Pytest, FastAPI `TestClient`, `unittest` (`SelfTest`)

---

## Folder Structure

```text
GRAPHRAG/
├── .streamlit/
│   └── config.toml                # Dark theme configuration for Streamlit
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI app factory and lifespan state
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py              # REST endpoints (/health, /query, /metrics, /graph/*, /evaluation/*)
│   │   └── schemas.py             # Pydantic request/response schemas
│   ├── core/
│   │   ├── __init__.py
│   │   ├── extraction.py          # CFG, text normalization, corpus loader, Embedder
│   │   ├── graph.py               # KG class, compatible unpickler, subgraph & path helpers
│   │   ├── retrieval.py           # fit_budget, Retriever, QueryService
│   │   ├── llm_client.py          # build_prompt, parse_output, Gemini, HFLocal, Mock
│   │   └── evaluation.py          # is_correct, faithfulness, sfr, stats_table, ablation_table, categorize
│   └── dashboard/
│       ├── __init__.py
│       ├── Home.py                # Navigation entrypoint + Page 1: Overview
│       ├── api_client.py          # Backend HTTP client & sidebar health widget
│       ├── theme.py               # Dark UI styles, KPI cards, Plotly layout helpers
│       └── pages/
│           ├── query.py           # Page 2: Query Playground
│           ├── comparison.py      # Page 3: Side-by-Side RAG Comparison
│           ├── graph.py           # Page 4: Knowledge Graph Explorer
│           └── metrics.py         # Page 5: Evaluation & Analytics
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_graph.py
│   ├── test_retrieval.py
│   └── test_edge_cases.py
├── graphrag_full.py               # Extracted standalone research CLI pipeline
├── GraphRAG_Full_Pipeline.ipynb   # Original research notebook (preserved)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation & Virtual Environment Setup

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## Dataset Download

The pipeline expects `hotpot_dev_distractor_v1.json` in the repository root (or configured via `HOTPOT_JSON`).

Try the original CMU URL first:
```powershell
curl.exe -L --fail -o hotpot_dev_distractor_v1.json http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
```

If the CMU mirror is unreachable, generate `hotpot_dev_distractor_v1.json` from the HuggingFace `hotpotqa/hotpot_qa` (`distractor`, `validation` split — 7,405 questions), matching the notebook fallback:
```powershell
python -c "import json, pandas as pd; from huggingface_hub import HfApi, hf_hub_download; files=[f for f in HfApi().list_repo_files('hotpotqa/hotpot_qa', repo_type='dataset') if 'distractor/validation' in f]; paths=[hf_hub_download('hotpotqa/hotpot_qa', f, repo_type='dataset') for f in files]; df=pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True); out=[dict(_id=r['id'], question=r['question'], answer=r['answer'], type=r['type'], level=r['level'], supporting_facts=[[t, int(s)] for t, s in zip(r['supporting_facts']['title'], r['supporting_facts']['sent_id'])], context=[[t, list(s)] for t, s in zip(r['context']['title'], r['context']['sentences'])]) for _, r in df.iterrows()]; json.dump(out, open('hotpot_dev_distractor_v1.json', 'w', encoding='utf-8')); print(len(out), 'questions saved')"
```

---

## Graph Building

Build the 200-question sample (`working_set.json`), knowledge graph (`index.pkl`), and graph statistics (`graph_stats.json`) inside `graphrag_work/`:

```powershell
$env:GRAPHRAG_DIR = "graphrag_work"
python graphrag_full.py build
```

*(Pass `--no-spacy` to build using regex capitalized entity extraction only.)*

Expected artifacts in `graphrag_work/`:
- `working_set.json` (200 sampled HotpotQA questions)
- `index.pkl` (serialized corpus, `KG`, `Embedder`, paragraph & sentence embedding matrices)
- `graph_stats.json` (e.g., `17,174` nodes, `66,867` edges, `8,009` sentences with `spaCy=True`)

*(Optional)* Run offline benchmark evaluation to populate `graphrag_work/results/`:
```powershell
# With Gemini API key:
$env:GEMINI_API_KEY = "your-key"
python graphrag_full.py all --llm gemini

# Or retrieval-oracle evaluation (no API key needed):
python graphrag_full.py run --llm mock
python graphrag_full.py report --llm mock
```

---

## Running Backend & Dashboard

### 1. Start the FastAPI Backend

Runs in **mock LLM mode** by default (no `GEMINI_API_KEY` required):
```powershell
$env:GRAPHRAG_DIR = "graphrag_work"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
*(If your `all-MiniLM-L6-v2` model is already cached and you are offline, set `$env:HF_HUB_OFFLINE = "1"` for instant startup.)*

API docs are available at `http://127.0.0.1:8000/docs`.

### 2. Start the Streamlit Dashboard

Open a second terminal (with `venv` activated):
```powershell
streamlit run app/dashboard/Home.py
```
Open `http://localhost:8501` in your browser.

---

## Available Retrieval Modes

| API Mode | Research Equivalent | Behavior |
|---|---|---|
| `baseline` | `baseline` | Dense Vector RAG over top-5 paragraphs, fitted to 450 words |
| `graph_experimental` | `graph_standalone` | Entity linking + multi-hop KG traversal (1–3 hops), no fallback |
| `graph_production` | `graph_fallback` | Multi-hop KG traversal with automatic fallback to Vector RAG when linking fails or `< 2` graph sentences are found |

---

## API Examples

### `GET /health`
```bash
curl http://127.0.0.1:8000/health
```

### `POST /query`
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Were Scott Derrickson and Ed Wood of the same nationality?\", \"mode\": \"graph_production\"}"
```

### `GET /metrics`
```bash
curl http://127.0.0.1:8000/metrics
```

---

## Testing

All tests run without a `GEMINI_API_KEY`:

```powershell
# Original 9 research self-tests
python graphrag_full.py selftest

# Full Pytest suite (API integration, graph, retrieval, edge cases)
pytest tests -v
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GRAPHRAG_DIR` | `graphrag_work` | Directory for `working_set.json`, `index.pkl`, `graph_stats.json`, `cache/`, and `results/` |
| `HOTPOT_JSON` | `hotpot_dev_distractor_v1.json` | Path to HotpotQA distractor validation JSON |
| `LLM_MODE` | `mock` (or `gemini` if `GEMINI_API_KEY` set) | Backend answer generation mode (`mock`, `gemini`, `hf`) |
| `GEMINI_API_KEY` | *(unset)* | Google Gemini API key (optional; not needed for mock mode or tests) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name when `LLM_MODE=gemini` |
| `GRAPHRAG_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the Streamlit dashboard |
| `HF_HUB_OFFLINE` | *(unset)* | Set to `1` to load cached HuggingFace embeddings without network calls |
| `GRAPHRAG_NO_SPACY` | *(unset)* | Set to `1` to disable spaCy NER during graph building |

---

## Known Limitations

- **Mock LLM Mode**: In mock mode, `POST /query` returns retrieved evidence, seed entities, graph paths, and latency metrics with `answer: null`. It intentionally does not fabricate generated answers.
- **Subgraph Rendering Cap**: The Knowledge Graph Explorer bounds visualizations (10–120 nodes, 1–3 hops) to keep interactive rendering responsive over the 17k-node graph.
- **200-Question Scope**: `working_set.json` indexes 200 sampled HotpotQA questions (1,978 unique paragraphs); entities outside those 200 questions trigger `graph_production` fallback to Vector RAG.
- **Windows Sandbox Note**: `FastAPI TestClient` uses `anyio` socketpairs internally; run `pytest` in a normal local shell environment.
