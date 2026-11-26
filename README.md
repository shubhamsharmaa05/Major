# GraphRAG vs Vector RAG: Comparative Retrieval and Evaluation Platform

A full-stack academic software platform built on top of the HotpotQA comparative retrieval research pipeline (`GraphRAG_Full_Pipeline.ipynb` / `graphrag_full.py`). It preserves the original research logic verbatim while delivering a production-style **FastAPI** backend, a five-page dark-theme **Streamlit** research dashboard, interactive **NetworkX + PyVis** knowledge graph exploration, and an automated **Pytest** suite.

---

## 1. Project Overview

Multi-hop question answering datasets such as **HotpotQA** (200 sampled questions: 100 `bridge` + 100 `comparison`, split into 20 `dev` and 180 `test`) require combining facts across multiple documents. This platform lets you run, inspect, and benchmark three retrieval strategies under an identical **450-word context budget**:

1. **Vector RAG (`baseline`)**: Dense paragraph similarity search (`all-MiniLM-L6-v2`, with TF-IDF fallback) returning the top-5 paragraphs fitted to 450 words.
2. **GraphRAG Experimental (`graph_experimental` / `graph_standalone`)**: Entity linking + multi-hop sentence co-mention graph traversal (1–3 hops) without fallback.
3. **GraphRAG Production (`graph_production` / `graph_fallback`)**: Multi-hop graph traversal that automatically falls back to Vector RAG when entity linking fails or fewer than `min_units` (`2`) graph sentences are retrieved.

---

## 2. Architecture & Preserved Research Logic

- **Preserved Research Core (`graphrag_full.py` & `app/core/`)**: `CFG`, `KG`, `Retriever`, `fit_budget`, `build_prompt`, `parse_output`, `is_correct`, `faithfulness`, `sfr`, `stats_table`, `ablation_table`, and `categorize` are kept logically unchanged.
- **Pickle Index Compatibility (`app/core/graph.py`)**: `_CompatibleIndexUnpickler` resolves `__main__.KG` and `__main__.Embedder` from `graphrag_work/index.pkl` so research indexes built via `python graphrag_full.py build` load cleanly inside FastAPI, Streamlit, and Pytest.
- **FastAPI Backend (`app/main.py`, `app/api/`)**: Serves `/health`, `/query`, `/metrics`, `/metrics/history`, `/dataset/questions`, `/graph/*`, and `/evaluation/summary` with strict validation (`400`, `503`, `504`, `500`), real latency telemetry, and honest mock LLM mode by default.
- **Streamlit Frontend (`app/dashboard/`)**: Five-page dark-theme UI connected to FastAPI over HTTP.

---

## 3. Technology Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn, Pydantic
- **Frontend**: Streamlit, Plotly, PyVis
- **AI & Graph**: Sentence Transformers (`all-MiniLM-L6-v2`), NetworkX, spaCy (`en_core_web_sm`), scikit-learn, SciPy
- **Data & Serialization**: Pandas, JSON, Pickle
- **Testing**: Pytest, FastAPI `TestClient`, `unittest` (`SelfTest`)

---

## 4. Folder Structure

```text
GRAPHRAG/
├── .streamlit/
│   └── config.toml                # Dark theme configuration for Streamlit
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI app factory and state lifecycle
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py              # REST endpoints (/health, /query, /metrics, /graph/*, /evaluation/*)
│   │   └── schemas.py             # Pydantic request/response models
│   ├── core/
│   │   ├── __init__.py
│   │   ├── extraction.py          # CFG, normalization, corpus loader, Embedder
│   │   ├── graph.py               # KG class, compatible unpickler, subgraph & shortest-path helpers
│   │   ├── retrieval.py           # fit_budget, Retriever, QueryService
│   │   ├── llm_client.py          # build_prompt, parse_output, Gemini, HFLocal, Mock
│   │   └── evaluation.py          # is_correct, faithfulness, sfr, stats_table, ablation_table, categorize
│   └── dashboard/
│       ├── __init__.py
│       ├── Home.py                # Navigation entrypoint + Page 1: Overview
│       ├── api_client.py          # FastAPI HTTP client & sidebar health widget
│       ├── theme.py               # Dark UI CSS, metric cards, Plotly layout helpers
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
├── graphrag_full.py               # Extracted standalone research pipeline CLI
├── GraphRAG_Full_Pipeline.ipynb   # Original research notebook (preserved)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 5. Step-by-Step Setup & How to Start (`Kaise Chalu Karna Hai`)

### Step 1: Open PowerShell & Activate Virtual Environment

```powershell
cd e:\GRAPHRAG
python -m venv venv              # Skip if venv already exists
.\venv\Scripts\Activate.ps1
```

*(On Linux/macOS: `python3 -m venv venv && source venv/bin/activate`.)*

### Step 2: Install Dependencies & spaCy Model

```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Step 3: Download HotpotQA Dataset (`hotpot_dev_distractor_v1.json`)

*(Skip if `hotpot_dev_distractor_v1.json` or `graphrag_work\working_set.json` already exists.)*

Try the CMU mirror first:
```powershell
curl.exe -L --fail -o hotpot_dev_distractor_v1.json http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
```

If CMU fails to resolve, export the validation split (7,405 questions) from HuggingFace `hotpotqa/hotpot_qa`:
```powershell
python -c "import json, pandas as pd; from huggingface_hub import HfApi, hf_hub_download; files=[f for f in HfApi().list_repo_files('hotpotqa/hotpot_qa', repo_type='dataset') if 'distractor/validation' in f]; paths=[hf_hub_download('hotpotqa/hotpot_qa', f, repo_type='dataset') for f in files]; df=pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True); out=[dict(_id=r['id'], question=r['question'], answer=r['answer'], type=r['type'], level=r['level'], supporting_facts=[[t, int(s)] for t, s in zip(r['supporting_facts']['title'], r['supporting_facts']['sent_id'])], context=[[t, list(s)] for t, s in zip(r['context']['title'], r['context']['sentences'])]) for _, r in df.iterrows()]; json.dump(out, open('hotpot_dev_distractor_v1.json', 'w', encoding='utf-8')); print(len(out), 'questions saved')"
```

### Step 4: Build Knowledge Graph & Vector Index

*(Skip if `graphrag_work\index.pkl` already exists.)*

```powershell
$env:GRAPHRAG_DIR = "graphrag_work"
python graphrag_full.py build
```

Expected artifacts created in `graphrag_work\`:
- `working_set.json` (200 sampled HotpotQA questions: 100 bridge, 100 comparison)
- `index.pkl` (corpus, `KG`, `Embedder`, paragraph & sentence embedding matrices)
- `graph_stats.json` (`17,174` nodes, `66,867` edges, `8,009` sentences, `embedder: "minilm"`)

### Step 5: Start the FastAPI Backend (Terminal 1)

Make sure no old `graphrag_full.py serve` or `uvicorn` process is occupying port `8000`.

- **Option A — Mock Mode (No API key needed, retrieval evidence + telemetry only):**
  ```powershell
  cd e:\GRAPHRAG
  .\venv\Scripts\Activate.ps1
  $env:HF_HUB_OFFLINE = "1"
  $env:GRAPHRAG_DIR = "graphrag_work"
  $env:LLM_MODE = "mock"
  uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```
- **Option B — Gemini Mode (Generates natural-language answers via Gemini API):**
  ```powershell
  cd e:\GRAPHRAG
  .\venv\Scripts\Activate.ps1
  $env:HF_HUB_OFFLINE = "1"
  $env:GRAPHRAG_DIR = "graphrag_work"
  $env:GEMINI_API_KEY = "your-gemini-api-key"
  $env:GEMINI_MODEL = "gemini-2.5-flash"
  $env:LLM_MODE = "gemini"
  uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```

Wait until you see `Uvicorn running on http://127.0.0.1:8000`. Interactive API docs are at `http://127.0.0.1:8000/docs`.

### Step 6: Start the Streamlit Dashboard (Terminal 2)

Open a **second** PowerShell window:

```powershell
cd e:\GRAPHRAG
.\venv\Scripts\Activate.ps1
streamlit run app/dashboard/Home.py
```

Open **`http://localhost:8501`** in your browser. In the left sidebar under **BACKEND STATUS**, verify it shows **`● ONLINE (v1.0.0)`** with **`Index: Ready`**.

---

## 6. Dashboard Pages Walkthrough (All 5 Pages)

| Sidebar Page | Purpose | What You See |
|---|---|---|
| **Overview** | Platform summary & live status | Dataset questions (`200`), processed questions, graph nodes (`17,174`) & edges (`66,867`), live query count, average latency, GraphRAG fallback rate, and 4 interactive charts |
| **Query Playground** | Test one question in one mode | Custom text box or HotpotQA dropdown, mode selector (`baseline`, `graph_experimental`, `graph_production`), hops slider (`1–3`), answer card, latency/fallback KPIs, and tagged evidence cards (`GRAPH`/`VECTOR`, `HOP`, related entities) |
| **RAG Comparison** | Side-by-side 3-mode comparison | Runs the exact same question through `baseline`, `graph_experimental`, and `graph_production` simultaneously; shows latency bar chart, unit counts, seed entities, graph paths, retrieved context, and offline score if evaluated |
| **Knowledge Graph Explorer** | Interactive graph visualization | Search any entity in the 17k-node graph, explore bounded 1–3 hop neighborhoods (`10–120` nodes) with PyVis, highlight seed entities from a question, and compute shortest paths with co-mention evidence |
| **Evaluation & Analytics** | Benchmark vs live telemetry | Two separate tabs: **(1) Research Evaluation Results** (`main_test.csv`/`main_all.csv`, `stats_test.csv`, `ablation_hops.csv`, `error_categories.csv`) and **(2) Live Application Usage Metrics** (`total_queries`, P50/P95 latency, fallback rate, entity linking failure rate) |

---

## 7. Sample Questions to Test & Expected Outputs

> **Important (Mock Mode vs Gemini Mode):**
> - In **Mock mode** (`LLM_MODE=mock`), the platform performs real retrieval, entity linking, graph traversal, and fallback, and returns **`answer: null`** with retrieved evidence (it never fabricates answers).
> - In **Gemini mode** (`LLM_MODE=gemini`), the LLM reads the retrieved evidence and also fills in **`answer`**.

### Example 1: 2-Hop Bridge Question (Inside `working_set.json`)

**Question to enter:**
```text
What is the population of the city where the Akademisches Kunstmuseum is?
```

**Expected Output:**
- **In `graph_experimental` / `graph_production` (hops = 2):**
  - `seed_entities`: `["Akademisches Kunstmuseum"]`
  - `linked`: `true`
  - `fallback_used`: `false`
  - `evidence_source`: `"graph"`
  - `hop_numbers`: `[1, 2]`
  - `evidence`: ~`7` graph sentences bridging `[Akademisches Kunstmuseum #0]` (*"...is an art museum in Bonn, Germany."*) to Bonn population sentences at Hop 2.
  - `answer`: `"300,000"` in Gemini mode (`null` in Mock mode).
- **In `baseline` (Vector RAG):**
  - `seed_entities`: `[]`
  - `evidence_source`: `"vector"`
  - `hop_numbers`: `[0]`
  - `evidence`: ~`16` vector-ranked sentences up to 450 words.

---

### Example 2: 2-Hop Bridge Question with Multiple Seeds

**Question to enter:**
```text
When was the Chinese American electronic musician and singer who collaborated on the album I Remember born?
```

**Expected Output:**
- `seed_entities`: `["chinese american", "I Remember"]`
- `linked`: `true`, `fallback_used`: `false`
- `evidence_source`: `"graph"`, `hop_numbers`: `[1, 2]`, ~`9` graph sentences starting with `[I Remember (AlunaGeorge album) #2]`.
- `answer` (Gemini mode): `"1989"` (`null` in Mock mode).

---

### Example 3: Comparison Question (`yes/no`)

**Question to enter:**
```text
Are Andrew Stevens and Charles Burnett both American?
```

**Expected Output:**
- `seed_entities`: `["Andrew Stevens", "Charles Burnett", "american"]`
- `linked`: `true`, `fallback_used`: `false`
- `evidence_source`: `"graph"`, `hop_numbers`: `[1, 2]`, ~`10` graph sentences covering both entities (`[Andrew Stevens #0]`, `[Charles Burnett #...]`).
- `answer` (Gemini mode): `"yes"` (`null` in Mock mode).

Another comparison question to try:
```text
are the documentaries Out of Place and The Mosuo Sisters by the same director ?
```
- **Expected seeds**: `["Out of Place", "The Mosuo Sisters"]`, `7` graph sentences, `answer` (Gemini): `"no"`.

---

### Example 4: Out-of-Index / Fallback Behavior Test

**Question to enter:**
```text
Were Scott Derrickson and Ed Wood of the same nationality?
```
*(These entities are in full HotpotQA, not in the 200-question `working_set.json` sample, so this cleanly demonstrates fallback behavior.)*

**Expected Output Comparison:**
- **`graph_experimental`**: `seed_entities: []`, `linked: false`, `fallback_used: false`, `evidence_source: "none"`, `evidence: []` (0 units).
- **`graph_production`**: `seed_entities: []`, `linked: false`, **`fallback_used: true`**, `fallback_reason: "entity_linking_failed"`, **`evidence_source: "vector"`**, `14` fallback vector sentences.
- **`baseline`**: `evidence_source: "vector"`, `14` vector sentences, `fallback_used: false`.

---

### Example 5: Knowledge Graph Explorer Inputs (Page 4)

- **Entity Search**: type `Akademisches`, `Film`, `Andrew`, or `Bonn` -> select node -> adjust `Neighbor Hops` (`1`–`3`) and `Max Subgraph Nodes` (`10`–`120`).
- **Seed Highlighting tab**: paste `Are Andrew Stevens and Charles Burnett both American?` -> click **Link Seeds from Question** -> highlights `Andrew Stevens`, `Charles Burnett`, and `american` in amber.
- **Shortest Path Finder tab**: enter two connected entities from the graph (e.g., `Akademisches Kunstmuseum` and `Bonn`, or `Andrew Stevens` and `American`) -> displays shortest path length, green path highlight, and edge co-mention sentences.

---

### Example 6: Validation & Error Handling Cases

| Input | Endpoint | Expected HTTP Status & Message |
|---|---|---|
| `""` (empty question) | `POST /query` | `400 Bad Request` — `"Question must not be empty or whitespace-only."` |
| `"   \t\n"` (whitespace only) | `POST /query` | `400 Bad Request` — `"Question must not be empty or whitespace-only."` |
| Question > `2000` characters | `POST /query` | `400 Bad Request` — `"Question exceeds maximum allowed length of 2000 characters."` |
| `mode: "invalid_mode"` | `POST /query` | `400 Bad Request` — `"Invalid mode..."` |
| Missing `graphrag_work/index.pkl` | `POST /query` | `503 Service Unavailable` — `"Graph index is missing or not loaded..."` |

---

## 8. Available Retrieval Modes & API Reference

### Retrieval Modes

| API Mode | Research Equivalent | Behavior |
|---|---|---|
| `baseline` | `baseline` | Vector RAG over top-5 paragraphs (450-word budget) |
| `graph_experimental` | `graph_standalone` | GraphRAG entity linking + multi-hop traversal, no vector fallback |
| `graph_production` | `graph_fallback` | GraphRAG with automatic Vector RAG fallback on linking failure or `< 2` graph units |

### Endpoints

- `GET /` — API overview and endpoint links
- `GET /health` — API status (`ok`/`degraded`), `graph_index_available`, `model_available`, `embedder_kind`, `llm_mode`, `version`, `graph_stats`
- `POST /query` — Executes retrieval (+ LLM if enabled) and returns evidence, source, hops, seeds, graph paths, fallback info, and latencies
- `GET /metrics` — Live runtime counts (`total_queries`, `baseline_queries`, `graph_queries`, `fallback_count`, `fallback_rate`, `entity_linking_failure_rate`, `p50_latency_ms`, `p95_latency_ms`)
- `GET /metrics/history` — Recent live query telemetry records
- `GET /dataset/questions` — Questions from `working_set.json`
- `GET /graph/stats`, `/graph/search`, `/graph/subgraph`, `/graph/path` — Knowledge graph exploration
- `GET /evaluation/summary` — Reads offline CSV/Markdown evaluation artifacts from `graphrag_work/results/`

### `curl` / PowerShell API Examples

**Health Check:**
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

**Query (`POST /query`):**
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query `
  -ContentType "application/json" `
  -Body '{"question": "What is the population of the city where the Akademisches Kunstmuseum is?", "mode": "graph_production", "hops": 2}'
```

**Sample JSON Response (Mock Mode):**
```json
{
  "question": "What is the population of the city where the Akademisches Kunstmuseum is?",
  "mode": "graph_production",
  "answer": null,
  "llm_mode": "mock",
  "evidence_source": "graph",
  "hop_numbers": [1, 2],
  "seed_entities": ["Akademisches Kunstmuseum"],
  "linked": true,
  "n_graph_units": 7,
  "fallback_used": false,
  "fallback_reason": null,
  "retrieval_latency_ms": 18.4,
  "total_latency_ms": 18.6,
  "error": null
}
```

**Live Metrics (`GET /metrics`):**
```powershell
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

---

## 9. Running Offline Research Evaluation (200 Questions)

To generate or refresh `graphrag_work\results\` (`main_test.csv`, `main_all.csv`, `stats_test.csv`, `ablation_hops.csv`, `error_categories.csv`, `summary.md`):

```powershell
# With Gemini API key:
$env:HF_HUB_OFFLINE = "1"
$env:GRAPHRAG_DIR = "graphrag_work"
$env:GEMINI_API_KEY = "your-gemini-api-key"
python graphrag_full.py all --llm gemini

# Or retrieval-oracle evaluation without an API key:
python graphrag_full.py run --llm mock
python graphrag_full.py report --llm mock
```

Once complete, refresh **Overview** and **Evaluation & Analytics** in Streamlit to inspect the updated benchmark tables and significance tests.

---

## 10. Automated Testing

All tests run without a `GEMINI_API_KEY`:

```powershell
# 1. Original 9 research self-tests
$env:HF_HUB_OFFLINE = "1"
python graphrag_full.py selftest

# 2. Full Pytest suite (30 tests: API integration, graph, retrieval, edge cases)
pytest tests -v
```

---

## 11. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GRAPHRAG_DIR` | `graphrag_work` | Directory storing `working_set.json`, `index.pkl`, `graph_stats.json`, `cache/`, `results/` |
| `HOTPOT_JSON` | `hotpot_dev_distractor_v1.json` | Path to HotpotQA distractor validation dataset |
| `LLM_MODE` | `mock` (or `gemini` if `GEMINI_API_KEY` set) | Backend answer mode (`mock`, `gemini`, `hf`) |
| `GEMINI_API_KEY` | *(unset)* | Optional Google Gemini API key (not needed for mock mode or tests) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model used when `LLM_MODE=gemini` |
| `GRAPHRAG_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the Streamlit dashboard |
| `HF_HUB_OFFLINE` | *(unset)* | Set to `1` to skip online HuggingFace Hub checks when MiniLM is cached |
| `GRAPHRAG_NO_SPACY` | *(unset)* | Set to `1` to disable spaCy NER during `build` |

---

## 12. Troubleshooting & Known Limitations

- **Dashboard shows `Offline` or old data after code edits**: Stop `uvicorn` (`Ctrl+C`) and restart `uvicorn app.main:app --host 127.0.0.1 --port 8000`, then refresh `http://localhost:8501`.
- **Opening `http://127.0.0.1:8000` shows JSON, not the UI**: Port `8000` is the FastAPI backend (`http://127.0.0.1:8000/docs` for Swagger UI); the visual dashboard runs on Streamlit at `http://localhost:8501`.
- **Slow startup without internet**: Set `$env:HF_HUB_OFFLINE = "1"` before starting `uvicorn` so SentenceTransformers loads cached `all-MiniLM-L6-v2` immediately.
- **Mock LLM Mode**: Returns `answer: null` and retrieval evidence only; it never invents generated answers.
- **200-Question Graph Scope**: `working_set.json` indexes 200 HotpotQA questions (`1,978` paragraphs, `17,174` nodes); questions outside those entities trigger `graph_production` fallback to Vector RAG.
- **Subgraph Rendering Cap**: Page 4 limits displayed nodes (`10–120`, `1–3` hops) to keep PyVis interactive rendering fast.

---

## 13. Cloud Deployment (Hugging Face Spaces Backend + Streamlit Cloud UI)

Because the backend loads PyTorch, `all-MiniLM-L6-v2`, spaCy, and `index.pkl`, deploy the FastAPI backend to **Hugging Face Spaces (Docker, 16 GB Free RAM)** and host the frontend on **Streamlit Community Cloud**:

### Part 1: Deploy Backend on Hugging Face Spaces (Docker)
1. Create a new Space at `https://huggingface.co/new-space` with **SDK = Docker** (Blank template, CPU Basic 16 GB RAM Free).
2. Connect/push this repository (`Dockerfile`, `scripts/bootstrap_and_run.py`, `app/`, `graphrag_full.py`, `requirements.txt`) to the Space.
3. *(Optional)* In Space **Settings → Variables & Secrets**, add `GEMINI_API_KEY` (and `LLM_MODE=gemini`) if you want LLM answer generation instead of mock mode; optionally set `AUTO_MOCK_REPORT=1` to auto-generate mock retrieval evaluation CSVs on first boot.
4. On first startup, `scripts/bootstrap_and_run.py` automatically downloads HotpotQA validation data, builds `index.pkl`, and starts FastAPI on port `7860`.
5. Copy your Space URL (e.g., `https://<your-hf-user>-<space-name>.hf.space`) and verify `https://<your-hf-user>-<space-name>.hf.space/health`.

### Part 2: Deploy Dashboard on Streamlit Community Cloud
1. Open `https://share.streamlit.io` → **Create app** → **Deploy a public app from GitHub**.
2. Set:
   - **Repository**: `shubhamsharmaa05/Major`
   - **Branch**: `feature/software-platform`
   - **Main file path**: `app/dashboard/Home.py`
3. Under **Advanced settings**:
   - **Python version**: `3.12`
   - **Secrets**:
     ```toml
     GRAPHRAG_API_URL = "https://<your-hf-user>-<space-name>.hf.space"
     ```
4. Click **Deploy!**

