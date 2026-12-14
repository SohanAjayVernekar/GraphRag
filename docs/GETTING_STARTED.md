# Getting Started Guide — GraphRAG (PubGraph 3D)

This guide walks through local setup (Windows PowerShell and Linux/macOS), running the 5-phase pipeline, launching **PubGraph 3D**, and preparing for cloud deployment.

---

## 1. Prerequisites

| Requirement | Recommended Version | Notes |
|---|---|---|
| Python | `3.11` | Best wheel support for `scispacy` and `hdbscan` |
| Docker Desktop / Engine | Latest | Runs Neo4j `5.26.0` with APOC & GDS plugins |
| RAM | `8 GB+` | Neo4j container uses `1G–2G` heap + `1G` pagecache |
| LLM Backend | Any supported provider | Free cloud tiers (Groq, Gemini, OpenRouter) or local Ollama |

---

## 2. Clone & Install

### Windows (PowerShell)

```powershell
git clone https://github.com/SohanAjayVernekar/GraphRag.git
cd GraphRag

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

### Linux / macOS

```bash
git clone https://github.com/SohanAjayVernekar/GraphRag.git
cd GraphRag

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

---

## 3. Environment Configuration

Copy `.env.example` to `.env`:

```bash
# Linux / macOS
cp .env.example .env

# Windows PowerShell
Copy-Item .env.example .env
```

Choose one LLM backend in `.env`:

- **Groq (Free Cloud — Recommended)**:
  ```env
  LLM_PROVIDER=groq
  GROQ_API_KEY=your_groq_key
  GROQ_MODEL=qwen/qwen3.8-27b
  ```
- **Google Gemini (Free Cloud)**:
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your_gemini_key
  GEMINI_MODEL=gemini-2.5-flash
  ```
- **Local Ollama (Offline / Private)**:
  ```env
  LLM_PROVIDER=ollama
  OLLAMA_BASE_URL=http://localhost:11434
  OLLAMA_MODEL=qwen3:8b
  ```
  Then pull the model locally: `ollama pull qwen3:8b` and run `ollama serve`.

---

## 4. Start Neo4j Database

```bash
docker compose up -d
docker ps --filter "name=graphrag-neo4j"
```

Wait until the container status shows `(healthy)` (usually 15–30 seconds). Neo4j Browser is available at `http://localhost:7474` (default credentials: `neo4j` / `graphrag123`).

---

## 5. Build the Corpus & Knowledge Graph

```bash
# Phase 1: Build 5,000-abstract corpus, semantic chunks, and UMAP projection
python chunker.py --num-abstracts 5000 --qa-pool-size 500

# Phase 2: Extract biomedical entities and populate Neo4j + vector index
python graph_builder.py --reset
```

Optional CLI testing & evaluation:

```bash
# Phase 3: Single multi-hop query with decomposition + GDS PageRank
python rag_pipeline.py --query "How does metformin affect AMPK signaling?" --decompose --gds

# Phase 4: Full PubMedQA benchmark evaluation
python evaluate.py --num-questions 200 --num-gen-questions 30
```

---

## 6. Launch PubGraph 3D

```bash
streamlit run app.py
```

Open `http://localhost:8501`. Click **Instant demo ✦** on the cover page or sign in with `APP_USERNAME` / `APP_PASSWORD` from `.env`.

---

## 7. Cloud Deployment Notes (Streamlit Community Cloud + Neo4j AuraDB)

To host **PubGraph 3D** online 24/7:

1. **Neo4j AuraDB Free**: Create a free instance at https://console.neo4j.io (supports up to 200k nodes / 400k relationships; the 5,000-abstract corpus uses ~88k nodes and ~229k relationships). Point `NEO4J_URI` to your `neo4j+s://...` URI and run `graph_builder.py --reset`.
2. **Streamlit Community Cloud**: Deploy `SohanAjayVernekar/GraphRag` (`app.py`) at https://share.streamlit.io.
3. **Secrets**: Add `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `LLM_PROVIDER`, and your cloud LLM key (e.g. `GROQ_API_KEY`) in **App Settings $\rightarrow$ Secrets**. `src/config.py` reads `st.secrets` automatically.
4. **GDS Fallback**: AuraDB Free does not bundle the GDS plugin; `src/gds_reranker.py` automatically falls back to vector + graph scores without errors.
