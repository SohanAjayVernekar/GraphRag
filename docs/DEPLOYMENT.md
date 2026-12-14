# Cloud Deployment Guide — PubGraph 3D (GraphRAG)

PubGraph 3D can be deployed publicly for **$0/month** in either **Public Demo Mode** (zero external dependencies) or **Live Cloud Mode** (Neo4j AuraDB Free + Groq/Gemini free tier).

---

## Option 1: Streamlit Community Cloud (Recommended)

### A. Public Demo Mode (Fastest — 2 Minutes, Zero API Keys)

1. Push your repository to GitHub (`SohanAjayVernekar/GraphRag`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select:
   - **Repository**: `SohanAjayVernekar/GraphRag`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **Python version**: `3.11` (automatically detected via `runtime.txt`)
4. Open **Advanced settings $\rightarrow$ Secrets** and paste:
   ```toml
   DEMO_MODE = "true"
   ```
5. Click **Deploy**. Visitors can immediately explore the 3D Knowledge Universe, curated cached Q&A, 3D Semantic Embedding Landscape, Benchmarks, 3D Pipeline Architecture, and Molecular Viewer in read-only mode.

> **Memory Tip**: On Streamlit Community Cloud's 1 GB free container, if installing full `requirements.txt` exceeds build memory due to `scispacy`/`hdbscan`, point your deployment branch's `requirements.txt` to the contents of `requirements-cloud.txt`.

### B. Live Cloud Mode (Neo4j AuraDB Free + Free Groq / Gemini LLM)

1. Create a free **Neo4j AuraDB Free** instance at [console.neo4j.io](https://console.neo4j.io) (supports up to 200k nodes & 400k edges; this 5,000-abstract corpus uses ~88k nodes & ~229k edges).
2. Populate AuraDB once from your local machine:
   ```bash
   NEO4J_URI="neo4j+s://<id>.databases.neo4j.io" NEO4J_PASSWORD="<pwd>" python graph_builder.py --reset
   ```
3. Paste your secrets into **Streamlit Cloud $\rightarrow$ App Settings $\rightarrow$ Secrets** (using `.streamlit/secrets.toml.example` as a template):
   ```toml
   DEMO_MODE = "false"
   PUBLIC_MAX_QUERIES = "10"
   NEO4J_URI = "neo4j+s://<id>.databases.neo4j.io"
   NEO4J_USER = "neo4j"
   NEO4J_PASSWORD = "<your-auradb-password>"
   NEO4J_DATABASE = "neo4j"
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "<your-groq-api-key>"
   GROQ_MODEL = "qwen/qwen3.8-27b"
   ```

---

## Option 2: Hugging Face Spaces (Streamlit SDK)

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) with **SDK: Streamlit** and **CPU basic (free)**.
2. Sync or push this repository (`app.py`, `src/`, `ui/`, `static/vendor/`, `outputs/`, `requirements-cloud.txt` as `requirements.txt`).
3. Under **Settings $\rightarrow$ Variables and secrets**, set `DEMO_MODE=true` (for read-only public demo) or add `NEO4J_*` + `GROQ_API_KEY` + `PUBLIC_MAX_QUERIES=10` for live mode.

---

## Option 3: GitHub Pages (Static 3D Knowledge Graph Preview)

A standalone, zero-backend interactive 3D Knowledge Graph preview is included at **`docs/index.html`**.

1. Go to **GitHub Repository $\rightarrow$ Settings $\rightarrow$ Pages**.
2. Under **Build and deployment $\rightarrow$ Source**, choose **Deploy from a branch**.
3. Select **Branch: `main`**, **Folder: `/docs`**, and click **Save**.
4. Your interactive 3D preview will be served at:
   `https://<your-username>.github.io/GraphRag/`

---

## Security & Resource Safeguards

- **Read-Only Public Demo**: Document ingestion (`Add a paper`) is automatically disabled when `DEMO_MODE=true` or when Neo4j is unreachable.
- **Per-Session Rate Limiting**: `PUBLIC_MAX_QUERIES` (default `10`) caps live LLM calls per browser session to prevent abuse of API quotas.
- **Offline-First Local JS**: Three.js `0.160.0`, Chart.js `4.4.3`, and 3Dmol.js `2.4.2` are bundled under `static/vendor/`, minimizing external CDN failures.
- **No Secrets in Git**: `.env`, `data/ui_preferences.json`, and real credentials are excluded via `.gitignore`.
