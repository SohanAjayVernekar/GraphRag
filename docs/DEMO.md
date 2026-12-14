# Demonstration Guide — PubGraph 3D (GraphRAG)

PubGraph 3D supports **three demonstration modes** so visitors, reviewers, and researchers can explore the platform with or without configuring a database or LLM API key.

---

## 1. Available Demonstration Modes

| Mode | Requirements | Live Neo4j? | Live LLM? | Best For |
|---|---|---|---|---|
| **1. Standalone Static 3D Preview** (`docs/index.html`) | Any web browser (GitHub Pages or local file) | No (curated JSON subset) | No | Instant zero-install 3D knowledge graph preview |
| **2. Public Demo Mode** (`DEMO_MODE=true` or Neo4j Offline) | Streamlit (`app.py`) — zero API keys or DB | No (curated read-only PubMedQA subset) | No (clearly labeled `[CACHED DEMO ANSWER]`) | Free cloud hosting on Streamlit Community Cloud / HF Spaces |
| **3. Live Research Mode** (`DEMO_MODE=false`) | Neo4j 5.26 (Docker or AuraDB Free) + Groq / Gemini / Ollama / OpenAI | Yes (`5,000` abstracts, `71,291` entities) | Yes (streaming grounded synthesis, rate-limited) | Full multi-hop GraphRAG, Cypher lab, live PDF ingestion |

---

## 2. Supported Features in Public Demo Mode

- **3D Knowledge Universe**: Full Three.js `InstancedMesh` 3D explorer over the curated biomedical subgraph (`Force-Directed`, `Galaxy Clusters`, `Spherical`, `Hierarchical`, `Community`, `Entity Relationship`, `Query-Specific`), with node search fly-to, neighbor focus, FPS HUD, fullscreen, and PNG export.
- **AI Research Assistant (Cached Replay)**: Accepts biomedical questions and returns clearly labeled **`[CACHED DEMO ANSWER]`** responses with retrieved PubMed passages, groundedness scores, and the **6-Stage Retrieval Result Replay**.
- **3D Semantic Embedding Landscape**: GPU-accelerated Three.js `BufferGeometry` + `THREE.Points` projection over curated biomedical topic clusters.
- **Research Analytics & Benchmarks**: Live animated Chart.js bar, radar, donut, and spline charts plus 3D Plotly trade-off view and 10-question PubMedQA answer comparison.
- **Interactive 3D 5-Phase Pipeline & Molecular Viewer**: Explore all 5 architecture phases in 3D and inspect verified RCSB PDB structures (`4CFF`, `4INS`, `1TUP`, `1M17`, `1HHO`) or uploaded `.pdb`/`.cif`/`.sdf` files via local 3Dmol.js.
- **Read-Only Protection**: Document ingestion (`Add a paper`) is disabled in Public Demo Mode so public visitors cannot mutate database state.

---

## 3. Example Biomedical Queries to Try

- *"How does metformin affect AMPK signaling?"*
- *"Does open access endoscopy close the door to an adequately informed patient?"*
- *"Rectal cancer threatening or affecting the prostatic plane: is partial prostatectomy oncologically adequate?"*
- **Concept Path Finder (Live Neo4j Mode)**: `mitochondria` $\rightarrow$ `apoptosis`, `insulin` $\rightarrow$ `inflammation`

---

## 4. Transparency: Live vs. Cached Functionality

- Every precomputed answer in Public Demo Mode is explicitly prefixed with **`[CACHED DEMO ANSWER]`** and accompanied by a persistent workspace banner stating **`Public Demo Mode (Read-Only)`**.
- The landing page 3D universe is labeled **`ILLUSTRATIVE 3D KNOWLEDGE UNIVERSE`** to distinguish it from live Neo4j subgraphs inside the workspace.
- In Live Mode, `PUBLIC_MAX_QUERIES` (default `10` per session) rate-limits live LLM requests to prevent unrestricted API usage on shared deployments.

---

## 5. Cloud Deployment Requirements

See [`docs/DEPLOYMENT.md`](DEPLOYMENT.md) for complete instructions on deploying to **Streamlit Community Cloud**, **Hugging Face Spaces**, and **GitHub Pages**.
