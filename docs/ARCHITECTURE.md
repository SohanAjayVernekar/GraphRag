# System Architecture — GraphRAG (PubGraph 3D)

This document details the verified implementation architecture, data flow, scoring formulas, and design trade-offs of **GraphRAG (PubGraph 3D)**.

---

## 1. End-to-End 5-Phase Pipeline

| Phase | Entrypoint / Modules | Inputs | Outputs |
|---|---|---|---|
| **Phase 1 — Semantic Chunking** | `chunker.py`, `src/data_loader.py` | 4,500 `ccdv/pubmed-summarization` + 500 `qiaojin/PubMedQA` abstracts | `data/abstracts.jsonl`, `data/pubmed_qa_filtered.jsonl`, `data/chunks_*.jsonl`, `outputs/semantic_chunks_umap.{html,png}` |
| **Phase 2 — Knowledge Graph** | `graph_builder.py`, `src/entity_typer.py` | `data/abstracts.jsonl`, `data/chunks_semantic.jsonl` | Neo4j nodes (`Article`, `Chunk`, `Entity`), edges (`HAS_CHUNK`, `MENTIONS`, `SEMANTIC_SIMILAR`), vector & fulltext indexes |
| **Phase 3 — Multi-Hop Retrieval & QA** | `rag_pipeline.py`, `src/llm_client.py` | Natural-language biomedical query | Ranked chunks, reasoning paths, subgraph payload, streamed grounded answer, groundedness score |
| **Phase 4 — Evaluation** | `evaluate.py`, `evaluation.ipynb` | 200 aligned PubMedQA retrieval queries, 30 generation queries | `outputs/evaluation_summary.csv`, `outputs/evaluation_comparison.png`, `outputs/evaluation_metrics.json` |
| **Phase 5 — GDS, Ingestion & 3D UI** | `src/query_decomposer.py`, `src/gds_reranker.py`, `src/ingest.py`, `app.py`, `ui/*` | Live queries, Cypher, entity pairs, uploaded PDFs/TXT | 11-page Streamlit workspace, Three.js 3D subgraphs, Chart.js animations, live Neo4j upserts |

---

## 2. Chunking Strategy (`chunker.py`)

Three chunking pipelines are implemented for controlled ablation:

1. **`fixed_token`**: Splits whitespace tokens into non-overlapping 100-token slices (`chunk_fixed_token`).
2. **`sentence_boundary`**: Uses `pySBD` (`pysbd.Segmenter(language="en", clean=False)`) to merge complete sentences up to 100 tokens (`chunk_sentence_boundary`).
3. **`semantic`**: Embeds individual sentences with `all-MiniLM-L6-v2` (normalized 384-dim vectors) and clusters them using `HDBSCAN(min_cluster_size=2)`. Because short biomedical abstracts (4–10 sentences) frequently produce 0–1 HDBSCAN clusters or high outlier rates, the pipeline falls back to cosine `AgglomerativeClustering(distance_threshold=0.55)` and assigns any remaining `-1` noise sentences to their nearest cluster centroid—preserving 100% of abstract text while keeping topical cohesion.

---

## 3. Knowledge Graph Schema & Indexing (`graph_builder.py`)

### Node Labels & Properties
- `(:Article {article_id, title, pub_date, source})` — 5,000 PubMed abstracts (`500` `pubmed_qa`, `4,500` `scientific_papers`, plus live `user_upload` papers).
- `(:Chunk {chunk_id, article_id, text, strategy, embedding})` — 12,034 semantic chunks storing 384-dim `LIST<FLOAT>` embeddings.
- `(:Entity {name, type})` — 71,291 normalized biomedical entities.

### Relationship Types
- `(:Article)-[:HAS_CHUNK]->(:Chunk)` — 12,034 edges
- `(:Chunk)-[:MENTIONS]->(:Entity)` — 215,745 edges
- `(:Chunk)-[:SEMANTIC_SIMILAR {score}]->(:Chunk)` — 1,265 cross-chunk edges where cosine similarity exceeds `0.85` (`settings.similarity_threshold`)

### Entity Extraction & Semantic Typing
1. `en_core_sci_sm` (SciSpacy) extracts candidate biomedical spans (gracefully falling back to `en_core_web_sm` or `spacy.blank("en")` if unavailable).
2. `normalize_entity_name()` lowercases, strips punctuation, enforces length `3..80`, rejects pure numbers/symbols, and filters 50+ generic scientific stop-entities (`patient`, `study`, `result`, `method`, `level`, `model`, etc.).
3. `src/entity_typer.py` assigns human-readable domain types (`Gene/Protein`, `Drug/Compound`, `Disease/Condition`, `Anatomy/Cell`, `Procedure/Assay`, or `Biomedical Concept`) via domain morphology and lexical cues.

---

## 4. Retrieval, Scoring & GDS Re-Ranking (`rag_pipeline.py`, `src/gds_reranker.py`)

1. **Optional Query Decomposition (`src/query_decomposer.py`)**: Prompts the configured LLM to split complex multi-hop biomedical questions into 1–3 focused JSON sub-questions.
2. **Seed Retrieval**: Queries Neo4j's `chunk_embedding` vector index (`CALL db.index.vector.queryNodes`) for each sub-question, re-scoring every candidate against the original query embedding via `vector.similarity.cosine`. When `hybrid_search=True`, also runs a sanitized Lucene fulltext search (`_sanitize_lucene_query`).
3. **Depth $\le 2$ Graph Expansion**: Expands seed chunks through shared `:Entity` nodes (`MENTIONS`), sibling article passages (`HAS_CHUNK`), and cross-paper `SEMANTIC_SIMILAR` bridges.
4. **Calibrated Hop Scoring (`compute_combined_score`)**: Relevance-gates 1-hop and 2-hop bonuses (requiring query cosine similarity $\ge 0.40$) so generic high-degree hub entities cannot displace rank-1 vector seeds.
5. **Neo4j GDS Centrality (`src/gds_reranker.py`)**: Projects candidate chunks and their `MENTIONS` neighborhoods into an ephemeral in-memory GDS graph (`gds.graph.project`), streams either `gds.pageRank.stream` or `gds.betweenness.stream`, min-max normalizes scores to `[0, 1]`, blends them with `centrality_weight = 0.025`, and drops the temporary projection in a `finally` block. Falls back gracefully if GDS is unavailable (e.g., Neo4j AuraDB Free).

---

## 5. Multi-Provider LLM Layer (`src/llm_client.py`, `src/config.py`)

`src/config.py` resolves configuration from OS environment variables (`.env`) with automatic fallback to Streamlit `st.secrets`. `LLMClient` provides unified synchronous (`chat`) and streaming (`stream_chat`) methods across:

| `LLM_PROVIDER` | Endpoint | Auth Mechanism | Default Model |
|---|---|---|---|
| `groq` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` (OpenAI SDK) | `qwen/qwen3.8-27b` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `GEMINI_API_KEY` (OpenAI SDK) | `gemini-2.5-flash` |
| `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` (OpenAI SDK) | `meta-llama/llama-3.3-70b-instruct:free` |
| `ollama_cloud` | `https://ollama.com/api/chat` | `Authorization: Bearer <OLLAMA_API_KEY>` | `gemma4:31b` |
| `ollama` | `http://localhost:11434/api/chat` | Local (optional Bearer) | `qwen3:8b` |
| `openai` | OpenAI API or `OPENAI_BASE_URL` | `OPENAI_API_KEY` | `gpt-4o-mini` |

`<think>...</think>` blocks from reasoning models are automatically stripped via `_strip_think_tags()`.

---

## 6. Frontend & 3D Rendering Architecture (`app.py`, `ui/`)

- **Fast Browsing vs Heavy ML Isolation**: Browsing pages (`Overview`, `Knowledge graph`, `Concept path finder`, `Entity & paper search`, `Cypher graph lab`, `Architecture & 3D lab`, `System status`) use a lightweight cached `get_neo4j_driver()` (`@st.cache_resource`) with 10-minute cached analytics (`@st.cache_data(ttl=600)`), avoiding PyTorch/SentenceTransformer startup latency until the user runs **Ask Graph** or **Add a paper**.
- **InstancedMesh 3D WebGL Engine (`ui/scene3d.py`)**:
  - **Single-Draw-Call Instancing**: Renders all graph nodes via `THREE.InstancedMesh` and all travelling edge pulses via a second `THREE.InstancedMesh`, with edges batched into `BufferGeometry` `LineSegments` grouped by Neo4j relationship type (`HAS_CHUNK`, `MENTIONS`, `SEMANTIC_SIMILAR`).
  - **7 Scientific Layout Modes**: `Force-Directed Network`, `Galaxy Clusters`, `Spherical Knowledge Graph`, `Hierarchical Research Network`, `Community Clusters`, `Entity Relationship View`, and `Query-Specific Subgraph`, each with centroid auto-centering and camera distance fitting.
  - **4 WebGL Performance Presets**: `Battery Saver`, `Balanced`, `High Quality`, and `Ultra` controlling DPR cap (`1.0–2.0`), glow halos, edge pulse count, distance-based label LOD, live FPS monitor HUD, and proper GPU resource disposal on `pagehide`.
  - **Interactive Research Controls**: In-canvas node search with cinematic camera fly-to, click/tap neighbor isolation + inspector panel, fullscreen toggle, and lossless PNG snapshot export.
- **6-Stage Retrieval Result Replay (`render_retrieval_replay_3d`)**: Replays post-execution retrieval stages (Query Processing $\rightarrow$ Semantic Seed Retrieval $\rightarrow$ Entity Identification $\rightarrow$ Multi-Hop Traversal $\rightarrow$ Evidence Collection $\rightarrow$ Grounded Synthesis) with Play/Pause/Step controls.
- **Offline-First Local JS Asset Bundling & `st.iframe` Runtime (`ui/runtime.py`, `static/vendor/`)**:
  - Vendors pinned copies of **Three.js `0.160.0`** (MIT), **Chart.js `4.4.3`** (MIT), and **3Dmol.js `2.4.2`** (BSD-3-Clause) with full upstream license texts under `static/vendor/`.
  - `get_vendor_script_tag()` loads local bundles first (cached in memory via `@lru_cache`) with an optional CDN fallback, enabling offline 3D graphs, charts, and local molecular structure rendering.
  - `render_html_frame()` uses `st.iframe` on modern Streamlit (`>=1.45` / `1.68.0`, eliminating `st.components.v1.html` deprecation warnings) with automatic fallback to `st.components.v1.html` on legacy Streamlit versions.
  - Persistent performance settings (`load_ui_preferences` / `save_ui_preferences`) store user graphics quality, node/edge caps, embedding scale preset, particle/bloom/reduced-motion toggles, animation speed, label density, and GPU `powerPreference` in `data/ui_preferences.json`.
- **GPU-Accelerated 3D Semantic Embedding Landscape (`ui/scene3d.py`, `app.py`)**: Projects 250 to 12,034 real 384-dimensional `Chunk.embedding` vectors from Neo4j into 3D via cached **PCA** or **UMAP** + KMeans topic clustering, rendered via `THREE.BufferGeometry` + `THREE.Points` with progressive `drawRange` loading, adaptive DPR safeguards (`<24 FPS` step-down), cluster centroid labels, adjustable point size, and GPU buffer disposal on `pagehide`.
- **Optional Molecular Viewer (`ui/molecular.py`)**: Integrates 3Dmol.js to inspect verified RCSB PDB experimental structures or user-uploaded `.pdb`/`.cif`/`.sdf` files (Protein Ribbon, Ball-and-Stick, Space-Filling, Van der Waals Surface) without conflating text NER co-mentions with physical molecular docking.
- **Animated Charts (`ui/charts.py`)**: Uses Chart.js `4.4.3` for count-up donut charts, staggered spline waves, rounded grouped bars, and radial bloom radar charts.
