# Changelog

All notable milestones and changes in **GraphRAG (PubGraph 3D)** are documented in this file based on the repository's Git history.

## [Unreleased]

### Documentation
- Redesigned `README.md` with a custom SVG banner (`docs/assets/banner.svg`), verified Mermaid architecture diagrams, cross-platform setup commands, and verified PubMedQA benchmarks.
- Added `docs/ARCHITECTURE.md`, `docs/GETTING_STARTED.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, and GitHub issue/PR templates.

### UI & Visualization
- Rebranded the interactive Streamlit workspace to **PubGraph 3D**.
- Added Three.js WebGL interactive 3D hero orb and labeled 3D Knowledge Graph subgraph explorer (`ui/scene3d.py`) with pinch-to-zoom, tap-to-inspect, glow halos, color-coded edges, and HUD controls.
- Replaced static Overview and Benchmarks charts with animated Chart.js visualizations (`ui/charts.py`) and a 3D Plotly pipeline trade-off view.
- Streamlined workspace sidebar into a left-aligned, zero-scroll navigation rail and fixed Streamlit header/toolbar overlap.
- Added full iOS Safari / cross-OS responsive CSS (`ui/theme.css`), safe-area insets, 16px anti-zoom inputs, and mobile quick navigation.

### Workspace Pages & Features
- Added **Concept Path Finder** (Neo4j `shortestPath` multi-hop biomedical bridge discovery with 3D bridge subgraph).
- Added **Entity & Paper Search** (live Neo4j entity & abstract browsing with one-click jump to **Ask Graph**).
- Added **Cypher Graph Lab** (read-only Cypher studio with biomedical presets and CSV export).
- Added **Query History & Bookmarks** (session Q&A tracking, subgraph reload, and Markdown/JSON report export).
- Added **System Status** diagnostics page (live Neo4j latency ping, LLM connectivity check, theme accent switcher, and cache refresh).
- Improved page-switching responsiveness by introducing a lightweight cached Neo4j driver (`get_neo4j_driver`) that avoids loading PyTorch for graph browsing pages.

### LLM & Cloud Support
- Added unified multi-provider cloud LLM support in `src/llm_client.py` and `src/config.py`: **Groq** (`qwen/qwen3.8-27b`), **Google Gemini** (`gemini-2.5-flash`), **OpenRouter**, **Ollama Cloud** (`Authorization: Bearer`), **Local Ollama**, and **OpenAI**.
- Added Streamlit `st.secrets` fallback in `src/config.py` for cloud deployments.

## [Initial Release] — 5-Phase GraphRAG Pipeline

### Added
- **Phase 1 (`chunker.py`, `src/data_loader.py`)**: 5,000-abstract PubMed + PubMedQA corpus alignment, fixed-token, sentence-boundary, and HDBSCAN/Agglomerative semantic chunking, plus UMAP cluster validation plots.
- **Phase 2 (`graph_builder.py`, `src/entity_typer.py`)**: Neo4j 5.26 + APOC + GDS schema, SciSpacy `en_core_sci_sm` biomedical NER, stop-entity filtering, semantic typing, 384-dim cosine vector index, and cross-chunk `SEMANTIC_SIMILAR` edges.
- **Phase 3 (`rag_pipeline.py`)**: Vector seed retrieval, optional hybrid Lucene search, depth $\le 2$ graph traversal, grounded answer streaming, and groundedness scoring.
- **Phase 4 (`evaluate.py`, `evaluation.ipynb`)**: Automated PubMedQA evaluation (`Recall@5`, `Recall@10`, `Hit@5`, `Hit@10`, `MRR`, `ROUGE-L`, `BERTScore F1`).
- **Phase 5 (`src/query_decomposer.py`, `src/gds_reranker.py`, `src/ingest.py`, `app.py`)**: Multi-hop LLM query decomposition, Neo4j GDS PageRank/Betweenness centrality re-ranking, live PDF/TXT ingestion, and Streamlit + PyVis workspace.
- **Tests (`tests/test_chunker.py`, `tests/test_pipeline.py`)**: 11 passing unit tests covering chunking, entity normalization, similarity edges, retrieval metrics, hop scoring, query decomposition parsing, entity typing, and Lucene query sanitization.
