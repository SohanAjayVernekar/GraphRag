<div align="center">

<picture>
  <img src="docs/assets/banner.svg" alt="GraphRAG · PubGraph 3D — Biomedical Knowledge Graph & Multi-Hop RAG" width="100%" />
</picture>

<br />

<h1>GraphRAG (PubGraph 3D)</h1>

<p><strong>Graph Retrieval-Augmented Generation for Scientific Literature &amp; Biomedical Knowledge Discovery</strong></p>

<p>
  An end-to-end 5-phase biomedical RAG platform combining sentence-level semantic chunking, SciSpacy NER, a Neo4j knowledge graph with 384-dim vector indexing, multi-hop graph expansion, Graph Data Science (GDS) centrality re-ranking, LLM query decomposition, and an interactive 11-page Streamlit + Three.js 3D explorer.
</p>

<p>
  <a href="https://github.com/SohanAjayVernekar/GraphRag/stargazers"><img src="https://img.shields.io/github/stars/SohanAjayVernekar/GraphRag?style=for-the-badge&color=cbbaff&labelColor=17151e" alt="GitHub Stars" /></a>
  <a href="https://github.com/SohanAjayVernekar/GraphRag/network/members"><img src="https://img.shields.io/github/forks/SohanAjayVernekar/GraphRag?style=for-the-badge&color=89d8c7&labelColor=17151e" alt="GitHub Forks" /></a>
  <a href="https://github.com/SohanAjayVernekar/GraphRag/issues"><img src="https://img.shields.io/github/issues/SohanAjayVernekar/GraphRag?style=for-the-badge&color=ffa8ac&labelColor=17151e" alt="GitHub Issues" /></a>
  <a href="https://github.com/SohanAjayVernekar/GraphRag/commits/main"><img src="https://img.shields.io/github/last-commit/SohanAjayVernekar/GraphRag?style=for-the-badge&color=d9f797&labelColor=17151e" alt="Last Commit" /></a>
  <a href="https://github.com/SohanAjayVernekar/GraphRag/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/SohanAjayVernekar/GraphRag/ci.yml?branch=main&style=for-the-badge&color=89d8c7&labelColor=17151e&label=CI" alt="CI Status" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/SohanAjayVernekar/GraphRag?style=for-the-badge&color=efca85&labelColor=17151e" alt="License" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/Neo4j-5.26%20%2B%20APOC%20%2B%20GDS-008CC1?style=flat-square&logo=neo4j&logoColor=white" alt="Neo4j 5.26" />
  <img src="https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Three.js-3D%20WebGL-000000?style=flat-square&logo=threedotjs&logoColor=white" alt="Three.js" />
  <img src="https://img.shields.io/badge/SciSpacy-Biomedical%20NER-09A3D5?style=flat-square&logo=spacy&logoColor=white" alt="SciSpacy" />
  <img src="https://img.shields.io/badge/SentenceTransformers-all--MiniLM--L6--v2-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="SentenceTransformers" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose" />
</p>

<p>
  <a href="#interactive-demo-and-showcase"><strong>Watch 3D Demo</strong></a> &nbsp;·&nbsp;
  <a href="docs/DEMO.md"><strong>Public Demo Guide</strong></a> &nbsp;·&nbsp;
  <a href="docs/index.html"><strong>Standalone 3D Preview</strong></a> &nbsp;·&nbsp;
  <a href="docs/DEPLOYMENT.md"><strong>Cloud Deployment</strong></a> &nbsp;·&nbsp;
  <a href="#getting-started">Run Locally</a> &nbsp;·&nbsp;
  <a href="#dataset-and-evaluation">Benchmarks</a> &nbsp;·&nbsp;
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

</div>

---

## Interactive Demo and Showcase

<div align="center">

![PubGraph 3D Interactive Knowledge Universe Demo](docs/assets/demo/pubgraph3d_demo.gif)

<p><em>Live capture of the InstancedMesh 3D Knowledge Universe orbiting Force-Directed &amp; Galaxy Cluster layouts (measured at 70–144 FPS).</em></p>

<p>
  <a href="docs/DEMO.md"><img src="https://img.shields.io/badge/Launch%20Public%20Demo%20Mode-00D9FF?style=for-the-badge&logo=streamlit&logoColor=050810" alt="Public Demo Mode" /></a>
  <a href="docs/index.html"><img src="https://img.shields.io/badge/Explore%20Standalone%203D%20Graph-8B5CF6?style=for-the-badge&logo=threedotjs&logoColor=white" alt="Standalone 3D Graph" /></a>
  <a href="docs/DEPLOYMENT.md"><img src="https://img.shields.io/badge/Deploy%20Free%20on%20Cloud-10B981?style=for-the-badge&logo=docker&logoColor=white" alt="Cloud Deployment" /></a>
</p>

</div>

> **Zero-Setup Exploration**: Run `DEMO_MODE=true streamlit run app.py` (or deploy to Streamlit Community Cloud / Hugging Face Spaces with `DEMO_MODE="true"`) to explore the curated read-only biomedical graph, cached Q&amp;A replay, GPU 3D embeddings, and 3Dmol.js molecular viewer with **no Neo4j database or API keys required**. For a static browser-only preview, open [`docs/index.html`](docs/index.html) or enable GitHub Pages on `/docs` (see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)).

---

## Project Overview

### What Is GraphRAG?

**Graph Retrieval-Augmented Generation (GraphRAG)** augments dense vector similarity search with a structured **Knowledge Graph**. Rather than treating scientific literature as isolated flat text passages, GraphRAG explicitly models documents, semantically cohesive chunks, biomedical entities, and cross-document similarity relationships as a traversable graph.

### Why Traditional RAG Falls Short on Scientific Literature

Standard vector-only RAG pipelines slice abstracts into fixed-length token windows and retrieve top-$k$ nearest neighbors independently. In biomedical research, this creates four recurring failure modes:

1. **Fragmented Context**: Fixed-token slicing splits experimental findings mid-sentence, degrading answer faithfulness.
2. **Missed Multi-Hop Evidence**: Answering questions that bridge a drug, a molecular pathway, and a clinical condition often requires connecting passages across separate papers that share entities rather than high lexical overlap.
3. **Opaque Retrieval**: Flat cosine similarity rankings offer no structural explanation of *why* two papers relate.
4. **No Global Graph Signal**: Vector search alone ignores structural centrality—whether a passage sits at the intersection of multiple corroborating entities and articles.

### How This Project Solves It

**GraphRAG (PubGraph 3D)** builds a reproducible 5-phase biomedical retrieval and exploration system over **5,000 PubMed abstracts** (`4,500` from `ccdv/pubmed-summarization` + `500` aligned `qiaojin/PubMedQA` abstracts):

- **Topical Semantic Chunking**: Preserves complete scientific thoughts via sentence segmentation (`pySBD`) and embedding clustering (`HDBSCAN` with cosine `AgglomerativeClustering` fallback).
- **Biomedical Entity Graph**: Extracts and normalizes **71,291 biomedical entities** using SciSpacy (`en_core_sci_sm`) and domain-specific semantic typing (`Gene/Protein`, `Disease/Condition`, `Drug/Compound`, `Anatomy/Cell`, `Procedure/Assay`).
- **Hybrid + Multi-Hop Retrieval**: Combines Neo4j 384-dim cosine vector search, optional Lucene full-text search, depth $\le 2$ graph traversal (`MENTIONS`, `HAS_CHUNK`, `SEMANTIC_SIMILAR`), LLM query decomposition, and relevance-gated Neo4j GDS PageRank/Betweenness re-ranking.
- **Interactive 3D Discovery Workspace**: Ships an 11-page Streamlit application (**PubGraph 3D**) with Three.js WebGL 3D subgraphs, shortest-path concept bridge discovery, a read-only Cypher lab, live PDF/abstract ingestion, and automated PubMedQA benchmarking.

### Intended Users & Ecosystem Impact

- **AI/ML Engineers & Researchers**: Studying hybrid vector + knowledge graph retrieval, chunking trade-offs, and GDS centrality calibration on reproducible PubMedQA benchmarks.
- **Biomedical & Bioinformatics Students**: Exploring entity co-mentions, hidden cross-paper paths, and grounded literature synthesis.
- **Open-Source Developers**: Using a clean, modular Python + Neo4j + Streamlit reference architecture that supports both local inference (Ollama) and free/commercial cloud LLM APIs (Groq, Google Gemini, OpenRouter, Ollama Cloud, OpenAI).

---

## Key Features

### Implemented & Verified Features

| Category | Implemented Capabilities | Source |
|---|---|---|
| **Phase 1 · Semantic Chunking** | Three comparable strategies (`fixed_token`, `sentence_boundary`, `semantic` with `pySBD` + `all-MiniLM-L6-v2` + `HDBSCAN` / `AgglomerativeClustering` fallback) and UMAP cluster projections (`HTML` + `PNG`) | [`chunker.py`](chunker.py), [`src/data_loader.py`](src/data_loader.py) |
| **Phase 2 · Knowledge Graph** | Neo4j 5.26 schema (`Article`, `Chunk`, `Entity`), SciSpacy `en_core_sci_sm` NER with stop-entity filtering, rule-based biomedical semantic typing, cross-chunk cosine similarity edges (`> 0.85`), 384-dim cosine vector index, and Lucene fulltext index | [`graph_builder.py`](graph_builder.py), [`src/entity_typer.py`](src/entity_typer.py) |
| **Phase 3 · GraphRAG Pipeline** | Vector seed search, optional hybrid BM25/Lucene search, depth $\le 2$ graph expansion, relevance-gated hop scoring, streaming & batch grounded answer synthesis with `[Article <id>]` citations, and groundedness ratio computation | [`rag_pipeline.py`](rag_pipeline.py), [`src/llm_client.py`](src/llm_client.py) |
| **Phase 4 · Evaluation Suite** | Automated PubMedQA evaluation computing `Recall@5`, `Recall@10`, `Hit@5`, `Hit@10`, `MRR`, `ROUGE-L`, and `BERTScore F1`, exporting CSV/JSON metrics, comparison plots, and an executable Jupyter notebook | [`evaluate.py`](evaluate.py), [`evaluation.ipynb`](evaluation.ipynb) |
| **Phase 5 · Advanced Reasoning** | Multi-hop LLM query decomposition (`decompose_query`) and Neo4j GDS subgraph projection with `PageRank` and `Betweenness` centrality re-ranking (`centrality_weight = 0.025`) | [`src/query_decomposer.py`](src/query_decomposer.py), [`src/gds_reranker.py`](src/gds_reranker.py) |
| **Interactive 11-Page Workspace** | **PubGraph 3D** Streamlit app: Overview dashboard, streamed Ask Graph (with vector-vs-graph comparison, quick prompts, groundedness gauge, copy & bookmark), 3D Three.js labeled subgraph & 2D PyVis explorer, Neo4j `shortestPath` Concept Path Finder, Entity & Paper Search, read-only Cypher Graph Lab, animated Chart.js Benchmarks, UMAP Semantic Map, Live PDF/TXT Paper Ingestion, Session History & Markdown/JSON Reports, and System Status diagnostics | [`app.py`](app.py), [`ui/scene3d.py`](ui/scene3d.py), [`ui/charts.py`](ui/charts.py), [`src/ingest.py`](src/ingest.py) |
| **Multi-Provider LLM Layer** | Unified client supporting **Groq**, **Google Gemini**, **OpenRouter**, **Ollama Cloud** (`Authorization: Bearer`), **Local Ollama**, and **OpenAI** (with `.env` and Streamlit `st.secrets` support) | [`src/llm_client.py`](src/llm_client.py), [`src/config.py`](src/config.py) |
| **Cross-OS & Mobile Support** | Touch-enabled 3D WebGL (drag orbit, two-finger pinch-to-zoom, tap-to-inspect), iOS Safari safe-area & anti-zoom styling, mobile quick-navigation bar, and automated unit tests (`pytest`: 11 passing tests) | [`ui/theme.css`](ui/theme.css), [`tests/`](tests/) |

### Experimental & Planned Features

- **Experimental**: Live PDF/TXT ingestion (`src/ingest.py`) links new documents against existing chunks via Neo4j vector search (`cosine > 0.85`), and falls back gracefully if SciSpacy is not installed in lightweight cloud environments.
- **Planned (Not Yet Implemented)**:
  - Automated CI/CD workflow (GitHub Actions for `pytest` and linting).
  - Pre-configured lean cloud requirements file and Neo4j AuraDB Free migration script for one-click cloud deployment.
  - Fine-grained relation extraction (e.g., `INHIBITS`, `TREATS`, `UPREGULATES`) beyond co-occurrence `MENTIONS` edges.
  - Persistent multi-user authentication and database-backed query history.

---

## GraphRAG vs Traditional RAG

The table below distinguishes general architectural differences from capabilities **directly verified in this repository**:

| Dimension | Traditional Vector-Only RAG | GraphRAG (This Repository) | Verified in Repo? |
|---|---|---|---|
| **Retrieval Methodology** | Top-$k$ dense cosine search over fixed-size text slices | Vector seed search + optional Lucene fulltext + depth $\le 2$ Neo4j traversal (`MENTIONS`, `HAS_CHUNK`, `SEMANTIC_SIMILAR`) | Verified ([`rag_pipeline.py`](rag_pipeline.py)) |
| **Knowledge Representation** | Flat collection of independent text vectors | Typed property graph (`Article`, `Chunk`, `Entity`) with 384-dim embeddings on `Chunk` nodes | Verified ([`graph_builder.py`](graph_builder.py)) |
| **Semantic Relationships** | Implicit in embedding distance only | Explicit `HAS_CHUNK`, `MENTIONS`, and `SEMANTIC_SIMILAR {score}` edges (`cosine > 0.85`) | Verified ([`graph_builder.py`](graph_builder.py)) |
| **Multi-Hop Reasoning** | Single-step nearest-neighbor lookup | Multi-hop traversal up to depth 2, LLM query decomposition into 2–3 sub-questions, and Neo4j `shortestPath` concept bridges | Verified ([`src/query_decomposer.py`](src/query_decomposer.py), [`app.py`](app.py)) |
| **Context Awareness** | Fixed 100-token windows can split sentences mid-thought | Sentence-aware semantic clustering preserves topical units; graph expansion pulls complementary passages | Verified ([`chunker.py`](chunker.py), `ROUGE-L`: `0.1965 -> 0.2107`) |
| **Ranking & Centrality** | Similarity score only | Relevance-gated hop bonus + Neo4j GDS `PageRank` / `Betweenness` subgraph centrality | Verified ([`src/gds_reranker.py`](src/gds_reranker.py), `MRR`: `0.9086 -> 0.9302`) |
| **Explainability** | Returned text snippets only | Interactive 3D/2D subgraph, multi-hop reasoning path list, entity inspector, and groundedness overlap score | Verified ([`app.py`](app.py), [`ui/scene3d.py`](ui/scene3d.py)) |
| **Causal / Typed Relations** | Not modeled | Currently models co-occurrence (`MENTIONS`) and similarity (`SEMANTIC_SIMILAR`); typed biomedical predicates (e.g., `TREATS`) are planned | Planned extension |

---

## System Architecture

All diagrams below reflect the exact modules, data stores, and runtime calls implemented in this repository. For deeper technical notes, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Data["Corpus & Live Input"]
        PM["ccdv/pubmed-summarization<br/>(4,500 Abstracts)"]
        PQA["qiaojin/PubMedQA pqa_labeled<br/>(500 Aligned Abstracts + QA)"]
        PDF["Live User Upload<br/>(PDF / TXT / Abstract)"]
    end

    subgraph Indexing["Offline & Live Indexing Pipelines"]
        CH["chunker.py<br/>pySBD + all-MiniLM-L6-v2<br/>HDBSCAN / Agglomerative"]
        GB["graph_builder.py & src/ingest.py<br/>SciSpacy NER + Entity Typer<br/>Cosine Similarity > 0.85"]
    end

    subgraph Storage["Neo4j 5.26 Knowledge Graph"]
        KG[("Articles · Chunks · Entities<br/>HAS_CHUNK · MENTIONS · SEMANTIC_SIMILAR")]
        VI["Vector Index: chunk_embedding<br/>(384-dim cosine)"]
        FT["Lucene Fulltext Index"]
        GDS["Neo4j GDS<br/>PageRank & Betweenness"]
    end

    subgraph Runtime["Retrieval, Synthesis & Evaluation"]
        RP["rag_pipeline.py<br/>Hybrid Seed + Depth ≤ 2 Expansion<br/>+ Query Decomposition + GDS Rerank"]
        LLM["src/llm_client.py<br/>Groq · Gemini · OpenRouter<br/>Ollama Cloud · Local Ollama · OpenAI"]
        EV["evaluate.py<br/>Recall@K · Hit@K · MRR<br/>ROUGE-L · BERTScore F1"]
    end

    subgraph UI["PubGraph 3D Frontend (app.py)"]
        ST["Streamlit 11-Page Workspace"]
        V3D["ui/scene3d.py (Three.js 3D)<br/>& PyVis 2D Subgraphs"]
        VCH["ui/charts.py (Chart.js)<br/>& Plotly Visualizations"]
    end

    PM & PQA --> CH --> GB --> KG
    PDF --> GB
    KG --- VI
    KG --- FT
    KG --- GDS
    ST --> RP
    RP <--> KG
    RP <--> GDS
    RP <--> LLM
    RP --> EV
    ST --- V3D
    ST --- VCH
```

### 2. Document Ingestion, Entity Extraction & Knowledge Graph Construction

```mermaid
flowchart LR
    A["Raw Abstract / Uploaded PDF<br/>(pypdf / data_loader.py)"] --> B["Sentence Segmentation<br/>(pySBD)"]
    B --> C["Sentence Embeddings<br/>(all-MiniLM-L6-v2, 384-dim)"]
    C --> D["Topical Clustering<br/>HDBSCAN -> Agglomerative Fallback"]
    D --> E["Semantic Chunks<br/>(12,034 Chunks)"]
    E --> F["SciSpacy NER<br/>(en_core_sci_sm)"]
    F --> G["Normalize & Filter<br/>Stop-Entities"]
    G --> H["Semantic Typing<br/>(src/entity_typer.py)"]
    E --> I["Chunk Embeddings &<br/>Pairwise Cosine > 0.85"]
    H --> J[("Neo4j Batch Upsert<br/>(:Article)-[:HAS_CHUNK]->(:Chunk)<br/>(:Chunk)-[:MENTIONS]->(:Entity)<br/>(:Chunk)-[:SEMANTIC_SIMILAR]->(:Chunk)")]
    I --> J
```

### 3. Query Processing, Multi-Hop Retrieval & Grounded Generation

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit UI (app.py)
    participant Pipe as GraphRAGPipeline (rag_pipeline.py)
    participant Decomp as QueryDecomposer
    participant Neo as Neo4j 5.26 + GDS
    participant LLM as LLMClient (Groq/Gemini/Ollama/OpenAI)

    User->>App: Submit biomedical question + pipeline settings
    App->>Pipe: retrieve_with_details(query, top_k, expand_graph, decompose, gds_rerank, hybrid_search)
    opt Query Decomposition Enabled
        Pipe->>Decomp: decompose_query(query)
        Decomp->>LLM: Generate 2-3 focused sub-questions (JSON)
        LLM-->>Decomp: Sub-questions list
    end
    Pipe->>Neo: db.index.vector.queryNodes(chunk_embedding, k, emb)
    opt Hybrid Search Enabled
        Pipe->>Neo: Lucene fulltext search on Chunk(text)
    end
    opt Graph Expansion Enabled (Depth <= 2)
        Pipe->>Neo: Traverse MENTIONS, HAS_CHUNK, SEMANTIC_SIMILAR
        Neo-->>Pipe: Candidate chunks + shared entity counts + reasoning paths
    end
    opt GDS Re-ranking Enabled
        Pipe->>Neo: gds.graph.project + pageRank / betweenness stream
        Neo-->>Pipe: Normalized centrality scores (weight = 0.025)
    end
    Pipe-->>App: Ranked chunks + subgraph + reasoning paths
    App->>Pipe: generate_stream(query, chunks)
    Pipe->>LLM: Grounded prompt with [Article <id>] context
    LLM-->>App: Streamed grounded biomedical answer
    App->>Pipe: compute_groundedness(answer, chunks)
    App-->>User: Streamed answer, groundedness meter, evidence & 3D subgraph
```

### 4. Knowledge Graph Schema (Neo4j)

```mermaid
erDiagram
    ARTICLE {
        string article_id PK
        string title
        string pub_date
        string source
    }
    CHUNK {
        string chunk_id PK
        string article_id FK
        string text
        string strategy
        float[] embedding "384-dim cosine vector index"
    }
    ENTITY {
        string name PK
        string type "Gene/Protein | Disease/Condition | Drug/Compound | Anatomy/Cell | Procedure/Assay | Biomedical Concept"
    }

    ARTICLE ||--o{ CHUNK : "HAS_CHUNK (12,034)"
    CHUNK }o--o{ ENTITY : "MENTIONS (215,745)"
    CHUNK }o--o{ CHUNK : "SEMANTIC_SIMILAR {score > 0.85} (1,265)"
```

---

## Technology Stack

| Category | Technology | Role in This Repository |
|---|---|---|
| **Frontend & UI** | Streamlit (`>=1.32.0`), Custom CSS (`ui/theme.css`) | 11-page interactive workspace (**PubGraph 3D**), responsive desktop/iOS layout, sidebar navigation, streaming UI |
| **3D & 2D Visualization** | Three.js `0.160.0` (WebGL), PyVis (`>=0.3.2`), Chart.js `4.4.3`, Plotly (`>=5.18.0`) | Interactive 3D labeled knowledge graphs with pinch-zoom/tap-inspect (`ui/scene3d.py`), 2D force graphs, animated donut/bar/radar/spline charts (`ui/charts.py`), 3D trade-off scatter plots |
| **Backend & Orchestration** | Python `3.11`, `python-dotenv`, `requests`, `pypdf` | Pipeline orchestration (`rag_pipeline.py`, `graph_builder.py`, `chunker.py`, `src/ingest.py`), PDF extraction, environment & `st.secrets` configuration (`src/config.py`) |
| **Graph Database & Vector Search** | Neo4j `5.26.0` (Docker) + APOC + Graph Data Science (GDS) | Property graph storage, native 384-dim cosine vector index (`chunk_embedding`), Lucene fulltext index, `shortestPath` bridge queries, and GDS PageRank/Betweenness |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim), PyTorch | Dense encoding for sentence clustering, chunk vector indexing, cosine similarity edges, and query retrieval |
| **NLP & Biomedical NER** | `spaCy` (`3.7.x`), `scispacy` (`en_core_sci_sm`), `pySBD`, `src/entity_typer.py` | Scientific sentence segmentation, biomedical entity extraction, noise filtering, and domain semantic typing |
| **Clustering & Dimensionality Reduction** | `hdbscan`, `scikit-learn`, `umap-learn` | Topical sentence clustering (HDBSCAN + Agglomerative fallback) and 2D UMAP semantic chunk space visualization |
| **LLM Inference Layer** | `openai` SDK, REST `/api/chat` (`src/llm_client.py`) | Unified sync & streaming interface for Groq, Google Gemini, OpenRouter, Ollama Cloud, local Ollama, and OpenAI |
| **Evaluation & Metrics** | `rouge-score`, `bert-score` (`distilbert-base-uncased`), `nbformat`, `datasets` | PubMedQA benchmark evaluation (`evaluate.py`) and reproducible notebook generation (`evaluation.ipynb`) |
| **Infrastructure & Testing** | Docker Compose (`docker-compose.yml`), `pytest` (`tests/`) | Reproducible Neo4j container with healthchecks and unit test suite (`11` passing tests) |

---

## Screenshots and Demonstration

All screenshots below are genuine live captures from **PubGraph 3D** running against Neo4j 5.26 (`5,000` PubMed abstracts, `12,034` chunks, `71,291` entities, `229,044` relationships) using local vendored Three.js, Chart.js, and 3Dmol.js inside `st.iframe`.

| 3D Scientific Landing Page | Research Command Center (Overview) |
|---|---|
| ![Landing Page](docs/assets/demo/01_landing_page.png) | ![Research Dashboard](docs/assets/demo/02_research_dashboard.png) |

| Advanced 3D Knowledge Universe | AI Research Assistant & 6-Stage Replay |
|---|---|
| ![3D Knowledge Universe](docs/assets/demo/03_knowledge_universe_3d.png) | ![AI Research Assistant](docs/assets/demo/04_ai_research_assistant.png) |

| 3D GPU Semantic Embedding Landscape (2,000 pts · 73 FPS) | Molecular Explorer (4CFF Human AMPK · 3Dmol.js) |
|---|---|
| ![3D Semantic Embedding Landscape](docs/assets/demo/05_semantic_embedding_landscape.png) | ![Molecular Explorer](docs/assets/demo/06_molecular_explorer.png) |

| Research Analytics & Animated Benchmarks | Responsive Mobile Interface (390×844) |
|---|---|
| ![Research Analytics](docs/assets/demo/07_research_analytics.png) | ![Mobile Interface](docs/assets/demo/08_mobile_interface.png) |

| Interactive 3D 5-Phase Pipeline Architecture | Offline Local Assets & Performance Settings |
|---|---|
| ![3D Pipeline Architecture](docs/assets/screenshots/architecture_3d.png) | ![Performance Settings](docs/assets/screenshots/performance_settings.png) |

---

## Getting Started

For an expanded step-by-step walkthrough (including cloud deployment notes), see [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md).

### Prerequisites & System Requirements

- **Python**: `3.11` (recommended for `scispacy` and `hdbscan` wheel compatibility)
- **Docker Desktop** (or Docker Engine with Compose plugin) for Neo4j 5.26 + APOC + GDS
- **RAM**: 8 GB minimum recommended (Neo4j heap is configured at `1G–2G` + `1G` pagecache in `docker-compose.yml`)
- **LLM Access**: Either a free cloud API key (**Groq**, **Google Gemini**, **OpenRouter**), **Ollama Cloud**, **OpenAI**, or **Local Ollama** (`qwen3:8b`)

### 1. Clone the Repository

```bash
git clone https://github.com/SohanAjayVernekar/GraphRag.git
cd GraphRag
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

*(Or with [`uv`](https://docs.astral.sh/uv/):)*

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

**Linux / macOS:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your chosen LLM provider and Neo4j credentials:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

Key settings in `.env` (never commit `.env` to Git):

```env
# Neo4j Connection (matches docker-compose.yml defaults)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=graphrag123
NEO4J_DATABASE=neo4j

# LLM Provider: "groq" | "gemini" | "openrouter" | "ollama_cloud" | "ollama" | "openai"
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=qwen/qwen3.8-27b

# Demo UI Login Credentials
APP_USERNAME=researcher
APP_PASSWORD=graphrag123
```

### 4. Start Neo4j (with APOC & Graph Data Science)

```bash
docker compose up -d
```

Verify Neo4j is healthy at `http://localhost:7474` (`bolt://localhost:7687`).

### 5. Run the Data & Graph Pipelines

**Windows (PowerShell):**
```powershell
# Phase 1: Download & align 5,000 PubMed abstracts, run semantic chunking & UMAP plot
.\.venv\Scripts\python.exe chunker.py --num-abstracts 5000 --qa-pool-size 500

# Phase 2: Extract SciSpacy entities, compute similarity edges, and build Neo4j graph
.\.venv\Scripts\python.exe graph_builder.py --reset

# Phase 3 (Optional CLI): Run 10-question comparison or single query
.\.venv\Scripts\python.exe rag_pipeline.py --compare-10
.\.venv\Scripts\python.exe rag_pipeline.py --query "How does metformin affect AMPK signaling?" --decompose --gds

# Phase 4 (Optional): Full PubMedQA evaluation (200 retrieval / 30 generation)
.\.venv\Scripts\python.exe evaluate.py --num-questions 200 --num-gen-questions 30
```

**Linux / macOS:**
```bash
python chunker.py --num-abstracts 5000 --qa-pool-size 500
python graph_builder.py --reset
python rag_pipeline.py --query "How does metformin affect AMPK signaling?" --decompose --gds
```

### 6. Launch the Interactive PubGraph 3D Web App

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

**Linux / macOS:**
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. Use **Instant demo ✦** or sign in with your configured `APP_USERNAME` / `APP_PASSWORD`.

### 7. Run the Unit Test Suite

```bash
pytest -q
```

### Example Queries to Try

- *"Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?"*
- *"How does metformin affect AMPK signaling?"*
- *"What connects chronic inflammation to insulin resistance?"*
- *"Does open access endoscopy close the door to an adequately informed patient?"*
- **Concept Path Finder**: `mitochondria` $\rightarrow$ `apoptosis` or `insulin` $\rightarrow$ `inflammation`

### Common Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Live corpus counts are unavailable` | Neo4j container is not running or still booting | Run `docker compose up -d`, wait for `healthy` status (`docker ps`), then click **System status $\rightarrow$ Refresh live graph cache** |
| `402 Payment Required` on Ollama Cloud | Ollama Cloud account needs credits/plan | Add credits at `ollama.com/plans` or switch `LLM_PROVIDER=groq` / `gemini` / `ollama` (local) in `.env` |
| `OSError: Can't find model 'en_core_sci_sm'` | SciSpacy model wheel not installed | Install `en_core_sci_sm-0.5.4.tar.gz` from the step above (pipeline falls back to `en_core_web_sm` / blank English tokenizer otherwise) |
| Slow first query in **Ask Graph** | First-time download/load of `all-MiniLM-L6-v2` | Subsequent queries reuse `@st.cache_resource`; Neo4j browsing pages use a lightweight driver without loading PyTorch |

---

## Project Structure

```text
GraphRag/
├── app.py                        # 11-page PubGraph 3D Streamlit application
├── chunker.py                    # Phase 1: Fixed, sentence-boundary, and semantic chunking + UMAP
├── graph_builder.py              # Phase 2: SciSpacy NER, cosine similarity edges, Neo4j loader
├── rag_pipeline.py               # Phase 3: Hybrid + multi-hop GraphRAG retrieval & synthesis CLI/API
├── evaluate.py                   # Phase 4: PubMedQA Recall@K, Hit@K, MRR, ROUGE-L, BERTScore evaluator
├── evaluation.ipynb              # Generated evaluation analysis notebook
├── docker-compose.yml            # Neo4j 5.26 + APOC + Graph Data Science container config
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template (no secrets)
├── CITATION.cff                  # Machine-readable academic citation metadata
├── CONTRIBUTING.md               # Contribution workflow and coding standards
├── CODE_OF_CONDUCT.md            # Community standards
├── SECURITY.md                   # Security policy and vulnerability reporting
├── CHANGELOG.md                  # Release and milestone history
├── src/
│   ├── config.py                 # Centralized settings loader (.env + Streamlit secrets)
│   ├── data_loader.py            # PubMed + PubMedQA corpus alignment loader
│   ├── entity_typer.py           # Biomedical entity semantic type classifier
│   ├── gds_reranker.py           # Neo4j GDS PageRank & Betweenness centrality re-ranking
│   ├── ingest.py                 # Live PDF/TXT semantic chunking, NER, and Neo4j upsert
│   ├── llm_client.py             # Multi-provider sync & streaming LLM client
│   └── query_decomposer.py       # Lightweight LLM multi-hop query decomposer
├── ui/
│   ├── scene3d.py                # Three.js WebGL 3D hero orb & labeled 3D subgraph viewer
│   ├── charts.py                 # Animated Chart.js donut, spline, bar, and radar components
│   └── theme.css                 # Dark editorial theme, animations, and iOS/mobile responsive CSS
├── tests/
│   ├── test_chunker.py           # Unit tests for Phase 1 chunking strategies
│   └── test_pipeline.py          # Unit tests for NER normalization, scoring, metrics, and Lucene sanitization
├── docs/
│   ├── ARCHITECTURE.md           # Deep-dive technical architecture & design decisions
│   ├── GETTING_STARTED.md        # Detailed setup, Neo4j, and cloud deployment guide
│   └── assets/
│       └── banner.svg            # Custom dark-theme SVG repository banner
└── .github/
    ├── ISSUE_TEMPLATE/           # Bug report and feature request templates
    └── PULL_REQUEST_TEMPLATE.md  # Pull request checklist
```

---

## Scientific Research Applications

### Supported Applications (Available Today)

- **Biomedical Literature Question Answering**: Grounded synthesis with `[Article <id>]` provenance and lexical groundedness verification over PubMed abstracts.
- **Hidden Concept Bridge Discovery**: Finding shortest multi-hop paths across separate studies connecting genes, proteins, drugs, and diseases via Neo4j `shortestPath`.
- **Interactive Knowledge Graph Exploration**: Orbiting entity-chunk-article neighborhoods in 3D WebGL or 2D force-directed layouts and inspecting all passages mentioning a concept.
- **Ad-Hoc Paper Ingestion & Analysis**: Uploading new PDF or TXT abstracts to immediately index their chunks, entities, and cross-corpus semantic links into Neo4j.
- **Retrieval & Chunking Research**: Comparing fixed-token, semantic vector, graph-expanded, and GDS centrality re-ranked pipelines on PubMedQA metrics.

### Potential Future Applications (Not Yet Implemented)

- Full-text PMC article indexing (beyond abstracts) with section-aware citations (Methods, Results, Limitations).
- Typed causal/mechanistic relation extraction (e.g., drug–target inhibition or gene–disease association graphs).
- Systematic review screening workflows and automated evidence synthesis tables.

---

## Dataset and Evaluation

### Dataset Construction (`src/data_loader.py`)

Public Parquet mirrors of `scientific_papers/pubmed` (`ccdv/pubmed-summarization`) omit PubMed IDs (`pubid`). To preserve realistic retrieval difficulty over 5,000 abstracts while guaranteeing exact ground-truth QA alignment, the corpus blends:

- **500** labeled abstracts from **`qiaojin/PubMedQA`** (`pqa_labeled`, preserving exact `pubid`s, questions, and gold long answers)
- **4,500** distractor abstracts streamed from **`ccdv/pubmed-summarization`**

### Knowledge Graph Statistics (Built Corpus)

- **Nodes**: `5,000` `:Article` · `12,034` `:Chunk` (`384`-dim embeddings) · `71,291` `:Entity` (SciSpacy `en_core_sci_sm`)
- **Relationships**: `12,034` `:HAS_CHUNK` · `215,745` `:MENTIONS` · `1,265` `:SEMANTIC_SIMILAR` (`cosine > 0.85`)

### Verified Evaluation Results (`outputs/evaluation_summary.csv`)

Evaluated on **200** aligned PubMedQA questions for retrieval and **30** questions for generation (`qwen3:8b`, `distilbert-base-uncased` BERTScore):

| Configuration | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Token Baseline (Vector Only) | 0.7250 | 0.7675 | 0.975 | 0.980 | 0.9669 | 0.1965 | 0.7987 |
| Semantic Chunks (Vector Only) | 0.5607 | 0.6101 | 0.940 | 0.945 | 0.9086 | 0.1978 | 0.7940 |
| **Semantic + Graph Expansion (Depth $\le$ 2)** | **0.5703** | **0.6230** | **0.960** | **0.965** | **0.9278** | **0.2107** | **0.8027** |
| Semantic + Graph + GDS PageRank | 0.5620 | 0.6171 | 0.960 | 0.965 | **0.9302** | 0.2097 | 0.8014 |

### Key Empirical Observations

1. **Graph Expansion Lifts Generation Quality Above Fixed-Token Baseline**: While 100-token slices achieve higher chunk-level recall when an abstract splits into fewer chunks, they break sentences mid-thought. Semantic chunks + depth $\le 2$ graph expansion preserve cohesive topical units and retrieve complementary evidence, yielding the highest **ROUGE-L** (`0.2107`) and **BERTScore F1** (`0.8027`).
2. **Calibrated GDS Centrality Improves Ranking (`MRR`)**: Relevance-gated GDS PageRank (`centrality_weight = 0.025`) combined with stop-entity filtering lifted semantic-chunk **MRR** from `0.9086` to `0.9302` (`+2.38%`) without letting generic high-degree terms displace rank-1 vector seeds.

---

## Development Roadmap

### Completed Milestones

- [x] Phase 1: Fixed-token, sentence-boundary, and HDBSCAN/Agglomerative semantic chunking + UMAP projection
- [x] Phase 2: Neo4j 5.26 knowledge graph builder with SciSpacy NER, semantic typing, vector index, and similarity edges
- [x] Phase 3: Multi-hop graph retrieval, hybrid Lucene search, streaming grounded synthesis, and groundedness scoring
- [x] Phase 4: Automated PubMedQA evaluation harness (`Recall@K`, `Hit@K`, `MRR`, `ROUGE-L`, `BERTScore F1`)
- [x] Phase 5: LLM query decomposition, Neo4j GDS PageRank/Betweenness re-ranking, and live PDF/TXT ingestion
- [x] PubGraph 3D 11-page interactive Streamlit workspace with Three.js 3D subgraphs, Chart.js animations, Concept Path Finder, Cypher Lab, and iOS/mobile touch support
- [x] Multi-provider cloud & local LLM layer (Groq, Gemini, OpenRouter, Ollama Cloud, local Ollama, OpenAI)

### Current Priorities & Planned Improvements

- [x] Add GitHub Actions CI pipeline for automated `pytest` and syntax checks
- [ ] Add lean `requirements-cloud.txt` and Neo4j AuraDB Free deployment guide for 24/7 cloud hosting
- [x] Migrate `st.components.v1.html` calls to `st.iframe` via a backward-compatible utility (`ui/runtime.py`)
- [x] Bundle Three.js `0.160.0`, Chart.js `4.4.3`, and 3Dmol.js `2.4.2` locally under `static/vendor/` for offline-first rendering
- [x] Capture and commit high-resolution screenshots of the live PubGraph 3D UI under `docs/assets/screenshots/`

### Research Extensions

- [ ] Typed biomedical relation extraction (`TREATS`, `INHIBITS`, `REGULATES`) using BioRE / LLM-assisted triple extraction
- [ ] Full-text PubMed Central (PMC) ingestion with section-level provenance
- [ ] Expanded evaluation across multi-hop biomedical QA benchmarks (e.g., BioASQ)

---

## Open-Source Contribution

Contributions from AI/ML engineers, biomedical researchers, students, and frontend/visualization developers are warmly welcome!

- **Read the guide**: See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup, branch naming, testing, and PR guidelines.
- **Report bugs or request features**: Use the structured templates in [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/).
- **Good first issues**:
  - Adding new read-only biomedical Cypher templates in the **Cypher Graph Lab**.
  - Expanding domain entity patterns and unit tests in `src/entity_typer.py` and `tests/`.
  - Improving documentation, adding live screenshots, or benchmarking additional embedding models.
- **Community standards**: Please review our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) and [`SECURITY.md`](SECURITY.md).

---

## License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for details.

---

## Citation and Acknowledgments

If you use this repository in academic work, coursework, or research prototypes, please cite it using [`CITATION.cff`](CITATION.cff) or the BibTeX entry below:

```bibtex
@software{vernekar_graphrag_2026,
  author       = {Vernekar, Sohan Ajay},
  title        = {GraphRAG (PubGraph 3D): Graph Retrieval-Augmented Generation for Scientific Literature},
  year         = {2026},
  url          = {https://github.com/SohanAjayVernekar/GraphRag}
}
```

### Acknowledgments

This project builds directly upon open-source datasets, models, and frameworks from the research community:

- **Datasets**: [PubMedQA (`qiaojin/PubMedQA`)](https://huggingface.co/datasets/qiaojin/PubMedQA) (Jin et al., EMNLP 2019) and [`ccdv/pubmed-summarization`](https://huggingface.co/datasets/ccdv/pubmed-summarization)
- **NLP & Embeddings**: [SciSpacy (`en_core_sci_sm`)](https://allenai.github.io/scispacy/) (AllenAI), [Sentence-Transformers (`all-MiniLM-L6-v2`)](https://www.sbert.net/), [pySBD](https://github.com/nipunsadvilkar/pySBD), [HDBSCAN](https://hdbscan.readthedocs.io/), and [UMAP](https://umap-learn.readthedocs.io/)
- **Graph & Visualization**: [Neo4j](https://neo4j.com/) (APOC & Graph Data Science), [Streamlit](https://streamlit.io/), [Three.js](https://threejs.org/), [PyVis](https://pyvis.readthedocs.io/), [Chart.js](https://www.chartjs.org/), and [Plotly](https://plotly.com/python/)
- **Evaluation**: [ROUGE](https://github.com/google-research/google-research/tree/master/rouge) and [BERTScore](https://github.com/Tiiiger/bert_score)
