# GraphRAG for Scientific Literature (PubMed + Neo4j)

A 5-phase Retrieval-Augmented Generation (RAG) system combining **semantic chunking**, a **Neo4j knowledge graph** with biomedical NER and vector indexing, **graph-enhanced multi-hop retrieval**, **Neo4j Graph Data Science (GDS) centrality re-ranking**, **LLM query decomposition**, and an interactive **Streamlit + PyVis** explorer.

---

## Architecture Overview

```
PubMed Abstracts (5,000 docs: 4,500 scientific_papers + 500 PubMedQA)
   │
   ├── Phase 1 (chunker.py)
   │     ├── Fixed-token baseline (100 tokens, 0 overlap)
   │     ├── Sentence-boundary merging (<= 100 tokens)
   │     └── Semantic clustering (all-MiniLM-L6-v2 + HDBSCAN / Agglomerative) + UMAP plot
   │
   ├── Phase 2 (graph_builder.py)
   │     ├── SciSpacy biomedical NER (en_core_sci_sm)
   │     ├── Cosine similarity graph edges (> 0.85 SEMANTIC_SIMILAR)
   │     └── Neo4j 5.26 + APOC + GDS + 384-dim cosine vector index (chunk_embedding)
   │
   ├── Phase 3 (rag_pipeline.py)
   │     ├── Vector seed search + depth<=2 graph traversal (MENTIONS, HAS_CHUNK, SEMANTIC_SIMILAR)
   │     └── Grounded answer generation via Ollama (qwen3:8b) or OpenAI API
   │
   ├── Phase 4 (evaluate.py & evaluation.ipynb)
   │     └── Recall@5, Recall@10, Hit@5, Hit@10, MRR, ROUGE-L, BERTScore F1
   │
   └── Phase 5 (src/query_decomposer.py, src/gds_reranker.py, app.py)
         ├── Lightweight LLM query decomposition for multi-hop questions
         ├── Neo4j GDS PageRank / Betweenness subgraph re-ranking
         └── Streamlit + PyVis interactive subgraph & answer explorer
```

---

## Knowledge Graph Schema (Neo4j)

- **Nodes**
  - `(:Article {article_id, title, pub_date, source})` — 5,000 PubMed abstracts
  - `(:Chunk {chunk_id, article_id, text, strategy, embedding})` — 12,034 semantic chunks (`384`-dim `LIST<FLOAT>`)
  - `(:Entity {name, type})` — 71,291 normalized biomedical entities extracted with SciSpacy (`en_core_sci_sm`)
- **Relationships**
  - `(:Article)-[:HAS_CHUNK]->(:Chunk)` — 12,034 edges
  - `(:Chunk)-[:MENTIONS]->(:Entity)` — 215,745 edges
  - `(:Chunk)-[:SEMANTIC_SIMILAR {score}]->(:Chunk)` — 1,265 cross-chunk similarity edges (`cosine > 0.85`)
- **Vector Index**
  - `chunk_embedding` on `Chunk(embedding)` (`384` dimensions, `cosine` similarity)

---

## Setup & Quickstart

### 1. Start Neo4j (with APOC & Graph Data Science)
```bash
docker compose up -d
```
Neo4j Browser is available at `http://localhost:7474` (default credentials in `.env`: `neo4j` / `graphrag123`).

### 2. Python Environment
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

### 3. Configure LLM Backend
Copy `.env.example` to `.env` if needed. By default the project uses local **Ollama** (`qwen3:8b` at `http://localhost:11434`), or set `LLM_PROVIDER=openai` and `OPENAI_API_KEY`.

---

## Running the 5 Phases

1. **Phase 1 — Semantic Chunking & UMAP Validation Plot**
   ```bash
   .venv/Scripts/python.exe chunker.py --num-abstracts 5000 --qa-pool-size 500
   ```
   Outputs JSONL files in `data/` and UMAP plots in `outputs/semantic_chunks_umap.html` and `outputs/semantic_chunks_umap.png`.

2. **Phase 2 — Build Neo4j Knowledge Graph**
   ```bash
   .venv/Scripts/python.exe graph_builder.py --reset
   ```

3. **Phase 3 — Graph-Enhanced Retrieval & 10-Question Comparison**
   ```bash
   .venv/Scripts/python.exe rag_pipeline.py --compare-10
   .venv/Scripts/python.exe rag_pipeline.py --query "Your biomedical question" --decompose --gds
   ```
   Saves 10-question comparison table to `outputs/comparison_10_questions.md`.

4. **Phase 4 — Full Evaluation**
   ```bash
   .venv/Scripts/python.exe evaluate.py --num-questions 200 --num-gen-questions 30
   ```
   Saves metrics to `outputs/evaluation_summary.csv`, `outputs/evaluation_comparison.png`, and `evaluation.ipynb`.

5. **Phase 5 — Interactive Demo**
   ```bash
   .venv/Scripts/streamlit.exe run app.py
   ```

---

## Evaluation Results (`PubMedQA pqa_labeled`)

Evaluated on **200** aligned PubMedQA questions for retrieval and **30** questions for generation (`qwen3:8b`, `distilbert-base-uncased` BERTScore):

| Configuration | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Token Baseline (Vector Only) | 0.7250 | 0.7675 | 0.975 | 0.980 | 0.9669 | 0.1965 | 0.7987 |
| Semantic Chunks (Vector Only) | 0.5607 | 0.6101 | 0.940 | 0.945 | 0.9086 | 0.1978 | 0.7940 |
| **Semantic + Graph Expansion (Depth ≤ 2)** | **0.5703** | **0.6230** | **0.960** | **0.965** | **0.9278** | **0.2107** | **0.8027** |
| Semantic + Graph + GDS PageRank | 0.5620 | 0.6171 | 0.960 | 0.965 | **0.9302** | 0.2097 | 0.8014 |

---

## Design Decisions & Key Learnings

1. **Dataset Alignment (`scientific_papers` + `PubMedQA`)**: Public Parquet mirrors of `scientific_papers/pubmed` (`ccdv/pubmed-summarization`) omit `pubmed_id`s. Blending 500 `PubMedQA (pqa_labeled)` abstracts (preserving exact `pubid`s) with 4,500 `ccdv/pubmed-summarization` distractor abstracts produces a realistic 5,000-abstract retrieval pool with guaranteed ground-truth QA alignment.
2. **HDBSCAN + Agglomerative Fallback**: Short abstracts (4–10 sentences) often yield high noise rates under pure HDBSCAN. Falling back to cosine `AgglomerativeClustering` when HDBSCAN produces 0–1 clusters and assigning remaining `-1` outliers to nearest centroids preserves 100% of abstract text while keeping clusters topically cohesive.
3. **Graph Scoring Calibration**: Early experiments with uncalibrated graph weights allowed generic high-degree biomedical entities (`patient`, `cell`, `expression`) to displace rank-1 vector seeds. Gating 1-hop/2-hop bonuses by query similarity (`>= 0.40`), filtering generic stop-entities during SciSpacy extraction, and applying relevance-gated GDS PageRank (`centrality_weight = 0.025`) lifted **MRR** (`0.9086 → 0.9302`) and **ROUGE-L** (`0.1978 → 0.2107`), outperforming the fixed-token baseline in answer quality.
4. **Why Semantic + Graph Beats Fixed Baseline on Generation**: Fixed 100-token slices achieve high chunk-level recall when abstracts split into fewer chunks, yet cut sentences mid-thought. Semantic chunks + graph expansion preserve complete topical units and retrieve complementary evidence, resulting in higher ROUGE-L and BERTScore F1.
