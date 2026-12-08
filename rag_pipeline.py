"""Phase 3: Graph-Enhanced Retrieval & Generation Pipeline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any, Iterator, Optional

import numpy as np
from neo4j import Driver
from sentence_transformers import SentenceTransformer

from chunker import split_sentences
from graph_builder import get_neo4j_driver
from src.config import settings
from src.data_loader import _read_jsonl
from src.gds_reranker import rerank_chunks_with_gds
from src.llm_client import LLMClient
from src.query_decomposer import decompose_query

_QA_SYSTEM_PROMPT = (
    "You are a biomedical research assistant answering scientific questions strictly from retrieved PubMed abstract passages.\n"
    "Guidelines:\n"
    "- Ground every claim in the provided context passages and cite article IDs like [Article <id>].\n"
    "- Be concise, accurate, and directly answer the question (including yes/no/unclear conclusion when supported).\n"
    "- If the passages do not contain enough evidence to answer fully, state the gap explicitly."
)


class GraphRAGPipeline:
    """Reusable pipeline holding shared Neo4j driver, embedding model, and LLM client."""

    def __init__(
        self,
        driver: Optional[Driver] = None,
        embed_model: Optional[SentenceTransformer] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> None:
        self._owns_driver = driver is None
        self.driver = driver or get_neo4j_driver()
        self.embed_model = embed_model or SentenceTransformer(settings.embedding_model)
        self.llm_client = llm_client or LLMClient()

    def close(self) -> None:
        if self._owns_driver:
            self.driver.close()

    def __enter__(self) -> "GraphRAGPipeline":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def embed_query(self, text: str) -> list[float]:
        vec = self.embed_model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.tolist()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        expand_graph: bool = True,
        decompose: bool = False,
        gds_rerank: bool = False,
        gds_algorithm: str = "pagerank",
        hybrid_search: bool = False,
        seed_k: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks via vector search + optional hybrid BM25, graph expansion, decomposition, and GDS."""
        result = self.retrieve_with_details(
            query=query,
            top_k=top_k,
            expand_graph=expand_graph,
            decompose=decompose,
            gds_rerank=gds_rerank,
            gds_algorithm=gds_algorithm,
            hybrid_search=hybrid_search,
            seed_k=seed_k,
            include_subgraph=False,
        )
        return result["chunks"]

    def retrieve_with_details(
        self,
        query: str,
        top_k: int = 5,
        expand_graph: bool = True,
        decompose: bool = False,
        gds_rerank: bool = False,
        gds_algorithm: str = "pagerank",
        hybrid_search: bool = False,
        seed_k: Optional[int] = None,
        include_subgraph: bool = True,
    ) -> dict[str, Any]:
        """Retrieve chunks along with decomposed sub-questions, reasoning paths, and subgraph metadata."""
        sub_questions = (
            decompose_query(query, llm_client=self.llm_client) if decompose else [query]
        )

        # Embed original query for final unified relevance scoring
        main_query_emb = self.embed_query(query)
        effective_seed_k = seed_k or top_k

        candidates: dict[str, dict[str, Any]] = {}
        all_seed_ids: list[str] = []

        with self.driver.session(database=settings.neo4j_database) as session:
            for sub_q in sub_questions:
                sub_emb = main_query_emb if sub_q == query else self.embed_query(sub_q)
                seed_rows = list(
                    session.run(
                        """
                        CALL db.index.vector.queryNodes($index_name, $k, $embedding)
                        YIELD node, score
                        RETURN node.chunk_id AS chunk_id,
                               node.article_id AS article_id,
                               node.text AS text,
                               node.strategy AS strategy,
                               score AS sub_vector_score,
                               vector.similarity.cosine(node.embedding, $main_embedding) AS vector_score
                        """,
                        index_name=settings.vector_index_name,
                        k=effective_seed_k,
                        embedding=sub_emb,
                        main_embedding=main_query_emb,
                    )
                )

                seed_ids: list[str] = []
                for rank, r in enumerate(seed_rows, start=1):
                    cid = r["chunk_id"]
                    seed_ids.append(cid)
                    if cid not in all_seed_ids:
                        all_seed_ids.append(cid)
                    v_score = float(r["vector_score"] or r["sub_vector_score"] or 0.0)
                    _merge_candidate(
                        candidates,
                        chunk_id=cid,
                        article_id=r["article_id"],
                        text=r["text"],
                        strategy=r["strategy"],
                        vector_score=v_score,
                        hop_distance=0,
                        shared_entities=0,
                        source_type="vector_seed",
                        bm25_rrf=1.0 / (60.0 + rank) if hybrid_search else 0.0,
                    )

                if hybrid_search:
                    ft_query = _sanitize_lucene_query(sub_q)
                    if ft_query:
                        try:
                            ft_rows = list(
                                session.run(
                                    """
                                    CALL db.index.fulltext.queryNodes('chunk_text', $ft_query, {limit: $k})
                                    YIELD node, score
                                    RETURN node.chunk_id AS chunk_id,
                                           node.article_id AS article_id,
                                           node.text AS text,
                                           node.strategy AS strategy,
                                           vector.similarity.cosine(node.embedding, $main_embedding) AS vector_score
                                    """,
                                    ft_query=ft_query,
                                    k=effective_seed_k,
                                    main_embedding=main_query_emb,
                                )
                            )
                            for rank, r in enumerate(ft_rows, start=1):
                                cid = r["chunk_id"]
                                if cid not in seed_ids:
                                    seed_ids.append(cid)
                                if cid not in all_seed_ids:
                                    all_seed_ids.append(cid)
                                _merge_candidate(
                                    candidates,
                                    chunk_id=cid,
                                    article_id=r["article_id"],
                                    text=r["text"],
                                    strategy=r["strategy"],
                                    vector_score=float(r["vector_score"] or 0.0),
                                    hop_distance=0,
                                    shared_entities=0,
                                    source_type="hybrid_bm25_seed",
                                    bm25_rrf=1.0 / (60.0 + rank),
                                )
                        except Exception:
                            pass

                if expand_graph and seed_ids:
                    # 1-hop shared-entity, SEMANTIC_SIMILAR, and co-article expansion
                    hop1_rows = list(
                        session.run(
                            """
                            MATCH (s:Chunk)
                            WHERE s.chunk_id IN $seed_ids
                            CALL (s) {
                                MATCH (s)-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(n:Chunk)
                                WHERE n <> s
                                RETURN n, 1 AS hop, count(DISTINCT e) AS shared_entities, 'entity_1hop' AS src
                                ORDER BY shared_entities DESC
                                LIMIT 25
                                UNION
                                MATCH (s)<-[:HAS_CHUNK]-(:Article)-[:HAS_CHUNK]->(n:Chunk)
                                WHERE n <> s
                                RETURN n, 1 AS hop, 2 AS shared_entities, 'same_article' AS src
                                LIMIT 10
                                UNION
                                MATCH (s)-[r:SEMANTIC_SIMILAR]-(n:Chunk)
                                WHERE n <> s
                                RETURN n, 1 AS hop, 2 AS shared_entities, 'semantic_similar' AS src
                                ORDER BY r.score DESC
                                LIMIT 15
                            }
                            WITH n, min(hop) AS min_hop, max(shared_entities) AS max_shared, collect(DISTINCT src)[0] AS src
                            RETURN n.chunk_id AS chunk_id,
                                   n.article_id AS article_id,
                                   n.text AS text,
                                   n.strategy AS strategy,
                                   min_hop AS hop_distance,
                                   max_shared AS shared_entities,
                                   src AS source_type,
                                   vector.similarity.cosine(n.embedding, $main_embedding) AS vector_score
                            ORDER BY vector_score DESC
                            LIMIT 40
                            """,
                            seed_ids=seed_ids,
                            main_embedding=main_query_emb,
                        )
                    )
                    for r in hop1_rows:
                        _merge_candidate(
                            candidates,
                            chunk_id=r["chunk_id"],
                            article_id=r["article_id"],
                            text=r["text"],
                            strategy=r["strategy"],
                            vector_score=float(r["vector_score"] or 0.0),
                            hop_distance=int(r["hop_distance"]),
                            shared_entities=int(r["shared_entities"]),
                            source_type=r["source_type"],
                        )

                    # 2-hop entity bridge expansion (depth <= 2) with strict fan-out cap
                    hop2_rows = list(
                        session.run(
                            """
                            MATCH (s:Chunk)-[:MENTIONS]->(e1:Entity)<-[:MENTIONS]-(mid:Chunk)
                            WHERE s.chunk_id IN $seed_ids AND mid <> s
                            WITH DISTINCT mid LIMIT 20
                            MATCH (mid)-[:MENTIONS]->(e2:Entity)<-[:MENTIONS]-(n:Chunk)
                            WHERE n <> mid AND NOT n.chunk_id IN $seed_ids
                            WITH n, count(DISTINCT e2) AS shared_entities
                            ORDER BY shared_entities DESC
                            LIMIT 30
                            RETURN n.chunk_id AS chunk_id,
                                   n.article_id AS article_id,
                                   n.text AS text,
                                   n.strategy AS strategy,
                                   2 AS hop_distance,
                                   shared_entities,
                                   'entity_2hop' AS source_type,
                                   vector.similarity.cosine(n.embedding, $main_embedding) AS vector_score
                            ORDER BY vector_score DESC
                            LIMIT 20
                            """,
                            seed_ids=seed_ids,
                            main_embedding=main_query_emb,
                        )
                    )
                    for r in hop2_rows:
                        _merge_candidate(
                            candidates,
                            chunk_id=r["chunk_id"],
                            article_id=r["article_id"],
                            text=r["text"],
                            strategy=r["strategy"],
                            vector_score=float(r["vector_score"] or 0.0),
                            hop_distance=2,
                            shared_entities=int(r["shared_entities"]),
                            source_type=r["source_type"],
                        )

        ranked = list(candidates.values())
        for item in ranked:
            base = compute_combined_score(
                vector_score=item["vector_score"],
                hop_distance=item["hop_distance"],
                shared_entities=item["shared_entities"],
                expand_graph=expand_graph,
            )
            rrf_bonus = min(0.05, 1.5 * item.get("bm25_rrf", 0.0)) if hybrid_search else 0.0
            item["combined_score"] = round(base + rrf_bonus, 4)

        ranked.sort(key=lambda x: x["combined_score"], reverse=True)

        if gds_rerank and expand_graph and len(ranked) >= 2:
            pool_for_gds = ranked[: max(top_k * 3, 20)]
            reranked_pool = rerank_chunks_with_gds(
                driver=self.driver,
                chunks=pool_for_gds,
                algorithm=gds_algorithm,
            )
            ranked = reranked_pool + ranked[len(pool_for_gds) :]

        final_chunks = ranked[:top_k]
        final_ids = [c["chunk_id"] for c in final_chunks]
        subgraph = (
            self.fetch_subgraph(final_ids)
            if include_subgraph and final_chunks
            else {"nodes": [], "edges": []}
        )
        reasoning_paths = (
            self.fetch_reasoning_paths(all_seed_ids, final_ids)
            if include_subgraph and expand_graph and final_chunks
            else []
        )

        return {
            "query": query,
            "sub_questions": sub_questions,
            "chunks": final_chunks,
            "subgraph": subgraph,
            "reasoning_paths": reasoning_paths,
        }

    def fetch_subgraph(
        self,
        chunk_ids: list[str],
        max_entities_per_chunk: int = 8,
    ) -> dict[str, Any]:
        """Fetch Articles, Chunks, Entities, and edges around retrieved chunks for visualization."""
        if not chunk_ids:
            return {"nodes": [], "edges": []}

        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()

        with self.driver.session(database=settings.neo4j_database) as session:
            # Articles & Chunks
            chunk_rows = list(
                session.run(
                    """
                    MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)
                    WHERE c.chunk_id IN $chunk_ids
                    RETURN a.article_id AS article_id, a.title AS title,
                           c.chunk_id AS chunk_id, c.text AS text
                    """,
                    chunk_ids=chunk_ids,
                )
            )
            for r in chunk_rows:
                a_id = f"article::{r['article_id']}"
                c_id = f"chunk::{r['chunk_id']}"
                nodes.setdefault(
                    a_id,
                    {"id": a_id, "label": r["article_id"], "group": "Article", "title": r["title"]},
                )
                nodes.setdefault(
                    c_id,
                    {"id": c_id, "label": r["chunk_id"], "group": "Chunk", "title": r["text"][:220]},
                )
                edge_key = (a_id, c_id, "HAS_CHUNK")
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    edges.append({"source": a_id, "target": c_id, "label": "HAS_CHUNK"})

            # Entities mentioned by retrieved chunks (capped per chunk for readable graphs)
            ent_rows = list(
                session.run(
                    """
                    MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
                    WHERE c.chunk_id IN $chunk_ids
                    WITH c, collect(DISTINCT e)[..$limit] AS ents
                    UNWIND ents AS e
                    RETURN c.chunk_id AS chunk_id, e.name AS entity_name, e.type AS entity_type
                    """,
                    chunk_ids=chunk_ids,
                    limit=max_entities_per_chunk,
                )
            )
            for r in ent_rows:
                c_id = f"chunk::{r['chunk_id']}"
                e_id = f"entity::{r['entity_name']}"
                nodes.setdefault(
                    e_id,
                    {
                        "id": e_id,
                        "label": r["entity_name"],
                        "group": "Entity",
                        "entity_type": r["entity_type"] or "Biomedical Concept",
                        "title": f"{r['entity_name']} ({r['entity_type'] or 'Biomedical Concept'})",
                    },
                )
                edge_key = (c_id, e_id, "MENTIONS")
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    edges.append({"source": c_id, "target": e_id, "label": "MENTIONS"})

            # SEMANTIC_SIMILAR edges among retrieved chunks
            sim_rows = list(
                session.run(
                    """
                    MATCH (c1:Chunk)-[r:SEMANTIC_SIMILAR]-(c2:Chunk)
                    WHERE c1.chunk_id IN $chunk_ids AND c2.chunk_id IN $chunk_ids AND c1.chunk_id < c2.chunk_id
                    RETURN c1.chunk_id AS c1, c2.chunk_id AS c2, r.score AS score
                    """,
                    chunk_ids=chunk_ids,
                )
            )
            for r in sim_rows:
                c1 = f"chunk::{r['c1']}"
                c2 = f"chunk::{r['c2']}"
                edge_key = (c1, c2, "SEMANTIC_SIMILAR")
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    edges.append(
                        {"source": c1, "target": c2, "label": f"SIMILAR ({r['score']:.2f})"}
                    )

        return {"nodes": list(nodes.values()), "edges": edges}

    def fetch_reasoning_paths(
        self,
        seed_ids: list[str],
        final_ids: list[str],
        limit: int = 12,
    ) -> list[dict[str, str]]:
        """Extract explicit Seed -> Entity/Similarity -> Target paths among retrieved chunks."""
        if not seed_ids or not final_ids:
            return []
        paths: list[dict[str, str]] = []
        with self.driver.session(database=settings.neo4j_database) as session:
            entity_paths = list(
                session.run(
                    """
                    MATCH (s:Chunk)-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(t:Chunk)
                    WHERE s.chunk_id IN $seed_ids AND t.chunk_id IN $final_ids AND s <> t
                    RETURN s.chunk_id AS src, collect(DISTINCT e.name)[..3] AS bridge_entities, t.chunk_id AS tgt
                    LIMIT $limit
                    """,
                    seed_ids=seed_ids,
                    final_ids=final_ids,
                    limit=limit,
                )
            )
            for r in entity_paths:
                bridges = ", ".join(r["bridge_entities"])
                paths.append(
                    {
                        "source": r["src"],
                        "relation": f"shared entities ({bridges})",
                        "target": r["tgt"],
                    }
                )

            sim_paths = list(
                session.run(
                    """
                    MATCH (s:Chunk)-[r:SEMANTIC_SIMILAR]-(t:Chunk)
                    WHERE s.chunk_id IN $seed_ids AND t.chunk_id IN $final_ids AND s <> t
                    RETURN s.chunk_id AS src, r.score AS score, t.chunk_id AS tgt
                    LIMIT $limit
                    """,
                    seed_ids=seed_ids,
                    final_ids=final_ids,
                    limit=limit,
                )
            )
            for r in sim_paths:
                paths.append(
                    {
                        "source": r["src"],
                        "relation": f"SEMANTIC_SIMILAR ({r['score']:.2f})",
                        "target": r["tgt"],
                    }
                )
        return paths[:limit]

    def inspect_entity(self, entity_name: str, limit: int = 12) -> list[dict[str, Any]]:
        """Return chunks and articles mentioning a given biomedical entity."""
        with self.driver.session(database=settings.neo4j_database) as session:
            rows = list(
                session.run(
                    """
                    MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity {name: $name})
                    RETURN a.article_id AS article_id, a.title AS title,
                           c.chunk_id AS chunk_id, c.text AS text, e.type AS entity_type
                    LIMIT $limit
                    """,
                    name=entity_name,
                    limit=limit,
                )
            )
        return [dict(r) for r in rows]

    def _build_qa_prompt(self, query: str, chunks: list[dict[str, Any]]) -> str:
        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            score = ch.get("combined_score", ch.get("vector_score", 0.0))
            context_blocks.append(
                f"[{idx}] (Article {ch['article_id']} | {ch.get('source_type', 'chunk')} | score={score:.3f})\n"
                f"{ch['text']}"
            )
        return (
            "Context Passages:\n"
            + "\n\n".join(context_blocks)
            + f"\n\nQuestion: {query}\n\nAnswer:"
        )

    def generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 240,
    ) -> str:
        """Generate a grounded answer from retrieved chunks using the configured LLM."""
        if not chunks:
            return "No relevant context passages were retrieved from the knowledge graph."
        prompt = self._build_qa_prompt(query, chunks)
        return self.llm_client.chat(
            system_prompt=_QA_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def generate_stream(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 280,
    ) -> Iterator[str]:
        """Stream answer tokens grounded in retrieved chunks."""
        if not chunks:
            yield "No relevant context passages were retrieved from the knowledge graph."
            return
        prompt = self._build_qa_prompt(query, chunks)
        yield from self.llm_client.stream_chat(
            system_prompt=_QA_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def compute_groundedness(
        self,
        answer: str,
        chunks: list[dict[str, Any]],
        support_threshold: float = 0.40,
    ) -> dict[str, Any]:
        """Verify claim-level semantic grounding and article citation coverage against chunks."""
        sents = [s for s in split_sentences(answer) if len(s.split()) >= 4]
        if not sents or not chunks:
            return {"grounded_ratio": 0.0, "mean_support": 0.0, "cited_articles": 0, "total_sentences": len(sents)}

        sent_embs = self.embed_model.encode(sents, normalize_embeddings=True, convert_to_numpy=True)
        chunk_embs = self.embed_model.encode(
            [c["text"] for c in chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        sims = sent_embs @ chunk_embs.T
        max_per_sent = sims.max(axis=1)
        supported = int(np.sum(max_per_sent >= support_threshold))

        retrieved_articles = {str(c["article_id"]) for c in chunks}
        cited = sum(1 for aid in retrieved_articles if aid in answer)

        return {
            "grounded_ratio": round(supported / len(sents), 3),
            "mean_support": round(float(np.mean(max_per_sent)), 3),
            "cited_articles": cited,
            "total_sentences": len(sents),
        }


def _sanitize_lucene_query(query: str) -> str:
    """Extract clean alphanumeric terms for Neo4j full-text Lucene query syntax."""
    tokens = re.findall(r"[A-Za-z0-9]{2,}", query)
    return " ".join(tokens[:16])


def compute_combined_score(
    vector_score: float,
    hop_distance: int,
    shared_entities: int,
    expand_graph: bool = True,
) -> float:
    """Combine cosine similarity and calibrated graph proximity into a single ranking score."""
    v = float(vector_score)
    if not expand_graph:
        return round(v, 4)
    if hop_distance == 0:
        return round(v + 0.08, 4)
    if hop_distance == 1:
        bonus = 0.04 + min(0.06, 0.02 * max(0, shared_entities)) if v >= 0.40 else 0.0
        return round(v + bonus, 4)
    bonus = 0.02 if v >= 0.45 else 0.0
    return round(v + bonus, 4)


def _merge_candidate(
    candidates: dict[str, dict[str, Any]],
    chunk_id: str,
    article_id: str,
    text: str,
    strategy: str,
    vector_score: float,
    hop_distance: int,
    shared_entities: int,
    source_type: str,
    bm25_rrf: float = 0.0,
) -> None:
    existing = candidates.get(chunk_id)
    if existing is None:
        candidates[chunk_id] = {
            "chunk_id": chunk_id,
            "article_id": article_id,
            "text": text,
            "strategy": strategy,
            "vector_score": round(vector_score, 4),
            "hop_distance": hop_distance,
            "shared_entities": shared_entities,
            "centrality_score": 0.0,
            "source_type": source_type,
            "bm25_rrf": bm25_rrf,
        }
        return

    existing["vector_score"] = max(existing["vector_score"], round(vector_score, 4))
    existing["bm25_rrf"] = max(existing.get("bm25_rrf", 0.0), bm25_rrf)
    if hop_distance < existing["hop_distance"]:
        existing["hop_distance"] = hop_distance
        existing["source_type"] = source_type
    existing["shared_entities"] = max(existing["shared_entities"], shared_entities)


# Module-level convenience functions matching the Phase 3 specification
def retrieve(
    query: str,
    top_k: int = 5,
    expand_graph: bool = True,
    decompose: bool = False,
    gds_rerank: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for a query using the Neo4j vector index and graph traversal."""
    with GraphRAGPipeline() as pipeline:
        return pipeline.retrieve(
            query=query,
            top_k=top_k,
            expand_graph=expand_graph,
            decompose=decompose,
            gds_rerank=gds_rerank,
        )


def generate(query: str, chunks: list[dict[str, Any]]) -> str:
    """Generate an answer given a query and retrieved chunks."""
    llm = LLMClient()
    if not chunks:
        return "No relevant context passages were retrieved from the knowledge graph."
    context_blocks = [
        f"[{i}] (Article {c['article_id']})\n{c['text']}" for i, c in enumerate(chunks, start=1)
    ]
    prompt = f"Context Passages:\n" + "\n\n".join(context_blocks) + f"\n\nQuestion: {query}\n\nAnswer:"
    return llm.chat(system_prompt=_QA_SYSTEM_PROMPT, user_prompt=prompt)


def run_10_question_comparison(num_questions: int = 10, top_k: int = 5) -> Path:
    """Phase 3 deliverable: compare answers with vs. without graph expansion on 10 PubMedQA queries."""
    qa_path = settings.data_dir / "pubmed_qa_filtered.jsonl"
    qa_items = _read_jsonl(qa_path)[:num_questions]

    rows: list[dict[str, Any]] = []
    with GraphRAGPipeline() as pipeline:
        for idx, item in enumerate(qa_items, start=1):
            q = item["question"]
            gold_id = str(item["pubid"])
            chunks_no_graph = pipeline.retrieve(q, top_k=top_k, expand_graph=False)
            ans_no_graph = pipeline.generate(q, chunks_no_graph)

            chunks_graph = pipeline.retrieve(q, top_k=top_k, expand_graph=True)
            ans_graph = pipeline.generate(q, chunks_graph)

            hit_no_graph = gold_id in {c["article_id"] for c in chunks_no_graph}
            hit_graph = gold_id in {c["article_id"] for c in chunks_graph}

            rows.append(
                {
                    "idx": idx,
                    "pubid": gold_id,
                    "question": q,
                    "gold_answer": item["long_answer"],
                    "hit_no_graph": hit_no_graph,
                    "hit_graph": hit_graph,
                    "answer_no_graph": ans_no_graph,
                    "answer_with_graph": ans_graph,
                }
            )
            print(f"[{idx}/{len(qa_items)}] pubid={gold_id} | hit_no_graph={hit_no_graph} | hit_graph={hit_graph}")

    csv_path = settings.outputs_dir / "comparison_10_questions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = settings.outputs_dir / "comparison_10_questions.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Phase 3: 10-Question Comparison (Vector Only vs. Graph-Enhanced RAG)\n\n")
        f.write("| # | PMID | Question | Hit (No Graph) | Hit (Graph) | Vector-Only Answer | Graph-Enhanced Answer | Gold Long Answer |\n")
        f.write("|---|------|----------|----------------|-------------|--------------------|-----------------------|------------------|\n")
        for r in rows:
            def _esc(s: str) -> str:
                return " ".join(str(s).split()).replace("|", "\\|")[:240]

            f.write(
                f"| {r['idx']} | {r['pubid']} | {_esc(r['question'])} | {r['hit_no_graph']} | {r['hit_graph']} | "
                f"{_esc(r['answer_no_graph'])} | {_esc(r['answer_with_graph'])} | {_esc(r['gold_answer'])} |\n"
            )

    print(f"Saved 10-question comparison to {md_path} and {csv_path}")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Graph-Enhanced Retrieval & Generation")
    parser.add_argument("--query", type=str, default=None, help="Run a single query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--decompose", action="store_true")
    parser.add_argument("--gds", action="store_true")
    parser.add_argument("--compare-10", action="store_true", help="Run 10-question comparison table")
    args = parser.parse_args()

    if args.compare_10:
        run_10_question_comparison(num_questions=10, top_k=args.top_k)
        return

    if args.query:
        with GraphRAGPipeline() as pipeline:
            details = pipeline.retrieve_with_details(
                args.query,
                top_k=args.top_k,
                expand_graph=not args.no_graph,
                decompose=args.decompose,
                gds_rerank=args.gds,
            )
            answer = pipeline.generate(args.query, details["chunks"])
            print("Sub-questions:", details["sub_questions"])
            print("Retrieved Chunks:", json.dumps([{k: v for k, v in c.items() if k != "text"} for c in details["chunks"]], indent=2))
            print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()
