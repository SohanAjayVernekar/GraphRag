"""Phase 5: Graph-based re-ranking using Neo4j Graph Data Science (GDS) centrality."""

from __future__ import annotations

import uuid
from typing import Any

from neo4j import Driver

from src.config import settings


def compute_gds_centrality(
    driver: Driver,
    chunk_ids: list[str],
    algorithm: str = "pagerank",
    database: str = settings.neo4j_database,
) -> dict[str, float]:
    """Project retrieved chunks + connected entities in GDS and compute centrality scores.

    Supports ``pagerank`` (default) and ``betweenness`` centrality.
    Returns a mapping ``chunk_id -> normalized_centrality`` in ``[0, 1]``.
    """
    if len(chunk_ids) < 2:
        return {cid: 0.0 for cid in chunk_ids}

    graph_name = f"rag_sub_{uuid.uuid4().hex[:12]}"
    scores: dict[str, float] = {cid: 0.0 for cid in chunk_ids}

    with driver.session(database=database) as session:
        try:
            # Project subgraph of candidate chunks, mentioned entities, and semantic links
            # using GDS 2.x Cypher projection (`gds.graph.project` aggregation function).
            proj = session.run(
                """
                MATCH (c:Chunk)
                WHERE c.chunk_id IN $chunk_ids
                OPTIONAL MATCH (c)-[r1:MENTIONS]->(e:Entity)
                WITH collect(DISTINCT c) AS chunks, collect(DISTINCT [c, e, r1]) AS m_triples
                UNWIND m_triples AS mt
                WITH mt[0] AS src, mt[1] AS tgt, mt[2] AS rel
                WHERE src IS NOT NULL AND tgt IS NOT NULL AND rel IS NOT NULL
                WITH gds.graph.project(
                    $graph_name,
                    src,
                    tgt,
                    {
                        sourceNodeLabels: labels(src),
                        targetNodeLabels: labels(tgt),
                        relationshipType: type(rel)
                    },
                    {undirectedRelationshipTypes: ['MENTIONS']}
                ) AS g
                RETURN g.nodeCount AS nodeCount, g.relationshipCount AS relCount
                """,
                graph_name=graph_name,
                chunk_ids=chunk_ids,
            ).single()

            if not proj or proj["nodeCount"] == 0 or proj["relCount"] == 0:
                return scores

            if algorithm == "betweenness":
                algo_cypher = """
                CALL gds.betweenness.stream($graph_name)
                YIELD nodeId, score
                WITH gds.util.asNode(nodeId) AS n, score
                WHERE n:Chunk AND n.chunk_id IN $chunk_ids
                RETURN n.chunk_id AS chunk_id, score
                """
            else:
                algo_cypher = """
                CALL gds.pageRank.stream($graph_name, {maxIterations: 20, dampingFactor: 0.85})
                YIELD nodeId, score
                WITH gds.util.asNode(nodeId) AS n, score
                WHERE n:Chunk AND n.chunk_id IN $chunk_ids
                RETURN n.chunk_id AS chunk_id, score
                """

            rows = list(session.run(algo_cypher, graph_name=graph_name, chunk_ids=chunk_ids))
            raw_scores = {r["chunk_id"]: float(r["score"]) for r in rows}
            if raw_scores:
                max_s = max(raw_scores.values())
                min_s = min(raw_scores.values())
                span = max_s - min_s
                for cid, val in raw_scores.items():
                    scores[cid] = (val - min_s) / span if span > 1e-12 else 0.5
        except Exception:
            # Graceful fallback if GDS projection finds an empty edge set or GDS is unavailable
            return scores
        finally:
            try:
                session.run(
                    "CALL gds.graph.drop($graph_name, false) YIELD graphName",
                    graph_name=graph_name,
                ).consume()
            except Exception:
                pass

    return scores


def rerank_chunks_with_gds(
    driver: Driver,
    chunks: list[dict[str, Any]],
    algorithm: str = "pagerank",
    centrality_weight: float = 0.025,
    database: str = settings.neo4j_database,
) -> list[dict[str, Any]]:
    """Re-rank retrieved candidate chunks by blending relevance-gated GDS centrality."""
    if not chunks:
        return chunks

    chunk_ids = [c["chunk_id"] for c in chunks]
    centrality_map = compute_gds_centrality(
        driver=driver,
        chunk_ids=chunk_ids,
        algorithm=algorithm,
        database=database,
    )

    reranked: list[dict[str, Any]] = []
    for c in chunks:
        c_copy = dict(c)
        cent = centrality_map.get(c_copy["chunk_id"], 0.0)
        base_score = float(c_copy.get("combined_score", c_copy.get("vector_score", 0.0)))
        vec_gate = max(0.0, float(c_copy.get("vector_score", base_score)))
        c_copy["centrality_score"] = round(cent, 4)
        c_copy["combined_score"] = round(
            base_score + centrality_weight * cent * vec_gate,
            4,
        )
        reranked.append(c_copy)

    reranked.sort(key=lambda x: x["combined_score"], reverse=True)
    return reranked
