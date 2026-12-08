"""Phase 2: Build the Neo4j Knowledge Graph with vector index and biomedical entities."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from neo4j import Driver, GraphDatabase
from sentence_transformers import SentenceTransformer
import spacy
from tqdm import tqdm

from chunker import load_chunks_jsonl
from src.config import settings
from src.data_loader import _read_jsonl
from src.entity_typer import classify_biomedical_entity

_STOP_ENTITIES = {
    "study",
    "studies",
    "result",
    "results",
    "method",
    "methods",
    "conclusion",
    "conclusions",
    "background",
    "objective",
    "objectives",
    "patient",
    "patients",
    "group",
    "groups",
    "data",
    "analysis",
    "effect",
    "effects",
    "level",
    "levels",
    "time",
    "year",
    "years",
    "day",
    "days",
    "month",
    "months",
    "week",
    "weeks",
    "increase",
    "decrease",
    "significant",
    "significantly",
    "compared",
    "associated",
    "factor",
    "factors",
    "rate",
    "rates",
    "risk",
    "use",
    "used",
    "using",
    "total",
    "high",
    "low",
    "model",
    "models",
    "case",
    "cases",
    "control",
    "controls",
}


def get_neo4j_driver() -> Driver:
    """Create a Neo4j driver from centralized settings."""
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )


def batched(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    """Yield fixed-size slices from a list."""
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def load_spacy_model(model_name: str = "en_core_sci_sm") -> spacy.language.Language:
    """Load SciSpacy biomedical NER model with graceful fallback."""
    try:
        return spacy.load(model_name, disable=["parser", "lemmatizer"])
    except OSError:
        try:
            return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        except OSError:
            return spacy.blank("en")


def normalize_entity_name(raw: str) -> Optional[str]:
    """Normalize extracted entity surface form and filter generic noise."""
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    cleaned = cleaned.strip(".,;:()[]{}\"'")
    if len(cleaned) < 3 or len(cleaned) > 80:
        return None
    if cleaned in _STOP_ENTITIES:
        return None
    if re.fullmatch(r"[\d\W]+", cleaned):
        return None
    return cleaned


def extract_entities_for_chunks(
    chunks: list[dict[str, Any]],
    nlp: Optional[spacy.language.Language] = None,
    batch_size: int = 128,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Extract unique biomedical entities and Chunk->Entity mention edges."""
    if nlp is None:
        nlp = load_spacy_model()

    entity_map: dict[str, str] = {}
    mentions: list[dict[str, str]] = []
    texts = [c["text"] for c in chunks]

    for chunk, doc in zip(
        chunks,
        tqdm(nlp.pipe(texts, batch_size=batch_size), total=len(texts), desc="Extracting SciSpacy entities", unit="chunk"),
    ):
        seen_in_chunk: set[str] = set()
        for ent in doc.ents:
            norm = normalize_entity_name(ent.text)
            if not norm or norm in seen_in_chunk:
                continue
            seen_in_chunk.add(norm)
            fallback_type = ent.label_ if ent.label_ and ent.label_ != "ENTITY" else "Biomedical Concept"
            ent_type = classify_biomedical_entity(norm, fallback=fallback_type)
            entity_map.setdefault(norm, ent_type)
            mentions.append({"chunk_id": chunk["chunk_id"], "entity_name": norm})

    entities = [{"name": name, "type": etype} for name, etype in entity_map.items()]
    return entities, mentions


def compute_semantic_similar_edges(
    chunk_ids: list[str],
    embeddings: np.ndarray,
    threshold: float = settings.similarity_threshold,
    block_size: int = 512,
    max_neighbors_per_chunk: int = 10,
) -> list[dict[str, Any]]:
    """Find chunk pairs with cosine similarity > threshold using block matrix multiplication."""
    n = len(chunk_ids)
    if n < 2:
        return []

    # Ensure unit-length float32 vectors for fast cosine similarity via dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = (embeddings / norms).astype(np.float32)

    edges: list[dict[str, Any]] = []
    for start in tqdm(range(0, n, block_size), desc="Computing SEMANTIC_SIMILAR edges", unit="block"):
        end = min(start + block_size, n)
        sim_block = normed[start:end] @ normed.T
        for local_i in range(end - start):
            global_i = start + local_i
            row = sim_block[local_i]
            # Only consider upper triangle j > global_i to avoid duplicate undirected pairs
            candidate_js = np.where(row[global_i + 1 :] > threshold)[0] + (global_i + 1)
            if len(candidate_js) == 0:
                continue
            if len(candidate_js) > max_neighbors_per_chunk:
                scores = row[candidate_js]
                top_idx = np.argpartition(scores, -max_neighbors_per_chunk)[-max_neighbors_per_chunk:]
                candidate_js = candidate_js[top_idx]

            src_id = chunk_ids[global_i]
            for j in candidate_js:
                edges.append(
                    {
                        "chunk_id_1": src_id,
                        "chunk_id_2": chunk_ids[int(j)],
                        "similarity": round(float(row[int(j)]), 4),
                    }
                )
    return edges


def setup_schema_and_vector_index(driver: Driver, database: str = settings.neo4j_database) -> None:
    """Create constraints, lookup indexes, and the 384-dim cosine vector index on Chunk.embedding."""
    statements = [
        "CREATE CONSTRAINT article_id_unique IF NOT EXISTS FOR (a:Article) REQUIRE a.article_id IS UNIQUE",
        "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
        "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
        "CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.type)",
        "CREATE INDEX chunk_article_idx IF NOT EXISTS FOR (c:Chunk) ON (c.article_id)",
        "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]",
        f"""
        CREATE VECTOR INDEX {settings.vector_index_name} IF NOT EXISTS
        FOR (c:Chunk) ON (c.embedding)
        OPTIONS {{indexConfig: {{`vector.dimensions`: {settings.embedding_dim}, `vector.similarity_function`: 'cosine'}}}}
        """.strip(),
    ]
    with driver.session(database=database) as session:
        for stmt in statements:
            session.run(stmt).consume()


def backfill_entity_types(driver: Driver, batch_size: int = 2000, database: str = settings.neo4j_database) -> int:
    """Classify existing Neo4j Entity nodes into semantic biomedical categories."""
    with driver.session(database=database) as session:
        rows = [
            {"name": r["name"], "type": classify_biomedical_entity(r["name"])}
            for r in session.run("MATCH (e:Entity) RETURN e.name AS name")
        ]
        for batch in batched(rows, batch_size):
            session.run(
                """
                UNWIND $rows AS row
                MATCH (e:Entity {name: row.name})
                SET e.type = row.type
                """,
                rows=batch,
            ).consume()
    return len(rows)


def clear_graph(driver: Driver, database: str = settings.neo4j_database) -> None:
    """Delete all existing nodes and relationships in batches."""
    with driver.session(database=database) as session:
        while True:
            res = session.run(
                "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(n) AS deleted"
            ).single()
            if not res or res["deleted"] == 0:
                break


def batch_insert_graph(
    driver: Driver,
    articles: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    entities: list[dict[str, str]],
    mentions: list[dict[str, str]],
    similar_edges: list[dict[str, Any]],
    batch_size: int = 500,
    database: str = settings.neo4j_database,
) -> dict[str, int]:
    """Batch-insert Articles, Chunks, Entities, and all relationships via Cypher UNWIND."""
    with driver.session(database=database) as session:
        # 1. Articles
        for batch in tqdm(list(batched(articles, batch_size)), desc="Inserting Articles", unit="batch"):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (a:Article {article_id: row.article_id})
                SET a.title = row.title,
                    a.pub_date = row.pub_date,
                    a.source = row.source
                """,
                rows=[
                    {
                        "article_id": a["article_id"],
                        "title": a.get("title", ""),
                        "pub_date": a.get("pub_date", "unknown"),
                        "source": a.get("source", "pubmed"),
                    }
                    for a in batch
                ],
            ).consume()

        # 2. Chunks + HAS_CHUNK relationships
        chunk_rows = [
            {
                "chunk_id": c["chunk_id"],
                "article_id": c["article_id"],
                "text": c["text"],
                "strategy": c["strategy"],
                "embedding": embeddings[idx].tolist(),
            }
            for idx, c in enumerate(chunks)
        ]
        for batch in tqdm(list(batched(chunk_rows, batch_size)), desc="Inserting Chunks", unit="batch"):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (c:Chunk {chunk_id: row.chunk_id})
                SET c.text = row.text,
                    c.strategy = row.strategy,
                    c.article_id = row.article_id,
                    c.embedding = row.embedding
                WITH c, row
                MATCH (a:Article {article_id: row.article_id})
                MERGE (a)-[:HAS_CHUNK]->(c)
                """,
                rows=batch,
            ).consume()

        # 3. Entities
        for batch in tqdm(list(batched(entities, batch_size)), desc="Inserting Entities", unit="batch"):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (e:Entity {name: row.name})
                SET e.type = row.type
                """,
                rows=batch,
            ).consume()

        # 4. MENTIONS relationships
        for batch in tqdm(list(batched(mentions, batch_size * 2)), desc="Inserting MENTIONS", unit="batch"):
            session.run(
                """
                UNWIND $rows AS row
                MATCH (c:Chunk {chunk_id: row.chunk_id})
                MATCH (e:Entity {name: row.entity_name})
                MERGE (c)-[:MENTIONS]->(e)
                """,
                rows=batch,
            ).consume()

        # 5. SEMANTIC_SIMILAR relationships (bidirectional logical link or undirected via single edge)
        for batch in tqdm(list(batched(similar_edges, batch_size * 2)), desc="Inserting SEMANTIC_SIMILAR", unit="batch"):
            session.run(
                """
                UNWIND $rows AS row
                MATCH (c1:Chunk {chunk_id: row.chunk_id_1})
                MATCH (c2:Chunk {chunk_id: row.chunk_id_2})
                MERGE (c1)-[r:SEMANTIC_SIMILAR]->(c2)
                SET r.score = row.similarity
                """,
                rows=batch,
            ).consume()

        counts_row = session.run(
            """
            RETURN
                count { MATCH (:Article) } AS articles,
                count { MATCH (:Chunk) } AS chunks,
                count { MATCH (:Entity) } AS entities,
                count { MATCH ()-[:HAS_CHUNK]->() } AS has_chunk,
                count { MATCH ()-[:MENTIONS]->() } AS mentions,
                count { MATCH ()-[:SEMANTIC_SIMILAR]->() } AS semantic_similar
            """
        ).single()

    return dict(counts_row) if counts_row else {}


def run_phase2(
    chunks_path: Optional[Path] = None,
    abstracts_path: Optional[Path] = None,
    similarity_threshold: float = settings.similarity_threshold,
    reset: bool = False,
) -> dict[str, int]:
    """Execute Phase 2: embed chunks, extract entities, populate Neo4j & vector index."""
    chunks_file = chunks_path or (settings.data_dir / "chunks_semantic.jsonl")
    abstracts_file = abstracts_path or (settings.data_dir / "abstracts.jsonl")

    chunks = load_chunks_jsonl(chunks_file)
    articles = _read_jsonl(abstracts_file)
    print(f"Loaded {len(articles)} articles and {len(chunks)} chunks from {chunks_file.name}.")

    model = SentenceTransformer(settings.embedding_model)
    embeddings = model.encode(
        [c["text"] for c in chunks],
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    np.save(settings.data_dir / "semantic_chunk_embeddings.npy", embeddings)

    entities, mentions = extract_entities_for_chunks(chunks)
    print(f"Extracted {len(entities)} unique entities and {len(mentions)} MENTIONS edges.")

    similar_edges = compute_semantic_similar_edges(
        [c["chunk_id"] for c in chunks],
        embeddings,
        threshold=similarity_threshold,
    )
    print(f"Found {len(similar_edges)} SEMANTIC_SIMILAR pairs (> {similarity_threshold}).")

    driver = get_neo4j_driver()
    try:
        driver.verify_connectivity()
        if reset:
            print("Clearing existing Neo4j graph...")
            clear_graph(driver)
        setup_schema_and_vector_index(driver)
        counts = batch_insert_graph(
            driver=driver,
            articles=articles,
            chunks=chunks,
            embeddings=embeddings,
            entities=entities,
            mentions=mentions,
            similar_edges=similar_edges,
        )
    finally:
        driver.close()

    print("Phase 2 complete. Neo4j counts:", json.dumps(counts, indent=2))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Build Neo4j Knowledge Graph")
    parser.add_argument("--chunks-path", type=Path, default=None)
    parser.add_argument("--abstracts-path", type=Path, default=None)
    parser.add_argument("--similarity-threshold", type=float, default=settings.similarity_threshold)
    parser.add_argument("--reset", action="store_true", help="Clear Neo4j before loading")
    args = parser.parse_args()
    run_phase2(
        chunks_path=args.chunks_path,
        abstracts_path=args.abstracts_path,
        similarity_threshold=args.similarity_threshold,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()
