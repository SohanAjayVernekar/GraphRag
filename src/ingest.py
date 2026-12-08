"""Live document/PDF ingestion into the Neo4j Knowledge Graph."""

from __future__ import annotations

import io
import uuid
from typing import Any, Optional

import numpy as np
from neo4j import Driver
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from chunker import chunk_semantic_batch
from graph_builder import (
    batch_insert_graph,
    extract_entities_for_chunks,
    load_spacy_model,
)
from src.config import settings


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract clean text from an uploaded PDF file."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return " ".join(" ".join(pages).split())


def ingest_document_to_neo4j(
    driver: Driver,
    embed_model: SentenceTransformer,
    title: str,
    text: str,
    article_id: Optional[str] = None,
    similarity_threshold: float = settings.similarity_threshold,
) -> dict[str, Any]:
    """Semantically chunk a new document, extract SciSpacy entities, link to Neo4j, and upsert."""
    cleaned_text = " ".join(text.split())
    if len(cleaned_text) < 40:
        raise ValueError("Document text is too short (minimum 40 characters).")

    doc_id = article_id or f"user_{uuid.uuid4().hex[:8]}"
    article = {
        "article_id": doc_id,
        "title": title.strip() or f"Uploaded Study {doc_id}",
        "pub_date": "uploaded",
        "source": "user_upload",
        "text": cleaned_text,
    }

    chunks, _, _ = chunk_semantic_batch([article], model=embed_model)
    if not chunks:
        raise ValueError("No chunks could be created from the provided text.")

    embeddings = embed_model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    nlp = load_spacy_model()
    entities, mentions = extract_entities_for_chunks(chunks, nlp=nlp)

    # Link new chunks against existing chunks in Neo4j via vector index (> threshold)
    similar_edges: list[dict[str, Any]] = []
    with driver.session(database=settings.neo4j_database) as session:
        for idx, ch in enumerate(chunks):
            matches = session.run(
                """
                CALL db.index.vector.queryNodes($index_name, 5, $emb)
                YIELD node, score
                WHERE score > $threshold AND node.chunk_id <> $cid
                RETURN node.chunk_id AS target_id, score
                """,
                index_name=settings.vector_index_name,
                emb=embeddings[idx].tolist(),
                threshold=similarity_threshold,
                cid=ch["chunk_id"],
            )
            for m in matches:
                similar_edges.append(
                    {
                        "chunk_id_1": ch["chunk_id"],
                        "chunk_id_2": m["target_id"],
                        "similarity": round(float(m["score"]), 4),
                    }
                )

    batch_insert_graph(
        driver=driver,
        articles=[article],
        chunks=chunks,
        embeddings=embeddings,
        entities=entities,
        mentions=mentions,
        similar_edges=similar_edges,
    )

    return {
        "article_id": doc_id,
        "title": article["title"],
        "chunks_added": len(chunks),
        "entities_extracted": len(entities),
        "mentions_added": len(mentions),
        "semantic_links_added": len(similar_edges),
    }
