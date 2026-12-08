"""Unit tests for Phase 2-4 helpers (entity normalization, similarity, metrics, scoring)."""

import numpy as np

from evaluate import compute_retrieval_metrics
from graph_builder import compute_semantic_similar_edges, normalize_entity_name
from rag_pipeline import _sanitize_lucene_query, compute_combined_score
from src.entity_typer import classify_biomedical_entity
from src.query_decomposer import _parse_json_list


def test_normalize_entity_name_filters_noise() -> None:
    assert normalize_entity_name("  BRCA1  ") == "brca1"
    assert normalize_entity_name("patients") is None
    assert normalize_entity_name("123") is None
    assert normalize_entity_name("a") is None
    assert normalize_entity_name("programmed cell death.") == "programmed cell death"


def test_compute_semantic_similar_edges_above_threshold() -> None:
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.14, 0.0],  # cosine ~ 0.99
            [0.0, 1.0, 0.0],    # orthogonal
        ],
        dtype=np.float32,
    )
    edges = compute_semantic_similar_edges(["c0", "c1", "c2"], embs, threshold=0.85)
    assert len(edges) == 1
    assert edges[0]["chunk_id_1"] == "c0"
    assert edges[0]["chunk_id_2"] == "c1"
    assert edges[0]["similarity"] > 0.85


def test_compute_retrieval_metrics() -> None:
    retrieved = ["x1", "g2", "x2", "g1", "x3", "x4", "x5", "x6", "x7", "x8"]
    gold = {"g1", "g2"}
    m = compute_retrieval_metrics(retrieved, gold)
    assert m["recall@5"] == 1.0
    assert m["recall@10"] == 1.0
    assert m["hit@5"] == 1.0
    assert m["mrr"] == 0.5  # first gold hit is at rank 2


def test_combined_score_prefers_closer_hop() -> None:
    s0 = compute_combined_score(0.8, hop_distance=0, shared_entities=0, expand_graph=True)
    s1 = compute_combined_score(0.8, hop_distance=1, shared_entities=1, expand_graph=True)
    s2 = compute_combined_score(0.8, hop_distance=2, shared_entities=1, expand_graph=True)
    assert s0 > s1 > s2


def test_parse_json_list_handles_fenced_output() -> None:
    raw = 'Here are sub-questions:\n```json\n["What is A?", "How does A affect B?"]\n```'
    assert _parse_json_list(raw) == ["What is A?", "How does A affect B?"]


def test_classify_biomedical_entity_categories() -> None:
    assert classify_biomedical_entity("breast cancer") == "Disease/Condition"
    assert classify_biomedical_entity("trastuzumab") == "Drug/Compound"
    assert classify_biomedical_entity("brca1") == "Gene/Protein"
    assert classify_biomedical_entity("mitochondria") == "Anatomy/Cell"
    assert classify_biomedical_entity("open access endoscopy") == "Procedure/Assay"


def test_sanitize_lucene_query_removes_special_chars() -> None:
    q = "Does BRCA1 (p<0.005) cause cancer/apoptosis?"
    sanitized = _sanitize_lucene_query(q)
    assert "(" not in sanitized and "?" not in sanitized and "/" not in sanitized
    assert "BRCA1" in sanitized and "cancer" in sanitized
