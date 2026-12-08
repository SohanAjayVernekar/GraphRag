"""Unit tests for Phase 1 chunking strategies."""

import numpy as np

from chunker import (
    chunk_fixed_token,
    chunk_sentence_boundary,
    cluster_sentence_embeddings,
    split_sentences,
)


def test_fixed_token_chunking_exact_size_no_overlap() -> None:
    words = [f"tok{i}" for i in range(250)]
    text = " ".join(words)
    chunks = chunk_fixed_token("art_1", text, chunk_size=100)
    assert len(chunks) == 3
    assert len(chunks[0]["text"].split()) == 100
    assert len(chunks[1]["text"].split()) == 100
    assert len(chunks[2]["text"].split()) == 50
    assert all(c["strategy"] == "fixed_token" for c in chunks)
    assert chunks[0]["text"].split()[-1] == "tok99"
    assert chunks[1]["text"].split()[0] == "tok100"


def test_sentence_boundary_preserves_sentences() -> None:
    s1 = "Mitochondria regulate programmed cell death in lace plant leaves. "
    s2 = "Caspase-like proteases are activated during perforation formation. "
    s3 = "Electron microscopy revealed membrane depolarization across cells."
    chunks = chunk_sentence_boundary("art_2", s1 + s2 + s3, max_tokens=16)
    assert len(chunks) >= 2
    assert all(c["strategy"] == "sentence_boundary" for c in chunks)
    joined = " ".join(c["text"] for c in chunks)
    assert "Mitochondria" in joined and "depolarization" in joined


def test_split_sentences_handles_abbreviations() -> None:
    text = "Patients (e.g. elderly adults) were treated vs. placebo. Outcomes improved significantly."
    sents = split_sentences(text)
    assert len(sents) == 2


def test_semantic_clustering_separates_distinct_topics() -> None:
    sents = [
        "Topic A sentence one",
        "Topic A sentence two",
        "Topic B sentence one",
        "Topic B sentence two",
    ]
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.98, 0.0],
        ],
        dtype=np.float32,
    )
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    labels = cluster_sentence_embeddings(sents, embs)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
