"""Phase 1: Semantic Chunking for PubMed abstracts.

Implements three chunking strategies:
1. ``fixed_token``: 100-token non-overlapping slices.
2. ``sentence_boundary``: Sentence-aware merging up to a token limit.
3. ``semantic``: Sentence embedding with ``all-MiniLM-L6-v2`` followed by
   HDBSCAN (with agglomerative clustering fallback) to form topically cohesive chunks.

Also generates a UMAP validation scatter plot colored by topic cluster.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.manifold import TSNE
from tqdm import tqdm
import pysbd
import umap

from src.config import settings
from src.data_loader import load_or_build_corpus

_SEGMENTER = pysbd.Segmenter(language="en", clean=False)


def split_sentences(text: str) -> list[str]:
    """Split scientific text into clean sentences using pySBD."""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    sentences = [s.strip() for s in _SEGMENTER.segment(normalized) if s and s.strip()]
    return sentences if sentences else [normalized]


def chunk_fixed_token(
    article_id: str,
    text: str,
    chunk_size: int = 100,
) -> list[dict[str, Any]]:
    """Fixed-token baseline: 100 whitespace tokens, zero overlap."""
    tokens = text.split()
    if not tokens:
        return []
    chunks: list[dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(tokens), chunk_size)):
        piece = " ".join(tokens[start : start + chunk_size]).strip()
        if not piece:
            continue
        chunks.append(
            {
                "article_id": article_id,
                "chunk_id": f"{article_id}__fixed__{idx}",
                "text": piece,
                "strategy": "fixed_token",
            }
        )
    return chunks


def chunk_sentence_boundary(
    article_id: str,
    text: str,
    max_tokens: int = 100,
) -> list[dict[str, Any]]:
    """Sentence-boundary strategy: merge sentences until reaching ``max_tokens``."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[dict[str, Any]] = []
    current_sents: list[str] = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = len(sent.split())
        if current_sents and (current_tokens + sent_tokens > max_tokens):
            chunks.append(
                {
                    "article_id": article_id,
                    "chunk_id": f"{article_id}__sentence__{len(chunks)}",
                    "text": " ".join(current_sents),
                    "strategy": "sentence_boundary",
                }
            )
            current_sents = [sent]
            current_tokens = sent_tokens
        else:
            current_sents.append(sent)
            current_tokens += sent_tokens

    if current_sents:
        chunks.append(
            {
                "article_id": article_id,
                "chunk_id": f"{article_id}__sentence__{len(chunks)}",
                "text": " ".join(current_sents),
                "strategy": "sentence_boundary",
            }
        )
    return chunks


def cluster_sentence_embeddings(
    sentences: list[str],
    embeddings: np.ndarray,
    min_cluster_size: int = 2,
    agglomerative_distance_threshold: float = 0.55,
) -> np.ndarray:
    """Cluster normalized sentence embeddings into topical groups using HDBSCAN + fallback."""
    n = len(sentences)
    if n <= 2:
        return np.zeros(n, dtype=int)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=1,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(embeddings)

    unique_non_noise = [lbl for lbl in set(labels) if lbl != -1]
    # If HDBSCAN treats everything as noise or collapses a long abstract into 1 cluster,
    # apply AgglomerativeClustering with cosine distance to capture semantic shifts.
    if len(unique_non_noise) == 0 or (len(unique_non_noise) == 1 and n >= 4):
        agg = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=agglomerative_distance_threshold,
        )
        labels = agg.fit_predict(embeddings)
        return labels

    # Assign any remaining HDBSCAN noise (-1) sentences to the nearest cluster centroid
    # so no abstract content is lost.
    if -1 in labels:
        centroids = {
            lbl: embeddings[labels == lbl].mean(axis=0)
            for lbl in unique_non_noise
        }
        for i, lbl in enumerate(labels):
            if lbl == -1:
                best_lbl = max(
                    centroids,
                    key=lambda c: float(np.dot(embeddings[i], centroids[c])),
                )
                labels[i] = best_lbl

    return labels


def chunk_semantic_batch(
    abstracts: list[dict[str, Any]],
    model: Optional[SentenceTransformer] = None,
    batch_size: int = 256,
) -> tuple[list[dict[str, Any]], np.ndarray, list[str]]:
    """Run semantic clustering across all abstracts with batched sentence encoding.

    Returns:
        chunks: List of semantic chunk dicts (``article_id``, ``chunk_id``, ``text``, ``strategy``).
        sample_embeddings: Sentence embeddings (for validation plotting).
        sample_texts: Corresponding sentence texts.
    """
    if model is None:
        model = SentenceTransformer(settings.embedding_model)

    all_sentences: list[str] = []
    article_slices: list[tuple[str, int, int]] = []

    for doc in abstracts:
        sents = split_sentences(doc["text"])
        if not sents:
            continue
        start = len(all_sentences)
        all_sentences.extend(sents)
        end = len(all_sentences)
        article_slices.append((doc["article_id"], start, end))

    if not all_sentences:
        return [], np.empty((0, settings.embedding_dim)), []

    embeddings = model.encode(
        all_sentences,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    semantic_chunks: list[dict[str, Any]] = []
    for article_id, start, end in tqdm(article_slices, desc="Semantic clustering", unit="doc"):
        doc_sents = all_sentences[start:end]
        doc_embs = embeddings[start:end]
        labels = cluster_sentence_embeddings(doc_sents, doc_embs)

        # Group sentence indices by cluster label, preserving intra-cluster order
        groups: dict[int, list[int]] = {}
        for sent_idx, lbl in enumerate(labels):
            groups.setdefault(int(lbl), []).append(sent_idx)

        # Order clusters by their earliest sentence in the abstract
        ordered_groups = sorted(groups.values(), key=lambda idxs: idxs[0])
        for chunk_idx, sent_indices in enumerate(ordered_groups):
            chunk_text = " ".join(doc_sents[i] for i in sent_indices).strip()
            if not chunk_text:
                continue
            semantic_chunks.append(
                {
                    "article_id": article_id,
                    "chunk_id": f"{article_id}__semantic__{chunk_idx}",
                    "text": chunk_text,
                    "strategy": "semantic",
                }
            )

    return semantic_chunks, embeddings, all_sentences


def generate_validation_plot(
    chunks: list[dict[str, Any]],
    model: Optional[SentenceTransformer] = None,
    sample_size: int = 1500,
    n_clusters: int = 12,
    output_dir: Path = settings.outputs_dir,
) -> tuple[Path, Path]:
    """Visualize semantic chunks with UMAP (and t-SNE fallback) colored by topic cluster."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not chunks:
        raise ValueError("No chunks available to plot.")

    rng = np.random.default_rng(42)
    if len(chunks) > sample_size:
        idx = rng.choice(len(chunks), size=sample_size, replace=False)
        sampled = [chunks[int(i)] for i in idx]
    else:
        sampled = chunks

    if model is None:
        model = SentenceTransformer(settings.embedding_model)

    texts = [c["text"] for c in sampled]
    embs = model.encode(
        texts,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # Cluster chunk embeddings globally using HDBSCAN first, falling back to KMeans
    # if noise ratio is high on diverse samples so topic regions remain clearly colored.
    hdb = hdbscan.HDBSCAN(min_cluster_size=15, min_samples=5, metric="euclidean")
    cluster_labels = hdb.fit_predict(embs)
    unique_valid = [c for c in set(cluster_labels) if c != -1]
    if len(unique_valid) < 4:
        k = min(n_clusters, max(2, len(sampled) // 20))
        cluster_labels = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(embs)

    try:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
        coords = reducer.fit_transform(embs)
        method_name = "UMAP"
    except Exception:
        reducer = TSNE(n_components=2, perplexity=min(30, max(5, len(sampled) // 4)), random_state=42)
        coords = reducer.fit_transform(embs)
        method_name = "t-SNE"

    # Interactive Plotly HTML
    hover_snippets = [t[:140].replace("\n", " ") + "..." for t in texts]
    fig = px.scatter(
        x=coords[:, 0],
        y=coords[:, 1],
        color=[f"Cluster {lbl}" for lbl in cluster_labels],
        hover_name=[c["chunk_id"] for c in sampled],
        hover_data={"Preview": hover_snippets},
        title=f"Semantic Chunks {method_name} Projection (n={len(sampled)})",
        labels={"x": f"{method_name}-1", "y": f"{method_name}-2", "color": "Topic Cluster"},
        template="plotly_white",
    )
    html_path = output_dir / "semantic_chunks_umap.html"
    fig.write_html(str(html_path))

    # Static Matplotlib PNG
    plt.figure(figsize=(10, 7), dpi=150)
    scatter = plt.scatter(
        coords[:, 0],
        coords[:, 1],
        c=cluster_labels,
        cmap="tab20",
        s=14,
        alpha=0.78,
    )
    plt.colorbar(scatter, label="Cluster Label")
    plt.title(f"Semantic Chunks {method_name} Validation Plot (n={len(sampled)})")
    plt.xlabel(f"{method_name}-1")
    plt.ylabel(f"{method_name}-2")
    plt.tight_layout()
    png_path = output_dir / "semantic_chunks_umap.png"
    plt.savefig(png_path)
    plt.close()

    return html_path, png_path


def save_chunks_jsonl(chunks: list[dict[str, Any]], path: Path) -> None:
    """Persist chunks in JSON Lines format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def load_chunks_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load chunks from a JSON Lines file."""
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def run_phase1(
    num_abstracts: int = settings.num_abstracts,
    qa_pool_size: int = 500,
    make_plot: bool = True,
) -> dict[str, Any]:
    """Execute Phase 1 end-to-end: load abstracts, build 3 chunk sets, and plot."""
    abstracts, qa_pairs = load_or_build_corpus(
        num_abstracts=num_abstracts,
        qa_pool_size=qa_pool_size,
    )
    print(f"Loaded {len(abstracts)} abstracts and {len(qa_pairs)} aligned PubMedQA questions.")

    fixed_chunks: list[dict[str, Any]] = []
    sentence_chunks: list[dict[str, Any]] = []
    for doc in tqdm(abstracts, desc="Fixed & sentence chunking", unit="doc"):
        fixed_chunks.extend(chunk_fixed_token(doc["article_id"], doc["text"], chunk_size=100))
        sentence_chunks.extend(chunk_sentence_boundary(doc["article_id"], doc["text"], max_tokens=100))

    model = SentenceTransformer(settings.embedding_model)
    semantic_chunks, _, _ = chunk_semantic_batch(abstracts, model=model)

    fixed_path = settings.data_dir / "chunks_fixed_token.jsonl"
    sentence_path = settings.data_dir / "chunks_sentence_boundary.jsonl"
    semantic_path = settings.data_dir / "chunks_semantic.jsonl"

    save_chunks_jsonl(fixed_chunks, fixed_path)
    save_chunks_jsonl(sentence_chunks, sentence_path)
    save_chunks_jsonl(semantic_chunks, semantic_path)

    stats: dict[str, Any] = {
        "num_abstracts": len(abstracts),
        "num_qa_pairs": len(qa_pairs),
        "fixed_token_chunks": len(fixed_chunks),
        "sentence_boundary_chunks": len(sentence_chunks),
        "semantic_chunks": len(semantic_chunks),
    }

    if make_plot:
        html_path, png_path = generate_validation_plot(semantic_chunks, model=model)
        stats["plot_html"] = str(html_path)
        stats["plot_png"] = str(png_path)

    print("Phase 1 complete:", json.dumps(stats, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Semantic Chunking for PubMed Abstracts")
    parser.add_argument("--num-abstracts", type=int, default=settings.num_abstracts)
    parser.add_argument("--qa-pool-size", type=int, default=500)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run_phase1(
        num_abstracts=args.num_abstracts,
        qa_pool_size=args.qa_pool_size,
        make_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
