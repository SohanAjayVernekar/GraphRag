"""Dataset loading and alignment for PubMed abstracts and PubMedQA."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm

from src.config import settings


def load_or_build_corpus(
    num_abstracts: int = settings.num_abstracts,
    qa_pool_size: int = 500,
    seed: int = 42,
    force_rebuild: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load or build a 5,000-abstract PubMed corpus aligned with PubMedQA (pqa_labeled).

    Because public Hugging Face mirrors of ``scientific_papers/pubmed`` (such as
    ``ccdv/pubmed-summarization``) omit PubMed IDs, we construct the corpus by
    combining ``qa_pool_size`` abstracts from ``qiaojin/PubMedQA`` (``pqa_labeled``)
    with ``num_abstracts - qa_pool_size`` abstracts streamed from
    ``ccdv/pubmed-summarization``. This preserves realistic retrieval difficulty
    over 5,000 abstracts while guaranteeing gold ``pubid`` alignment for Phase 3
    and Phase 4 evaluation.
    """
    abstracts_path = settings.data_dir / "abstracts.jsonl"
    qa_path = settings.data_dir / "pubmed_qa_filtered.jsonl"

    if not force_rebuild and abstracts_path.exists() and qa_path.exists():
        abstracts = _read_jsonl(abstracts_path)
        qa_pairs = _read_jsonl(qa_path)
        if len(abstracts) >= min(num_abstracts, 100) and len(qa_pairs) > 0:
            return abstracts[:num_abstracts], qa_pairs

    rng = random.Random(seed)

    # 1. Load PubMedQA pqa_labeled (1,000 labeled items)
    qa_ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    qa_indices = list(range(len(qa_ds)))
    rng.shuffle(qa_indices)
    selected_qa_indices = qa_indices[: min(qa_pool_size, len(qa_ds), num_abstracts)]

    abstracts: list[dict[str, Any]] = []
    qa_pairs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx in selected_qa_indices:
        row = qa_ds[idx]
        pubid = str(row["pubid"])
        if pubid in seen_ids:
            continue
        seen_ids.add(pubid)

        contexts = row["context"].get("contexts", []) if isinstance(row["context"], dict) else []
        abstract_text = " ".join(c.strip() for c in contexts if c and c.strip()).strip()
        if not abstract_text:
            continue

        abstracts.append(
            {
                "article_id": pubid,
                "title": f"PubMed Study {pubid}",
                "pub_date": "unknown",
                "text": abstract_text,
                "source": "pubmed_qa",
            }
        )
        qa_pairs.append(
            {
                "pubid": pubid,
                "question": row["question"],
                "long_answer": row["long_answer"],
                "final_decision": row["final_decision"],
                "contexts": contexts,
            }
        )

    # 2. Fill remainder of the corpus from ccdv/pubmed-summarization (scientific_papers/pubmed mirror)
    remaining = max(0, num_abstracts - len(abstracts))
    if remaining > 0:
        sp_stream = load_dataset(
            "ccdv/pubmed-summarization",
            "document",
            split="train",
            streaming=True,
        )
        pbar = tqdm(total=remaining, desc="Streaming PubMed abstracts", unit="doc")
        for idx, row in enumerate(sp_stream):
            if len(abstracts) >= num_abstracts:
                break
            raw_abstract = (row.get("abstract") or "").strip()
            # Clean newline/formatting artifacts common in scientific_papers
            clean_abstract = " ".join(raw_abstract.split())
            if len(clean_abstract) < 120:
                continue

            article_id = f"pubmed_sp_{idx}"
            if article_id in seen_ids:
                continue
            seen_ids.add(article_id)

            # Extract a short pseudo-title from the opening clause if no title column exists
            first_sentence = clean_abstract.split(". ")[0][:140].strip()
            abstracts.append(
                {
                    "article_id": article_id,
                    "title": first_sentence if first_sentence else f"PubMed Document {idx}",
                    "pub_date": "unknown",
                    "text": clean_abstract,
                    "source": "scientific_papers_pubmed",
                }
            )
            pbar.update(1)
        pbar.close()

    rng.shuffle(abstracts)
    _write_jsonl(abstracts_path, abstracts)
    _write_jsonl(qa_path, qa_pairs)
    return abstracts, qa_pairs


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
