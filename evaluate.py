"""Phase 4: Full Evaluation of Retrieval (Recall@5, Recall@10, MRR) and Generation (ROUGE-L, BERTScore)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional

from bert_score import score as bert_score_fn
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from chunker import load_chunks_jsonl
from rag_pipeline import GraphRAGPipeline
from src.config import settings
from src.data_loader import _read_jsonl


def compute_retrieval_metrics(
    retrieved_chunk_ids: list[str],
    gold_chunk_ids: set[str],
) -> dict[str, float]:
    """Compute chunk-level Recall@5, Recall@10, Article Hit@5/10, and Reciprocal Rank."""
    if not gold_chunk_ids:
        return {
            "recall@5": 0.0,
            "recall@10": 0.0,
            "hit@5": 0.0,
            "hit@10": 0.0,
            "mrr": 0.0,
        }

    top5 = retrieved_chunk_ids[:5]
    top10 = retrieved_chunk_ids[:10]

    hits_5 = [cid for cid in top5 if cid in gold_chunk_ids]
    hits_10 = [cid for cid in top10 if cid in gold_chunk_ids]

    rr = 0.0
    for rank, cid in enumerate(top10, start=1):
        if cid in gold_chunk_ids:
            rr = 1.0 / rank
            break

    return {
        "recall@5": len(hits_5) / len(gold_chunk_ids),
        "recall@10": len(hits_10) / len(gold_chunk_ids),
        "hit@5": 1.0 if hits_5 else 0.0,
        "hit@10": 1.0 if hits_10 else 0.0,
        "mrr": rr,
    }


def evaluate_generation_batch(
    predictions: list[str],
    references: list[str],
    bert_model_type: str = "distilbert-base-uncased",
) -> dict[str, float]:
    """Compute average ROUGE-L F1 and BERTScore F1 across prediction/reference pairs."""
    if not predictions:
        return {"rougeL": 0.0, "bertscore_f1": 0.0}

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        scorer.score(ref, pred)["rougeL"].fmeasure
        for pred, ref in zip(predictions, references)
    ]

    _, _, f1 = bert_score_fn(
        predictions,
        references,
        lang="en",
        model_type=bert_model_type,
        verbose=False,
    )
    return {
        "rougeL": float(np.mean(rouge_scores)),
        "bertscore_f1": float(f1.mean().item()),
    }


class FixedChunkBaselineRetriever:
    """In-memory cosine vector baseline over fixed-token chunks (no graph expansion)."""

    def __init__(self, embed_model: SentenceTransformer) -> None:
        self.embed_model = embed_model
        chunks_path = settings.data_dir / "chunks_fixed_token.jsonl"
        self.chunks = load_chunks_jsonl(chunks_path)
        cache_path = settings.data_dir / "fixed_chunk_embeddings.npy"
        if cache_path.exists():
            embs = np.load(cache_path)
            if len(embs) == len(self.chunks):
                self.embeddings = embs
            else:
                self.embeddings = self._encode_and_cache(cache_path)
        else:
            self.embeddings = self._encode_and_cache(cache_path)

        self.gold_by_article: dict[str, set[str]] = {}
        for c in self.chunks:
            self.gold_by_article.setdefault(c["article_id"], set()).add(c["chunk_id"])

    def _encode_and_cache(self, cache_path: Path) -> np.ndarray:
        embs = self.embed_model.encode(
            [c["text"] for c in self.chunks],
            batch_size=128,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.save(cache_path, embs)
        return embs

    def retrieve(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        q_emb = self.embed_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        scores = self.embeddings @ q_emb
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        results: list[dict[str, Any]] = []
        for idx in top_idx:
            ch = dict(self.chunks[int(idx)])
            ch["vector_score"] = round(float(scores[int(idx)]), 4)
            ch["combined_score"] = ch["vector_score"]
            ch["source_type"] = "fixed_vector_baseline"
            results.append(ch)
        return results


def run_evaluation(
    num_questions: int = settings.eval_num_questions,
    num_gen_questions: int = 50,
    include_gds: bool = True,
) -> dict[str, Any]:
    """Run retrieval evaluation (N=num_questions) and generation evaluation (N=num_gen_questions)."""
    qa_items = _read_jsonl(settings.data_dir / "pubmed_qa_filtered.jsonl")[:num_questions]
    semantic_chunks = load_chunks_jsonl(settings.data_dir / "chunks_semantic.jsonl")
    semantic_gold_by_article: dict[str, set[str]] = {}
    for c in semantic_chunks:
        semantic_gold_by_article.setdefault(c["article_id"], set()).add(c["chunk_id"])

    embed_model = SentenceTransformer(settings.embedding_model)
    fixed_baseline = FixedChunkBaselineRetriever(embed_model=embed_model)

    modes = [
        ("fixed_baseline", "Fixed-Token Baseline (Vector Only)"),
        ("semantic_vector", "Semantic Chunks (Vector Only)"),
        ("semantic_graph", "Semantic + Graph Expansion (Depth<=2)"),
    ]
    if include_gds:
        modes.append(("semantic_graph_gds", "Semantic + Graph + GDS PageRank"))

    summary: dict[str, dict[str, Any]] = {}
    per_question_logs: list[dict[str, Any]] = []

    with GraphRAGPipeline(embed_model=embed_model) as pipeline:
        for mode_key, mode_label in modes:
            ret_metrics_list: list[dict[str, float]] = []
            gen_preds: list[str] = []
            gen_refs: list[str] = []

            for q_idx, item in enumerate(tqdm(qa_items, desc=f"Eval [{mode_key}]", unit="q")):
                query = item["question"]
                pubid = str(item["pubid"])

                if mode_key == "fixed_baseline":
                    retrieved = fixed_baseline.retrieve(query, top_k=10)
                    gold_ids = fixed_baseline.gold_by_article.get(pubid, set())
                elif mode_key == "semantic_vector":
                    retrieved = pipeline.retrieve(query, top_k=10, expand_graph=False)
                    gold_ids = semantic_gold_by_article.get(pubid, set())
                elif mode_key == "semantic_graph":
                    retrieved = pipeline.retrieve(query, top_k=10, expand_graph=True, gds_rerank=False)
                    gold_ids = semantic_gold_by_article.get(pubid, set())
                else:
                    retrieved = pipeline.retrieve(query, top_k=10, expand_graph=True, gds_rerank=True)
                    gold_ids = semantic_gold_by_article.get(pubid, set())

                m = compute_retrieval_metrics([c["chunk_id"] for c in retrieved], gold_ids)
                ret_metrics_list.append(m)

                if q_idx < num_gen_questions:
                    ans = pipeline.generate(query, retrieved[:5])
                    gen_preds.append(ans)
                    gen_refs.append(item["long_answer"])
                else:
                    ans = None

                per_question_logs.append(
                    {
                        "mode": mode_key,
                        "pubid": pubid,
                        "question": query,
                        **m,
                        "generated_answer": ans,
                    }
                )

            agg: dict[str, Any] = {
                "label": mode_label,
                "num_retrieval_questions": len(qa_items),
                "num_generation_questions": len(gen_preds),
                "recall@5": round(float(np.mean([x["recall@5"] for x in ret_metrics_list])), 4),
                "recall@10": round(float(np.mean([x["recall@10"] for x in ret_metrics_list])), 4),
                "hit@5": round(float(np.mean([x["hit@5"] for x in ret_metrics_list])), 4),
                "hit@10": round(float(np.mean([x["hit@10"] for x in ret_metrics_list])), 4),
                "mrr": round(float(np.mean([x["mrr"] for x in ret_metrics_list])), 4),
            }
            if gen_preds:
                gen_scores = evaluate_generation_batch(gen_preds, gen_refs)
                agg["rougeL"] = round(gen_scores["rougeL"], 4)
                agg["bertscore_f1"] = round(gen_scores["bertscore_f1"], 4)
            else:
                agg["rougeL"] = 0.0
                agg["bertscore_f1"] = 0.0

            summary[mode_key] = agg

    # Save JSON, CSV, and comparison bar chart
    metrics_json = settings.outputs_dir / "evaluation_metrics.json"
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = settings.outputs_dir / "evaluation_summary.csv"
    fieldnames = [
        "mode",
        "label",
        "num_retrieval_questions",
        "num_generation_questions",
        "recall@5",
        "recall@10",
        "hit@5",
        "hit@10",
        "mrr",
        "rougeL",
        "bertscore_f1",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for k, v in summary.items():
            writer.writerow({"mode": k, **v})

    details_path = settings.outputs_dir / "evaluation_details.jsonl"
    with details_path.open("w", encoding="utf-8") as f:
        for row in per_question_logs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    plot_evaluation_chart(summary, settings.outputs_dir / "evaluation_comparison.png")
    create_evaluation_notebook(settings.project_root / "evaluation.ipynb")

    print("Evaluation summary:\n", json.dumps(summary, indent=2))
    return summary


def plot_evaluation_chart(summary: dict[str, dict[str, Any]], output_path: Path) -> None:
    """Create a grouped bar chart comparing retrieval and generation metrics across configurations."""
    modes = list(summary.keys())
    labels = [summary[m]["label"] for m in modes]
    metrics = ["recall@5", "recall@10", "mrr", "rougeL", "bertscore_f1"]
    metric_names = ["Recall@5", "Recall@10", "MRR", "ROUGE-L", "BERTScore F1"]

    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(modes))

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    for i, (m_key, label) in enumerate(zip(modes, labels)):
        vals = [summary[m_key].get(metric, 0.0) for metric in metrics]
        bars = ax.bar(x + (i - (len(modes) - 1) / 2) * width, vals, width, label=label)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Score")
    ax.set_title("GraphRAG Evaluation: Fixed Baseline vs. Semantic + Graph Expansion + GDS")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def create_evaluation_notebook(notebook_path: Path) -> None:
    """Generate a structured Jupyter notebook presenting Phase 4 evaluation metrics and plots."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# GraphRAG for Scientific Literature — Phase 4 Evaluation\n\n"
            "This notebook evaluates retrieval quality (**Recall@5**, **Recall@10**, **MRR**) and "
            "generation quality (**ROUGE-L**, **BERTScore F1**) on PubMedQA (`pqa_labeled`) "
            "questions aligned with our 5,000-abstract PubMed corpus.\n\n"
            "Configurations compared:\n"
            "1. **Fixed-Token Baseline (Vector Only)**\n"
            "2. **Semantic Chunks (Vector Only)**\n"
            "3. **Semantic + Graph Expansion (Depth ≤ 2)**\n"
            "4. **Semantic + Graph + GDS PageRank Re-ranking**"
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from pathlib import Path\n\n"
            "summary_df = pd.read_csv('outputs/evaluation_summary.csv')\n"
            "summary_df"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename='outputs/evaluation_comparison.png'))"
        ),
        nbf.v4.new_code_cell(
            "details = [json.loads(line) for line in Path('outputs/evaluation_details.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]\n"
            "details_df = pd.DataFrame(details)\n"
            "details_df.groupby('mode')[['recall@5', 'recall@10', 'hit@5', 'hit@10', 'mrr']].mean().round(4)"
        ),
        nbf.v4.new_markdown_cell(
            "## Re-running Evaluation\n"
            "To re-run the full benchmark from Python or CLI:\n"
            "```bash\n"
            "python evaluate.py --num-questions 200 --num-gen-questions 50\n"
            "```"
        ),
    ]
    nb["cells"] = cells
    notebook_path.write_text(nbf.writes(nb), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: Full GraphRAG Evaluation")
    parser.add_argument("--num-questions", type=int, default=settings.eval_num_questions)
    parser.add_argument("--num-gen-questions", type=int, default=50)
    parser.add_argument("--no-gds", action="store_true")
    args = parser.parse_args()
    run_evaluation(
        num_questions=args.num_questions,
        num_gen_questions=args.num_gen_questions,
        include_gds=not args.no_gds,
    )


if __name__ == "__main__":
    main()
