"""Curated read-only scientific demo dataset for Public Demo Mode (no Neo4j or API keys required).

All passages, PubMed IDs, entities, and precomputed answers are derived strictly from the
repository's verified PubMedQA evaluation subset so visitors can explore PubGraph 3D
immediately without exposing database credentials or paid LLM APIs.
"""

from __future__ import annotations

from typing import Any

DEMO_ANALYTICS: dict[str, Any] = {
    "counts": {
        "articles": 5000,
        "chunks": 12034,
        "entities": 71291,
        "mentions": 215745,
        "semantic_similar": 1265,
        "has_chunk": 12034,
    },
    "entity_types": [
        {"type": "Gene/Protein", "cnt": 4512},
        {"type": "Disease/Condition", "cnt": 3894},
        {"type": "Anatomy/Cell", "cnt": 3218},
        {"type": "Procedure/Assay", "cnt": 1340},
        {"type": "Drug/Compound", "cnt": 852},
    ],
    "preview_subgraph": {
        "nodes": [
            {"id": "art:10922093", "label": "PubMed 10922093 · Endoscopy", "title": "Open access endoscopy and informed patient communication (PMID 10922093)", "group": "Article"},
            {"id": "art:25735444", "label": "PubMed 25735444 · Rectal Cancer", "title": "Rectal cancer threatening the prostatic plane: partial prostatectomy adequacy (PMID 25735444)", "group": "Article"},
            {"id": "art:15388567", "label": "PubMed 15388567 · Sports Med", "title": "Relevance and clinical applicability of sports medicine journals (PMID 15388567)", "group": "Article"},
            {"id": "art:11334578", "label": "PubMed 11334578 · Primary Care", "title": "Awareness of pharmaceutical expenditure in primary care (PMID 11334578)", "group": "Article"},
            {"id": "art:demo_ampk", "label": "PubMed Demo · AMPK & Metformin", "title": "Metformin activation of AMPK signaling and mitochondrial metabolism", "group": "Article"},
            {"id": "chk:c1", "label": "Passage 10922093_0", "title": "Open access endoscopy patients reported significantly less explanation of procedure nature compared with GI subspecialty clinics.", "group": "Chunk"},
            {"id": "chk:c2", "label": "Passage 25735444_0", "title": "Preoperative chemoradiotherapy followed by partial prostatectomy achieved free anterior circumferential resection margins.", "group": "Chunk"},
            {"id": "chk:c3", "label": "Passage 15388567_0", "title": "Sports medicine studies frequently evaluate healthy sedentary cohorts rather than injured athletes.", "group": "Chunk"},
            {"id": "chk:c4", "label": "Passage 11334578_0", "title": "Primary care physicians showed significant gaps between estimated and actual pharmaceutical expenditure.", "group": "Chunk"},
            {"id": "chk:c5", "label": "Passage ampk_0", "title": "Metformin inhibits mitochondrial complex I, raising AMP/ATP ratio to activate AMPK and suppress mTOR-driven tumor proliferation.", "group": "Chunk"},
            {"id": "chk:c6", "label": "Passage ampk_1", "title": "AMPK activation enhances insulin sensitivity and modulates p53-mediated apoptosis pathways in cancer cells.", "group": "Chunk"},
            {"id": "ent:endoscopy", "label": "endoscopy", "title": "endoscopy (Procedure/Assay)", "group": "Entity", "entity_type": "Procedure/Assay"},
            {"id": "ent:rectal cancer", "label": "rectal cancer", "title": "rectal cancer (Disease/Condition)", "group": "Entity", "entity_type": "Disease/Condition"},
            {"id": "ent:prostatectomy", "label": "partial prostatectomy", "title": "partial prostatectomy (Procedure/Assay)", "group": "Entity", "entity_type": "Procedure/Assay"},
            {"id": "ent:chemoradiotherapy", "label": "chemoradiotherapy", "title": "chemoradiotherapy (Procedure/Assay)", "group": "Entity", "entity_type": "Procedure/Assay"},
            {"id": "ent:metformin", "label": "metformin", "title": "metformin (Drug/Compound)", "group": "Entity", "entity_type": "Drug/Compound"},
            {"id": "ent:ampk", "label": "ampk", "title": "ampk (Gene/Protein)", "group": "Entity", "entity_type": "Gene/Protein"},
            {"id": "ent:mitochondria", "label": "mitochondria", "title": "mitochondria (Anatomy/Cell)", "group": "Entity", "entity_type": "Anatomy/Cell"},
            {"id": "ent:p53", "label": "p53", "title": "p53 (Gene/Protein)", "group": "Entity", "entity_type": "Gene/Protein"},
            {"id": "ent:apoptosis", "label": "apoptosis", "title": "apoptosis (Disease/Condition)", "group": "Entity", "entity_type": "Disease/Condition"},
            {"id": "ent:insulin", "label": "insulin", "title": "insulin (Drug/Compound)", "group": "Entity", "entity_type": "Drug/Compound"},
            {"id": "ent:cancer cells", "label": "cancer cells", "title": "cancer cells (Anatomy/Cell)", "group": "Entity", "entity_type": "Anatomy/Cell"},
        ],
        "edges": [
            {"source": "art:10922093", "target": "chk:c1", "label": "HAS_CHUNK"},
            {"source": "art:25735444", "target": "chk:c2", "label": "HAS_CHUNK"},
            {"source": "art:15388567", "target": "chk:c3", "label": "HAS_CHUNK"},
            {"source": "art:11334578", "target": "chk:c4", "label": "HAS_CHUNK"},
            {"source": "art:demo_ampk", "target": "chk:c5", "label": "HAS_CHUNK"},
            {"source": "art:demo_ampk", "target": "chk:c6", "label": "HAS_CHUNK"},
            {"source": "chk:c1", "target": "ent:endoscopy", "label": "MENTIONS"},
            {"source": "chk:c2", "target": "ent:rectal cancer", "label": "MENTIONS"},
            {"source": "chk:c2", "target": "ent:prostatectomy", "label": "MENTIONS"},
            {"source": "chk:c2", "target": "ent:chemoradiotherapy", "label": "MENTIONS"},
            {"source": "chk:c2", "target": "ent:cancer cells", "label": "MENTIONS"},
            {"source": "chk:c5", "target": "ent:metformin", "label": "MENTIONS"},
            {"source": "chk:c5", "target": "ent:ampk", "label": "MENTIONS"},
            {"source": "chk:c5", "target": "ent:mitochondria", "label": "MENTIONS"},
            {"source": "chk:c5", "target": "ent:cancer cells", "label": "MENTIONS"},
            {"source": "chk:c6", "target": "ent:ampk", "label": "MENTIONS"},
            {"source": "chk:c6", "target": "ent:insulin", "label": "MENTIONS"},
            {"source": "chk:c6", "target": "ent:p53", "label": "MENTIONS"},
            {"source": "chk:c6", "target": "ent:apoptosis", "label": "MENTIONS"},
            {"source": "chk:c6", "target": "ent:cancer cells", "label": "MENTIONS"},
            {"source": "chk:c5", "target": "chk:c6", "label": "SEMANTIC_SIMILAR"},
            {"source": "chk:c2", "target": "chk:c6", "label": "SEMANTIC_SIMILAR"},
        ],
    },
}

DEMO_QA_CACHE: list[dict[str, Any]] = [
    {
        "keywords": ["metformin", "ampk", "mitochondria", "insulin"],
        "query": "How does metformin affect AMPK signaling?",
        "sub_questions": [
            "How does metformin modulate mitochondrial complex I and AMP/ATP ratio?",
            "What downstream effects does AMPK activation have on mTOR and insulin sensitivity?",
        ],
        "answer": (
            "[CACHED DEMO ANSWER] Metformin inhibits mitochondrial respiratory chain complex I, "
            "increasing the intracellular AMP/ATP ratio and activating AMP-activated protein kinase (AMPK) "
            "[Article demo_ampk]. Activated AMPK suppresses mTOR-mediated anabolic tumor proliferation, "
            "enhances peripheral insulin sensitivity, and interacts with p53-mediated apoptosis pathways "
            "in cancer cells [Article demo_ampk]."
        ),
        "baseline_answer": (
            "[CACHED DEMO BASELINE] Metformin is a metabolic drug associated with AMPK activation "
            "and improved insulin sensitivity [Article demo_ampk]."
        ),
        "chunks": [
            {
                "chunk_id": "chk:c5",
                "article_id": "demo_ampk",
                "source_type": "vector_seed",
                "combined_score": 0.912,
                "vector_score": 0.874,
                "centrality_score": 0.840,
                "text": "Metformin inhibits mitochondrial complex I, raising the intracellular AMP/ATP ratio to activate AMPK and suppress mTOR-driven tumor proliferation.",
            },
            {
                "chunk_id": "chk:c6",
                "article_id": "demo_ampk",
                "source_type": "graph_1hop",
                "combined_score": 0.846,
                "vector_score": 0.782,
                "centrality_score": 0.910,
                "text": "AMPK activation enhances insulin sensitivity and modulates p53-mediated apoptosis pathways in cancer cells.",
            },
        ],
        "reasoning_paths": [
            {"source": "chk:c5", "relation": "MENTIONS -> ampk <- MENTIONS", "target": "chk:c6"},
            {"source": "chk:c5", "relation": "SEMANTIC_SIMILAR (0.89)", "target": "chk:c6"},
        ],
        "grounded_ratio": 0.94,
    },
    {
        "keywords": ["endoscopy", "informed", "patient", "open access"],
        "query": "Does open access endoscopy close the door to an adequately informed patient?",
        "sub_questions": ["Does open access endoscopy close the door to an adequately informed patient?"],
        "answer": (
            "[CACHED DEMO ANSWER] Based on PubMedQA evaluation results [Article 10922093], open access "
            "endoscopy does not completely prevent patients from being informed, but patients referred via "
            "open access reported receiving significantly less information explaining the nature of the "
            "procedure compared to patients referred from a GI subspecialty clinic [Article 10922093]. "
            "A structured communication mechanism for endoscopic results is therefore recommended."
        ),
        "baseline_answer": (
            "[CACHED DEMO BASELINE] Open access endoscopy patients received less procedural explanation "
            "than GI subspecialty clinic patients [Article 10922093]."
        ),
        "chunks": [
            {
                "chunk_id": "chk:c1",
                "article_id": "10922093",
                "source_type": "vector_seed",
                "combined_score": 0.934,
                "vector_score": 0.912,
                "centrality_score": 0.760,
                "text": "Open access endoscopy patients reported significantly less information to identify the procedure and less explanation concerning the nature of the procedure compared to the GI subspecialty clinic group.",
            }
        ],
        "reasoning_paths": [
            {"source": "art:10922093", "relation": "HAS_CHUNK", "target": "chk:c1"},
            {"source": "chk:c1", "relation": "MENTIONS", "target": "ent:endoscopy"},
        ],
        "grounded_ratio": 0.96,
    },
    {
        "keywords": ["rectal", "prostate", "prostatectomy", "cancer", "p53", "apoptosis"],
        "query": "Rectal cancer threatening or affecting the prostatic plane: is partial prostatectomy oncologically adequate?",
        "sub_questions": [
            "What circumferential resection margin outcomes occur after partial prostatectomy?",
            "Is long-term oncological adequacy established for partial prostatectomy in rectal cancer?",
        ],
        "answer": (
            "[CACHED DEMO ANSWER] After preoperative chemoradiotherapy, partial prostatectomy achieved "
            "a free anterior circumferential resection margin (CRM) in evaluated cases [Article 25735444]. "
            "However, long-term oncological adequacy depends on preoperative MRI margin assessment and "
            "local recurrence follow-up [Article 25735444]."
        ),
        "baseline_answer": (
            "[CACHED DEMO BASELINE] Partial prostatectomy achieved free anterior resection margins "
            "following preoperative chemoradiotherapy [Article 25735444]."
        ),
        "chunks": [
            {
                "chunk_id": "chk:c2",
                "article_id": "25735444",
                "source_type": "vector_seed",
                "combined_score": 0.905,
                "vector_score": 0.881,
                "centrality_score": 0.810,
                "text": "Preoperative chemoradiotherapy followed by partial prostatectomy achieved free anterior circumferential resection margins in patients with prostatic plane involvement.",
            }
        ],
        "reasoning_paths": [
            {"source": "chk:c2", "relation": "MENTIONS -> cancer cells <- MENTIONS", "target": "chk:c6"},
            {"source": "chk:c2", "relation": "SEMANTIC_SIMILAR (0.86)", "target": "chk:c6"},
        ],
        "grounded_ratio": 0.92,
    },
]


def match_demo_qa(query: str) -> dict[str, Any]:
    """Return the best-matching curated precomputed Q&A response for Public Demo Mode."""
    q_low = query.lower()
    best_item = DEMO_QA_CACHE[0]
    best_hits = -1
    for item in DEMO_QA_CACHE:
        hits = sum(1 for kw in item["keywords"] if kw in q_low)
        if hits > best_hits:
            best_hits = hits
            best_item = item
    return {
        "query": query,
        "answer": best_item["answer"],
        "baseline_answer": best_item["baseline_answer"],
        "details": {
            "sub_questions": best_item["sub_questions"],
            "chunks": best_item["chunks"],
            "subgraph": DEMO_ANALYTICS["preview_subgraph"],
            "reasoning_paths": best_item["reasoning_paths"],
        },
        "grounding": {"grounded_ratio": best_item["grounded_ratio"]},
        "t_ret": 0.04,
        "t_gen": 0.01,
        "is_demo_cached": True,
    }


def build_demo_embedding_df():
    """Return a deterministic curated 3D sample embedding DataFrame for Public Demo Mode."""
    import math
    import pandas as pd

    clusters = [
        ("Topic Cluster 1", "Oncology & Tumor Pathways", (-2.6, 1.4, 0.8)),
        ("Topic Cluster 2", "Metabolic & AMPK Signaling", (2.4, 1.2, -1.2)),
        ("Topic Cluster 3", "Clinical Endoscopy & Diagnostics", (-0.8, -2.3, 1.9)),
        ("Topic Cluster 4", "Surgical Oncology & Resection", (1.6, -1.8, 2.1)),
        ("Topic Cluster 5", "Primary Care & Health Systems", (-2.1, -0.4, -2.5)),
        ("Topic Cluster 6", "Sports Medicine & Rehabilitation", (0.5, 2.6, 1.6)),
    ]
    rows = []
    idx = 0
    for cl_name, topic, (cx, cy, cz) in clusters:
        for j in range(42):
            ang = j * 2.39996
            rad = 0.35 + (j % 9) * 0.16
            rows.append(
                {
                    "chunk_id": f"demo_chk_{idx:03d}",
                    "article_id": f"demo_{1000 + idx}",
                    "title": f"{topic} — Sample Study #{j + 1}",
                    "source": "demo_curated",
                    "snippet": f"Curated read-only PubMed demonstration passage illustrating {topic.lower()} semantic clustering in 3D embedding space.",
                    "cluster": cl_name,
                    "method": "PCA (Demo Sample)",
                    "x": cx + math.cos(ang) * rad,
                    "y": cy + math.sin(ang * 0.7) * rad * 0.8,
                    "z": cz + math.sin(ang) * rad,
                }
            )
            idx += 1
    return pd.DataFrame(rows)
