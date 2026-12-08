"""Streamlit workspace for exploring scientific literature with GraphRAG."""

from __future__ import annotations

import html as html_lib
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import pandas as pd
import plotly.graph_objects as go
from pyvis.network import Network
import streamlit as st
import streamlit.components.v1 as components

from src.config import settings
from ui.scene3d import render_hero_3d_model, render_subgraph_3d

if TYPE_CHECKING:
    from rag_pipeline import GraphRAGPipeline


st.set_page_config(
    page_title="GraphRAG · PubMed explorer",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="auto",
)

ENTITY_COLORS = {
    "Gene/Protein": "#BDA6FA",
    "Disease/Condition": "#FFA8AC",
    "Drug/Compound": "#89D8C7",
    "Anatomy/Cell": "#C8E98D",
    "Procedure/Assay": "#EFCA85",
    "Biomedical Concept": "#B5B0C3",
}

DEMO_USERNAME = os.getenv("APP_USERNAME", "researcher")
DEMO_PASSWORD = os.getenv("APP_PASSWORD", "graphrag123")


BRAND = (
    '<span class="brand"><span class="brand-mark" aria-hidden="true"><i></i></span>'
    '<span>Graph<span class="brand-suffix">RAG</span></span></span>'
)


def apply_theme(public_page: bool = False) -> None:
    stylesheet = (Path(__file__).parent / "ui" / "theme.css").read_text(encoding="utf-8")
    if public_page:
        stylesheet += """
        [data-testid="stSidebar"], [data-testid="stHeader"],
        [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
        """
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline() -> GraphRAGPipeline:
    from rag_pipeline import GraphRAGPipeline

    return GraphRAGPipeline()


@st.cache_data(ttl=60)
def get_graph_analytics() -> dict[str, Any]:
    """Fetch live Neo4j counts, entity type breakdown, and a default preview subgraph."""
    try:
        pipeline = get_pipeline()
        with pipeline.driver.session(database=settings.neo4j_database) as session:
            counts = dict(
                session.run(
                    """
                    RETURN
                        count { MATCH (:Article) } AS articles,
                        count { MATCH (:Chunk) } AS chunks,
                        count { MATCH (:Entity) } AS entities,
                        count { MATCH ()-[:MENTIONS]->() } AS mentions,
                        count { MATCH ()-[:SEMANTIC_SIMILAR]->() } AS semantic_similar,
                        count { MATCH ()-[:HAS_CHUNK]->() } AS has_chunk
                    """
                ).single()
                or {}
            )
            entity_types = [
                dict(r)
                for r in session.run(
                    "MATCH (e:Entity) RETURN coalesce(e.type, 'Biomedical Concept') AS type, count(*) AS cnt ORDER BY cnt DESC"
                )
            ]
            preview_rows = [
                r["cid"]
                for r in session.run(
                    "MATCH (a:Article {source: 'pubmed_qa'})-[:HAS_CHUNK]->(c:Chunk) RETURN c.chunk_id AS cid LIMIT 6"
                )
            ]
        preview_subgraph = (
            pipeline.fetch_subgraph(preview_rows, max_entities_per_chunk=7)
            if preview_rows
            else {"nodes": [], "edges": []}
        )
        return {
            "counts": counts,
            "entity_types": entity_types,
            "preview_subgraph": preview_subgraph,
        }
    except Exception:
        return {"counts": {}, "entity_types": [], "preview_subgraph": {"nodes": [], "edges": []}}


@st.cache_data
def get_sample_questions() -> list[dict[str, Any]]:
    qa_path = settings.data_dir / "pubmed_qa_filtered.jsonl"
    if not qa_path.exists():
        return [
            {
                "pubid": "demo",
                "question": "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
                "long_answer": "",
            }
        ]
    from src.data_loader import _read_jsonl

    return _read_jsonl(qa_path)[:40]


def render_pyvis_subgraph(subgraph: dict[str, Any], height_px: int = 520) -> str:
    """Render the interactive graph on the workspace canvas."""
    net = Network(
        height=f"{height_px}px",
        width="100%",
        bgcolor="#17151E",
        directed=False,
        cdn_resources="remote",
    )
    net.barnes_hut(gravity=-2700, central_gravity=0.34, spring_length=125)

    for node in subgraph.get("nodes", []):
        group = node["group"]
        if group == "Article":
            color, shape, size = ("#C6B2FF", "box", 21)
        elif group == "Chunk":
            color, shape, size = ("#D9F797", "dot", 17)
        else:
            etype = node.get("entity_type", "Biomedical Concept")
            color = ENTITY_COLORS.get(etype, ENTITY_COLORS["Biomedical Concept"])
            shape, size = ("diamond", 12)

        net.add_node(
            node["id"],
            label=str(node["label"])[:32],
            title=node.get("title", ""),
            color=color,
            shape=shape,
            size=size,
            font={"color": "#17151E" if shape == "box" else "#F5F3FA"},
        )

    for edge in subgraph.get("edges", []):
        net.add_edge(
            edge["source"],
            edge["target"],
            title=edge.get("label", ""),
            label=edge.get("label", ""),
            color="#676177",
            font={"size": 10, "color": "#D1CBDF", "strokeColor": "#17151E"},
        )

    html_content = net.generate_html()
    dark_patch = (
        "<style>html, body, .card { margin: 0; padding: 0; background: #17151E; border: 0; overflow: hidden; } "
        "#mynetwork { border: 0; border-radius: 16px; }</style></head>"
    )
    return html_content.replace("</head>", dark_patch, 1)


def render_cover_page() -> None:
    st.markdown(
        f"""
        <header class="masthead">
          {BRAND}
          <nav aria-label="On this page">
            <a href="#corpus" target="_self">Corpus</a>
            <a href="#methods" target="_self">Methods</a>
          </nav>
        </header>
        """,
        unsafe_allow_html=True,
    )
    copy, illustration = st.columns([1.05, 1], gap="large")
    with copy:
        st.markdown(
            """
            <div class="hero-copy">
              <div class="eyebrow"><i aria-hidden="true"></i>Scientific literature explorer</div>
              <h1>Explore the<br><em>PubMed graph.</em></h1>
              <p>Ask a biomedical question and follow the evidence through articles,
              passages, and the concepts that connect them.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open workspace  →", type="primary"):
            st.session_state["auth_stage"] = "login"
            st.rerun()
    with illustration:
        st.markdown('<div class="hero-3d-shell">', unsafe_allow_html=True)
        components.html(render_hero_3d_model(height_px=460), height=468, scrolling=False)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <section id="corpus" class="corpus-strip" aria-label="Reference corpus">
          <h2>Reference <br>corpus</h2>
          <div><strong>5,000</strong><span>PubMed abstracts</span></div>
          <div><strong>12,034</strong><span>Semantic chunks</span></div>
          <div><strong>71,291</strong><span>Biomedical entities</span></div>
        </section>
        <section id="methods" class="methods">
          <h2>Inside the workspace</h2>
          <div class="method-grid">
            <article><i class="method-icon layers" aria-hidden="true"></i>
              <h3>Semantic search</h3><p>Find passages by keyword and meaning across the PubMed corpus.</p></article>
            <article><i class="method-icon links" aria-hidden="true"></i>
              <h3>Knowledge graph</h3><p>Trace connections between papers, passages, and biomedical entities.</p></article>
            <article><i class="method-icon bars" aria-hidden="true"></i>
              <h3>Benchmarks</h3><p>Compare retrieval and answer quality across graph and vector pipelines.</p></article>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    components.html(
        """
        <script>
        (function() {
          const doc = window.parent && window.parent.document;
          if (!doc) return;
          const bindNav = () => {
            doc.querySelectorAll('.masthead nav a[href^="#"]').forEach(link => {
              if (link.dataset.boundScroll) return;
              link.dataset.boundScroll = "1";
              link.addEventListener('click', (e) => {
                e.preventDefault();
                const id = link.getAttribute('href').slice(1);
                const target = doc.getElementById(id);
                if (!target) return;
                target.scrollIntoView({ behavior: 'smooth', block: 'center' });
                target.classList.add('section-flash');
                setTimeout(() => target.classList.remove('section-flash'), 1200);
              });
            });
          };
          bindNav();
          setTimeout(bindNav, 350);
        })();
        </script>
        """,
        height=0,
    )


def render_login_page() -> None:
    _, center_col, _ = st.columns([1, 2, 1])
    with center_col:
        st.markdown(
            f"""
            <header class="login-intro">{BRAND}
              <h1>Workspace sign in</h1>
              <p>Enter your researcher credentials to explore the PubMed graph.</p>
            </header>
            """,
            unsafe_allow_html=True,
        )
        demo_login = "APP_USERNAME" not in os.environ and "APP_PASSWORD" not in os.environ
        with st.form("login_form"):
            username = st.text_input("Researcher username", value=DEMO_USERNAME if demo_login else "")
            password = st.text_input("Password", type="password", value=DEMO_PASSWORD if demo_login else "")
            if demo_login:
                st.caption("Demo credentials are filled in. Sign in to open the workspace.")
            submitted = st.form_submit_button("Sign in  →", type="primary", use_container_width=True)

        if submitted:
            if username.strip() == DEMO_USERNAME and password == DEMO_PASSWORD:
                st.session_state["authenticated"] = True
                st.session_state["username"] = username.strip()
                st.session_state["auth_stage"] = "app"
                st.rerun()
            else:
                st.error("Invalid username or password.")

        if st.button("← Back to explorer", use_container_width=True):
            st.session_state["auth_stage"] = "cover"
            st.rerun()


def render_page_header(title: str, subtitle: str, analytics: dict[str, Any]) -> None:
    counts = analytics.get("counts", {})
    corpus_label = f"{counts['articles']:,} articles" if "articles" in counts else "Corpus unavailable"
    model_name = settings.ollama_model if settings.llm_provider == "ollama" else settings.openai_model
    st.markdown(
        f"""
        <header class="page-heading">
            <div class="page-context"><span>PubMed workspace</span>
              <span>{corpus_label} &nbsp;·&nbsp; {html_lib.escape(model_name)}</span>
            </div>
            <h1>{html_lib.escape(title)}</h1>
            <p>{html_lib.escape(subtitle)}</p>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_overview_page(analytics: dict[str, Any]) -> None:
    """Page 1: Graph Overview & Telemetry (1 feature)."""
    render_page_header(
        "Graph overview",
        "Explore the corpus, its biomedical entities, and the performance of each retrieval method.",
        analytics,
    )
    counts = analytics.get("counts", {})
    ent_rows = analytics.get("entity_types", [])
    typed_total = sum(r["cnt"] for r in ent_rows if r["type"] != "Biomedical Concept")
    total_rels = (
        counts.get("mentions", 0)
        + counts.get("has_chunk", 0)
        + counts.get("semantic_similar", 0)
    )

    if counts:
        st.markdown(
            f"""
            <div class="vx-mini-grid">
                <div class="vx-mini-tile">
                    <div class="vx-mini-label">PubMed abstracts</div>
                    <div class="vx-mini-val">{counts.get('articles', 0):,}</div>
                    <div class="vx-mini-sub">Indexed articles</div>
                </div>
                <div class="vx-mini-tile">
                    <div class="vx-mini-label">Semantic chunks</div>
                    <div class="vx-mini-val">{counts.get('chunks', 0):,}</div>
                    <div class="vx-mini-sub">Searchable passages</div>
                </div>
                <div class="vx-mini-tile">
                    <div class="vx-mini-label">Biomedical entities</div>
                    <div class="vx-mini-val">{counts.get('entities', 0):,}</div>
                    <div class="vx-mini-sub">{typed_total:,} typed concepts</div>
                </div>
                <div class="vx-mini-tile">
                    <div class="vx-mini-label">Graph relationships</div>
                    <div class="vx-mini-val">{total_rels:,}</div>
                    <div class="vx-mini-sub">{counts.get('semantic_similar', 0):,} similarity edges</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Live corpus counts are unavailable. Check the Neo4j connection to see graph statistics.")

    c1, c2 = st.columns([1.0, 1.35], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("#### Entity distribution")
            typed_rows = [r for r in ent_rows if r["type"] != "Biomedical Concept"][:5]
            if typed_rows:
                fig = go.Figure(
                    data=[
                        go.Pie(
                            labels=[r["type"] for r in typed_rows],
                            values=[r["cnt"] for r in typed_rows],
                            hole=0.68,
                            marker=dict(
                                colors=[ENTITY_COLORS.get(r["type"], "#B5B0C3") for r in typed_rows],
                                line=dict(color="#201E29", width=3),
                            ),
                            textinfo="none",
                        )
                    ]
                )
                fig.update_layout(
                    margin=dict(l=8, r=8, t=12, b=8),
                    height=320,
                    legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#E8E4F1"),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.caption("The distribution appears when typed entities are available in Neo4j.")
    with c2:
        with st.container(border=True):
            st.markdown("#### Retrieval and generation scores")
            summary_path = settings.outputs_dir / "evaluation_summary.csv"
            if summary_path.exists():
                df = pd.read_csv(summary_path)
                metrics = ["recall@5", "recall@10", "bertscore_f1", "mrr", "hit@10"]
                x_labels = ["Recall@5", "Recall@10", "BERTScore", "MRR", "Hit@10"]
                fig2 = go.Figure()
                for mode, name, color in [
                    ("semantic_graph", "Semantic + Graph", "#D9F797"),
                    ("semantic_vector", "Semantic Vector", "#BDA6FA"),
                    ("fixed_baseline", "Fixed Baseline", "#89D8C7"),
                ]:
                    row = df[df["mode"] == mode].iloc[0]
                    fig2.add_trace(
                        go.Scatter(
                            x=x_labels,
                            y=[row[m] for m in metrics],
                            name=name,
                            mode="lines+markers",
                            line=dict(color=color, width=3, shape="spline"),
                        )
                    )
                fig2.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=-0.20),
                    yaxis=dict(range=[0.50, 1.03]),
                    height=320,
                    margin=dict(l=12, r=12, t=20, b=12),
                )
                st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
            else:
                st.caption("Run the evaluation to see retrieval and generation scores.")

    st.markdown(
        """
        <h4 class="reference-heading">Reference benchmark</h4>
        <div class="vx-seg-bar">
            <div class="vx-seg vx-seg-1"><div class="vx-seg-lbl">Phase 1 Chunks</div><div class="vx-seg-val">12,034</div></div>
            <div class="vx-seg vx-seg-2"><div class="vx-seg-lbl">Phase 2 Entities</div><div class="vx-seg-val">71,291</div></div>
            <div class="vx-seg vx-seg-3"><div class="vx-seg-lbl">Hit@10</div><div class="vx-seg-val">96.5%</div></div>
            <div class="vx-seg vx-seg-4"><div class="vx-seg-lbl">Graph ROUGE-L</div><div class="vx-seg-val">0.211</div></div>
            <div class="vx-seg vx-seg-5"><div class="vx-seg-lbl">BERTScore F1</div><div class="vx-seg-val">0.803</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ask_page(analytics: dict[str, Any]) -> None:
    """Page 2: Ask & Answer (1 feature: Query, Retrieval Controls, Streamed Answer, Evidence)."""
    render_page_header(
        "Ask GraphRAG",
        "Ask a biomedical question and inspect the passages behind the answer.",
        analytics,
    )
    sample_items = get_sample_questions()
    question_options = ["Write your own question"] + [item["question"] for item in sample_items]
    qa_lookup = {item["question"]: item for item in sample_items}

    with st.container(border=True):
        query = st.text_area(
            "Research question",
            placeholder="How does metformin affect AMPK signaling?",
            key="research_question",
            height=100,
        )

        def select_sample() -> None:
            sample = st.session_state["sample_question"]
            st.session_state["research_question"] = "" if sample == question_options[0] else sample

        st.selectbox("Sample questions", question_options, key="sample_question", on_change=select_sample)
        with st.expander("Retrieval settings"):
            pipeline_col, depth_col, rank_col = st.columns([1.7, 1, 1])
            with pipeline_col:
                retrieval_mode = st.selectbox(
                    "Retrieval pipeline",
                    options=["Hybrid + Graph + GDS", "Graph Expansion Only", "Vector-Only Baseline"],
                )
            with depth_col:
                top_k = st.selectbox("Passages to retrieve", options=[3, 5, 8, 10, 15], index=1)
            with rank_col:
                gds_algorithm = st.selectbox(
                    "GDS centrality", options=["pagerank", "betweenness"],
                    disabled=retrieval_mode != "Hybrid + Graph + GDS",
                )
            decompose = st.checkbox("Decompose the question into sub-questions", value=False)
            compare_mode = st.checkbox("Compare vector and graph answers side by side", value=False)
        run_clicked = st.button("Ask graph  →", type="primary")
        if run_clicked and not query.strip():
            st.warning("Enter a question or choose a sample to search the graph.")

    expand_graph = retrieval_mode != "Vector-Only Baseline"
    hybrid_search = retrieval_mode == "Hybrid + Graph + GDS"
    gds_rerank = retrieval_mode == "Hybrid + Graph + GDS"

    if run_clicked and query.strip():
        pipeline = get_pipeline()
        cleaned_query = query.strip()
        with st.spinner("Retrieving subgraph & generating grounded answer..."):
            t0 = time.perf_counter()
            details = pipeline.retrieve_with_details(
                query=cleaned_query,
                top_k=top_k,
                expand_graph=expand_graph,
                decompose=decompose,
                gds_rerank=gds_rerank,
                gds_algorithm=gds_algorithm,
                hybrid_search=hybrid_search,
                include_subgraph=True,
            )
            t_ret = time.perf_counter() - t0

        st.session_state["last_result"] = {
            "query": cleaned_query,
            "details": details,
            "t_ret": t_ret,
            "compare_mode": compare_mode,
        }

        if not compare_mode:
            stream_box = st.empty()
            t1 = time.perf_counter()
            acc = ""
            for tok in pipeline.generate_stream(cleaned_query, details["chunks"]):
                acc += tok
                stream_box.markdown(
                    f'<div class="vx-answer-panel"><b>Synthesized Answer</b><br>{html_lib.escape(acc).replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True,
                )
            t_gen = time.perf_counter() - t1
            answer = acc.strip()
            baseline_answer = None
        else:
            t1 = time.perf_counter()
            answer = pipeline.generate(cleaned_query, details["chunks"])
            base_details = pipeline.retrieve_with_details(
                query=cleaned_query,
                top_k=top_k,
                expand_graph=False,
                decompose=False,
                gds_rerank=False,
                hybrid_search=False,
                include_subgraph=False,
            )
            baseline_answer = pipeline.generate(cleaned_query, base_details["chunks"])
            t_gen = time.perf_counter() - t1

        grounding = pipeline.compute_groundedness(answer, details["chunks"])
        st.session_state["last_result"].update(
            {
                "answer": answer,
                "t_gen": t_gen,
                "grounding": grounding,
                "baseline_answer": baseline_answer,
                "streamed_once": not compare_mode,
            }
        )
    elif "last_result" in st.session_state:
        st.session_state["last_result"]["streamed_once"] = False

    saved = st.session_state.get("last_result")
    if not saved:
        return

    details = saved["details"]
    answer = saved["answer"]
    grounding = saved["grounding"]
    ground_pct = int(round(grounding["grounded_ratio"] * 100))

    if len(details["sub_questions"]) > 1:
        st.caption("Sub-questions: " + " | ".join(details["sub_questions"]))

    if saved.get("compare_mode") and saved.get("baseline_answer"):
        cv, cg = st.columns(2)
        with cv:
            st.markdown(f'<div class="vx-answer-panel"><b>Vector-Only Baseline</b><br>{html_lib.escape(saved["baseline_answer"])}</div>', unsafe_allow_html=True)
        with cg:
            st.markdown(f'<div class="vx-answer-panel"><b>Graph-Enhanced RAG</b><br>{html_lib.escape(answer)}</div>', unsafe_allow_html=True)
    elif not saved.get("streamed_once"):
        st.markdown(f'<div class="vx-answer-panel"><b>Synthesized Answer</b><br>{html_lib.escape(answer)}</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="vx-seg-bar">
            <div class="vx-seg vx-seg-1"><div class="vx-seg-lbl">Retrieval</div><div class="vx-seg-val">{saved['t_ret']:.2f}s</div></div>
            <div class="vx-seg vx-seg-2"><div class="vx-seg-lbl">Generation</div><div class="vx-seg-val">{saved['t_gen']:.2f}s</div></div>
            <div class="vx-seg vx-seg-3"><div class="vx-seg-lbl">Groundedness</div><div class="vx-seg-val">{ground_pct}%</div></div>
            <div class="vx-seg vx-seg-4"><div class="vx-seg-lbl">Subgraph Nodes</div><div class="vx-seg-val">{len(details['subgraph']['nodes'])}</div></div>
            <div class="vx-seg vx-seg-5"><div class="vx-seg-lbl">Graph Edges</div><div class="vx-seg-val">{len(details['subgraph']['edges'])}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(f"#### Retrieved Evidence ({len(details['chunks'])} Chunks)")
    for i, ch in enumerate(details["chunks"], start=1):
        with st.expander(
            f"[{i}] Article {ch['article_id']} • {ch.get('source_type', 'chunk')} • "
            f"score={ch.get('combined_score', 0):.3f} (vec={ch.get('vector_score', 0):.3f}, gds={ch.get('centrality_score', 0):.3f})",
            expanded=(i <= 2),
        ):
            st.write(ch["text"])

    matched_qa = qa_lookup.get(saved["query"])
    if matched_qa and matched_qa.get("long_answer"):
        with st.expander(f"PubMedQA reference answer (PMID {matched_qa['pubid']})"):
            st.write(matched_qa["long_answer"])

    st.download_button(
        "Download result (JSON)",
        data=json.dumps({"query": saved["query"], "answer": answer, "grounding": grounding, "chunks": details["chunks"]}, indent=2),
        file_name="graphrag_result.json",
        mime="application/json",
    )


def render_knowledge_graph_page(analytics: dict[str, Any]) -> None:
    """Page 3: Knowledge Graph Explorer (1 feature: Interactive PyVis Subgraph, Paths, Entity Inspector)."""
    render_page_header(
        "Knowledge graph",
        "Drag nodes to explore their connections. Select an entity below to find the passages that mention it.",
        analytics,
    )
    saved = st.session_state.get("last_result")
    subgraph = saved["details"]["subgraph"] if saved else analytics.get("preview_subgraph", {"nodes": [], "edges": []})
    reasoning_paths = saved["details"].get("reasoning_paths", []) if saved else []

    with st.container(border=True):
        cap_col, mode_col = st.columns([1.8, 1])
        with cap_col:
            if saved:
                st.caption(f"Showing subgraph for last query: **{saved['query']}**")
            else:
                st.caption("Sample PubMedQA graph. Ask a question in **Ask Graph** to see the connections behind your answer.")
        with mode_col:
            graph_view = st.radio(
                "Graph view",
                options=["3D Interactive", "2D PyVis"],
                horizontal=True,
                label_visibility="collapsed",
            )

        if subgraph.get("nodes"):
            if graph_view == "3D Interactive":
                components.html(render_subgraph_3d(subgraph, ENTITY_COLORS, height_px=540), height=548, scrolling=False)
            else:
                components.html(render_pyvis_subgraph(subgraph, height_px=520), height=530, scrolling=False)
        else:
            st.info("No graph nodes available.")

    if reasoning_paths:
        st.markdown(
            f"""
            <div class="vx-path-track">
                <span>Subgraph Nodes <b>{len(subgraph['nodes'])}</b></span>
                <span class="vx-path-dots">●── {len(reasoning_paths)} multi-hop entity &amp; similarity bridges ──●</span>
                <span>Relationships <b>{len(subgraph['edges'])}</b></span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Multi-hop reasoning paths ({len(reasoning_paths)})", expanded=True):
            for p in reasoning_paths:
                st.markdown(f"- `{p['source']}` ─[{p['relation']}]→ `{p['target']}`")

    entity_nodes = [n for n in subgraph.get("nodes", []) if n["group"] == "Entity"]
    if entity_nodes:
        with st.container(border=True):
            st.markdown("#### Entity inspector")
            pills_html = "".join(
                f'<span class="entity-pill" style="color:{ENTITY_COLORS.get(n.get("entity_type"), "#B5B0C3")};">'
                f'{html_lib.escape(n["label"])} ({html_lib.escape(n.get("entity_type") or "Concept")})</span>'
                for n in entity_nodes[:20]
            )
            st.markdown(pills_html, unsafe_allow_html=True)
            chosen = st.selectbox(
                "Select an entity to find all mentioning chunks in Neo4j:",
                options=["-- Pick entity --"] + sorted({n["label"] for n in entity_nodes}),
            )
            if chosen != "-- Pick entity --":
                pipeline = get_pipeline()
                for m in pipeline.inspect_entity(chosen, limit=8):
                    st.markdown(f"**Article {m['article_id']}** (`{m['chunk_id']}` • {m['entity_type']}): {m['text'][:240]}...")


def render_benchmarks_page(analytics: dict[str, Any]) -> None:
    """Page 4: Benchmarks (1 feature: Phase 4 Metrics & Phase 3 Comparison Table)."""
    render_page_header(
        "Benchmarks",
        "Compare retrieval and answer quality across the PubMedQA evaluation set.",
        analytics,
    )
    with st.container(border=True):
        summary_path = settings.outputs_dir / "evaluation_summary.csv"
        comp_path = settings.outputs_dir / "comparison_10_questions.csv"
        if summary_path.exists():
            df = pd.read_csv(summary_path)
            metrics = ["recall@5", "recall@10", "mrr", "rougeL", "bertscore_f1"]
            labels = ["Recall@5", "Recall@10", "MRR", "ROUGE-L", "BERTScore F1"]
            colors = ["#89D8C7", "#BDA6FA", "#D9F797", "#FFA8AC"]
            fig = go.Figure()
            for idx, (_, row) in enumerate(df.iterrows()):
                fig.add_trace(go.Bar(name=row["label"], x=labels, y=[row[m] for m in metrics], marker_color=colors[idx % len(colors)]))
            fig.update_layout(
                barmode="group",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=-0.15),
                height=390,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df, use_container_width=True, hide_index=True)
        if comp_path.exists():
            st.subheader("Answer comparison")
            st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)
        if not summary_path.exists() and not comp_path.exists():
            st.info("Run the evaluation to see benchmark results here.")


def render_umap_page(analytics: dict[str, Any]) -> None:
    """Page 5: Semantic Chunk Space (1 feature: Interactive UMAP Projection)."""
    render_page_header(
        "Semantic map",
        "Explore a UMAP projection of the passages, colored by topic cluster.",
        analytics,
    )
    with st.container(border=True):
        html_path = settings.outputs_dir / "semantic_chunks_umap.html"
        png_path = settings.outputs_dir / "semantic_chunks_umap.png"
        if html_path.exists():
            components.html(html_path.read_text(encoding="utf-8"), height=650, scrolling=True)
        elif png_path.exists():
            st.image(str(png_path), use_container_width=True)
        else:
            st.info("A topic map will appear after semantic chunking produces a projection.")


def render_ingest_page(analytics: dict[str, Any]) -> None:
    """Page 6: Upload & Ingest Paper (1 feature: Live PDF/Text Chunking & Neo4j Upsert)."""
    render_page_header(
        "Add a paper",
        "Upload a PDF or text file, or paste an abstract to add its passages and entities to Neo4j.",
        analytics,
    )
    with st.container(border=True):
        uploaded = st.file_uploader("Upload a PDF or TXT paper/abstract", type=["pdf", "txt"])
        doc_title = st.text_input("Document Title", placeholder="e.g., Role of AMPK in Metformin-Mediated Tumor Suppression")
        pasted_text = st.text_area("Or paste abstract / paper text directly:", height=210)

        if st.button("Add paper to graph  →", type="primary"):
            from src.ingest import extract_text_from_pdf_bytes, ingest_document_to_neo4j

            raw_text = pasted_text.strip()
            title_to_use = doc_title.strip()
            if uploaded is not None:
                raw_text = (
                    extract_text_from_pdf_bytes(uploaded.getvalue())
                    if uploaded.name.lower().endswith(".pdf")
                    else uploaded.getvalue().decode("utf-8", errors="ignore")
                )
                if not title_to_use:
                    title_to_use = uploaded.name
            if len(raw_text) < 40:
                st.error("Please provide at least 40 characters of text.")
                return
            pipeline = get_pipeline()
            with st.spinner("Running semantic chunking, SciSpacy NER, and Neo4j upsert..."):
                summary = ingest_document_to_neo4j(
                    driver=pipeline.driver,
                    embed_model=pipeline.embed_model,
                    title=title_to_use,
                    text=raw_text,
                )
            get_graph_analytics.clear()
            st.success(f"Ingested **{summary['title']}** (`{summary['article_id']}`)")
            st.json(summary)


def main() -> None:
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "auth_stage" not in st.session_state:
        st.session_state["auth_stage"] = "cover"

    public_page = not st.session_state["authenticated"]
    apply_theme(public_page)
    if public_page:
        if st.session_state["auth_stage"] == "login":
            render_login_page()
        else:
            render_cover_page()
        return

    pages = {
        "Overview": render_overview_page,
        "Ask Graph": render_ask_page,
        "Knowledge graph": render_knowledge_graph_page,
        "Benchmarks": render_benchmarks_page,
        "Semantic map": render_umap_page,
        "Add a paper": render_ingest_page,
    }

    with st.sidebar:
        st.markdown(BRAND, unsafe_allow_html=True)
        page = st.radio("Workspace", options=list(pages))
        st.divider()
        st.caption(f"Signed in as **{st.session_state.get('username', DEMO_USERNAME)}**")
        if st.button("Sign out", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["auth_stage"] = "cover"
            st.rerun()

    pages[page](get_graph_analytics())


if __name__ == "__main__":
    main()
