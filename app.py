"""Streamlit workspace for exploring scientific literature with GraphRAG."""

from __future__ import annotations

import html as html_lib
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd
import plotly.graph_objects as go
from pyvis.network import Network
import streamlit as st

from src.config import settings
from src.demo_data import DEMO_ANALYTICS, build_demo_embedding_df, match_demo_qa
from ui.charts import (
    render_animated_bar_chart,
    render_animated_donut_chart,
    render_animated_radar_chart,
    render_animated_scores_chart,
)
from ui.molecular import VERIFIED_PDB_EXAMPLES, render_molecular_viewer
from ui.runtime import (
    DEFAULT_PERF_SETTINGS,
    load_ui_preferences,
    render_html_frame,
    save_ui_preferences,
    vendor_assets_status,
)
from ui.scene3d import (
    EMBEDDING_PRESETS,
    LAYOUT_MODES,
    PERF_PRESETS,
    render_embedding_landscape_3d,
    render_hero_3d_model,
    render_pipeline_3d,
    render_retrieval_replay_3d,
    render_subgraph_3d,
)

if TYPE_CHECKING:
    from rag_pipeline import GraphRAGPipeline


st.set_page_config(
    page_title="PubGraph 3D · Biomedical Knowledge Explorer",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ENTITY_COLORS = {
    "Gene/Protein": "#8B5CF6",
    "Disease/Condition": "#F43F5E",
    "Drug/Compound": "#10B981",
    "Anatomy/Cell": "#00D9FF",
    "Procedure/Assay": "#F59E0B",
    "Biomedical Concept": "#94A3B8",
}

DEMO_USERNAME = os.getenv("APP_USERNAME", "researcher")
DEMO_PASSWORD = os.getenv("APP_PASSWORD", "graphrag123")
ENV_DEMO_MODE = os.getenv("DEMO_MODE", "false").strip().lower() in ("1", "true", "yes")
MAX_LIVE_QUERIES_PER_SESSION = int(os.getenv("PUBLIC_MAX_QUERIES", "10"))


def is_demo_mode(analytics: Optional[dict[str, Any]] = None) -> bool:
    """Return True when Public Demo Mode is enabled via env, toggle, or Neo4j fallback."""
    if ENV_DEMO_MODE or st.session_state.get("demo_mode", False):
        return True
    if analytics is not None and analytics.get("is_demo"):
        return True
    return False


BRAND = (
    '<span class="brand"><span class="brand-mark" aria-hidden="true"><i></i></span>'
    '<span>Pub<span class="brand-suffix">Graph 3D</span></span></span>'
)


THEME_ACCENTS = {
    "Scientific Cyan & Violet (Default)": ("#8B5CF6", "#00D9FF"),
    "Emerald & Cyan": ("#10B981", "#00D9FF"),
    "Quantum Violet & Gold": ("#8B5CF6", "#F59E0B"),
}


def inject_mobile_meta() -> None:
    """Inject iOS Safari / Android / PWA meta tags into parent document head."""
    render_html_frame(
        """
        <script>
        (function() {
          const doc = window.parent && window.parent.document;
          if (!doc || !doc.head || doc.head.dataset.iosMetaInjected) return;
          doc.head.dataset.iosMetaInjected = "1";
          const metas = [
            ["viewport", "width=device-width, initial-scale=1, viewport-fit=cover"],
            ["apple-mobile-web-app-capable", "yes"],
            ["apple-mobile-web-app-status-bar-style", "black-translucent"],
            ["apple-mobile-web-app-title", "PubGraph 3D"],
            ["theme-color", "#100f15"]
          ];
          metas.forEach(([name, content]) => {
            let el = doc.head.querySelector(`meta[name="${name}"]`);
            if (!el) {
              el = doc.createElement("meta");
              el.setAttribute("name", name);
              doc.head.appendChild(el);
            }
            el.setAttribute("content", content);
          });
        })();
        </script>
        """,
        height=0,
    )


def render_copy_button(text: str, label: str = "Copy answer") -> None:
    """Render a cross-OS (including iOS Safari) copy-to-clipboard button."""
    payload = json.dumps(text)
    render_html_frame(
        f"""
        <style>
          body {{ margin: 0; background: transparent; font-family: system-ui, -apple-system, sans-serif; }}
          button {{
            width: 100%; min-height: 44px; padding: 8px 14px; border-radius: 12px;
            border: 1px solid rgba(203,186,255,0.35); background: #24212d; color: #f5f3fa;
            font-size: 14px; font-weight: 600; cursor: pointer;
          }}
          button:active {{ transform: scale(0.98); }}
        </style>
        <button id="cp">{html_lib.escape(label)}</button>
        <script>
        const txt = {payload};
        document.getElementById("cp").addEventListener("click", async () => {{
          const btn = document.getElementById("cp");
          try {{
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              await navigator.clipboard.writeText(txt);
            }} else {{
              const ta = document.createElement("textarea");
              ta.value = txt; ta.style.position = "fixed"; ta.style.opacity = "0";
              document.body.appendChild(ta); ta.focus(); ta.select();
              document.execCommand("copy"); document.body.removeChild(ta);
            }}
            btn.textContent = "Copied ✓";
            setTimeout(() => btn.textContent = {json.dumps(label)}, 1800);
          }} catch (e) {{
            btn.textContent = "Copy blocked";
          }}
        }});
        </script>
        """,
        height=48,
    )


def apply_theme(public_page: bool = False) -> None:
    stylesheet = (Path(__file__).parent / "ui" / "theme.css").read_text(encoding="utf-8")
    accent_name = st.session_state.get("theme_accent", "Scientific Cyan & Violet (Default)")
    primary_acc, secondary_acc = THEME_ACCENTS.get(accent_name, ("#8B5CF6", "#00D9FF"))
    stylesheet += f"\n:root {{ --violet: {primary_acc}; --lime: {secondary_acc}; --cyan: {secondary_acc}; }}\n"
    if not st.session_state.get("animations_enabled", True):
        stylesheet += "\n*, *::before, *::after { animation: none !important; transition-duration: 0.01ms !important; }\n"
    if public_page:
        stylesheet += """
        [data-testid="stSidebar"], [data-testid="stHeader"],
        [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
        """
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_neo4j_driver():
    """Lightweight cached Neo4j driver (instant startup, no PyTorch model load)."""
    from neo4j import GraphDatabase

    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )


@st.cache_resource
def get_pipeline() -> GraphRAGPipeline:
    from rag_pipeline import GraphRAGPipeline

    return GraphRAGPipeline()


@st.cache_data(ttl=600)
def get_graph_analytics() -> dict[str, Any]:
    """Fetch live Neo4j counts, entity type breakdown, and a default preview subgraph without loading PyTorch."""
    try:
        driver = get_neo4j_driver()
        with driver.session(database=settings.neo4j_database) as session:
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
            sub_rows = list(
                session.run(
                    """
                    MATCH (e:Entity)<-[:MENTIONS]-(c:Chunk)<-[:HAS_CHUNK]-(a:Article)
                    WHERE coalesce(e.type, 'Biomedical Concept') <> 'Biomedical Concept'
                    WITH e, collect(DISTINCT c) AS chunks, collect(DISTINCT a) AS arts
                    WHERE size(chunks) >= 2
                    ORDER BY size(chunks) DESC
                    LIMIT 10
                    UNWIND chunks[..3] AS c
                    MATCH (a:Article)-[:HAS_CHUNK]->(c)
                    OPTIONAL MATCH (c)-[:MENTIONS]->(e2:Entity)
                    WHERE coalesce(e2.type, 'Biomedical Concept') <> 'Biomedical Concept'
                    WITH a, c, collect(DISTINCT {name: e2.name, type: coalesce(e2.type, 'Biomedical Concept')})[..5] AS ents
                    RETURN a.article_id AS aid, coalesce(a.title, a.article_id) AS title,
                           c.chunk_id AS cid, left(coalesce(c.text, ''), 180) AS snippet, ents
                    LIMIT 16
                    """
                )
            )
        nodes_map: dict[str, dict[str, Any]] = {}
        edges_seen: set[tuple[str, str, str]] = set()
        edges: list[dict[str, Any]] = []
        for r in sub_rows:
            a_id = f"art:{r['aid']}"
            c_id = f"chk:{r['cid']}"
            nodes_map.setdefault(a_id, {"id": a_id, "label": str(r["title"])[:30], "title": str(r["title"]), "group": "Article"})
            nodes_map.setdefault(c_id, {"id": c_id, "label": f"Passage {str(r['cid'])[-6:]}", "title": str(r["snippet"]), "group": "Chunk"})
            if (a_id, c_id, "HAS_CHUNK") not in edges_seen:
                edges_seen.add((a_id, c_id, "HAS_CHUNK"))
                edges.append({"source": a_id, "target": c_id, "label": "HAS_CHUNK"})
            for ent in r["ents"] or []:
                if not ent.get("name"):
                    continue
                e_id = f"ent:{ent['name']}"
                nodes_map.setdefault(
                    e_id,
                    {"id": e_id, "label": str(ent["name"]), "title": f"{ent['name']} ({ent['type']})", "group": "Entity", "entity_type": ent["type"]},
                )
                if (c_id, e_id, "MENTIONS") not in edges_seen:
                    edges_seen.add((c_id, e_id, "MENTIONS"))
                    edges.append({"source": c_id, "target": e_id, "label": "MENTIONS"})
        return {
            "counts": counts,
            "entity_types": entity_types,
            "preview_subgraph": {"nodes": list(nodes_map.values()), "edges": edges},
        }
    except Exception:
        return {**DEMO_ANALYTICS, "is_demo": True}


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


def render_site_footer(workspace: bool = False) -> None:
    """Render a structured multi-column footer on both cover and workspace pages."""
    nav_links = (
        """
        <li>Overview &amp; Telemetry</li>
        <li>Ask PubGraph 3D (Multi-Hop)</li>
        <li>3D Knowledge Graph Explorer</li>
        <li>Entity &amp; Paper Search</li>
        <li>Cypher Graph Lab</li>
        """
        if workspace
        else """
        <li><a href="#corpus" target="_self">Reference Corpus</a></li>
        <li><a href="#architecture" target="_self">5-Phase Architecture</a></li>
        <li><a href="#methods" target="_self">Workspace Features</a></li>
        """
    )
    st.markdown(
        f"""
        <footer class="site-footer">
          <div class="footer-grid">
            <div class="footer-col">
              {BRAND}
              <p>A 5-phase biomedical Retrieval-Augmented Generation platform combining semantic chunking,
              SciSpacy NER, Neo4j Graph Data Science, and interactive 3D subgraph exploration.</p>
            </div>
            <div class="footer-col">
              <h4>Explore</h4>
              <ul>{nav_links}</ul>
            </div>
            <div class="footer-col">
              <h4>Core Stack</h4>
              <ul>
                <li>Neo4j 5.26 + APOC + GDS</li>
                <li>SciSpacy (en_core_sci_sm)</li>
                <li>all-MiniLM-L6-v2 Embeddings</li>
                <li>Ollama / OpenAI Synthesis</li>
                <li>Three.js WebGL &amp; PyVis</li>
              </ul>
            </div>
            <div class="footer-col">
              <h4>Project</h4>
              <ul>
                <li><a href="https://github.com/SohanAjayVernekar/GraphRag" target="_blank" rel="noopener noreferrer">GitHub Repository ↗</a></li>
                <li>PubMed + PubMedQA Dataset</li>
                <li>5,000 Abstracts · 71,291 Entities</li>
                <li>MIT Open Research License</li>
              </ul>
            </div>
          </div>
          <div class="footer-bottom">
            <span>© 2026 PubGraph 3D · Biomedical Knowledge Explorer</span>
            <span>Built with Streamlit · Neo4j · Three.js</span>
          </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def _active_model_name() -> str:
    p = settings.llm_provider
    if p == "groq":
        return settings.groq_model
    if p == "gemini":
        return settings.gemini_model
    if p == "openrouter":
        return settings.openrouter_model
    if p in ("ollama", "ollama_cloud"):
        return settings.ollama_model
    return settings.openai_model


def render_workspace_header(active_page: str, analytics: dict[str, Any]) -> None:
    """Render sleek top status ribbon inside the authenticated workspace (no duplicate logo)."""
    demo_active = is_demo_mode(analytics)
    counts = analytics.get("counts", {})
    neo4j_ok = bool(counts) and not demo_active
    status_label = (
        "✦ Public Demo Mode · Read-Only Curated Data"
        if demo_active
        else (f"● Neo4j Live · {counts.get('articles', 0):,} papers" if neo4j_ok else "○ Neo4j Offline")
    )
    status_cls = "ws-chip live" if (neo4j_ok or demo_active) else "ws-chip"
    model_name = "Cached Demo Answers" if demo_active else _active_model_name()
    provider_label = "DEMO" if demo_active else ("Ollama Cloud" if settings.llm_provider == "ollama_cloud" else settings.llm_provider.upper())
    user_label = st.session_state.get("username", DEMO_USERNAME)
    st.markdown(
        f"""
        <header class="ws-topbar">
          <div class="ws-topbar-left">
            <span class="ws-chip" style="color:var(--violet);border-color:rgba(203,186,255,0.28);">PubGraph 3D / {html_lib.escape(active_page)}</span>
          </div>
          <div class="ws-topbar-right">
            <span class="{status_cls}">{status_label}</span>
            <span class="ws-chip">{html_lib.escape(provider_label)} · {html_lib.escape(model_name)}</span>
            <span class="ws-chip">{html_lib.escape(user_label)}</span>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )
    if demo_active:
        st.info(
            "**Public Demo Mode (Read-Only)**: Exploring a curated PubMedQA subset with clearly labeled "
            "precomputed answers—no API keys or live Neo4j database required."
        )


def render_cover_page() -> None:
    st.markdown(
        f"""
        <header class="masthead">
          {BRAND}
          <nav aria-label="On this page">
            <a href="#corpus" target="_self">Corpus</a>
            <a href="#architecture" target="_self">Architecture</a>
            <a href="#methods" target="_self">Features</a>
            <a href="https://github.com/SohanAjayVernekar/GraphRag/blob/main/docs/ARCHITECTURE.md" target="_blank" rel="noopener noreferrer">Docs ↗</a>
            <a href="https://github.com/SohanAjayVernekar/GraphRag" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
          </nav>
          <span class="masthead-status"><i aria-hidden="true"></i>PubMed · Neo4j · WebGL 3D</span>
        </header>
        """,
        unsafe_allow_html=True,
    )
    copy, illustration = st.columns([1.08, 1.12], gap="large")
    with copy:
        st.markdown(
            """
            <div class="hero-copy">
              <div class="eyebrow"><i aria-hidden="true"></i>Next-generation scientific intelligence</div>
              <h1>Discover the Hidden Connections in <em>Scientific Knowledge.</em></h1>
              <p>Explore biomedical literature through immersive 3D knowledge graphs, semantic intelligence, and graph-powered AI research.</p>
              <div class="hero-tags">
                <span>5,000 PubMed Abstracts</span>
                <span>Neo4j 5.26 + GDS</span>
                <span>Three.js 3D Universe</span>
                <span>Multi-Hop GraphRAG</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cta1, cta2 = st.columns([1, 1], gap="small")
        with cta1:
            if st.button("Launch Research Workspace  →", type="primary", use_container_width=True):
                st.session_state["authenticated"] = True
                st.session_state["username"] = DEMO_USERNAME
                st.session_state["auth_stage"] = "app"
                st.session_state["nav_page"] = "Overview"
                st.rerun()
        with cta2:
            if st.button("Explore 3D Knowledge Graph  ✦", use_container_width=True):
                st.session_state["authenticated"] = True
                st.session_state["username"] = DEMO_USERNAME
                st.session_state["auth_stage"] = "app"
                st.session_state["nav_page"] = "Knowledge graph"
                st.rerun()
        if st.button("Researcher Sign In", key="cover_login_btn"):
            st.session_state["auth_stage"] = "login"
            st.rerun()
    with illustration:
        render_html_frame(
            render_hero_3d_model(
                height_px=580,
                perf_preset=st.session_state.get("perf_preset", "Balanced"),
                animations_enabled=st.session_state.get("animations_enabled", True),
            ),
            height=588,
            scrolling=False,
        )
        st.caption("Illustrative 3D knowledge universe on the landing page. Live Neo4j PubMed graph data loads inside the workspace.")

    st.markdown(
        """
        <section id="corpus" class="corpus-strip" aria-label="Reference corpus">
          <h2>Reference <br>corpus</h2>
          <div><strong>5,000</strong><span>PubMed abstracts</span></div>
          <div><strong>12,034</strong><span>Semantic chunks</span></div>
          <div><strong>71,291</strong><span>Biomedical entities</span></div>
        </section>
        <section id="architecture" class="phase-section">
          <h2>5-Phase PubGraph 3D Architecture</h2>
          <p class="phase-sub">End-to-end biomedical retrieval pipeline from raw PubMed abstracts to centrality-reranked multi-hop answers.</p>
          <div class="phase-grid">
            <div class="phase-card">
              <span class="phase-badge">Phase 01</span>
              <h3>Semantic Chunking</h3>
              <p>Sentence-boundary merging and HDBSCAN + Agglomerative clustering over 384-dim MiniLM embeddings.</p>
            </div>
            <div class="phase-card">
              <span class="phase-badge">Phase 02</span>
              <h3>Neo4j Knowledge Graph</h3>
              <p>SciSpacy biomedical NER extracts 71K+ entities linked via MENTIONS, HAS_CHUNK, and cosine &gt;0.85 edges.</p>
            </div>
            <div class="phase-card">
              <span class="phase-badge">Phase 03</span>
              <h3>Multi-Hop Retrieval</h3>
              <p>Vector seed search expanded up to depth ≤ 2 across shared entities and cross-paper semantic bridges.</p>
            </div>
            <div class="phase-card">
              <span class="phase-badge">Phase 04</span>
              <h3>Benchmark Evaluation</h3>
              <p>Measured on 200 PubMedQA questions with Recall@K, Hit@K, MRR, ROUGE-L, and BERTScore F1.</p>
            </div>
            <div class="phase-card">
              <span class="phase-badge">Phase 05</span>
              <h3>GDS &amp; 3D Explorer</h3>
              <p>Query decomposition, GDS PageRank/Betweenness re-ranking, Cypher Lab, and interactive 3D subgraphs.</p>
            </div>
          </div>
        </section>
        <section id="methods" class="methods">
          <h2>Inside the workspace</h2>
          <div class="method-grid">
            <article><span class="method-num">01</span><i class="method-icon layers" aria-hidden="true"></i>
              <h3>Ask PubGraph 3D</h3><p>Stream grounded biomedical answers with multi-hop evidence, query decomposition, and vector-vs-graph comparison.</p></article>
            <article><span class="method-num">02</span><i class="method-icon links" aria-hidden="true"></i>
              <h3>3D &amp; 2D Knowledge Graph</h3><p>Orbit live Neo4j subgraphs in interactive Three.js 3D or 2D PyVis with animated multi-hop reasoning paths.</p></article>
            <article><span class="method-num">03</span><i class="method-icon bars" aria-hidden="true"></i>
              <h3>Entity &amp; Paper Search</h3><p>Search 71,291 typed biomedical entities and 5,000 PubMed abstracts, and launch questions directly from any concept.</p></article>
            <article><span class="method-num">04</span><i class="method-icon layers" aria-hidden="true"></i>
              <h3>Cypher Graph Lab</h3><p>Run safe read-only Cypher queries directly against Neo4j with biomedical templates and one-click CSV export.</p></article>
            <article><span class="method-num">05</span><i class="method-icon bars" aria-hidden="true"></i>
              <h3>Benchmarks &amp; Semantic Map</h3><p>Inspect Phase 4 PubMedQA evaluation charts and explore interactive UMAP topic clusters across passages.</p></article>
            <article><span class="method-num">06</span><i class="method-icon links" aria-hidden="true"></i>
              <h3>Live Ingestion &amp; History</h3><p>Upload new PDF/TXT papers straight into Neo4j and export your full session Q&amp;A history as Markdown or JSON.</p></article>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    render_site_footer(workspace=False)
    render_html_frame(
        """
        <script>
        (function() {
          const doc = window.parent && window.parent.document;
          if (!doc) return;
          const bindNav = () => {
            doc.querySelectorAll('.masthead nav a[href^="#"], .site-footer a[href^="#"]').forEach(link => {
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
    render_site_footer(workspace=False)


def render_page_header(title: str, subtitle: str, analytics: dict[str, Any]) -> None:
    counts = analytics.get("counts", {})
    corpus_label = f"{counts['articles']:,} articles" if "articles" in counts else "Corpus unavailable"
    model_name = _active_model_name()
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

    # Interactive 3D Overview Hero Banner (Left: Unified Card + Actions, Right: Centered 3D Subgraph)
    hero_l, hero_r = st.columns([1.0, 1.25], gap="medium")
    with hero_l:
        with st.container(border=True):
            st.markdown(
                """
                <div class="overview-hero-inner">
                  <span class="eyebrow"><i aria-hidden="true"></i>Live Biomedical Knowledge Graph</span>
                  <h2>Interactive <em>3D PubMed</em> intelligence at a glance.</h2>
                  <p>Orbit live Neo4j connections on the right, or jump directly into multi-hop Q&amp;A,
                  shortest-path concept discovery, and Cypher analytics.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2, gap="small")
            with b1:
                if st.button("Ask PubGraph 3D  →", type="primary", use_container_width=True, key="ov_ask"):
                    st.session_state["nav_page"] = "Ask Graph"
                    st.rerun()
            with b2:
                if st.button("Full 3D Explorer  ✦", use_container_width=True, key="ov_3d"):
                    st.session_state["nav_page"] = "Knowledge graph"
                    st.rerun()
            b3, b4 = st.columns(2, gap="small")
            with b3:
                if st.button("Concept Path Finder", use_container_width=True, key="ov_path"):
                    st.session_state["nav_page"] = "Concept path finder"
                    st.rerun()
            with b4:
                if st.button("Entity & Paper Search", use_container_width=True, key="ov_search"):
                    st.session_state["nav_page"] = "Entity & paper search"
                    st.rerun()
    with hero_r:
        preview_sub = analytics.get("preview_subgraph", {"nodes": [], "edges": []})
        if preview_sub.get("nodes"):
            render_html_frame(render_subgraph_3d(preview_sub, ENTITY_COLORS, height_px=380), height=388, scrolling=False)
        else:
            render_html_frame(render_hero_3d_model(height_px=380), height=388, scrolling=False)

    st.write("")

    if counts:
        st.markdown(
            f"""
            <div class="vx-mini-grid">
                <div class="vx-mini-tile">
                    <span class="vx-mini-badge">PubMed Corpus</span>
                    <div class="vx-mini-label">PubMed abstracts</div>
                    <div class="vx-mini-val">{counts.get('articles', 0):,}</div>
                    <div class="vx-mini-sub">Indexed articles</div>
                </div>
                <div class="vx-mini-tile">
                    <span class="vx-mini-badge" style="color:#d9f797;background:rgba(217,247,151,0.12);">384-Dim Vectors</span>
                    <div class="vx-mini-label">Semantic chunks</div>
                    <div class="vx-mini-val">{counts.get('chunks', 0):,}</div>
                    <div class="vx-mini-sub">Searchable passages</div>
                </div>
                <div class="vx-mini-tile">
                    <span class="vx-mini-badge" style="color:#89d8c7;background:rgba(137,216,199,0.12);">SciSpacy NER</span>
                    <div class="vx-mini-label">Biomedical entities</div>
                    <div class="vx-mini-val">{counts.get('entities', 0):,}</div>
                    <div class="vx-mini-sub">{typed_total:,} typed concepts</div>
                </div>
                <div class="vx-mini-tile">
                    <span class="vx-mini-badge" style="color:#ffa8ac;background:rgba(255,168,172,0.12);">Neo4j Graph</span>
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
                render_html_frame(
                    render_animated_donut_chart(
                        labels=[r["type"] for r in typed_rows],
                        values=[int(r["cnt"]) for r in typed_rows],
                        colors=[ENTITY_COLORS.get(r["type"], "#B5B0C3") for r in typed_rows],
                        total=typed_total,
                        height_px=400,
                    ),
                    height=408,
                    scrolling=False,
                )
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
                series = []
                for mode, name, color in [
                    ("semantic_graph", "Semantic + Graph", "#D9F797"),
                    ("semantic_vector", "Semantic Vector", "#BDA6FA"),
                    ("fixed_baseline", "Fixed Baseline", "#89D8C7"),
                ]:
                    row = df[df["mode"] == mode].iloc[0]
                    series.append({"name": name, "color": color, "values": [float(row[m]) for m in metrics]})
                render_html_frame(
                    render_animated_scores_chart(x_labels=x_labels, series=series, height_px=400),
                    height=408,
                    scrolling=False,
                )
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
        "Ask PubGraph 3D",
        "Ask a biomedical question and inspect the passages behind the answer.",
        analytics,
    )
    sample_items = get_sample_questions()
    question_options = ["Write your own question"] + [item["question"] for item in sample_items]
    qa_lookup = {item["question"]: item for item in sample_items}

    with st.container(border=True):
        st.caption("Quick biomedical prompts:")
        quick_prompts = [
            "How does metformin affect AMPK signaling?",
            "Do mitochondria play a role in programmed cell death?",
            "What connects chronic inflammation to insulin resistance?",
            "How does p53 regulate tumor suppression and apoptosis?",
        ]
        qcols = st.columns(4, gap="small")
        for idx, qp in enumerate(quick_prompts):
            with qcols[idx]:
                if st.button(qp[:34] + ("…" if len(qp) > 34 else ""), key=f"qp_{idx}", use_container_width=True):
                    st.session_state["research_question"] = qp
                    st.rerun()

        query = st.text_area(
            "Research question",
            placeholder="How does metformin affect AMPK signaling?",
            key="research_question",
            height=130,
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
        cleaned_query = query.strip()
        demo_active = is_demo_mode(analytics)
        if demo_active:
            demo_res = match_demo_qa(cleaned_query)
            st.session_state["last_result"] = {
                **demo_res,
                "compare_mode": compare_mode,
                "streamed_once": False,
            }
            history = st.session_state.setdefault("query_history", [])
            history.insert(
                0,
                {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "query": cleaned_query,
                    "mode": "Public Demo (Cached)",
                    "t_ret": demo_res["t_ret"],
                    "t_gen": demo_res["t_gen"],
                    "grounded_pct": int(round(demo_res["grounding"]["grounded_ratio"] * 100)),
                    "nodes": len(demo_res["details"]["subgraph"]["nodes"]),
                    "edges": len(demo_res["details"]["subgraph"]["edges"]),
                    "chunks_count": len(demo_res["details"]["chunks"]),
                    "answer": demo_res["answer"],
                    "result_snapshot": dict(st.session_state["last_result"]),
                },
            )
        else:
            live_count = st.session_state.get("live_query_count", 0)
            if live_count >= MAX_LIVE_QUERIES_PER_SESSION:
                st.warning(
                    f"Session rate limit reached ({MAX_LIVE_QUERIES_PER_SESSION} live AI queries). "
                    "Switch to **Public Demo Mode** in System status to continue exploring cached biomedical queries."
                )
                return
            st.session_state["live_query_count"] = live_count + 1
            pipeline = get_pipeline()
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
            history = st.session_state.setdefault("query_history", [])
            history.insert(
                0,
                {
                    "timestamp": time.strftime("%H:%M:%S"),
                    "query": cleaned_query,
                    "mode": retrieval_mode,
                    "t_ret": round(t_ret, 2),
                    "t_gen": round(t_gen, 2),
                    "grounded_pct": int(round(grounding["grounded_ratio"] * 100)),
                    "nodes": len(details["subgraph"]["nodes"]),
                    "edges": len(details["subgraph"]["edges"]),
                    "chunks_count": len(details["chunks"]),
                    "answer": answer,
                    "result_snapshot": dict(st.session_state["last_result"]),
                },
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
        <div class="ground-meter">
          <div class="ground-meter-head">
            <span>Evidence Groundedness Score</span>
            <b>{ground_pct}% verified against retrieved PubMed passages</b>
          </div>
          <div class="ground-meter-track">
            <div class="ground-meter-fill" style="width:{min(max(ground_pct, 4), 100)}%;"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_html_frame(render_retrieval_replay_3d(saved["query"], details, height_px=340), height=348, scrolling=False)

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

    act1, act2, act3 = st.columns([1.2, 1.1, 1.1])
    with act1:
        st.download_button(
            "Download result (JSON)",
            data=json.dumps({"query": saved["query"], "answer": answer, "grounding": grounding, "chunks": details["chunks"]}, indent=2),
            file_name="graphrag_result.json",
            mime="application/json",
            use_container_width=True,
        )
    with act2:
        if st.button("Bookmark answer ★", use_container_width=True):
            bookmarks = st.session_state.setdefault("bookmarks", [])
            if not any(b["query"] == saved["query"] for b in bookmarks):
                bookmarks.insert(0, {"query": saved["query"], "answer": answer, "grounded_pct": ground_pct, "saved_at": time.strftime("%H:%M:%S")})
            st.toast("Saved to Bookmarks!")
    with act3:
        render_copy_button(answer, "Copy answer")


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
                st.caption(f"Live Neo4j subgraph for last query: **{saved['query']}**")
            else:
                st.caption("Live Neo4j interconnected biomedical hub subgraph. Ask a question in **Ask Graph** to inspect query-specific connections.")
        with mode_col:
            graph_view = st.radio(
                "Graph view",
                options=["3D Interactive", "2D PyVis"],
                horizontal=True,
                label_visibility="collapsed",
            )

        if graph_view == "3D Interactive":
            c_lay, c_perf, c_rel = st.columns([1.3, 1.0, 1.5])
            with c_lay:
                layout_mode = st.selectbox("3D Layout Mode", options=LAYOUT_MODES, index=0)
            with c_perf:
                perf_preset = st.selectbox(
                    "WebGL Quality Preset",
                    options=list(PERF_PRESETS.keys()),
                    index=list(PERF_PRESETS.keys()).index(st.session_state.get("perf_preset", "Balanced")),
                )
                st.session_state["perf_preset"] = perf_preset
            with c_rel:
                rel_filter = st.multiselect(
                    "Relationship Filter",
                    options=["HAS_CHUNK", "MENTIONS", "SEMANTIC_SIMILAR"],
                    default=["HAS_CHUNK", "MENTIONS", "SEMANTIC_SIMILAR"],
                )

        if subgraph.get("nodes"):
            if graph_view == "3D Interactive":
                render_html_frame(
                    render_subgraph_3d(
                        subgraph,
                        ENTITY_COLORS,
                        height_px=680,
                        layout_mode=layout_mode,
                        perf_preset=perf_preset,
                        rel_filter=rel_filter,
                        animations_enabled=st.session_state.get("animations_enabled", True),
                        perf_overrides=st.session_state.get("perf_settings"),
                    ),
                    height=688,
                    scrolling=False,
                )
            else:
                render_html_frame(render_pyvis_subgraph(subgraph, height_px=660), height=670, scrolling=False)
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
    """Page 4: Benchmarks — Floating KPIs, Bar + Radar + 3D Performance Space, and Answer Explorer."""
    render_page_header(
        "Benchmarks",
        "Compare retrieval precision, ranking quality, and answer faithfulness across the PubMedQA evaluation set.",
        analytics,
    )
    summary_path = settings.outputs_dir / "evaluation_summary.csv"
    comp_path = settings.outputs_dir / "comparison_10_questions.csv"

    if not summary_path.exists() and not comp_path.exists():
        st.info("Run the evaluation to see benchmark results here.")
        return

    if summary_path.exists():
        df = pd.read_csv(summary_path)
        colors = ["#89D8C7", "#BDA6FA", "#D9F797", "#FFA8AC"]

        # 1. Floating Winner KPI Strip
        best_mrr_row = df.loc[df["mrr"].idxmax()]
        best_rouge_row = df.loc[df["rougeL"].idxmax()]
        best_bert_row = df.loc[df["bertscore_f1"].idxmax()]
        best_hit_row = df.loc[df["hit@10"].idxmax()]
        st.markdown(
            f"""
            <div class="vx-mini-grid">
              <div class="vx-mini-tile">
                <span class="vx-mini-badge">Peak Ranking</span>
                <div class="vx-mini-label">Best MRR</div>
                <div class="vx-mini-val">{best_mrr_row['mrr']:.3f}</div>
                <div class="vx-mini-sub">{html_lib.escape(str(best_mrr_row['label'])[:28])}</div>
              </div>
              <div class="vx-mini-tile">
                <span class="vx-mini-badge" style="color:#d9f797;background:rgba(217,247,151,0.12);">Peak Answer Quality</span>
                <div class="vx-mini-label">Best ROUGE-L</div>
                <div class="vx-mini-val">{best_rouge_row['rougeL']:.3f}</div>
                <div class="vx-mini-sub">{html_lib.escape(str(best_rouge_row['label'])[:28])}</div>
              </div>
              <div class="vx-mini-tile">
                <span class="vx-mini-badge" style="color:#89d8c7;background:rgba(137,216,199,0.12);">Semantic Fidelity</span>
                <div class="vx-mini-label">Best BERTScore F1</div>
                <div class="vx-mini-val">{best_bert_row['bertscore_f1']:.3f}</div>
                <div class="vx-mini-sub">{html_lib.escape(str(best_bert_row['label'])[:28])}</div>
              </div>
              <div class="vx-mini-tile">
                <span class="vx-mini-badge" style="color:#ffa8ac;background:rgba(255,168,172,0.12);">200 PubMedQA Queries</span>
                <div class="vx-mini-label">Best Hit@10</div>
                <div class="vx-mini-val">{best_hit_row['hit@10'] * 100:.1f}%</div>
                <div class="vx-mini-sub">{html_lib.escape(str(best_hit_row['label'])[:28])}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")

        # 2. Side-by-Side Animated Bar Chart + Animated Radar Chart
        ch1, ch2 = st.columns([1.3, 1.0], gap="medium")
        with ch1:
            with st.container(border=True):
                st.markdown("#### Metric breakdown by pipeline")
                metrics = ["recall@5", "recall@10", "mrr", "rougeL", "bertscore_f1"]
                labels = ["Recall@5", "Recall@10", "MRR", "ROUGE-L", "BERTScore F1"]
                bar_series = [
                    {
                        "name": str(row["label"]),
                        "color": colors[idx % len(colors)],
                        "values": [float(row[m]) for m in metrics],
                    }
                    for idx, (_, row) in enumerate(df.iterrows())
                ]
                render_html_frame(
                    render_animated_bar_chart(x_labels=labels, series=bar_series, height_px=440),
                    height=448,
                    scrolling=False,
                )

        with ch2:
            with st.container(border=True):
                st.markdown("#### Multi-axis radar profile")
                radar_metrics = ["recall@5", "recall@10", "hit@10", "mrr", "bertscore_f1"]
                radar_labels = ["Recall@5", "Recall@10", "Hit@10", "MRR", "BERTScore"]
                radar_series = [
                    {
                        "name": str(row["label"]),
                        "color": colors[idx % len(colors)],
                        "values": [float(row[m]) for m in radar_metrics],
                    }
                    for idx, (_, row) in enumerate(df.iterrows())
                ]
                render_html_frame(
                    render_animated_radar_chart(axis_labels=radar_labels, series=radar_series, height_px=440),
                    height=448,
                    scrolling=False,
                )

        # 3. Interactive 3D Performance Space + Formatted Summary Table
        t1, t2 = st.columns([1.0, 1.35], gap="medium")
        with t1:
            with st.container(border=True):
                st.markdown("#### 3D Pipeline Trade-off Space")
                fig3d = go.Figure(
                    data=[
                        go.Scatter3d(
                            x=df["mrr"],
                            y=df["bertscore_f1"],
                            z=df["rougeL"],
                            mode="markers+text",
                            text=[lbl.split("(")[0].strip() for lbl in df["label"]],
                            textposition="top center",
                            textfont=dict(size=10, color="#f5f3fa"),
                            marker=dict(
                                size=12,
                                color=colors[: len(df)],
                                line=dict(color="#ffffff", width=1.2),
                                opacity=0.95,
                            ),
                        )
                    ]
                )
                fig3d.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=0, r=0, t=10, b=0),
                    height=420,
                    scene=dict(
                        bgcolor="rgba(23,21,30,0.65)",
                        xaxis=dict(title="MRR", gridcolor="rgba(203,186,255,0.16)"),
                        yaxis=dict(title="BERTScore", gridcolor="rgba(203,186,255,0.16)"),
                        zaxis=dict(title="ROUGE-L", gridcolor="rgba(203,186,255,0.16)"),
                    ),
                )
                st.plotly_chart(fig3d, use_container_width=True, config={"displayModeBar": False})
        with t2:
            with st.container(border=True):
                st.markdown("#### Detailed evaluation summary")
                display_df = df.copy()
                for col in ["recall@5", "recall@10", "hit@5", "hit@10", "mrr", "rougeL", "bertscore_f1"]:
                    if col in display_df.columns:
                        display_df[col] = display_df[col].map(lambda v: f"{float(v):.4f}")
                st.dataframe(display_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download evaluation summary (CSV)",
                    data=df.to_csv(index=False),
                    file_name="graphrag_evaluation_summary.csv",
                    mime="text/csv",
                )

    # 4. Interactive Side-by-Side Answer Comparison Explorer
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        st.write("")
        with st.container(border=True):
            st.markdown("#### Interactive answer comparison (Vector-Only vs Graph-Enhanced)")
            if {"question", "answer_no_graph", "answer_with_graph"}.issubset(comp_df.columns) and len(comp_df) > 0:
                q_labels = [f"Q{int(r['idx'])} (PMID {r['pubid']}): {str(r['question'])[:85]}" for _, r in comp_df.iterrows()]
                selected_idx = st.selectbox("Select an evaluated PubMedQA question", range(len(q_labels)), format_func=lambda i: q_labels[i])
                row = comp_df.iloc[selected_idx]
                if "gold_answer" in comp_df.columns and pd.notna(row["gold_answer"]):
                    st.markdown(
                        f'<div class="search-card"><div class="search-card-meta">PubMedQA Ground-Truth Reference · PMID {html_lib.escape(str(row["pubid"]))}</div>'
                        f'<div class="search-card-body">{html_lib.escape(str(row["gold_answer"]))}</div></div>',
                        unsafe_allow_html=True,
                    )
                c_vec, c_gr = st.columns(2, gap="medium")
                with c_vec:
                    st.markdown(
                        f'<div class="vx-answer-panel"><b>Vector-Only Baseline</b><br>{html_lib.escape(str(row["answer_no_graph"]))}</div>',
                        unsafe_allow_html=True,
                    )
                with c_gr:
                    st.markdown(
                        f'<div class="vx-answer-panel" style="border-color:rgba(217,247,151,0.38);"><b>Graph-Enhanced RAG</b><br>{html_lib.escape(str(row["answer_with_graph"]))}</div>',
                        unsafe_allow_html=True,
                    )
                with st.expander("View full 10-question comparison table"):
                    st.dataframe(comp_df, use_container_width=True, hide_index=True)
            else:
                st.dataframe(comp_df, use_container_width=True, hide_index=True)


@st.cache_data(ttl=600)
def get_embedding_landscape_3d(limit: int = 750, method: str = "PCA", n_clusters: int = 6) -> pd.DataFrame:
    """Fetch real 384-dim chunk embeddings from Neo4j and project them into 3D via PCA or UMAP + KMeans."""
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    with get_neo4j_driver().session(database=settings.neo4j_database) as session:
        rows = [
            dict(r)
            for r in session.run(
                """
                MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)
                WHERE c.embedding IS NOT NULL
                RETURN c.chunk_id AS chunk_id, a.article_id AS article_id,
                       coalesce(a.title, a.article_id) AS title,
                       coalesce(a.source, 'pubmed') AS source,
                       left(coalesce(c.text, ''), 220) AS snippet,
                       c.embedding AS embedding
                LIMIT $limit
                """,
                limit=int(limit),
            )
        ]
    if len(rows) < 6:
        return pd.DataFrame()

    mat = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    used_method = method.upper()
    if used_method == "UMAP" and len(rows) >= 20:
        try:
            import umap

            reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.15, metric="cosine", random_state=42)
            coords = reducer.fit_transform(mat)
        except Exception:
            coords = PCA(n_components=3, random_state=42).fit_transform(mat)
            used_method = "PCA"
    else:
        coords = PCA(n_components=3, random_state=42).fit_transform(mat)
        used_method = "PCA"

    k = min(n_clusters, len(rows))
    clusters = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(mat)

    return pd.DataFrame(
        {
            "chunk_id": [r["chunk_id"] for r in rows],
            "article_id": [str(r["article_id"]) for r in rows],
            "title": [str(r["title"]) for r in rows],
            "source": [str(r["source"]) for r in rows],
            "snippet": [str(r["snippet"]) for r in rows],
            "cluster": [f"Topic Cluster {c + 1}" for c in clusters],
            "method": used_method,
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
        }
    )


def render_umap_page(analytics: dict[str, Any]) -> None:
    """Page 5: GPU-Accelerated 3D Semantic Embedding Landscape (up to 12,034 chunks) + 2D UMAP."""
    render_page_header(
        "Semantic embedding landscape",
        "GPU-accelerated Three.js 3D point cloud of 384-dimensional biomedical embeddings (250 to 12,034 chunks) with PCA/UMAP projection.",
        analytics,
    )
    tab3d, tab2d = st.tabs(["3D GPU Embedding Landscape (Live Neo4j)", "2D UMAP Projection"])

    with tab3d:
        st.caption(
            "Scientific note: This 3D point cloud is a dimensionality-reduced projection (PCA or UMAP) of the original "
            "384-dimensional `all-MiniLM-L6-v2` embeddings in Neo4j. It summarizes global topic structure and does not "
            "preserve every pairwise relationship from the full 384-dimensional space."
        )
        prefs = st.session_state.get("perf_settings", DEFAULT_PERF_SETTINGS)
        preset_keys = list(EMBEDDING_PRESETS.keys())
        default_preset = prefs.get("embedding_preset", "Balanced (750)")
        if default_preset not in preset_keys:
            default_preset = "Balanced (750)"

        c1, c2, c3, c4 = st.columns([1.2, 0.9, 0.9, 0.9])
        with c1:
            emb_preset = st.selectbox("Dataset scale preset", preset_keys, index=preset_keys.index(default_preset))
            sample_n = EMBEDDING_PRESETS[emb_preset]
        with c2:
            proj_method = st.selectbox("3D Projection", ["PCA", "UMAP"], index=0)
        with c3:
            cam_view = st.selectbox("Camera perspective", ["Isometric", "Top-Down", "Side Profile"])
        with c4:
            pt_size = st.slider("Point size", min_value=0.05, max_value=0.24, value=0.11, step=0.01)

        search_kw = st.text_input("Filter passages by keyword", placeholder="e.g., cancer, insulin, therapy, mitochondria")

        if proj_method == "UMAP" and sample_n > 2000:
            st.caption("UMAP over >2,000 vectors may take 15–40s on first run (cached for 10 minutes thereafter). Switch to PCA for instant projection.")

        try:
            if is_demo_mode(analytics):
                df3d = build_demo_embedding_df()
            else:
                with st.spinner(f"Projecting {sample_n:,} embeddings via {proj_method}..."):
                    df3d = get_embedding_landscape_3d(limit=sample_n, method=proj_method)
        except Exception as exc:
            st.info(f"Live Neo4j embeddings unavailable ({exc}). Displaying curated read-only demo embedding landscape.")
            df3d = build_demo_embedding_df()

        if not df3d.empty:
            cluster_opts = sorted(df3d["cluster"].unique().tolist())
            selected_clusters = st.multiselect("Highlight topic clusters", cluster_opts, default=cluster_opts)
            filtered = df3d[df3d["cluster"].isin(selected_clusters)]
            if search_kw.strip():
                kw = search_kw.strip().lower()
                filtered = filtered[
                    filtered["title"].str.lower().str.contains(kw, na=False)
                    | filtered["snippet"].str.lower().str.contains(kw, na=False)
                ]

            palette = ["#00D9FF", "#8B5CF6", "#10B981", "#F59E0B", "#F43F5E", "#38BDF8"]
            color_map = {cl: palette[i % len(palette)] for i, cl in enumerate(cluster_opts)}
            saved = st.session_state.get("last_result")
            ret_ids = {c["chunk_id"] for c in saved["details"].get("chunks", [])} if saved else set()

            points_payload = [
                {
                    "chunk_id": r["chunk_id"],
                    "article_id": r["article_id"],
                    "cluster": r["cluster"],
                    "title": r["title"],
                    "snippet": r["snippet"],
                    "x": r["x"],
                    "y": r["y"],
                    "z": r["z"],
                    "color": color_map.get(r["cluster"], "#00D9FF"),
                    "is_seed": r["chunk_id"] in ret_ids,
                }
                for _, r in filtered.iterrows()
            ]
            centroids_payload = []
            for cl, grp in filtered.groupby("cluster"):
                centroids_payload.append(
                    {
                        "label": cl,
                        "count": int(len(grp)),
                        "color": color_map.get(cl, "#00D9FF"),
                        "x": float(grp["x"].mean()),
                        "y": float(grp["y"].mean()),
                        "z": float(grp["z"].mean()),
                    }
                )

            render_html_frame(
                render_embedding_landscape_3d(
                    points=points_payload,
                    centroids=centroids_payload,
                    projection_method=str(df3d["method"].iloc[0]),
                    point_size=pt_size,
                    camera_preset=cam_view,
                    perf_preset=prefs.get("perf_preset", "Balanced"),
                    perf_overrides=prefs,
                    height_px=640,
                ),
                height=648,
                scrolling=False,
            )

            if not filtered.empty:
                picked = st.selectbox(
                    "Inspect passage metadata",
                    options=filtered["chunk_id"].tolist()[:40],
                    format_func=lambda cid: f"{cid} — {filtered.loc[filtered['chunk_id'] == cid, 'title'].iloc[0][:70]}",
                )
                row = filtered[filtered["chunk_id"] == picked].iloc[0]
                st.markdown(
                    f'<div class="search-card"><div class="search-card-meta">{html_lib.escape(row["cluster"])} · Article {html_lib.escape(row["article_id"])} · {html_lib.escape(row["source"])}</div>'
                    f'<div class="search-card-title">{html_lib.escape(row["title"])}</div>'
                    f'<div class="search-card-body">{html_lib.escape(row["snippet"])}...</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No embeddings available from Neo4j yet. Start Neo4j to explore the 3D embedding landscape.")

    with tab2d:
        with st.container(border=True):
            html_path = settings.outputs_dir / "semantic_chunks_umap.html"
            png_path = settings.outputs_dir / "semantic_chunks_umap.png"
            if html_path.exists():
                render_html_frame(html_path.read_text(encoding="utf-8"), height=740, scrolling=True)
            elif png_path.exists():
                st.image(str(png_path), use_container_width=True)
            else:
                st.info("A 2D UMAP topic map will appear after semantic chunking produces a projection.")


def render_architecture_lab_page(analytics: dict[str, Any]) -> None:
    """Page 12: Interactive 3D 5-Phase Pipeline Architecture & Optional Molecular Structure Viewer."""
    render_page_header(
        "Architecture & 3D lab",
        "Inspect the verified 5-phase GraphRAG pipeline in interactive 3D, or explore verified experimental protein structures via 3Dmol.js.",
        analytics,
    )
    tab_pipe, tab_mol = st.tabs(["3D Pipeline Architecture", "Molecular Structure Viewer (Optional · RCSB PDB)"])

    with tab_pipe:
        st.caption("Click any 3D phase octahedron or top pill to inspect its verified source modules, technologies, inputs, and outputs.")
        render_html_frame(render_pipeline_3d(height_px=540), height=548, scrolling=False)

    with tab_mol:
        st.info(
            "**Scientific Accuracy Notice**: This optional viewer renders verified experimental 3D molecular structures "
            "directly from RCSB PDB (`.pdb`) or user-uploaded `.pdb`/`.cif`/`.sdf` files via 3Dmol.js. Text-based biomedical "
            "entity co-mentions in PubMed abstracts do not imply physical binding or molecular docking."
        )
        m1, m2, m3 = st.columns([1.8, 1.1, 0.9])
        with m1:
            preset_lbl = st.selectbox("Verified RCSB PDB Structure", list(VERIFIED_PDB_EXAMPLES.keys()))
            default_pdb, pdb_desc = VERIFIED_PDB_EXAMPLES[preset_lbl]
            custom_pdb = st.text_input("Or enter a 4-character RCSB PDB ID", value=default_pdb)
        with m2:
            mol_style = st.selectbox("Visualization Mode", ["Protein Ribbon", "Ball-and-Stick", "Space-Filling"])
            show_surface = st.checkbox("Show Van der Waals Surface", value=False)
        with m3:
            up_mol = st.file_uploader("Upload PDB / mmCIF / SDF", type=["pdb", "cif", "sdf"])

        st.caption(pdb_desc)
        up_data, up_fmt = None, "pdb"
        if up_mol is not None:
            up_data = up_mol.getvalue().decode("utf-8", errors="ignore")
            up_fmt = up_mol.name.rsplit(".", 1)[-1].lower()
        render_html_frame(
            render_molecular_viewer(
                pdb_id=custom_pdb or default_pdb,
                style=mol_style,
                show_surface=show_surface,
                uploaded_data=up_data,
                uploaded_format=up_fmt,
                height_px=520,
            ),
            height=528,
            scrolling=False,
        )


def render_ingest_page(analytics: dict[str, Any]) -> None:
    """Page 6: Upload & Ingest Paper (1 feature: Live PDF/Text Chunking & Neo4j Upsert)."""
    render_page_header(
        "Add a paper",
        "Upload a PDF or text file, or paste an abstract to add its passages and entities to Neo4j.",
        analytics,
    )
    if is_demo_mode(analytics):
        st.warning(
            "**Read-Only Public Demo Mode**: Document ingestion is disabled in public demo mode to protect the "
            "knowledge graph from unauthorized writes. Run PubGraph 3D locally with Docker Neo4j to ingest custom PDFs."
        )
        return
    with st.container(border=True):
        uploaded = st.file_uploader("Upload a PDF or TXT paper/abstract", type=["pdf", "txt"])
        doc_title = st.text_input("Document Title", placeholder="e.g., Role of AMPK in Metformin-Mediated Tumor Suppression")
        pasted_text = st.text_area("Or paste abstract / paper text directly:", height=280)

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


def render_search_page(analytics: dict[str, Any]) -> None:
    """Page 7: Entity & Paper Explorer (live Neo4j search across entities and PubMed abstracts)."""
    render_page_header(
        "Entity & paper search",
        "Search across 71,291 biomedical entities and 5,000 PubMed abstracts directly in Neo4j.",
        analytics,
    )
    tab_ent, tab_art = st.tabs(["Biomedical Entities", "PubMed Articles"])

    with tab_ent:
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.2, 1.3, 0.8])
            with c1:
                ent_query = st.text_input("Search entity name", placeholder="e.g., metformin, mitochondria, cancer, p53")
            with c2:
                ent_type = st.selectbox("Entity type", ["All types"] + list(ENTITY_COLORS.keys()))
            with c3:
                ent_limit = st.selectbox("Max results", [10, 25, 50], index=0)

        try:
            with get_neo4j_driver().session(database=settings.neo4j_database) as session:
                rows = [
                    dict(r)
                    for r in session.run(
                        """
                        MATCH (e:Entity)<-[:MENTIONS]-(c:Chunk)
                        WHERE ($q = '' OR toLower(e.name) CONTAINS toLower($q))
                          AND ($etype = 'All types' OR coalesce(e.type, 'Biomedical Concept') = $etype)
                        WITH e, count(DISTINCT c) AS mentions
                        ORDER BY mentions DESC
                        LIMIT $limit
                        RETURN e.name AS name, coalesce(e.type, 'Biomedical Concept') AS type, mentions
                        """,
                        q=ent_query.strip(),
                        etype=ent_type,
                        limit=int(ent_limit),
                    )
                ]
            if rows:
                for row in rows:
                    col_info, col_btn = st.columns([4.2, 1.2])
                    color = ENTITY_COLORS.get(row["type"], "#B5B0C3")
                    with col_info:
                        st.markdown(
                            f"""
                            <div class="search-card">
                              <div class="search-card-meta" style="color:{color}">{html_lib.escape(row['type'])} · {row['mentions']} mentioning chunks</div>
                              <div class="search-card-title">{html_lib.escape(row['name'])}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with col_btn:
                        st.write("")
                        if st.button("Ask graph →", key=f"ask_ent_{row['name']}", use_container_width=True):
                            st.session_state["research_question"] = f"What is the biomedical role and clinical evidence regarding {row['name']}?"
                            st.session_state["nav_page"] = "Ask Graph"
                            st.rerun()
            else:
                st.info("No matching entities found. Try a shorter biomedical keyword.")
        except Exception as exc:
            st.warning(f"Neo4j search is currently unavailable ({exc}). Start Neo4j to browse live entities.")

    with tab_art:
        with st.container(border=True):
            art_query = st.text_input("Search article titles or passages", placeholder="e.g., apoptosis, insulin resistance, randomized")
            art_limit = st.slider("Articles to show", min_value=5, max_value=30, value=10)
        try:
            with get_neo4j_driver().session(database=settings.neo4j_database) as session:
                art_rows = [
                    dict(r)
                    for r in session.run(
                        """
                        MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)
                        WHERE ($q = '' OR toLower(coalesce(a.title, '')) CONTAINS toLower($q) OR toLower(c.text) CONTAINS toLower($q))
                        WITH a, collect(c.text)[0] AS snippet, count(c) AS chunk_cnt
                        RETURN a.article_id AS article_id, coalesce(a.title, a.article_id) AS title,
                               coalesce(a.source, 'pubmed') AS source, chunk_cnt, snippet
                        LIMIT $limit
                        """,
                        q=art_query.strip(),
                        limit=int(art_limit),
                    )
                ]
            if art_rows:
                for art in art_rows:
                    snippet = str(art.get("snippet") or "")[:280]
                    st.markdown(
                        f"""
                        <div class="search-card">
                          <div class="search-card-meta">PMID / ID: {html_lib.escape(str(art['article_id']))} · {html_lib.escape(str(art['source']))} · {art['chunk_cnt']} chunks</div>
                          <div class="search-card-title">{html_lib.escape(str(art['title']))}</div>
                          <div class="search-card-body">{html_lib.escape(snippet)}...</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No matching articles found.")
        except Exception as exc:
            st.warning(f"Neo4j article search unavailable ({exc}).")


def render_cypher_lab_page(analytics: dict[str, Any]) -> None:
    """Page 8: Read-only Neo4j Cypher Query Studio with biomedical templates."""
    render_page_header(
        "Cypher graph lab",
        "Run safe, read-only Cypher queries directly against the PubMed knowledge graph and export results.",
        analytics,
    )
    presets = {
        "Top 15 most-connected entities": (
            "MATCH (e:Entity)<-[:MENTIONS]-(c:Chunk)\n"
            "RETURN e.name AS entity, coalesce(e.type, 'Biomedical Concept') AS type, count(c) AS chunks\n"
            "ORDER BY chunks DESC LIMIT 15"
        ),
        "Strongest cross-paper semantic bridges": (
            "MATCH (c1:Chunk)-[r:SEMANTIC_SIMILAR]->(c2:Chunk)\n"
            "WHERE c1.article_id <> c2.article_id\n"
            "RETURN c1.article_id AS article_a, c2.article_id AS article_b, round(r.score, 4) AS cosine_sim\n"
            "ORDER BY r.score DESC LIMIT 20"
        ),
        "Drug & Disease co-mentions in same passage": (
            "MATCH (d:Entity {type: 'Drug/Compound'})<-[:MENTIONS]-(c:Chunk)-[:MENTIONS]->(dis:Entity {type: 'Disease/Condition'})\n"
            "RETURN d.name AS drug, dis.name AS disease, count(DISTINCT c) AS co_mentions\n"
            "ORDER BY co_mentions DESC LIMIT 20"
        ),
        "Graph schema counts by label": (
            "CALL db.labels() YIELD label\n"
            "RETURN label ORDER BY label"
        ),
    }

    with st.container(border=True):
        preset_choice = st.selectbox("Choose a biomedical Cypher template", list(presets.keys()))
        cypher_text = st.text_area("Read-only Cypher query", value=presets[preset_choice], height=170)
        run_cypher = st.button("Run Cypher query  →", type="primary")

    if run_cypher:
        upper_q = cypher_text.upper()
        forbidden = ("DELETE ", "DETACH ", "CREATE ", "MERGE ", "SET ", "REMOVE ", "DROP ", "LOAD CSV")
        if any(tok in upper_q for tok in forbidden):
            st.error("Write operations are disabled in Cypher Graph Lab. Please run read-only MATCH / RETURN queries.")
            return
        try:
            t0 = time.perf_counter()
            with get_neo4j_driver().session(database=settings.neo4j_database) as session:
                records = [dict(r) for r in session.run(cypher_text)]
            elapsed = (time.perf_counter() - t0) * 1000
            st.success(f"Returned **{len(records)}** rows in **{elapsed:.1f} ms**.")
            if records:
                df = pd.DataFrame(records)
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download results (CSV)",
                    data=df.to_csv(index=False),
                    file_name="cypher_lab_results.csv",
                    mime="text/csv",
                )
            else:
                st.info("Query executed successfully and returned 0 rows.")
        except Exception as exc:
            st.error(f"Cypher execution error: {exc}")


def render_path_finder_page(analytics: dict[str, Any]) -> None:
    """Page 10: Biomedical Concept Shortest-Path & Hidden Bridge Discovery."""
    render_page_header(
        "Concept path finder",
        "Discover hidden multi-hop biomedical links between any two entities across separate PubMed papers.",
        analytics,
    )
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            source_ent = st.text_input("Source entity", value="mitochondria", placeholder="e.g., metformin, mitochondria, p53")
        with c2:
            target_ent = st.text_input("Target entity", value="apoptosis", placeholder="e.g., cancer, apoptosis, insulin")
        with c3:
            max_hops = st.selectbox("Max hops", options=[2, 4, 6], index=1)
        find_btn = st.button("Find shortest path  →", type="primary")

    if not find_btn:
        st.caption("Tip: Try pairs like **mitochondria → apoptosis**, **insulin → inflammation**, or **metformin → cancer**.")
        return

    if not source_ent.strip() or not target_ent.strip():
        st.warning("Enter both a source and a target biomedical concept.")
        return

    try:
        with get_neo4j_driver().session(database=settings.neo4j_database) as session:
            record = session.run(
                f"""
                MATCH (a:Entity) WHERE toLower(a.name) CONTAINS toLower($src)
                WITH a LIMIT 1
                MATCH (b:Entity) WHERE toLower(b.name) CONTAINS toLower($dst) AND a <> b
                WITH a, b LIMIT 1
                MATCH p = shortestPath((a)-[*1..{int(max_hops)}]-(b))
                RETURN [n IN nodes(p) | {{
                    id: elementId(n),
                    labels: labels(n),
                    name: coalesce(n.name, n.title, n.chunk_id, 'Node'),
                    text: coalesce(n.text, ''),
                    article_id: coalesce(n.article_id, ''),
                    entity_type: coalesce(n.type, 'Biomedical Concept')
                }}] AS path_nodes,
                [r IN relationships(p) | type(r)] AS path_rels
                """,
                src=source_ent.strip(),
                dst=target_ent.strip(),
            ).single()

        if not record or not record["path_nodes"]:
            st.info(f"No path found within {max_hops} hops between **{source_ent}** and **{target_ent}**. Try increasing max hops or broader terms.")
            return

        p_nodes = record["path_nodes"]
        p_rels = record["path_rels"]
        st.success(f"Discovered a **{len(p_rels)}-hop biomedical bridge** connecting **{p_nodes[0]['name']}** to **{p_nodes[-1]['name']}**!")

        # Build chain visualization cards
        chain_html = ['<div class="bridge-chain">']
        for i, node in enumerate(p_nodes):
            lbl = node["labels"][0] if node["labels"] else "Node"
            chain_html.append(
                f'<div class="bridge-node"><span class="bridge-tag">{html_lib.escape(lbl)}</span>'
                f'<strong>{html_lib.escape(str(node["name"])[:48])}</strong></div>'
            )
            if i < len(p_rels):
                chain_html.append(f'<div class="bridge-arrow">─[{html_lib.escape(p_rels[i])}]→</div>')
        chain_html.append("</div>")
        st.markdown("".join(chain_html), unsafe_allow_html=True)

        # Render 3D subgraph of this exact bridge
        sub_nodes = []
        for n in p_nodes:
            grp = n["labels"][0] if n["labels"] else "Entity"
            sub_nodes.append({
                "id": n["id"],
                "label": str(n["name"])[:38],
                "title": n["text"][:200] if n["text"] else str(n["name"]),
                "group": grp,
                "entity_type": n["entity_type"],
            })
        sub_edges = [
            {"source": p_nodes[i]["id"], "target": p_nodes[i + 1]["id"], "label": p_rels[i]}
            for i in range(len(p_rels))
        ]
        render_html_frame(render_subgraph_3d({"nodes": sub_nodes, "edges": sub_edges}, ENTITY_COLORS, height_px=540), height=548, scrolling=False)

        # Supporting passages along the bridge
        chunks_in_path = [n for n in p_nodes if "Chunk" in n["labels"] and n["text"]]
        if chunks_in_path:
            st.markdown("#### Supporting PubMed Passages on this Path")
            for ch in chunks_in_path:
                st.markdown(
                    f'<div class="search-card"><div class="search-card-meta">Article {html_lib.escape(str(ch["article_id"]))}</div>'
                    f'<div class="search-card-body">{html_lib.escape(ch["text"])}</div></div>',
                    unsafe_allow_html=True,
                )
    except Exception as exc:
        st.warning(f"Path finder requires a live Neo4j connection ({exc}).")


def render_system_status_page(analytics: dict[str, Any]) -> None:
    """Page 11: Live System Health, Cloud Readiness & Cross-OS Diagnostics."""
    render_page_header(
        "System status",
        "Check live connectivity for Neo4j, the LLM backend, embeddings, and mobile/cross-OS readiness.",
        analytics,
    )
    counts = analytics.get("counts", {})
    neo4j_ok = bool(counts)
    neo4j_ms = None
    if neo4j_ok:
        try:
            t0 = time.perf_counter()
            with get_neo4j_driver().session(database=settings.neo4j_database) as session:
                session.run("RETURN 1").single()
            neo4j_ms = (time.perf_counter() - t0) * 1000
        except Exception:
            neo4j_ok = False

    llm_ok = False
    llm_detail = f"Provider: {settings.llm_provider}"
    if settings.llm_provider in ("ollama", "ollama_cloud"):
        is_cloud = settings.llm_provider == "ollama_cloud" or "ollama.com" in settings.ollama_base_url
        base_url = "https://ollama.com" if (settings.llm_provider == "ollama_cloud" and "localhost" in settings.ollama_base_url) else settings.ollama_base_url
        try:
            import urllib.request

            req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags")
            if settings.ollama_api_key:
                req.add_header("Authorization", f"Bearer {settings.ollama_api_key}")
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                llm_ok = resp.status == 200 and (not is_cloud or bool(settings.ollama_api_key))
            if is_cloud and not settings.ollama_api_key:
                llm_detail = f"Ollama Cloud ({settings.ollama_model}) · Missing OLLAMA_API_KEY"
            else:
                label = "Ollama Cloud" if is_cloud else "Ollama Local"
                llm_detail = f"{label} ({settings.ollama_model}) @ {base_url}"
        except Exception:
            label = "Ollama Cloud" if is_cloud else "Ollama Local"
            llm_detail = f"{label} unreachable @ {base_url}"
    elif settings.llm_provider == "groq":
        llm_ok = bool(settings.groq_api_key)
        llm_detail = f"Groq Cloud Free ({settings.groq_model})" + (" · API key ready" if llm_ok else " · Missing GROQ_API_KEY")
    elif settings.llm_provider == "gemini":
        llm_ok = bool(settings.gemini_api_key)
        llm_detail = f"Google Gemini Free ({settings.gemini_model})" + (" · API key ready" if llm_ok else " · Missing GEMINI_API_KEY")
    elif settings.llm_provider == "openrouter":
        llm_ok = bool(settings.openrouter_api_key)
        llm_detail = f"OpenRouter Free ({settings.openrouter_model})" + (" · API key ready" if llm_ok else " · Missing OPENROUTER_API_KEY")
    else:
        llm_ok = bool(settings.openai_api_key)
        llm_detail = f"OpenAI-compatible ({settings.openai_model})" + (" · API key set" if llm_ok else " · Missing API key")

    st.markdown(
        f"""
        <div class="health-grid">
          <div class="health-card">
            <span class="health-badge {'ok' if neo4j_ok else 'warn'}">{'● Online' if neo4j_ok else '○ Offline'}</span>
            <h3>Neo4j Knowledge Graph</h3>
            <p>{f"Connected ({neo4j_ms:.1f} ms) · {counts.get('articles', 0):,} articles · {counts.get('entities', 0):,} entities" if neo4j_ok and neo4j_ms is not None else "Not reachable. Start Neo4j Docker or configure AuraDB URI in .env."}</p>
          </div>
          <div class="health-card">
            <span class="health-badge {'ok' if llm_ok else 'warn'}">{'● Ready' if llm_ok else '○ Check config'}</span>
            <h3>LLM Synthesis Engine</h3>
            <p>{html_lib.escape(llm_detail)}</p>
          </div>
          <div class="health-card">
            <span class="health-badge ok">● Cross-OS &amp; iOS Ready</span>
            <h3>Web &amp; Mobile Compatibility</h3>
            <p>Touch-enabled 3D WebGL (pinch-zoom &amp; tap-inspect), iOS Safari safe-area padding, 16px anti-zoom inputs, and Windows/macOS/Linux/iOS/Android support.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    vendor_ok = vendor_assets_status()
    all_local = all(vendor_ok.values())
    vendor_summary = " · ".join(f"{k} {'✓' if v else 'CDN'}" for k, v in vendor_ok.items())

    st.markdown(
        f"""
        <div class="search-card" style="margin-bottom:1.25rem;">
          <div class="search-card-meta">Offline-First Local JS Assets · {'100% Local Ready' if all_local else 'CDN Fallback Active'}</div>
          <div class="search-card-body">{html_lib.escape(vendor_summary)} — Stored in <code>static/vendor/</code> with upstream licenses preserved.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prefs = st.session_state.setdefault("perf_settings", load_ui_preferences())
    with st.container(border=True):
        st.markdown("#### Performance & Rendering Settings")
        st.caption("Preferences persist automatically to `data/ui_preferences.json` and apply across all 3D WebGL views.")
        p1, p2, p3 = st.columns(3)
        with p1:
            preset_names = list(PERF_PRESETS.keys())
            g_preset = st.selectbox("Graphics quality", preset_names, index=preset_names.index(prefs.get("perf_preset", "Balanced")))
            max_nodes = st.slider("Maximum visible nodes", 30, 250, int(prefs.get("max_visible_nodes", 120)), step=10)
            max_edges = st.slider("Maximum visible relationships", 50, 600, int(prefs.get("max_visible_edges", 260)), step=20)
        with p2:
            emb_names = list(EMBEDDING_PRESETS.keys())
            cur_emb = prefs.get("embedding_preset", "Balanced (750)")
            emb_pref = st.selectbox("Embedding sample size", emb_names, index=emb_names.index(cur_emb) if cur_emb in emb_names else 1)
            label_dens = st.slider("Label density (max 3D labels)", 5, 90, int(prefs.get("label_density", 26)), step=5)
            anim_spd = st.slider("Animation speed", 0.25, 2.0, float(prefs.get("animation_speed", 1.0)), step=0.25)
        with p3:
            gpu_opts = ["high-performance", "low-power"]
            gpu_pref = st.selectbox("GPU acceleration mode", gpu_opts, index=gpu_opts.index(prefs.get("gpu_preference", "high-performance")))
            particle_fx = st.checkbox("Particle & pulse effects", value=bool(prefs.get("particle_effects", True)))
            bloom_fx = st.checkbox("Node bloom / glow halos", value=bool(prefs.get("bloom_effects", True)))
            reduced_m = st.checkbox("Reduced-motion mode", value=bool(prefs.get("reduced_motion", False)))
            theme_names = list(THEME_ACCENTS.keys())
            cur_theme = prefs.get("theme_accent", theme_names[0])
            theme_sel = st.selectbox("Workspace theme accent", theme_names, index=theme_names.index(cur_theme) if cur_theme in theme_names else 0)

        b1, b2, b3 = st.columns([1.2, 1.0, 1.2])
        with b1:
            if st.button("Save performance settings", type="primary", use_container_width=True):
                updated = {
                    "perf_preset": g_preset,
                    "max_visible_nodes": max_nodes,
                    "max_visible_edges": max_edges,
                    "embedding_preset": emb_pref,
                    "particle_effects": particle_fx,
                    "bloom_effects": bloom_fx,
                    "animation_speed": anim_spd,
                    "label_density": label_dens,
                    "reduced_motion": reduced_m,
                    "gpu_preference": gpu_pref,
                    "theme_accent": theme_sel,
                }
                st.session_state["perf_settings"] = updated
                st.session_state["perf_preset"] = g_preset
                st.session_state["theme_accent"] = theme_sel
                st.session_state["animations_enabled"] = not reduced_m
                save_ui_preferences(updated)
                st.toast("Performance preferences saved!")
                st.rerun()
        with b2:
            if st.button("Reset defaults", use_container_width=True):
                st.session_state["perf_settings"] = dict(DEFAULT_PERF_SETTINGS)
                st.session_state["perf_preset"] = DEFAULT_PERF_SETTINGS["perf_preset"]
                st.session_state["theme_accent"] = DEFAULT_PERF_SETTINGS["theme_accent"]
                st.session_state["animations_enabled"] = True
                save_ui_preferences(DEFAULT_PERF_SETTINGS)
                st.toast("Restored default performance settings.")
                st.rerun()
        with b3:
            if st.button("Refresh live graph cache  ↻", use_container_width=True):
                get_graph_analytics.clear()
                get_embedding_landscape_3d.clear()
                st.toast("Graph & 3D embedding caches cleared!")
                st.rerun()
    st.toggle(
        "Public Demo Mode (Read-Only Curated Data — No Neo4j / API Keys Required)",
        value=bool(st.session_state.get("demo_mode", ENV_DEMO_MODE)),
        key="demo_mode",
        disabled=ENV_DEMO_MODE,
    )
    st.caption(f"Embedding model: `{settings.embedding_model}` ({settings.embedding_dim}-dim) · Database: `{settings.neo4j_database}` · Streamlit: `{st.__version__}` (using `st.iframe`)")


def render_history_page(analytics: dict[str, Any]) -> None:
    """Page 9: Session Q&A History, Bookmarks & Research Report Export."""
    render_page_header(
        "Query history & bookmarks",
        "Review past questions, manage saved bookmarks, reload any subgraph into 3D, or export a research report.",
        analytics,
    )
    bookmarks = st.session_state.get("bookmarks", [])
    if bookmarks:
        with st.expander(f"Saved Bookmarks ({len(bookmarks)})", expanded=True):
            for b_idx, bm in enumerate(bookmarks, start=1):
                st.markdown(
                    f'<div class="search-card"><div class="search-card-meta">Saved {bm["saved_at"]} · {bm["grounded_pct"]}% grounded</div>'
                    f'<div class="search-card-title">{html_lib.escape(bm["query"])}</div>'
                    f'<div class="search-card-body">{html_lib.escape(bm["answer"][:360])}</div></div>',
                    unsafe_allow_html=True,
                )
            st.download_button(
                "Export bookmarks (JSON)",
                data=json.dumps(bookmarks, indent=2),
                file_name="graphrag_bookmarks.json",
                mime="application/json",
            )
    history = st.session_state.get("query_history", [])
    if not history:
        with st.container(border=True):
            st.info("No questions asked in this session yet. Head to **Ask Graph** to run your first biomedical query.")
            if st.button("Go to Ask Graph  →", type="primary"):
                st.session_state["nav_page"] = "Ask Graph"
                st.rerun()
        return

    avg_ground = sum(h["grounded_pct"] for h in history) / len(history)
    avg_ret = sum(h["t_ret"] for h in history) / len(history)
    st.markdown(
        f"""
        <div class="ground-meter">
          <div class="ground-meter-head">
            <span>Evidence Groundedness Score</span>
            <b>{ground_pct}% verified against retrieved PubMed passages</b>
          </div>
          <div class="ground-meter-track">
            <div class="ground-meter-fill" style="width:{min(max(ground_pct, 4), 100)}%;"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_html_frame(render_retrieval_replay_3d(saved["query"], details, height_px=340), height=348, scrolling=False)

    st.markdown(
        f"""
        <div class="vx-seg-bar">
          <div class="vx-seg"><div class="vx-seg-lbl">Session Queries</div><div class="vx-seg-val">{len(history)}</div></div>
          <div class="vx-seg"><div class="vx-seg-lbl">Avg Groundedness</div><div class="vx-seg-val">{avg_ground:.0f}%</div></div>
          <div class="vx-seg"><div class="vx-seg-lbl">Avg Retrieval</div><div class="vx-seg-val">{avg_ret:.2f}s</div></div>
          <div class="vx-seg"><div class="vx-seg-lbl">Total Evidence</div><div class="vx-seg-val">{sum(h['chunks_count'] for h in history)}</div></div>
          <div class="vx-seg"><div class="vx-seg-lbl">Latest Run</div><div class="vx-seg-val">{history[0]['timestamp']}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    md_lines = ["# PubGraph 3D Research Session Report\n"]
    for idx, item in enumerate(history, start=1):
        md_lines.append(
            f"## {idx}. {item['query']}\n"
            f"- **Time:** {item['timestamp']} | **Pipeline:** {item['mode']} | **Groundedness:** {item['grounded_pct']}%\n\n"
            f"{item['answer']}\n"
        )
        with st.expander(
            f"[{item['timestamp']}] {item['query']} — {item['grounded_pct']}% grounded · {item['nodes']} nodes",
            expanded=(idx == 1),
        ):
            st.markdown(f'<div class="vx-answer-panel">{html_lib.escape(item["answer"]).replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
            st.caption(f"Pipeline: {item['mode']} · Retrieval: {item['t_ret']}s · Generation: {item['t_gen']}s · {item['chunks_count']} chunks")
            if st.button("Inspect subgraph in 3D  →", key=f"reload_hist_{idx}"):
                st.session_state["last_result"] = item["result_snapshot"]
                st.session_state["nav_page"] = "Knowledge graph"
                st.rerun()

    exp_col1, exp_col2, exp_col3 = st.columns([1, 1, 1])
    with exp_col1:
        st.download_button(
            "Export report (Markdown)",
            data="\n".join(md_lines),
            file_name="graphrag_session_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with exp_col2:
        clean_export = [{k: v for k, v in h.items() if k != "result_snapshot"} for h in history]
        st.download_button(
            "Export history (JSON)",
            data=json.dumps(clean_export, indent=2),
            file_name="graphrag_session_history.json",
            mime="application/json",
            use_container_width=True,
        )
    with exp_col3:
        if st.button("Clear session history", use_container_width=True):
            st.session_state["query_history"] = []
            st.rerun()


def main() -> None:
    if "perf_settings" not in st.session_state:
        loaded = load_ui_preferences()
        st.session_state["perf_settings"] = loaded
        st.session_state["perf_preset"] = loaded.get("perf_preset", "Balanced")
        st.session_state["theme_accent"] = loaded.get("theme_accent", "Scientific Cyan & Violet (Default)")
        st.session_state["animations_enabled"] = not bool(loaded.get("reduced_motion", False))
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "auth_stage" not in st.session_state:
        st.session_state["auth_stage"] = "cover"

    public_page = not st.session_state["authenticated"]
    apply_theme(public_page)
    inject_mobile_meta()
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
        "Concept path finder": render_path_finder_page,
        "Entity & paper search": render_search_page,
        "Cypher graph lab": render_cypher_lab_page,
        "Benchmarks": render_benchmarks_page,
        "Semantic map": render_umap_page,
        "Architecture & 3D lab": render_architecture_lab_page,
        "Add a paper": render_ingest_page,
        "Query history": render_history_page,
        "System status": render_system_status_page,
    }

    page_names = list(pages.keys())
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in pages:
        st.session_state["nav_page"] = page_names[0]

    current_page = st.session_state["nav_page"]
    st.session_state["mobile_quick_nav"] = current_page

    def _on_quick_nav() -> None:
        st.session_state["nav_page"] = st.session_state["mobile_quick_nav"]

    nav_items = [
        ("Overview", "◈   Overview"),
        ("Ask Graph", "✦   Ask Graph"),
        ("Knowledge graph", "⬡   Knowledge graph"),
        ("Concept path finder", "⟁   Concept path finder"),
        ("Entity & paper search", "⌕   Entity & paper search"),
        ("Cypher graph lab", "⌘   Cypher graph lab"),
        ("Benchmarks", "▤   Benchmarks"),
        ("Semantic map", "◎   Semantic map"),
        ("Architecture & 3D lab", "❖   Architecture & 3D lab"),
        ("Add a paper", "＋   Add a paper"),
        ("Query history", "◷   Query history"),
        ("System status", "◉   System status"),
    ]

    user_name = st.session_state.get("username", DEMO_USERNAME)
    with st.sidebar:
        st.markdown(
            f'<div class="sb-brand-head">{BRAND}<span class="sb-ver">v3.0</span></div>',
            unsafe_allow_html=True,
        )
        for key_name, label_text in nav_items:
            is_active = current_page == key_name
            if st.button(
                label_text,
                key=f"sb_nav_{key_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.session_state["nav_page"] = key_name
                    st.rerun()

        st.markdown(
            f"""
            <div class="sb-user-row">
              <div class="sb-avatar">{html_lib.escape(user_name[:1].upper())}</div>
              <div class="sb-user-meta">
                <strong>{html_lib.escape(user_name)}</strong>
                <span>● Online</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("←   Sign out", key="sb_signout", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["auth_stage"] = "cover"
            st.rerun()

    page = st.session_state["nav_page"]
    analytics = get_graph_analytics()
    render_workspace_header(page, analytics)
    st.selectbox(
        "Quick navigate",
        options=page_names,
        label_visibility="collapsed",
        key="mobile_quick_nav",
        on_change=_on_quick_nav,
    )
    pages[page](analytics)
    render_site_footer(workspace=True)


if __name__ == "__main__":
    main()
