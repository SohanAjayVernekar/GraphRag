"""Next-generation Three.js WebGL scientific visualization engine for PubGraph 3D.

Provides:
- ``render_hero_3d_model``: Illustrative 3D deep-space knowledge universe for the landing page.
- ``render_subgraph_3d``: InstancedMesh-optimized 3D Knowledge Universe with 7 layout modes,
  4 performance presets, search + camera fly-to, neighbor focus, FPS HUD, fullscreen, and PNG export.
- ``render_retrieval_replay_3d``: 6-stage GraphRAG retrieval result replay visualizer.
- ``render_pipeline_3d``: Interactive 3D 5-phase pipeline architecture explorer.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ui.runtime import get_vendor_script_tag

PERF_PRESETS: dict[str, dict[str, Any]] = {
    "Battery Saver": {"max_dpr": 1.0, "max_labels": 12, "halos": False, "pulses": 8, "stars": 45, "label_dist": 13.0},
    "Balanced": {"max_dpr": 1.5, "max_labels": 26, "halos": True, "pulses": 22, "stars": 110, "label_dist": 18.0},
    "High Quality": {"max_dpr": 2.0, "max_labels": 45, "halos": True, "pulses": 36, "stars": 180, "label_dist": 24.0},
    "Ultra": {"max_dpr": 2.0, "max_labels": 90, "halos": True, "pulses": 56, "stars": 260, "label_dist": 34.0},
}

LAYOUT_MODES = [
    "Force-Directed Network",
    "Galaxy Clusters",
    "Spherical Knowledge Graph",
    "Hierarchical Research Network",
    "Community Clusters",
    "Entity Relationship View",
    "Query-Specific Subgraph",
]


def render_hero_3d_model(
    height_px: int = 580,
    perf_preset: str = "Balanced",
    animations_enabled: bool = True,
) -> str:
    """Render an illustrative deep-space 3D knowledge universe for the landing page."""
    cfg = PERF_PRESETS.get(perf_preset, PERF_PRESETS["Balanced"])
    cfg_json = json.dumps({**cfg, "animate": bool(animations_enabled)})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: transparent;
    font-family: "IBM Plex Mono", Consolas, monospace;
    color: #F8FAFC;
    user-select: none; -webkit-user-select: none; overscroll-behavior: none;
  }}
  #stage {{
    position: relative; width: 100%; height: 100%;
    border-radius: 22px; overflow: hidden;
    border: 1px solid rgba(0, 217, 255, 0.2);
    background:
      radial-gradient(circle at 52% 46%, rgba(139, 92, 246, 0.22), rgba(0, 217, 255, 0.08) 38%, rgba(5, 8, 16, 0.96) 76%);
  }}
  canvas {{
    position: relative; display: block; width: 100% !important; height: 100% !important;
    cursor: grab; touch-action: none; z-index: 2;
  }}
  canvas:active {{ cursor: grabbing; }}
  .hud {{
    position: absolute; z-index: 6;
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 13px; border-radius: 999px;
    background: rgba(11, 17, 32, 0.72);
    border: 1px solid rgba(0, 217, 255, 0.26);
    backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    font-size: 10.5px; letter-spacing: 0.06em; color: #E2E8F0;
    pointer-events: none;
  }}
  .hud .dot {{ width: 7px; height: 7px; border-radius: 50%; background: #00D9FF; box-shadow: 0 0 10px #00D9FF; }}
  .hud-top {{ top: 16px; right: 16px; }}
  .hud-bot {{ bottom: 16px; left: 50%; transform: translateX(-50%); color: #94A3B8; }}
</style>
</head>
<body>
<div id="stage">
  <div class="hud hud-top"><span class="dot"></span>ILLUSTRATIVE 3D KNOWLEDGE UNIVERSE</div>
  <div class="hud hud-bot">Drag to orbit · Scroll / Pinch to zoom · Mouse parallax</div>
</div>

{get_vendor_script_tag("three")}
<script>
(function() {{
  const CFG = {cfg_json};
  const container = document.getElementById("stage");
  const W = container.clientWidth || 640;
  const H = container.clientHeight || {height_px};

  if (typeof THREE === "undefined") {{
    container.innerHTML += '<div style="position:absolute;inset:0;display:grid;place-items:center;color:#94A3B8;">WebGL 3D preview requires Three.js CDN access.</div>';
    return;
  }}

  let renderer;
  try {{
    renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true, powerPreference: "high-performance" }});
  }} catch (e) {{
    container.innerHTML += '<div style="position:absolute;inset:0;display:grid;place-items:center;color:#94A3B8;">WebGL unavailable on this device.</div>';
    return;
  }}
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, CFG.max_dpr));
  renderer.setSize(W, H);
  renderer.setClearColor(0x050810, 0);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x050810, 0.048);
  const camera = new THREE.PerspectiveCamera(45, W / H, 0.1, 100);
  camera.position.set(0, 0.3, 7.6);

  scene.add(new THREE.AmbientLight(0xdbeafe, 0.75));
  const lCyan = new THREE.PointLight(0x00d9ff, 3.2, 26); lCyan.position.set(6, 5, 7); scene.add(lCyan);
  const lViolet = new THREE.PointLight(0x8b5cf6, 2.8, 24); lViolet.position.set(-6, -4, 6); scene.add(lViolet);
  const lEmerald = new THREE.PointLight(0x10b981, 1.8, 20); lEmerald.position.set(0, 5, -6); scene.add(lEmerald);

  const root = new THREE.Group();
  scene.add(root);

  // Core translucent wireframe geodesic nucleus
  const coreMesh = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1.12, 1),
    new THREE.MeshPhysicalMaterial({{
      color: 0x0b1120, emissive: 0x4c1d95, emissiveIntensity: 0.5,
      roughness: 0.2, metalness: 0.4, transparent: true, opacity: 0.62, flatShading: true
    }})
  );
  root.add(coreMesh);
  const coreWire = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(1.18, 1)),
    new THREE.LineBasicMaterial({{ color: 0x00d9ff, transparent: true, opacity: 0.35 }})
  );
  root.add(coreWire);

  // Orbital rings
  const rings = [];
  [0x00d9ff, 0x8b5cf6, 0x10b981].forEach((col, i) => {{
    const t = new THREE.Mesh(
      new THREE.TorusGeometry(2.4 + i * 0.48, 0.01, 10, 110),
      new THREE.MeshBasicMaterial({{ color: col, transparent: true, opacity: 0.28 - i * 0.05 }})
    );
    t.rotation.x = Math.PI * (0.26 + i * 0.22);
    t.rotation.y = Math.PI * (i * 0.35);
    root.add(t);
    rings.push(t);
  }});

  // InstancedMesh for 72 scientific nodes (single GPU draw call)
  const palette = [new THREE.Color(0x00d9ff), new THREE.Color(0x8b5cf6), new THREE.Color(0x10b981), new THREE.Color(0xf59e0b)];
  const totalNodes = 72;
  const nodeGeo = new THREE.SphereGeometry(1, 16, 16);
  const nodeMat = new THREE.MeshStandardMaterial({{ roughness: 0.22, metalness: 0.25, emissive: 0x1e293b, emissiveIntensity: 0.45 }});
  const instNodes = new THREE.InstancedMesh(nodeGeo, nodeMat, totalNodes);
  const dummy = new THREE.Object3D();
  const positions = [];
  for (let i = 0; i < totalNodes; i++) {{
    const phi = Math.acos(1 - 2 * (i + 0.5) / totalNodes);
    const theta = Math.PI * (1 + Math.sqrt(5)) * i;
    const r = (i < 18 ? 1.8 : (i < 46 ? 2.55 : 3.35)) + Math.sin(i * 17.3) * 0.2;
    const v = new THREE.Vector3(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
    positions.push({{ v, size: i < 18 ? 0.11 : (i < 46 ? 0.085 : 0.065), phase: i * 0.41 }});
    dummy.position.copy(v);
    dummy.scale.setScalar(positions[i].size);
    dummy.updateMatrix();
    instNodes.setMatrixAt(i, dummy.matrix);
    instNodes.setColorAt(i, palette[i % palette.length]);
  }}
  instNodes.instanceMatrix.needsUpdate = true;
  if (instNodes.instanceColor) instNodes.instanceColor.needsUpdate = true;
  root.add(instNodes);

  // Batched neural / synaptic edges
  const eCoords = [];
  const ePairs = [];
  for (let i = 0; i < totalNodes; i++) {{
    for (let j = i + 1; j < totalNodes; j++) {{
      if (positions[i].v.distanceTo(positions[j].v) < 1.48) {{
        eCoords.push(positions[i].v.x, positions[i].v.y, positions[i].v.z, positions[j].v.x, positions[j].v.y, positions[j].v.z);
        ePairs.push([i, j]);
      }}
    }}
  }}
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute("position", new THREE.Float32BufferAttribute(eCoords, 3));
  root.add(new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({{ color: 0x60a5fa, transparent: true, opacity: 0.26 }})));

  // Travelling signal pulses (InstancedMesh)
  const pulseCount = Math.min(CFG.pulses, ePairs.length);
  const pulseInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.036, 8, 8), new THREE.MeshBasicMaterial({{ color: 0x00d9ff }}), Math.max(pulseCount, 1));
  const pulses = [];
  for (let k = 0; k < pulseCount; k++) {{
    pulses.push({{ pair: ePairs[Math.floor((k / pulseCount) * ePairs.length)], t: Math.random(), speed: 0.26 + Math.random() * 0.4 }});
  }}
  root.add(pulseInst);

  // Deep-space background star particles
  const starPos = new Float32Array(CFG.stars * 3);
  for (let i = 0; i < CFG.stars; i++) {{
    starPos[i * 3] = (Math.random() - 0.5) * 14;
    starPos[i * 3 + 1] = (Math.random() - 0.5) * 10;
    starPos[i * 3 + 2] = (Math.random() - 0.5) * 10;
  }}
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
  const stars = new THREE.Points(starGeo, new THREE.PointsMaterial({{ color: 0x93c5fd, size: 0.038, transparent: true, opacity: 0.55 }}));
  scene.add(stars);

  let dragging = false, lx = 0, ly = 0, targetRotY = 0, targetRotX = 0.2, targetZ = 7.6;
  let parallaxX = 0, parallaxY = 0, pinchDist = 0;

  renderer.domElement.addEventListener("pointerdown", e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
  window.addEventListener("pointerup", () => dragging = false);
  window.addEventListener("pointermove", e => {{
    const rect = renderer.domElement.getBoundingClientRect();
    parallaxX = ((e.clientX - rect.left) / Math.max(rect.width, 1) - 0.5) * 0.35;
    parallaxY = ((e.clientY - rect.top) / Math.max(rect.height, 1) - 0.5) * 0.25;
    if (dragging) {{
      targetRotY += (e.clientX - lx) * 0.0065;
      targetRotX = Math.max(-1.2, Math.min(1.2, targetRotX + (e.clientY - ly) * 0.0065));
      lx = e.clientX; ly = e.clientY;
    }}
  }});
  renderer.domElement.addEventListener("wheel", e => {{
    e.preventDefault();
    targetZ = Math.max(4.8, Math.min(12.5, targetZ + e.deltaY * 0.004));
  }}, {{ passive: false }});
  renderer.domElement.addEventListener("touchstart", e => {{
    if (e.touches.length === 2) pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
  }}, {{ passive: true }});
  renderer.domElement.addEventListener("touchmove", e => {{
    if (e.touches.length === 2 && pinchDist > 0) {{
      e.preventDefault();
      const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
      targetZ = Math.max(4.8, Math.min(12.5, targetZ - (d - pinchDist) * 0.015));
      pinchDist = d;
    }}
  }}, {{ passive: false }});

  const clock = new THREE.Clock();
  const tmpV = new THREE.Vector3();
  let rafId = 0;
  function animate() {{
    rafId = requestAnimationFrame(animate);
    const t = clock.getElapsedTime();
    if (!dragging && CFG.animate) targetRotY += 0.003;
    root.rotation.y += (targetRotY + parallaxX - root.rotation.y) * 0.1;
    root.rotation.x += (targetRotX + parallaxY - root.rotation.x) * 0.1;
    camera.position.z += (targetZ - camera.position.z) * 0.1;

    if (CFG.animate) {{
      coreMesh.rotation.y = -t * 0.3;
      coreWire.rotation.y = t * 0.18;
      rings.forEach((r, idx) => {{ r.rotation.z += 0.0022 * (idx % 2 === 0 ? 1 : -1); }});
      for (let k = 0; k < pulseCount; k++) {{
        const p = pulses[k];
        p.t = (p.t + 0.008 * p.speed) % 1;
        tmpV.lerpVectors(positions[p.pair[0]].v, positions[p.pair[1]].v, p.t);
        dummy.position.copy(tmpV);
        dummy.scale.setScalar(1);
        dummy.updateMatrix();
        pulseInst.setMatrixAt(k, dummy.matrix);
      }}
      pulseInst.instanceMatrix.needsUpdate = true;
      stars.rotation.y = t * 0.025;
    }}
    renderer.render(scene, camera);
  }}
  animate();

  window.addEventListener("pagehide", () => {{
    cancelAnimationFrame(rafId);
    nodeGeo.dispose(); nodeMat.dispose(); edgeGeo.dispose(); starGeo.dispose();
    renderer.dispose();
  }});
}})();
</script>
</body>
</html>"""


EMBEDDING_PRESETS: dict[str, int] = {
    "Low (250)": 250,
    "Balanced (750)": 750,
    "High (2,000)": 2000,
    "Ultra (5,000)": 5000,
    "Full Dataset (12,034)": 12034,
}


def render_subgraph_3d(
    subgraph: dict[str, Any],
    entity_colors: dict[str, str],
    height_px: int = 660,
    layout_mode: str = "Force-Directed Network",
    perf_preset: str = "Balanced",
    rel_filter: Optional[list[str]] = None,
    animations_enabled: bool = True,
    perf_overrides: Optional[dict[str, Any]] = None,
) -> str:
    """Render an InstancedMesh-optimized 3D Knowledge Universe for real Neo4j subgraphs."""
    ov = perf_overrides or {}
    max_nodes = int(ov.get("max_visible_nodes", 160))
    max_edges = int(ov.get("max_visible_edges", 360))
    allowed_rels = set(rel_filter) if rel_filter else None

    raw_nodes = subgraph.get("nodes", [])[:max_nodes]
    kept_ids = {str(n["id"]) for n in raw_nodes}
    raw_edges = [
        {
            "source": str(e["source"]),
            "target": str(e["target"]),
            "label": str(e.get("label", "RELATED")),
        }
        for e in subgraph.get("edges", [])
        if str(e["source"]) in kept_ids
        and str(e["target"]) in kept_ids
        and (allowed_rels is None or str(e.get("label", "")) in allowed_rels)
    ][:max_edges]

    nodes_payload = []
    for n in raw_nodes:
        group = n.get("group", "Entity")
        if group == "Article":
            color = "#8B5CF6"
        elif group == "Chunk":
            color = "#00D9FF"
        else:
            etype = n.get("entity_type", "Biomedical Concept")
            color = entity_colors.get(etype, "#94A3B8")
        nodes_payload.append(
            {
                "id": str(n["id"]),
                "label": str(n.get("label", n["id"]))[:42],
                "title": str(n.get("title", n.get("label", ""))),
                "group": group,
                "entity_type": n.get("entity_type", group),
                "color": color,
            }
        )

    base_cfg = dict(PERF_PRESETS.get(perf_preset, PERF_PRESETS["Balanced"]))
    if "bloom_effects" in ov:
        base_cfg["halos"] = bool(ov["bloom_effects"])
    if "particle_effects" in ov and not ov["particle_effects"]:
        base_cfg["pulses"] = 0
    if "label_density" in ov:
        base_cfg["max_labels"] = int(ov["label_density"])
    anim_ok = bool(animations_enabled) and not bool(ov.get("reduced_motion", False))
    anim_speed = float(ov.get("animation_speed", 1.0))
    gpu_pref = str(ov.get("gpu_preference", "high-performance"))
    payload_json = json.dumps(
        {
            "nodes": nodes_payload,
            "edges": raw_edges,
            "layout": layout_mode,
            "cfg": {**base_cfg, "animate": anim_ok, "speed": anim_speed, "gpu": gpu_pref, "preset": perf_preset},
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: #050810;
    font-family: "IBM Plex Mono", Consolas, monospace;
    color: #F8FAFC;
    user-select: none; -webkit-user-select: none; overscroll-behavior: none;
  }}
  #wrap {{
    position: relative; width: 100%; height: 100%;
    border-radius: 18px; border: 1px solid rgba(0, 217, 255, 0.22);
    overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #0f172a 0%, #050810 78%);
  }}
  canvas {{ display: block; width: 100% !important; height: 100% !important; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  #topbar {{
    position: absolute; left: 12px; top: 12px; right: 12px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    z-index: 15; pointer-events: none;
  }}
  .ctrl-group {{ display: flex; flex-wrap: wrap; gap: 6px; pointer-events: auto; align-items: center; }}
  .ctrl-group button, .ctrl-group input {{
    padding: 5px 10px; border-radius: 999px;
    border: 1px solid rgba(0, 217, 255, 0.28);
    background: rgba(11, 17, 32, 0.84);
    color: #E2E8F0; font: 600 10.5px/1 "IBM Plex Mono", Consolas, monospace;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  }}
  .ctrl-group button {{ cursor: pointer; }}
  .ctrl-group button.active {{ border-color: #00D9FF; color: #00D9FF; }}
  .ctrl-group input {{ width: 165px; outline: none; font-weight: 500; }}
  .ctrl-group input:focus {{ border-color: #00D9FF; }}
  #fps {{
    padding: 5px 10px; border-radius: 999px;
    background: rgba(11, 17, 32, 0.78);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #10B981; font-size: 10px; pointer-events: none;
  }}
  #inspector {{
    position: absolute; right: 14px; bottom: 54px; width: 270px; max-height: 220px; overflow-y: auto;
    display: none; padding: 12px 14px; border-radius: 14px;
    background: rgba(11, 17, 32, 0.92); border: 1px solid rgba(0, 217, 255, 0.42);
    backdrop-filter: blur(12px); z-index: 18; font-size: 11px; line-height: 1.45;
  }}
  #inspector .tag {{ color: #00D9FF; font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.08em; }}
  #inspector .name {{ font-size: 13px; font-weight: 700; color: #F8FAFC; margin: 3px 0 6px; word-break: break-word; }}
  #inspector .desc {{ color: #94A3B8; font-size: 10.5px; }}
  #tooltip {{
    position: absolute; pointer-events: none; display: none; max-width: 280px;
    padding: 8px 11px; border-radius: 10px;
    background: rgba(11, 17, 32, 0.94); border: 1px solid rgba(139, 92, 246, 0.5);
    font-size: 11px; line-height: 1.4; z-index: 20;
  }}
  #legend {{
    position: absolute; left: 12px; bottom: 12px;
    display: flex; flex-wrap: wrap; gap: 9px;
    padding: 6px 12px; border-radius: 999px;
    background: rgba(11, 17, 32, 0.82); border: 1px solid rgba(148, 163, 184, 0.22);
    font-size: 10.5px; color: #CBD5E1; z-index: 10;
  }}
  #legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  #legend i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
</style>
</head>
<body>
<div id="wrap">
  <div id="topbar">
    <div class="ctrl-group">
      <input id="searchBox" type="text" placeholder="Fly to node..." />
      <button id="btnLabels" class="active">Labels: ON</button>
      <button id="btnEdges" class="active">Edges: ON</button>
      <button id="btnSpin" class="active">Orbit: ON</button>
      <button id="btnReset">Reset</button>
      <button id="btnSnap">PNG</button>
      <button id="btnFs">Fullscreen</button>
    </div>
    <div id="fps">LIVE NEO4J · -- FPS</div>
  </div>
  <div id="inspector"></div>
  <div id="tooltip"></div>
  <div id="legend">
    <span><i style="background:#8B5CF6"></i>Article</span>
    <span><i style="background:#00D9FF"></i>Chunk</span>
    <span><i style="background:#10B981"></i>Drug</span>
    <span><i style="background:#F43F5E"></i>Disease</span>
    <span><i style="background:#F59E0B"></i>Assay</span>
  </div>
</div>

{get_vendor_script_tag("three")}
<script>
(function() {{
  const PAYLOAD = {payload_json};
  const CFG = PAYLOAD.cfg;
  const wrap = document.getElementById("wrap");
  const tooltip = document.getElementById("tooltip");
  const inspector = document.getElementById("inspector");
  const fpsEl = document.getElementById("fps");
  const W = wrap.clientWidth || 920;
  const H = wrap.clientHeight || {height_px};

  if (typeof THREE === "undefined" || !PAYLOAD.nodes.length) {{
    wrap.innerHTML += '<div style="position:absolute;inset:0;display:grid;place-items:center;color:#94A3B8;">3D WebGL unavailable. Switch to 2D PyVis view.</div>';
    return;
  }}

  let renderer;
  try {{
    renderer = new THREE.WebGLRenderer({{ antialias: CFG.preset !== "Battery Saver", alpha: true, preserveDrawingBuffer: true, powerPreference: CFG.gpu || "high-performance" }});
  }} catch (e) {{
    wrap.innerHTML += '<div style="position:absolute;inset:0;display:grid;place-items:center;color:#94A3B8;">WebGL context unavailable. Switch to 2D PyVis view.</div>';
    return;
  }}
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, CFG.max_dpr));
  renderer.setSize(W, H);
  wrap.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x050810, 0.024);
  const camera = new THREE.PerspectiveCamera(48, W / H, 0.1, 220);

  scene.add(new THREE.AmbientLight(0xdbeafe, 0.85));
  const l1 = new THREE.PointLight(0x00d9ff, 3.0, 48); l1.position.set(10, 12, 12); scene.add(l1);
  const l2 = new THREE.PointLight(0x8b5cf6, 2.5, 42); l2.position.set(-10, -8, 10); scene.add(l2);

  const root = new THREE.Group();
  scene.add(root);

  // Build graph nodes & degree map
  const nodes = PAYLOAD.nodes.map((n, i) => ({{ ...n, idx: i, pos: new THREE.Vector3(), vel: new THREE.Vector3(), neighbors: new Set() }}));
  const byId = new Map(nodes.map(n => [n.id, n]));
  const edges = PAYLOAD.edges.map(e => ({{ source: byId.get(e.source), target: byId.get(e.target), label: e.label }})).filter(e => e.source && e.target);
  edges.forEach(e => {{ e.source.neighbors.add(e.target.idx); e.target.neighbors.add(e.source.idx); }});

  // Compute 7 distinct 3D scientific layout modes
  const mode = PAYLOAD.layout;
  const N = Math.max(nodes.length, 1);
  if (mode === "Hierarchical Research Network") {{
    const tiers = {{ Article: 3.4, Chunk: 0.0, Entity: -3.4 }};
    const counts = {{ Article: 0, Chunk: 0, Entity: 0 }};
    nodes.forEach(n => counts[n.group] = (counts[n.group] || 0) + 1);
    const seen = {{ Article: 0, Chunk: 0, Entity: 0 }};
    nodes.forEach(n => {{
      const k = seen[n.group]++;
      const total = Math.max(counts[n.group], 1);
      const angle = (k / total) * Math.PI * 2;
      const rad = n.group === "Article" ? 2.6 : (n.group === "Chunk" ? 4.4 : 6.0);
      n.pos.set(rad * Math.cos(angle), tiers[n.group] ?? -3.2, rad * Math.sin(angle));
    }});
  }} else if (mode === "Galaxy Clusters") {{
    const types = [...new Set(nodes.map(n => n.entity_type || n.group))];
    nodes.forEach((n, i) => {{
      const arm = types.indexOf(n.entity_type || n.group);
      const frac = i / N;
      const angle = arm * ((Math.PI * 2) / Math.max(types.length, 1)) + frac * 4.8;
      const r = 1.2 + frac * 6.2;
      n.pos.set(r * Math.cos(angle), (Math.sin(i * 3.1) * 0.9), r * Math.sin(angle));
    }});
  }} else if (mode === "Spherical Knowledge Graph") {{
    nodes.forEach((n, i) => {{
      const phi = Math.acos(1 - 2 * (i + 0.5) / N);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const r = n.group === "Article" ? 2.2 : (n.group === "Chunk" ? 4.2 : 6.2);
      n.pos.set(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
    }});
  }} else if (mode === "Community Clusters" || mode === "Entity Relationship View") {{
    const buckets = [...new Set(nodes.map(n => mode === "Entity Relationship View" ? n.entity_type : n.group))];
    nodes.forEach((n, i) => {{
      const b = buckets.indexOf(mode === "Entity Relationship View" ? n.entity_type : n.group);
      const ca = (b / Math.max(buckets.length, 1)) * Math.PI * 2;
      const cx = Math.cos(ca) * 3.6, cz = Math.sin(ca) * 3.6;
      const la = i * 2.399;
      const lr = 0.7 + ((i % 7) * 0.34);
      n.pos.set(cx + Math.cos(la) * lr, Math.sin(i * 1.7) * 1.4, cz + Math.sin(la) * lr);
    }});
  }} else {{
    // Force-Directed Network & Query-Specific Subgraph
    nodes.forEach((n, i) => {{
      const phi = Math.acos(1 - 2 * (i + 0.5) / N);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const r = mode === "Query-Specific Subgraph"
        ? (n.group === "Chunk" ? 1.8 : (n.group === "Article" ? 3.5 : 5.0))
        : (n.group === "Article" ? 2.2 : (n.group === "Chunk" ? 3.6 : 5.2));
      n.pos.set(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
    }});
    const iters = nodes.length > 80 ? 55 : 85;
    for (let iter = 0; iter < iters; iter++) {{
      for (let i = 0; i < nodes.length; i++) {{
        for (let j = i + 1; j < nodes.length; j++) {{
          const diff = new THREE.Vector3().subVectors(nodes[i].pos, nodes[j].pos);
          const distSq = Math.max(diff.lengthSq(), 0.25);
          diff.normalize().multiplyScalar(0.68 / distSq);
          nodes[i].vel.add(diff); nodes[j].vel.sub(diff);
        }}
      }}
      for (const e of edges) {{
        const diff = new THREE.Vector3().subVectors(e.target.pos, e.source.pos);
        const dist = diff.length() || 0.01;
        diff.normalize().multiplyScalar((dist - 2.35) * 0.048);
        e.source.vel.add(diff); e.target.vel.sub(diff);
      }}
      for (const n of nodes) {{
        n.vel.addScaledVector(n.pos, -0.012);
        n.vel.multiplyScalar(0.82);
        n.pos.add(n.vel);
      }}
    }}
  }}

  // Re-center centroid to (0,0,0) and auto-fit camera distance
  const centroid = new THREE.Vector3();
  nodes.forEach(n => centroid.add(n.pos));
  centroid.divideScalar(N);
  let maxRadius = 2.8;
  nodes.forEach(n => {{ n.pos.sub(centroid); maxRadius = Math.max(maxRadius, n.pos.length()); }});
  const fitZ = Math.max(10.0, maxRadius * 2.55);
  camera.position.set(0, 0.6, fitZ);

  // InstancedMesh for ALL nodes (1 GPU draw call)
  const sphereGeo = new THREE.SphereGeometry(1, 20, 20);
  const sphereMat = new THREE.MeshStandardMaterial({{ roughness: 0.22, metalness: 0.22, emissive: 0x0f172a, emissiveIntensity: 0.45 }});
  const instNodes = new THREE.InstancedMesh(sphereGeo, sphereMat, nodes.length);
  const dummy = new THREE.Object3D();
  const baseColors = [];
  const baseScales = [];

  nodes.forEach((n, i) => {{
    const deg = n.neighbors.size;
    const rad = n.group === "Article" ? 0.38 : (n.group === "Chunk" ? 0.26 : Math.min(0.42, 0.19 + deg * 0.04));
    baseScales.push(rad);
    const col = new THREE.Color(n.color);
    baseColors.push(col);
    dummy.position.copy(n.pos);
    dummy.scale.setScalar(rad);
    dummy.updateMatrix();
    instNodes.setMatrixAt(i, dummy.matrix);
    instNodes.setColorAt(i, col);
  }});
  instNodes.instanceMatrix.needsUpdate = true;
  if (instNodes.instanceColor) instNodes.instanceColor.needsUpdate = true;
  root.add(instNodes);

  // Optional additive glow halos (preset-gated)
  if (CFG.halos) {{
    const glowTexCache = new Map();
    function getGlowTex(hex) {{
      if (glowTexCache.has(hex)) return glowTexCache.get(hex);
      const c = document.createElement("canvas"); c.width = 96; c.height = 96;
      const g = c.getContext("2d");
      const gr = g.createRadialGradient(48, 48, 4, 48, 48, 46);
      gr.addColorStop(0, hex); gr.addColorStop(0.35, hex + "55"); gr.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = gr; g.fillRect(0, 0, 96, 96);
      const t = new THREE.CanvasTexture(c);
      glowTexCache.set(hex, t);
      return t;
    }}
    nodes.forEach((n, i) => {{
      if (n.neighbors.size >= 2 || n.group === "Article") {{
        const sp = new THREE.Sprite(new THREE.SpriteMaterial({{ map: getGlowTex(n.color), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }}));
        sp.position.copy(n.pos);
        sp.scale.setScalar(baseScales[i] * 4.8);
        root.add(sp);
      }}
    }});
  }}

  // Distance-gated high-DPI label sprites (capped by performance preset)
  const labelSprites = [];
  const rankedNodes = [...nodes].sort((a, b) => (b.neighbors.size + (b.group === "Article" ? 3 : 0)) - (a.neighbors.size + (a.group === "Article" ? 3 : 0)));
  rankedNodes.slice(0, CFG.max_labels).forEach(n => {{
    const c = document.createElement("canvas");
    const ctx = c.getContext("2d");
    const fs = 22;
    ctx.font = `600 ${{fs}}px "IBM Plex Mono", sans-serif`;
    const txt = n.label.length > 22 ? n.label.slice(0, 20) + "…" : n.label;
    const tw = Math.ceil(ctx.measureText(txt).width);
    c.width = tw + 28; c.height = fs + 18;
    ctx.font = `600 ${{fs}}px "IBM Plex Mono", sans-serif`;
    ctx.fillStyle = "rgba(5, 8, 16, 0.86)";
    ctx.strokeStyle = n.color; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.roundRect(2, 2, c.width - 4, c.height - 4, c.height / 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#F8FAFC"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(txt, c.width / 2, c.height / 2 + 1);
    const tex = new THREE.CanvasTexture(c); tex.minFilter = THREE.LinearFilter;
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest: false }}));
    sp.scale.set(c.width * 0.0092, c.height * 0.0092, 1);
    sp.position.set(n.pos.x, n.pos.y + baseScales[n.idx] + 0.34, n.pos.z);
    sp.userData = {{ nodeIdx: n.idx }};
    root.add(sp);
    labelSprites.push(sp);
  }});

  // Batched color-coded edges
  const edgeGroup = new THREE.Group();
  const edgeColorsByType = {{ HAS_CHUNK: 0x8b5cf6, MENTIONS: 0x00d9ff, SEMANTIC_SIMILAR: 0x10b981 }};
  const edgeBuckets = new Map();
  edges.forEach(e => {{
    const col = edgeColorsByType[e.label] || 0x64748b;
    if (!edgeBuckets.has(col)) edgeBuckets.set(col, []);
    edgeBuckets.get(col).push(e.source.pos.x, e.source.pos.y, e.source.pos.z, e.target.pos.x, e.target.pos.y, e.target.pos.z);
  }});
  edgeBuckets.forEach((coords, col) => {{
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(coords, 3));
    edgeGroup.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({{ color: col, transparent: true, opacity: 0.44 }})));
  }});
  root.add(edgeGroup);

  // Instanced travelling edge pulses
  const pulseCount = Math.min(CFG.pulses, edges.length);
  const pulseInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.052, 8, 8), new THREE.MeshBasicMaterial({{ color: 0x00d9ff }}), Math.max(pulseCount, 1));
  const pulses = [];
  for (let k = 0; k < pulseCount; k++) {{
    pulses.push({{ edge: edges[Math.floor((k / Math.max(pulseCount, 1)) * edges.length)], t: Math.random(), speed: 0.25 + Math.random() * 0.4 }});
  }}
  if (pulseCount > 0) root.add(pulseInst);

  // Camera orbit, fly-to target, selection highlight, and HUD controls
  let dragging = false, lx = 0, ly = 0, targetRotY = 0, targetRotX = 0.2, targetZ = fitZ;
  let camLookTarget = new THREE.Vector3(0, 0, 0);
  let camPosOffset = new THREE.Vector3(0, 0.6, 0);
  let selectedIdx = -1, hoveredIdx = -1;
  let showLabels = true, showEdges = true, autoSpin = CFG.animate;
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2(-99, -99);

  function focusNode(idx) {{
    selectedIdx = idx;
    const n = nodes[idx];
    autoSpin = false;
    btnSpin.textContent = "Orbit: OFF"; btnSpin.classList.remove("active");
    camLookTarget.copy(n.pos);
    targetZ = Math.max(4.5, fitZ * 0.45);
    const dimColor = new THREE.Color(0x1e293b);
    for (let i = 0; i < nodes.length; i++) {{
      const keep = i === idx || n.neighbors.has(i);
      instNodes.setColorAt(i, keep ? baseColors[i] : dimColor);
      dummy.position.copy(nodes[i].pos);
      dummy.scale.setScalar(i === idx ? baseScales[i] * 1.5 : baseScales[i]);
      dummy.updateMatrix();
      instNodes.setMatrixAt(i, dummy.matrix);
    }}
    instNodes.instanceMatrix.needsUpdate = true;
    if (instNodes.instanceColor) instNodes.instanceColor.needsUpdate = true;
    inspector.innerHTML = `<div class="tag">${{n.group}} · ${{n.entity_type}} · ${{n.neighbors.size}} links</div><div class="name">${{n.label}}</div><div class="desc">${{n.title.slice(0, 260)}}</div>`;
    inspector.style.display = "block";
  }}

  function resetView() {{
    selectedIdx = -1;
    camLookTarget.set(0, 0, 0);
    targetRotY = 0; targetRotX = 0.2; targetZ = fitZ;
    inspector.style.display = "none";
    for (let i = 0; i < nodes.length; i++) {{
      instNodes.setColorAt(i, baseColors[i]);
      dummy.position.copy(nodes[i].pos);
      dummy.scale.setScalar(baseScales[i]);
      dummy.updateMatrix();
      instNodes.setMatrixAt(i, dummy.matrix);
    }}
    instNodes.instanceMatrix.needsUpdate = true;
    if (instNodes.instanceColor) instNodes.instanceColor.needsUpdate = true;
  }}

  const btnLabels = document.getElementById("btnLabels");
  const btnEdges = document.getElementById("btnEdges");
  const btnSpin = document.getElementById("btnSpin");
  const searchBox = document.getElementById("searchBox");

  btnLabels.addEventListener("click", () => {{
    showLabels = !showLabels;
    btnLabels.textContent = showLabels ? "Labels: ON" : "Labels: OFF";
    btnLabels.classList.toggle("active", showLabels);
  }});
  btnEdges.addEventListener("click", () => {{
    showEdges = !showEdges;
    edgeGroup.visible = showEdges;
    if (pulseCount > 0) pulseInst.visible = showEdges;
    btnEdges.textContent = showEdges ? "Edges: ON" : "Edges: OFF";
    btnEdges.classList.toggle("active", showEdges);
  }});
  btnSpin.addEventListener("click", () => {{
    autoSpin = !autoSpin;
    btnSpin.textContent = autoSpin ? "Orbit: ON" : "Orbit: OFF";
    btnSpin.classList.toggle("active", autoSpin);
  }});
  document.getElementById("btnReset").addEventListener("click", resetView);
  document.getElementById("btnSnap").addEventListener("click", () => {{
    renderer.render(scene, camera);
    const a = document.createElement("a");
    a.download = "pubgraph3d_snapshot.png";
    a.href = renderer.domElement.toDataURL("image/png");
    a.click();
  }});
  document.getElementById("btnFs").addEventListener("click", () => {{
    if (!document.fullscreenElement) wrap.requestFullscreen?.();
    else document.exitFullscreen?.();
  }});
  searchBox.addEventListener("keydown", e => {{
    if (e.key === "Enter") {{
      const q = searchBox.value.trim().toLowerCase();
      if (!q) {{ resetView(); return; }}
      const found = nodes.find(n => n.label.toLowerCase().includes(q) || n.title.toLowerCase().includes(q));
      if (found) focusNode(found.idx);
    }}
  }});

  let downX = 0, downY = 0, pinchDist = 0;
  renderer.domElement.addEventListener("pointerdown", e => {{ dragging = true; lx = downX = e.clientX; ly = downY = e.clientY; }});
  window.addEventListener("pointerup", e => {{
    if (dragging && Math.hypot(e.clientX - downX, e.clientY - downY) < 5) {{
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObject(instNodes, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) focusNode(hits[0].instanceId);
      else if (selectedIdx !== -1) resetView();
    }}
    dragging = false;
  }});
  window.addEventListener("pointermove", e => {{
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    if (dragging) {{
      targetRotY += (e.clientX - lx) * 0.0065;
      targetRotX = Math.max(-1.3, Math.min(1.3, targetRotX + (e.clientY - ly) * 0.0065));
      lx = e.clientX; ly = e.clientY;
    }}
    if (tooltip.style.display === "block") {{
      tooltip.style.left = Math.min(rect.width - 280, Math.max(10, e.clientX - rect.left + 14)) + "px";
      tooltip.style.top = Math.min(rect.height - 90, Math.max(10, e.clientY - rect.top + 14)) + "px";
    }}
  }});
  renderer.domElement.addEventListener("wheel", e => {{
    e.preventDefault();
    targetZ = Math.max(4.0, Math.min(34, targetZ + e.deltaY * 0.009));
  }}, {{ passive: false }});
  renderer.domElement.addEventListener("touchstart", e => {{
    if (e.touches.length === 2) pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
  }}, {{ passive: true }});
  renderer.domElement.addEventListener("touchmove", e => {{
    if (e.touches.length === 2 && pinchDist > 0) {{
      e.preventDefault();
      const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
      targetZ = Math.max(4.0, Math.min(34, targetZ - (d - pinchDist) * 0.025));
      pinchDist = d;
    }}
  }}, {{ passive: false }});

  window.addEventListener("resize", () => {{
    const w = wrap.clientWidth || W, h = wrap.clientHeight || H;
    camera.aspect = w / h; camera.updateProjectionMatrix(); renderer.setSize(w, h);
  }});

  const tmpV = new THREE.Vector3();
  const worldPos = new THREE.Vector3();
  let frames = 0, lastFpsTime = performance.now(), rafId = 0;

  function animate() {{
    rafId = requestAnimationFrame(animate);
    frames++;
    const now = performance.now();
    if (now - lastFpsTime >= 750) {{
      const fps = Math.round((frames * 1000) / (now - lastFpsTime));
      fpsEl.textContent = `${{CFG.preset.toUpperCase()}} · ${{nodes.length}}N / ${{edges.length}}E · ${{fps}} FPS`;
      frames = 0; lastFpsTime = now;
    }}

    if (!dragging && autoSpin) targetRotY += 0.0022 * (CFG.speed || 1.0);
    root.rotation.y += (targetRotY - root.rotation.y) * 0.12;
    root.rotation.x += (targetRotX - root.rotation.x) * 0.12;
    camera.position.z += (targetZ - camera.position.z) * 0.1;
    root.position.x += (-camLookTarget.x - root.position.x) * 0.1;
    root.position.y += (-camLookTarget.y - root.position.y) * 0.1;

    // Distance-based label LOD
    for (const sp of labelSprites) {{
      sp.getWorldPosition(worldPos);
      const dist = camera.position.distanceTo(worldPos);
      const isSelected = sp.userData.nodeIdx === selectedIdx;
      sp.visible = showLabels && (isSelected || dist < CFG.label_dist);
    }}

    if (CFG.animate && showEdges && pulseCount > 0) {{
      for (let k = 0; k < pulseCount; k++) {{
        const p = pulses[k];
        p.t = (p.t + 0.007 * p.speed) % 1;
        tmpV.lerpVectors(p.edge.source.pos, p.edge.target.pos, p.t);
        dummy.position.copy(tmpV); dummy.scale.setScalar(1); dummy.updateMatrix();
        pulseInst.setMatrixAt(k, dummy.matrix);
      }}
      pulseInst.instanceMatrix.needsUpdate = true;
    }}

    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObject(instNodes, false);
    if (hits.length > 0 && hits[0].instanceId !== undefined) {{
      hoveredIdx = hits[0].instanceId;
      const nd = nodes[hoveredIdx];
      tooltip.innerHTML = `<div style="color:#00D9FF;font-size:9.5px;text-transform:uppercase">${{nd.group}} · ${{nd.entity_type}}</div><div style="font-weight:700;margin:2px 0">${{nd.label}}</div><div style="color:#94A3B8;font-size:10px">Click to focus &amp; inspect</div>`;
      tooltip.style.display = "block";
    }} else {{
      hoveredIdx = -1;
      tooltip.style.display = "none";
    }}
    renderer.render(scene, camera);
  }}
  animate();

  window.addEventListener("pagehide", () => {{
    cancelAnimationFrame(rafId);
    sphereGeo.dispose(); sphereMat.dispose();
    renderer.dispose();
  }});
}})();
</script>
</body>
</html>"""


def render_retrieval_replay_3d(
    query: str,
    details: dict[str, Any],
    height_px: int = 380,
) -> str:
    """Render an explainable 6-stage GraphRAG retrieval result replay visualizer."""
    chunks = details.get("chunks", [])
    sub_qs = details.get("sub_questions", [query])
    subgraph = details.get("subgraph", {"nodes": [], "edges": []})
    paths = details.get("reasoning_paths", [])
    entities = [n["label"] for n in subgraph.get("nodes", []) if n.get("group") == "Entity"][:10]
    seeds = [f"Article {c.get('article_id', '')}" for c in chunks[:4]]

    stages = [
        {"id": 1, "title": "1. Query Processing", "color": "#00D9FF", "detail": f"Active sub-queries ({len(sub_qs)}): " + " | ".join(sub_qs[:3])},
        {"id": 2, "title": "2. Semantic Seed Retrieval", "color": "#8B5CF6", "detail": f"Matched top dense vector/hybrid seeds: {', '.join(seeds) or 'Retrieved passages'}"},
        {"id": 3, "title": "3. Entity Identification", "color": "#10B981", "detail": f"Biomedical entities linked: {', '.join(entities[:6]) or 'Graph entities'}"},
        {"id": 4, "title": "4. Multi-Hop Traversal", "color": "#F59E0B", "detail": f"Explored {len(subgraph.get('nodes', []))} nodes, {len(subgraph.get('edges', []))} edges, and {len(paths)} reasoning bridges."},
        {"id": 5, "title": "5. Evidence Collection", "color": "#00D9FF", "detail": f"Ranked {len(chunks)} evidence passages with relevance-gated hop & GDS centrality scoring."},
        {"id": 6, "title": "6. Grounded Synthesis", "color": "#10B981", "detail": "Synthesized answer grounded strictly in retrieved [Article <id>] PubMed passages."},
    ]
    payload_json = json.dumps({"stages": stages})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: #050810; color: #F8FAFC;
    font-family: "IBM Plex Mono", Consolas, monospace;
  }}
  .shell {{
    width: 100%; height: 100%; padding: 14px 16px;
    border-radius: 16px; border: 1px solid rgba(0, 217, 255, 0.24);
    background: radial-gradient(circle at 80% 20%, rgba(139,92,246,0.16), transparent 55%), #080d1a;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .top {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
  .badge {{
    font-size: 10px; letter-spacing: 0.08em; text-transform: uppercase;
    padding: 4px 10px; border-radius: 999px;
    background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.4); color: #F59E0B;
  }}
  .btns button {{
    padding: 5px 11px; margin-left: 5px; border-radius: 999px;
    border: 1px solid rgba(0, 217, 255, 0.35); background: rgba(11, 17, 32, 0.85);
    color: #F8FAFC; font: 600 10.5px/1 "IBM Plex Mono", monospace; cursor: pointer;
  }}
  .btns button:hover {{ border-color: #00D9FF; color: #00D9FF; }}
  .track {{
    display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin: 14px 0;
  }}
  .step {{
    padding: 10px 9px; border-radius: 12px; cursor: pointer;
    border: 1px solid rgba(148, 163, 184, 0.18); background: rgba(15, 23, 42, 0.72);
    transition: all 240ms ease; opacity: 0.55;
  }}
  .step.done {{ opacity: 0.92; border-color: rgba(16, 185, 129, 0.45); }}
  .step.active {{
    opacity: 1; transform: translateY(-4px);
    border-color: #00D9FF; background: rgba(0, 217, 255, 0.12);
    box-shadow: 0 10px 24px -12px rgba(0, 217, 255, 0.65);
  }}
  .step-num {{ font-size: 10px; color: #00D9FF; margin-bottom: 4px; }}
  .step-title {{ font-size: 11px; font-weight: 700; color: #F8FAFC; line-height: 1.3; }}
  .detail-box {{
    padding: 14px 16px; border-radius: 12px;
    background: rgba(11, 17, 32, 0.88); border: 1px solid rgba(139, 92, 246, 0.32);
    min-height: 92px;
  }}
  .detail-head {{ font-size: 12.5px; font-weight: 700; color: #00D9FF; margin-bottom: 6px; }}
  .detail-body {{ font-size: 12px; color: #CBD5E1; line-height: 1.5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  @media (max-width: 720px) {{ .track {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<div class="shell">
  <div class="top">
    <span class="badge">Retrieval Result Replay · Post-Execution Trace</span>
    <div class="btns">
      <button id="btnPlay">Pause</button>
      <button id="btnNext">Next Stage →</button>
      <button id="btnRestart">Restart</button>
    </div>
  </div>
  <div class="track" id="track"></div>
  <div class="detail-box">
    <div class="detail-head" id="dHead"></div>
    <div class="detail-body" id="dBody"></div>
  </div>
</div>
<script>
(function() {{
  const {{ stages }} = {payload_json};
  const track = document.getElementById("track");
  const dHead = document.getElementById("dHead");
  const dBody = document.getElementById("dBody");
  let idx = 0, playing = true;

  const els = stages.map((s, i) => {{
    const el = document.createElement("div");
    el.className = "step";
    el.innerHTML = `<div class="step-num" style="color:${{s.color}}">STAGE 0${{s.id}}</div><div class="step-title">${{s.title.slice(3)}}</div>`;
    el.addEventListener("click", () => {{ idx = i; render(); }});
    track.appendChild(el);
    return el;
  }});

  function render() {{
    els.forEach((el, i) => {{
      el.classList.toggle("active", i === idx);
      el.classList.toggle("done", i < idx);
    }});
    dHead.textContent = stages[idx].title;
    dHead.style.color = stages[idx].color;
    dBody.textContent = stages[idx].detail;
  }}
  render();

  const timer = setInterval(() => {{
    if (!playing) return;
    idx = (idx + 1) % stages.length;
    render();
  }}, 2400);

  document.getElementById("btnPlay").addEventListener("click", e => {{
    playing = !playing;
    e.target.textContent = playing ? "Pause" : "Play";
  }});
  document.getElementById("btnNext").addEventListener("click", () => {{ idx = (idx + 1) % stages.length; render(); }});
  document.getElementById("btnRestart").addEventListener("click", () => {{ idx = 0; render(); }});
  window.addEventListener("pagehide", () => clearInterval(timer));
}})();
</script>
</body>
</html>"""


def render_pipeline_3d(height_px: int = 520) -> str:
    """Render an interactive Three.js 3D visualization of the verified 5-phase GraphRAG architecture."""
    phases = [
        {
            "id": 1,
            "name": "Phase 1 · Semantic Chunking",
            "color": "#00D9FF",
            "tech": "pySBD, Sentence-Transformers (all-MiniLM-L6-v2), HDBSCAN, AgglomerativeClustering, UMAP",
            "inputs": "4,500 ccdv/pubmed-summarization + 500 aligned qiaojin/PubMedQA abstracts",
            "outputs": "12,034 semantic chunks (384-dim embeddings) + UMAP topic projection",
            "files": "chunker.py, src/data_loader.py",
            "role": "Splits scientific abstracts into sentences and clusters embeddings into topically cohesive units without cutting findings mid-thought.",
        },
        {
            "id": 2,
            "name": "Phase 2 · Knowledge Graph",
            "color": "#8B5CF6",
            "tech": "Neo4j 5.26 + APOC, SciSpacy (en_core_sci_sm), src/entity_typer.py",
            "inputs": "Semantic chunks + 384-dim embeddings + article metadata",
            "outputs": "5,000 Articles, 12,034 Chunks, 71,291 Entities, 229,044 edges, chunk_embedding vector index",
            "files": "graph_builder.py, src/entity_typer.py, src/ingest.py",
            "role": "Extracts & normalizes biomedical entities, filters stop-entities, types concepts, links cosine > 0.85 chunks, and indexes vectors in Neo4j.",
        },
        {
            "id": 3,
            "name": "Phase 3 · Multi-Hop RAG",
            "color": "#10B981",
            "tech": "Neo4j Vector + Lucene Fulltext, Groq / Gemini / OpenRouter / Ollama / OpenAI",
            "inputs": "Natural-language biomedical question + pipeline flags",
            "outputs": "Depth <= 2 expanded candidate chunks, reasoning paths, streamed cited answer, groundedness ratio",
            "files": "rag_pipeline.py, src/llm_client.py",
            "role": "Combines vector & hybrid seeds with depth <= 2 graph traversal and relevance-gated scoring to synthesize grounded [Article <id>] answers.",
        },
        {
            "id": 4,
            "name": "Phase 4 · Evaluation Suite",
            "color": "#F59E0B",
            "tech": "rouge-score, bert-score (distilbert-base-uncased), nbformat, Jupyter",
            "inputs": "200 aligned PubMedQA retrieval queries & 30 generation queries",
            "outputs": "Recall@5/10, Hit@5/10, MRR (0.9302), ROUGE-L (0.2107), BERTScore F1 (0.8027)",
            "files": "evaluate.py, evaluation.ipynb, tests/test_pipeline.py",
            "role": "Benchmarks fixed-token, semantic vector, graph-expanded, and GDS-reranked configurations on verified PubMedQA ground truth.",
        },
        {
            "id": 5,
            "name": "Phase 5 · GDS & 3D Explorer",
            "color": "#00D9FF",
            "tech": "Neo4j GDS (PageRank / Betweenness), Three.js 0.160 WebGL, Chart.js, Streamlit",
            "inputs": "Candidate subgraphs, Cypher queries, entity pairs, uploaded PDFs",
            "outputs": "Centrality-reranked passages, query sub-questions, interactive 3D Knowledge Universe",
            "files": "src/gds_reranker.py, src/query_decomposer.py, app.py, ui/scene3d.py, ui/charts.py",
            "role": "Applies LLM query decomposition, GDS subgraph centrality re-ranking, and renders the interactive 3D scientific command center.",
        },
    ]
    phases_json = json.dumps(phases)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: #050810; color: #F8FAFC;
    font-family: "IBM Plex Mono", Consolas, monospace;
  }}
  #wrap {{
    position: relative; width: 100%; height: 100%;
    border-radius: 18px; border: 1px solid rgba(0, 217, 255, 0.22);
    overflow: hidden;
    background: radial-gradient(circle at 50% 35%, #111b33 0%, #050810 78%);
  }}
  canvas {{ display: block; width: 100% !important; height: 100% !important; cursor: grab; touch-action: none; }}
  .pills {{
    position: absolute; top: 12px; left: 12px; right: 12px;
    display: flex; flex-wrap: wrap; gap: 6px; z-index: 12;
  }}
  .pills button {{
    padding: 6px 11px; border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.28); background: rgba(11, 17, 32, 0.85);
    color: #CBD5E1; font: 600 10.5px/1 "IBM Plex Mono", monospace; cursor: pointer;
  }}
  .pills button.active {{ border-color: #00D9FF; color: #00D9FF; background: rgba(0, 217, 255, 0.14); }}
  .panel {{
    position: absolute; left: 14px; right: 14px; bottom: 14px; z-index: 12;
    padding: 14px 16px; border-radius: 14px;
    background: rgba(11, 17, 32, 0.92); border: 1px solid rgba(0, 217, 255, 0.34);
    backdrop-filter: blur(12px);
    display: grid; grid-template-columns: 1.4fr 1fr 1fr; gap: 12px;
  }}
  .panel h3 {{ font-size: 13px; color: #00D9FF; margin-bottom: 5px; }}
  .panel p {{ font-size: 11px; color: #CBD5E1; line-height: 1.45; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  .kv-lbl {{ font-size: 9.5px; color: #8B5CF6; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 2px; }}
  .kv-val {{ font-size: 10.5px; color: #E2E8F0; margin-bottom: 6px; line-height: 1.38; }}
  @media (max-width: 720px) {{ .panel {{ grid-template-columns: 1fr; max-height: 210px; overflow-y: auto; }} }}
</style>
</head>
<body>
<div id="wrap">
  <div class="pills" id="pills"></div>
  <div class="panel" id="panel"></div>
</div>
{get_vendor_script_tag("three")}
<script>
(function() {{
  const PHASES = {phases_json};
  const wrap = document.getElementById("wrap");
  const pillsEl = document.getElementById("pills");
  const panelEl = document.getElementById("panel");
  const W = wrap.clientWidth || 920, H = wrap.clientHeight || {height_px};
  let active = 0;

  function renderPanel(idx) {{
    active = idx;
    const p = PHASES[idx];
    [...pillsEl.children].forEach((b, i) => b.classList.toggle("active", i === idx));
    panelEl.innerHTML = `
      <div>
        <h3 style="color:${{p.color}}">${{p.name}}</h3>
        <p>${{p.role}}</p>
        <div class="kv-lbl" style="margin-top:8px">Source Modules</div>
        <div class="kv-val">${{p.files}}</div>
      </div>
      <div>
        <div class="kv-lbl">Technologies</div>
        <div class="kv-val">${{p.tech}}</div>
      </div>
      <div>
        <div class="kv-lbl">Inputs</div>
        <div class="kv-val">${{p.inputs}}</div>
        <div class="kv-lbl">Outputs</div>
        <div class="kv-val">${{p.outputs}}</div>
      </div>`;
  }}

  PHASES.forEach((p, i) => {{
    const b = document.createElement("button");
    b.textContent = `0${{p.id}} · ${{p.name.split("·")[1].trim()}}`;
    b.addEventListener("click", () => renderPanel(i));
    pillsEl.appendChild(b);
  }});
  renderPanel(0);

  if (typeof THREE === "undefined") return;
  let renderer;
  try {{ renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }}); }} catch (e) {{ return; }}
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  wrap.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, W / H, 0.1, 100);
  camera.position.set(0, 2.2, 11.2);

  scene.add(new THREE.AmbientLight(0xdbeafe, 0.85));
  const pl = new THREE.PointLight(0x00d9ff, 3.0, 35); pl.position.set(4, 6, 8); scene.add(pl);
  const pl2 = new THREE.PointLight(0x8b5cf6, 2.5, 35); pl2.position.set(-5, -3, 6); scene.add(pl2);

  const group = new THREE.Group();
  group.position.y = 0.9;
  scene.add(group);

  const meshes = [];
  const positions = PHASES.map((_, i) => new THREE.Vector3((i - 2) * 2.45, Math.sin(i * 0.9) * 0.35, 0));
  PHASES.forEach((p, i) => {{
    const box = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.68, 0),
      new THREE.MeshStandardMaterial({{ color: p.color, emissive: p.color, emissiveIntensity: 0.45, roughness: 0.25, metalness: 0.3 }})
    );
    box.position.copy(positions[i]);
    box.userData = {{ idx: i }};
    group.add(box);
    meshes.push(box);

    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.95, 0.025, 10, 48),
      new THREE.MeshBasicMaterial({{ color: p.color, transparent: true, opacity: 0.45 }})
    );
    ring.position.copy(positions[i]);
    ring.rotation.x = Math.PI / 2.2;
    group.add(ring);
  }});

  // Connecting pipeline rails + flowing data packets
  const lineCoords = [];
  for (let i = 0; i < positions.length - 1; i++) {{
    lineCoords.push(positions[i].x, positions[i].y, positions[i].z, positions[i + 1].x, positions[i + 1].y, positions[i + 1].z);
  }}
  const lGeo = new THREE.BufferGeometry();
  lGeo.setAttribute("position", new THREE.Float32BufferAttribute(lineCoords, 3));
  group.add(new THREE.LineSegments(lGeo, new THREE.LineBasicMaterial({{ color: 0x00d9ff, transparent: true, opacity: 0.55 }})));

  const packets = [];
  const pktGeo = new THREE.SphereGeometry(0.09, 10, 10);
  for (let i = 0; i < positions.length - 1; i++) {{
    const m = new THREE.Mesh(pktGeo, new THREE.MeshBasicMaterial({{ color: 0x00d9ff }}));
    group.add(m);
    packets.push({{ m, a: positions[i], b: positions[i + 1], t: i * 0.22 }});
  }}

  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  renderer.domElement.addEventListener("pointerdown", e => {{
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(meshes, false);
    if (hits.length > 0) renderPanel(hits[0].object.userData.idx);
  }});

  const clock = new THREE.Clock();
  let rafId = 0;
  function animate() {{
    rafId = requestAnimationFrame(animate);
    const t = clock.getElapsedTime();
    const targetCamX = positions[active].x * 0.42;
    camera.position.x += (targetCamX - camera.position.x) * 0.08;
    camera.lookAt(positions[active].x * 0.28, 0.7, 0);

    meshes.forEach((m, i) => {{
      m.rotation.y = t * (i === active ? 1.1 : 0.45);
      const s = i === active ? 1.28 : 0.92;
      m.scale.lerp(new THREE.Vector3(s, s, s), 0.12);
    }});
    packets.forEach(p => {{
      p.t = (p.t + 0.012) % 1;
      p.m.position.lerpVectors(p.a, p.b, p.t);
    }});
    renderer.render(scene, camera);
  }}
  animate();

  window.addEventListener("pagehide", () => {{ cancelAnimationFrame(rafId); renderer.dispose(); }});
}})();
</script>
</body>
</html>"""


def render_embedding_landscape_3d(
    points: list[dict[str, Any]],
    centroids: list[dict[str, Any]],
    projection_method: str = "PCA",
    point_size: float = 0.11,
    camera_preset: str = "Isometric",
    perf_preset: str = "Balanced",
    perf_overrides: Optional[dict[str, Any]] = None,
    height_px: int = 640,
) -> str:
    """Render a GPU-accelerated Three.js BufferGeometry + Points 3D Semantic Embedding Landscape.

    Supports up to 12,034 chunks via progressive drawRange batching, adaptive DPR safeguards,
    cluster centroid labels, raycast inspection, live FPS monitoring, and GPU buffer disposal.
    """
    ov = perf_overrides or {}
    base_cfg = dict(PERF_PRESETS.get(perf_preset, PERF_PRESETS["Balanced"]))
    anim_ok = not bool(ov.get("reduced_motion", False))
    anim_speed = float(ov.get("animation_speed", 1.0))
    gpu_pref = str(ov.get("gpu_preference", "high-performance"))

    # Compact columnar payload for minimal JSON overhead even at 12,034 points
    xs = [round(float(p["x"]), 4) for p in points]
    ys = [round(float(p["y"]), 4) for p in points]
    zs = [round(float(p["z"]), 4) for p in points]
    cols = [str(p["color"]) for p in points]
    seeds = [1 if p.get("is_seed") else 0 for p in points]
    meta = [
        [str(p["chunk_id"]), str(p["article_id"]), str(p["cluster"]), str(p["title"])[:64], str(p["snippet"])[:180]]
        for p in points
    ]

    payload_json = json.dumps(
        {
            "xs": xs,
            "ys": ys,
            "zs": zs,
            "cols": cols,
            "seeds": seeds,
            "meta": meta,
            "centroids": centroids,
            "method": projection_method,
            "pointSize": float(point_size),
            "camPreset": camera_preset,
            "cfg": {**base_cfg, "animate": anim_ok, "speed": anim_speed, "gpu": gpu_pref, "preset": perf_preset},
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: {height_px}px; overflow: hidden;
    background: #050810; color: #F8FAFC;
    font-family: "IBM Plex Mono", Consolas, monospace;
    user-select: none; -webkit-user-select: none; overscroll-behavior: none;
  }}
  #wrap {{
    position: relative; width: 100%; height: 100%;
    border-radius: 18px; border: 1px solid rgba(0, 217, 255, 0.24);
    overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #0e182e 0%, #050810 80%);
  }}
  canvas {{ display: block; width: 100% !important; height: 100% !important; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  #hudTop {{
    position: absolute; left: 12px; top: 12px; right: 12px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    z-index: 14; pointer-events: none;
  }}
  .ctrl {{ display: flex; flex-wrap: wrap; gap: 6px; pointer-events: auto; }}
  .ctrl button {{
    padding: 5px 10px; border-radius: 999px;
    border: 1px solid rgba(0, 217, 255, 0.28); background: rgba(11, 17, 32, 0.84);
    color: #E2E8F0; font: 600 10.5px/1 "IBM Plex Mono", monospace; cursor: pointer;
    backdrop-filter: blur(8px);
  }}
  .ctrl button.active {{ border-color: #00D9FF; color: #00D9FF; }}
  #fpsBadge {{
    padding: 5px 11px; border-radius: 999px;
    background: rgba(11, 17, 32, 0.82); border: 1px solid rgba(16, 185, 129, 0.38);
    color: #10B981; font-size: 10px;
  }}
  #card {{
    position: absolute; left: 14px; bottom: 14px; max-width: 380px; display: none;
    padding: 12px 14px; border-radius: 14px;
    background: rgba(11, 17, 32, 0.94); border: 1px solid rgba(0, 217, 255, 0.45);
    backdrop-filter: blur(12px); z-index: 18; font-size: 11px; line-height: 1.45;
  }}
  #card .meta {{ color: #00D9FF; font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.07em; }}
  #card .ttl {{ font-size: 12.5px; font-weight: 700; color: #F8FAFC; margin: 3px 0 5px; }}
  #card .snip {{ color: #94A3B8; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 11.5px; }}
  #hint {{
    position: absolute; right: 14px; bottom: 14px;
    padding: 5px 11px; border-radius: 999px;
    background: rgba(11, 17, 32, 0.8); border: 1px solid rgba(148, 163, 184, 0.22);
    color: #94A3B8; font-size: 10px; z-index: 12;
  }}
</style>
</head>
<body>
<div id="wrap">
  <div id="hudTop">
    <div class="ctrl">
      <button id="btnLabels" class="active">Cluster Labels: ON</button>
      <button id="btnSpin" class="active">Orbit: ON</button>
      <button id="btnReset">Reset</button>
      <button id="btnSnap">PNG</button>
      <button id="btnFs">Fullscreen</button>
    </div>
    <div id="fpsBadge">GPU POINTS · Loading...</div>
  </div>
  <div id="card"></div>
  <div id="hint">Click any point to inspect · Drag to orbit · Scroll/Pinch zoom</div>
</div>

{get_vendor_script_tag("three")}
<script>
(function() {{
  const D = {payload_json};
  const CFG = D.cfg;
  const wrap = document.getElementById("wrap");
  const fpsEl = document.getElementById("fpsBadge");
  const cardEl = document.getElementById("card");
  const W = wrap.clientWidth || 920, H = wrap.clientHeight || {height_px};
  const N = D.xs.length;

  if (typeof THREE === "undefined" || N === 0) {{
    wrap.innerHTML += '<div style="position:absolute;inset:0;display:grid;place-items:center;color:#94A3B8;">WebGL 3D Embedding Landscape unavailable.</div>';
    return;
  }}

  let renderer;
  try {{
    renderer = new THREE.WebGLRenderer({{ antialias: N <= 5000, alpha: true, preserveDrawingBuffer: true, powerPreference: CFG.gpu || "high-performance" }});
  }} catch (e) {{
    wrap.innerHTML += '<div style="position:absolute;inset:0;display:grid;place-items:center;color:#94A3B8;">WebGL context unavailable on this device.</div>';
    return;
  }}
  let activeDpr = Math.min(window.devicePixelRatio || 1, CFG.max_dpr);
  renderer.setPixelRatio(activeDpr);
  renderer.setSize(W, H);
  wrap.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x050810, 0.025);
  const camera = new THREE.PerspectiveCamera(48, W / H, 0.05, 160);

  const root = new THREE.Group();
  scene.add(root);

  // Subtle 3D reference axes grid
  const gridHelper = new THREE.GridHelper(12, 16, 0x1e3a5f, 0x0f172a);
  gridHelper.position.y = -4.2;
  root.add(gridHelper);

  // Normalize coordinates into [-4.2, 4.2] cube for consistent framing
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < N; i++) {{
    if (D.xs[i] < minX) minX = D.xs[i]; if (D.xs[i] > maxX) maxX = D.xs[i];
    if (D.ys[i] < minY) minY = D.ys[i]; if (D.ys[i] > maxY) maxY = D.ys[i];
    if (D.zs[i] < minZ) minZ = D.zs[i]; if (D.zs[i] > maxZ) maxZ = D.zs[i];
  }}
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-4);
  const scaleNorm = 8.4 / span;

  const positions = new Float32Array(N * 3);
  const colors = new Float32Array(N * 3);
  const cObj = new THREE.Color();
  const seedCoords = [];

  for (let i = 0; i < N; i++) {{
    const x = (D.xs[i] - cx) * scaleNorm;
    const y = (D.ys[i] - cy) * scaleNorm;
    const z = (D.zs[i] - cz) * scaleNorm;
    positions[i * 3] = x; positions[i * 3 + 1] = y; positions[i * 3 + 2] = z;
    cObj.set(D.cols[i]);
    colors[i * 3] = cObj.r; colors[i * 3 + 1] = cObj.g; colors[i * 3 + 2] = cObj.b;
    if (D.seeds[i]) seedCoords.push(new THREE.Vector3(x, y, z));
  }}

  // Soft circular GPU point texture
  const ptCanvas = document.createElement("canvas");
  ptCanvas.width = 64; ptCanvas.height = 64;
  const pctx = ptCanvas.getContext("2d");
  const grad = pctx.createRadialGradient(32, 32, 4, 32, 32, 30);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.55, "rgba(255,255,255,0.85)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  pctx.fillStyle = grad; pctx.fillRect(0, 0, 64, 64);
  const ptTex = new THREE.CanvasTexture(ptCanvas);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  // Progressive drawRange loading so large 5K-12K datasets stream smoothly onto GPU
  let drawnCount = Math.min(N, 600);
  geo.setDrawRange(0, drawnCount);

  const mat = new THREE.PointsMaterial({{
    size: D.pointSize,
    map: ptTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.92,
    alphaTest: 0.08,
    depthWrite: false
  }});
  const cloud = new THREE.Points(geo, mat);
  root.add(cloud);

  // Highlight last-query retrieved seeds as bright glowing octahedra
  if (seedCoords.length > 0) {{
    const sGeo = new THREE.OctahedronGeometry(0.18, 0);
    const sMat = new THREE.MeshBasicMaterial({{ color: 0x00d9ff }});
    const seedInst = new THREE.InstancedMesh(sGeo, sMat, seedCoords.length);
    const dm = new THREE.Object3D();
    seedCoords.forEach((v, i) => {{ dm.position.copy(v); dm.updateMatrix(); seedInst.setMatrixAt(i, dm.matrix); }});
    seedInst.instanceMatrix.needsUpdate = true;
    root.add(seedInst);
  }}

  // Intelligent cluster centroid labels
  const labelSprites = [];
  D.centroids.forEach(ct => {{
    const c = document.createElement("canvas");
    const ctx = c.getContext("2d");
    ctx.font = '600 20px "IBM Plex Mono", sans-serif';
    const txt = `${{ct.label}} (${{ct.count}})`;
    const tw = Math.ceil(ctx.measureText(txt).width);
    c.width = tw + 26; c.height = 36;
    ctx.font = '600 20px "IBM Plex Mono", sans-serif';
    ctx.fillStyle = "rgba(5, 8, 16, 0.86)";
    ctx.strokeStyle = ct.color; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.roundRect(2, 2, c.width - 4, c.height - 4, 18); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#F8FAFC"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(txt, c.width / 2, c.height / 2 + 1);
    const tex = new THREE.CanvasTexture(c);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest: false }}));
    sp.scale.set(c.width * 0.011, c.height * 0.011, 1);
    sp.position.set((ct.x - cx) * scaleNorm, (ct.y - cy) * scaleNorm + 0.55, (ct.z - cz) * scaleNorm);
    root.add(sp);
    labelSprites.push(sp);
  }});

  // Camera perspective presets
  let targetRotY = 0.45, targetRotX = 0.35, targetZ = 12.2;
  if (D.camPreset === "Top-Down") {{ targetRotY = 0; targetRotX = 1.42; }}
  else if (D.camPreset === "Side Profile") {{ targetRotY = 1.57; targetRotX = 0.06; }}
  camera.position.set(0, 0.4, targetZ);

  let dragging = false, lx = 0, ly = 0, downX = 0, downY = 0, pinchDist = 0;
  let showLabels = true, autoSpin = CFG.animate;
  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = Math.max(0.16, D.pointSize * 1.4);
  const mouse = new THREE.Vector2(-99, -99);

  document.getElementById("btnLabels").addEventListener("click", e => {{
    showLabels = !showLabels;
    e.target.textContent = showLabels ? "Cluster Labels: ON" : "Cluster Labels: OFF";
    e.target.classList.toggle("active", showLabels);
    labelSprites.forEach(s => s.visible = showLabels);
  }});
  document.getElementById("btnSpin").addEventListener("click", e => {{
    autoSpin = !autoSpin;
    e.target.textContent = autoSpin ? "Orbit: ON" : "Orbit: OFF";
    e.target.classList.toggle("active", autoSpin);
  }});
  document.getElementById("btnReset").addEventListener("click", () => {{
    targetRotY = 0.45; targetRotX = 0.35; targetZ = 12.2; cardEl.style.display = "none";
  }});
  document.getElementById("btnSnap").addEventListener("click", () => {{
    renderer.render(scene, camera);
    const a = document.createElement("a"); a.download = "pubgraph3d_embeddings.png"; a.href = renderer.domElement.toDataURL("image/png"); a.click();
  }});
  document.getElementById("btnFs").addEventListener("click", () => {{
    if (!document.fullscreenElement) wrap.requestFullscreen?.(); else document.exitFullscreen?.();
  }});

  renderer.domElement.addEventListener("pointerdown", e => {{ dragging = true; lx = downX = e.clientX; ly = downY = e.clientY; }});
  window.addEventListener("pointerup", e => {{
    if (dragging && Math.hypot(e.clientX - downX, e.clientY - downY) < 5) {{
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObject(cloud, false);
      if (hits.length > 0 && hits[0].index !== undefined) {{
        const m = D.meta[hits[0].index];
        cardEl.innerHTML = `<div class="meta">${{m[2]}} · Article ${{m[1]}} · ${{m[0]}}</div><div class="ttl">${{m[3]}}</div><div class="snip">${{m[4]}}...</div>`;
        cardEl.style.display = "block";
      }}
    }}
    dragging = false;
  }});
  window.addEventListener("pointermove", e => {{
    if (!dragging) return;
    targetRotY += (e.clientX - lx) * 0.0065;
    targetRotX = Math.max(-1.45, Math.min(1.45, targetRotX + (e.clientY - ly) * 0.0065));
    lx = e.clientX; ly = e.clientY;
  }});
  renderer.domElement.addEventListener("wheel", e => {{
    e.preventDefault(); targetZ = Math.max(4.5, Math.min(28, targetZ + e.deltaY * 0.008));
  }}, {{ passive: false }});
  renderer.domElement.addEventListener("touchstart", e => {{
    if (e.touches.length === 2) pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
  }}, {{ passive: true }});
  renderer.domElement.addEventListener("touchmove", e => {{
    if (e.touches.length === 2 && pinchDist > 0) {{
      e.preventDefault();
      const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
      targetZ = Math.max(4.5, Math.min(28, targetZ - (d - pinchDist) * 0.025));
      pinchDist = d;
    }}
  }}, {{ passive: false }});

  let frames = 0, lastT = performance.now(), lowFpsStreak = 0, rafId = 0;
  function animate() {{
    rafId = requestAnimationFrame(animate);
    frames++;
    if (drawnCount < N) {{
      drawnCount = Math.min(N, drawnCount + Math.max(400, Math.ceil(N / 12)));
      geo.setDrawRange(0, drawnCount);
    }}
    const now = performance.now();
    if (now - lastT >= 750) {{
      const fps = Math.round((frames * 1000) / (now - lastT));
      // Automatic performance safeguard: step down DPR if FPS drops below 24
      if (fps < 24 && activeDpr > 1.0) {{
        lowFpsStreak++;
        if (lowFpsStreak >= 2) {{ activeDpr = 1.0; renderer.setPixelRatio(1.0); }}
      }}
      fpsEl.textContent = `${{D.method}} GPU · ${{drawnCount.toLocaleString()}}/${{N.toLocaleString()}} pts · ${{fps}} FPS`;
      frames = 0; lastT = now;
    }}
    if (!dragging && autoSpin) targetRotY += 0.002 * (CFG.speed || 1.0);
    root.rotation.y += (targetRotY - root.rotation.y) * 0.12;
    root.rotation.x += (targetRotX - root.rotation.x) * 0.12;
    camera.position.z += (targetZ - camera.position.z) * 0.1;
    renderer.render(scene, camera);
  }}
  animate();

  window.addEventListener("pagehide", () => {{
    cancelAnimationFrame(rafId);
    geo.dispose(); mat.dispose(); ptTex.dispose();
    renderer.dispose();
  }});
}})();
</script>
</body>
</html>"""
