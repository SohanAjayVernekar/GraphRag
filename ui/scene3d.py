"""Interactive 3D WebGL (Three.js + Canvas3D fallback) components for GraphRAG."""

from __future__ import annotations

import json
from typing import Any


def render_hero_3d_model(height_px: int = 470) -> str:
    """Return a self-contained HTML/JS 3D interactive biomedical knowledge-graph model."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: transparent;
    font-family: "IBM Plex Mono", "Cascadia Mono", Consolas, monospace;
    color: #f5f3fa;
    user-select: none;
    -webkit-user-select: none;
    -webkit-touch-callout: none;
    overscroll-behavior: none;
  }}
  #stage {{
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 22px;
    overflow: hidden;
    background:
      radial-gradient(circle at 50% 48%, rgba(198, 178, 255, 0.16), rgba(217, 247, 151, 0.05) 38%, rgba(16, 15, 21, 0.0) 72%);
  }}
  #stage::before {{
    content: "";
    position: absolute;
    inset: 0;
    background-image: radial-gradient(rgba(190, 173, 220, 0.28) 1px, transparent 1px);
    background-size: 20px 20px;
    mask-image: radial-gradient(ellipse at center, black 18%, transparent 74%);
    pointer-events: none;
    z-index: 1;
  }}
  canvas {{
    position: relative;
    display: block;
    width: 100% !important;
    height: 100% !important;
    cursor: grab;
    touch-action: none;
    z-index: 2;
  }}
  canvas:active {{ cursor: grabbing; }}

  /* Floating HUD chips around the 3D model */
  .hud-chip {{
    position: absolute;
    z-index: 5;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(18, 16, 26, 0.64);
    border: 1px solid rgba(203, 186, 255, 0.22);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    font-size: 11px;
    letter-spacing: 0.06em;
    color: #e9e4f5;
    box-shadow: 0 12px 28px -10px rgba(0, 0, 0, 0.65);
    pointer-events: none;
  }}
  .hud-chip .dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    box-shadow: 0 0 10px currentColor;
    animation: pulse-dot 2.2s ease-in-out infinite;
  }}
  .chip-live {{ top: 20px; right: 20px; }}
  .chip-hint {{ bottom: 18px; left: 50%; transform: translateX(-50%); color: #b9b3c8; }}

  @keyframes pulse-dot {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.45; transform: scale(1.35); }}
  }}
</style>
</head>
<body>
<div id="stage">
  <div class="hud-chip chip-live"><span class="dot" style="color:#D9F797;background:#D9F797"></span>LIVE 3D GRAPH</div>
  <div class="hud-chip chip-hint">Drag to orbit · Scroll to zoom</div>
</div>

<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
(function() {{
  const container = document.getElementById("stage");
  const W = container.clientWidth || 540;
  const H = container.clientHeight || {height_px};

  function runCanvasFallback() {{
    const canvas = document.createElement("canvas");
    canvas.width = W * devicePixelRatio;
    canvas.height = H * devicePixelRatio;
    container.appendChild(canvas);
    const ctx = canvas.getContext("2d");
    ctx.scale(devicePixelRatio, devicePixelRatio);

    const palette = ["#C6B2FF", "#D9F797", "#89D8C7", "#FFA8AC", "#EFCA85"];
    const nodes = [];
    for (let i = 0; i < 64; i++) {{
      const phi = Math.acos(1 - 2 * (i + 0.5) / 64);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const r = 115 + (i % 4) * 18;
      nodes.push({{
        x: r * Math.sin(phi) * Math.cos(theta),
        y: r * Math.cos(phi),
        z: r * Math.sin(phi) * Math.sin(theta),
        color: palette[i % palette.length],
        size: 3 + (i % 4) * 1.4
      }});
    }}
    let rotY = 0, rotX = 0.25, dragging = false, lx = 0, ly = 0;
    canvas.addEventListener("pointerdown", e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
    window.addEventListener("pointerup", () => dragging = false);
    window.addEventListener("pointermove", e => {{
      if (!dragging) return;
      rotY += (e.clientX - lx) * 0.008;
      rotX += (e.clientY - ly) * 0.008;
      lx = e.clientX; ly = e.clientY;
    }});
    function tick(t) {{
      ctx.clearRect(0, 0, W, H);
      if (!dragging) rotY += 0.0045;
      const cy = Math.cos(rotY), sy = Math.sin(rotY);
      const cx = Math.cos(rotX), sx = Math.sin(rotX);
      const proj = nodes.map(n => {{
        const x1 = n.x * cy - n.z * sy;
        const z1 = n.x * sy + n.z * cy;
        const y2 = n.y * cx - z1 * sx;
        const z2 = n.y * sx + z1 * cx;
        const scale = 380 / (380 + z2);
        return {{ sx: W/2 + x1 * scale, sy: H/2 + y2 * scale, z: z2, scale, color: n.color, size: n.size }};
      }});
      ctx.lineWidth = 0.8;
      for (let i = 0; i < proj.length; i++) {{
        for (let j = i + 1; j < proj.length; j++) {{
          const dx = proj[i].sx - proj[j].sx, dy = proj[i].sy - proj[j].sy;
          if (dx*dx + dy*dy < 3400) {{
            ctx.strokeStyle = "rgba(198,178,255,0.16)";
            ctx.beginPath(); ctx.moveTo(proj[i].sx, proj[i].sy); ctx.lineTo(proj[j].sx, proj[j].sy); ctx.stroke();
          }}
        }}
      }}
      proj.sort((a,b) => b.z - a.z).forEach(p => {{
        ctx.beginPath();
        ctx.fillStyle = p.color;
        ctx.shadowColor = p.color;
        ctx.shadowBlur = 12;
        ctx.arc(p.sx, p.sy, p.size * p.scale, 0, Math.PI * 2);
        ctx.fill();
      }});
      ctx.shadowBlur = 0;
      requestAnimationFrame(tick);
    }}
    requestAnimationFrame(tick);
  }}

  if (typeof THREE === "undefined") {{
    runCanvasFallback();
    return;
  }}

  let renderer;
  try {{
    renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
  }} catch (e) {{
    runCanvasFallback();
    return;
  }}

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  renderer.setClearColor(0x000000, 0);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(44, W / H, 0.1, 100);
  camera.position.set(0, 0.25, 7.2);

  // Lights
  scene.add(new THREE.AmbientLight(0xd8ccf5, 0.75));
  const keyLight = new THREE.PointLight(0xcbbaff, 3.2, 24);
  keyLight.position.set(5, 6, 7);
  scene.add(keyLight);
  const rimLight = new THREE.PointLight(0xd9f797, 2.6, 22);
  rimLight.position.set(-6, -4, 5);
  scene.add(rimLight);
  const mintLight = new THREE.PointLight(0x89d8c7, 1.8, 20);
  mintLight.position.set(0, 5, -6);
  scene.add(mintLight);

  const root = new THREE.Group();
  scene.add(root);

  // Inner glowing wireframe icosahedron core
  const coreGeo = new THREE.IcosahedronGeometry(1.18, 1);
  const coreMat = new THREE.MeshPhysicalMaterial({{
    color: 0x3b2d58,
    emissive: 0x6b4cb8,
    emissiveIntensity: 0.45,
    roughness: 0.22,
    metalness: 0.35,
    transparent: true,
    opacity: 0.62,
    flatShading: true
  }});
  const coreMesh = new THREE.Mesh(coreGeo, coreMat);
  root.add(coreMesh);

  const coreWire = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(1.24, 1)),
    new THREE.LineBasicMaterial({{ color: 0xcbbaff, transparent: true, opacity: 0.42 }})
  );
  root.add(coreWire);

  // Orbital rings
  const ringColors = [0xcbbaff, 0xd9f797, 0x89d8c7];
  const rings = [];
  ringColors.forEach((col, idx) => {{
    const torus = new THREE.Mesh(
      new THREE.TorusGeometry(2.55 + idx * 0.42, 0.011, 12, 120),
      new THREE.MeshBasicMaterial({{ color: col, transparent: true, opacity: 0.32 - idx * 0.06 }})
    );
    torus.rotation.x = Math.PI * (0.28 + idx * 0.24);
    torus.rotation.y = Math.PI * (idx * 0.33);
    root.add(torus);
    rings.push(torus);
  }});

  // Knowledge Graph 3D Nodes arranged on concentric shells
  const nodePalette = [0xc6b2ff, 0xd9f797, 0x89d8c7, 0xffa8ac, 0xefca85];
  const nodeData = [];
  const nodeMeshes = [];
  const sphereGeo = new THREE.SphereGeometry(1, 18, 18);
  const octaGeo = new THREE.OctahedronGeometry(1, 0);

  const totalNodes = 56;
  for (let i = 0; i < totalNodes; i++) {{
    const phi = Math.acos(1 - 2 * (i + 0.5) / totalNodes);
    const theta = Math.PI * (1 + Math.sqrt(5)) * i;
    const shell = i < 16 ? 1.85 : (i < 38 ? 2.55 : 3.25);
    const jitter = (Math.sin(i * 12.9898) * 0.22);
    const r = shell + jitter;
    const pos = new THREE.Vector3(
      r * Math.sin(phi) * Math.cos(theta),
      r * Math.cos(phi),
      r * Math.sin(phi) * Math.sin(theta)
    );
    const col = nodePalette[i % nodePalette.length];
    const size = i < 16 ? 0.115 : (i < 38 ? 0.088 : 0.068);
    const mat = new THREE.MeshStandardMaterial({{
      color: col,
      emissive: col,
      emissiveIntensity: 0.65,
      roughness: 0.25,
      metalness: 0.2
    }});
    const mesh = new THREE.Mesh(i % 3 === 0 ? octaGeo : sphereGeo, mat);
    mesh.position.copy(pos);
    mesh.scale.setScalar(size);
    root.add(mesh);
    nodeMeshes.push(mesh);
    nodeData.push({{ basePos: pos.clone(), phase: i * 0.47, speed: 0.8 + (i % 5) * 0.22, size, col }});
  }}

  // Connect nearby nodes with synaptic graph edges
  const edgePositions = [];
  const edgePairs = [];
  for (let i = 0; i < totalNodes; i++) {{
    for (let j = i + 1; j < totalNodes; j++) {{
      const d = nodeData[i].basePos.distanceTo(nodeData[j].basePos);
      if (d < 1.58) {{
        edgePositions.push(
          nodeData[i].basePos.x, nodeData[i].basePos.y, nodeData[i].basePos.z,
          nodeData[j].basePos.x, nodeData[j].basePos.y, nodeData[j].basePos.z
        );
        edgePairs.push([i, j]);
      }}
    }}
  }}
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute("position", new THREE.Float32BufferAttribute(edgePositions, 3));
  const edgeLines = new THREE.LineSegments(
    edgeGeo,
    new THREE.LineBasicMaterial({{ color: 0x9f8ec4, transparent: true, opacity: 0.28 }})
  );
  root.add(edgeLines);

  // Travelling signal pulses along edges
  const pulseCount = Math.min(24, edgePairs.length);
  const pulses = [];
  const pulseGeo = new THREE.SphereGeometry(0.036, 10, 10);
  for (let k = 0; k < pulseCount; k++) {{
    const pMat = new THREE.MeshBasicMaterial({{ color: k % 2 === 0 ? 0xd9f797 : 0xc6b2ff }});
    const pMesh = new THREE.Mesh(pulseGeo, pMat);
    root.add(pMesh);
    pulses.push({{
      mesh: pMesh,
      pair: edgePairs[Math.floor((k / pulseCount) * edgePairs.length)],
      t: Math.random(),
      speed: 0.28 + Math.random() * 0.42
    }});
  }}

  // Ambient floating stardust particles
  const starCount = 140;
  const starPos = new Float32Array(starCount * 3);
  for (let i = 0; i < starCount; i++) {{
    starPos[i * 3] = (Math.random() - 0.5) * 11;
    starPos[i * 3 + 1] = (Math.random() - 0.5) * 8;
    starPos[i * 3 + 2] = (Math.random() - 0.5) * 9;
  }}
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
  const stars = new THREE.Points(
    starGeo,
    new THREE.PointsMaterial({{ color: 0xcbbaff, size: 0.04, transparent: true, opacity: 0.55 }})
  );
  scene.add(stars);

  // Interactive orbit + scroll zoom + hover parallax
  let isDragging = false;
  let prevX = 0, prevY = 0;
  let targetRotY = 0, targetRotX = 0.22;
  let velY = 0.0038, velX = 0;
  let targetZ = 7.2;

  renderer.domElement.addEventListener("pointerdown", e => {{
    isDragging = true;
    prevX = e.clientX;
    prevY = e.clientY;
  }});
  window.addEventListener("pointerup", () => {{ isDragging = false; }});
  window.addEventListener("pointermove", e => {{
    if (isDragging) {{
      const dx = e.clientX - prevX;
      const dy = e.clientY - prevY;
      velY = dx * 0.0045;
      velX = dy * 0.0045;
      targetRotY += velY;
      targetRotX = Math.max(-1.2, Math.min(1.2, targetRotX + velX));
      prevX = e.clientX;
      prevY = e.clientY;
    }}
  }});
  renderer.domElement.addEventListener("wheel", e => {{
    e.preventDefault();
    targetZ = Math.max(5.0, Math.min(12.5, targetZ + e.deltaY * 0.004));
  }}, {{ passive: false }});

  // Two-finger pinch-to-zoom for iOS Safari / Android touch screens
  let pinchStartDist = 0;
  renderer.domElement.addEventListener("touchstart", e => {{
    if (e.touches.length === 2) {{
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      pinchStartDist = Math.hypot(dx, dy);
    }}
  }}, {{ passive: true }});
  renderer.domElement.addEventListener("touchmove", e => {{
    if (e.touches.length === 2 && pinchStartDist > 0) {{
      e.preventDefault();
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      const dist = Math.hypot(dx, dy);
      targetZ = Math.max(5.0, Math.min(12.5, targetZ - (dist - pinchStartDist) * 0.015));
      pinchStartDist = dist;
    }}
  }}, {{ passive: false }});

  window.addEventListener("resize", () => {{
    const w = container.clientWidth || W;
    const h = container.clientHeight || H;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }});

  const clock = new THREE.Clock();
  function animate() {{
    requestAnimationFrame(animate);
    const t = clock.getElapsedTime();

    if (!isDragging) {{
      velY = velY * 0.94 + 0.0036 * 0.06;
      velX *= 0.92;
      targetRotY += velY;
      targetRotX = targetRotX * 0.992 + (0.22 + Math.sin(t * 0.45) * 0.08) * 0.008;
    }}

    root.rotation.y += (targetRotY - root.rotation.y) * 0.14;
    root.rotation.x += (targetRotX - root.rotation.x) * 0.14;
    root.position.y = Math.sin(t * 1.15) * 0.18;
    camera.position.z += (targetZ - camera.position.z) * 0.1;

    coreMesh.rotation.y = -t * 0.35;
    coreMesh.rotation.x = t * 0.22;
    coreWire.rotation.y = t * 0.2;
    const corePulse = 1 + Math.sin(t * 2.1) * 0.045;
    coreMesh.scale.setScalar(corePulse);

    rings.forEach((ring, i) => {{
      ring.rotation.z += 0.0025 * (i % 2 === 0 ? 1 : -1);
      ring.rotation.x += 0.0012 * (i + 1) * 0.5;
    }});

    // Gentle breathing float on each node
    for (let i = 0; i < totalNodes; i++) {{
      const d = nodeData[i];
      const scalePulse = d.size * (1 + Math.sin(t * d.speed + d.phase) * 0.14);
      nodeMeshes[i].scale.setScalar(scalePulse);
      nodeMeshes[i].rotation.y = t * 0.9 + d.phase;
    }}

    // Move synaptic pulses along edges
    for (let k = 0; k < pulses.length; k++) {{
      const p = pulses[k];
      p.t = (p.t + 0.008 * p.speed) % 1;
      const a = nodeData[p.pair[0]].basePos;
      const b = nodeData[p.pair[1]].basePos;
      p.mesh.position.lerpVectors(a, b, p.t);
    }}

    stars.rotation.y = t * 0.03;
    stars.position.y = Math.sin(t * 0.6) * 0.15;

    renderer.render(scene, camera);
  }}
  animate();
}})();
</script>
</body>
</html>"""


def render_subgraph_3d(
    subgraph: dict[str, Any],
    entity_colors: dict[str, str],
    height_px: int = 540,
) -> str:
    """Render an interactive 3D Three.js force-layout view of a Neo4j subgraph."""
    nodes_payload = []
    for n in subgraph.get("nodes", []):
        group = n.get("group", "Entity")
        if group == "Article":
            color, radius = "#C6B2FF", 0.34
        elif group == "Chunk":
            color, radius = "#D9F797", 0.26
        else:
            etype = n.get("entity_type", "Biomedical Concept")
            color = entity_colors.get(etype, "#B5B0C3")
            radius = 0.20
        nodes_payload.append(
            {
                "id": str(n["id"]),
                "label": str(n.get("label", n["id"]))[:42],
                "title": str(n.get("title", n.get("label", ""))),
                "group": group,
                "entity_type": n.get("entity_type", group),
                "color": color,
                "radius": radius,
            }
        )

    edges_payload = [
        {
            "source": str(e["source"]),
            "target": str(e["target"]),
            "label": str(e.get("label", "")),
        }
        for e in subgraph.get("edges", [])
    ]

    data_json = json.dumps({"nodes": nodes_payload, "edges": edges_payload})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: #17151E;
    font-family: "IBM Plex Mono", "Cascadia Mono", Consolas, monospace;
    color: #f5f3fa;
    user-select: none;
    -webkit-user-select: none;
    -webkit-touch-callout: none;
    overscroll-behavior: none;
  }}
  #wrap {{
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 20px;
    border: 1px solid rgba(203, 186, 255, 0.22);
    overflow: hidden;
    background: radial-gradient(circle at 50% 48%, #272038 0%, #17151e 74%);
  }}
  canvas {{ display: block; width: 100% !important; height: 100% !important; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  #tooltip {{
    position: absolute;
    pointer-events: none;
    display: none;
    max-width: 310px;
    padding: 10px 13px;
    border-radius: 12px;
    background: rgba(20, 18, 28, 0.92);
    border: 1px solid rgba(203, 186, 255, 0.45);
    backdrop-filter: blur(8px);
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.6);
    font-size: 12px;
    line-height: 1.45;
    z-index: 20;
  }}
  #tooltip .tt-tag {{
    display: inline-block;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #D9F797;
    margin-bottom: 4px;
  }}
  #tooltip .tt-title {{ color: #f5f3fa; font-weight: 600; word-break: break-word; }}
  #legend {{
    position: absolute;
    left: 14px;
    bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    padding: 7px 12px;
    border-radius: 999px;
    background: rgba(20, 18, 28, 0.78);
    border: 1px solid rgba(203, 186, 255, 0.22);
    font-size: 11px;
    color: #cfc9de;
    z-index: 10;
  }}
  #legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  #legend i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
  #controls {{
    position: absolute;
    left: 14px;
    top: 14px;
    display: flex;
    gap: 6px;
    z-index: 12;
  }}
  #controls button {{
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid rgba(203, 186, 255, 0.28);
    background: rgba(20, 18, 28, 0.82);
    color: #e9e4f5;
    font: 600 10.5px/1 "IBM Plex Mono", Consolas, monospace;
    cursor: pointer;
    backdrop-filter: blur(8px);
  }}
  #controls button.active {{
    border-color: rgba(217, 247, 151, 0.55);
    color: #D9F797;
  }}
  #hint {{
    position: absolute;
    right: 14px;
    top: 14px;
    padding: 6px 11px;
    border-radius: 999px;
    background: rgba(20, 18, 28, 0.75);
    border: 1px solid rgba(203, 186, 255, 0.22);
    font-size: 10.5px;
    color: #b9b3c8;
    z-index: 10;
  }}
</style>
</head>
<body>
<div id="wrap">
  <div id="controls">
    <button id="btnLabels" class="active">Labels: ON</button>
    <button id="btnSpin" class="active">Orbit: ON</button>
    <button id="btnReset">Reset</button>
  </div>
  <div id="hint">Drag to orbit · Scroll/Pinch zoom · Tap/Hover nodes</div>
  <div id="legend">
    <span><i style="background:#C6B2FF"></i>Article</span>
    <span><i style="background:#D9F797"></i>Chunk</span>
    <span><i style="background:#BDA6FA"></i>Gene/Protein</span>
    <span><i style="background:#FFA8AC"></i>Disease</span>
    <span><i style="background:#89D8C7"></i>Drug</span>
    <span><i style="background:#C8E98D"></i>Cell/Anatomy</span>
  </div>
  <div id="tooltip"></div>
</div>

<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
(function() {{
  const DATA = {data_json};
  const wrap = document.getElementById("wrap");
  const tooltip = document.getElementById("tooltip");
  const W = wrap.clientWidth || 900;
  const H = wrap.clientHeight || {height_px};

  if (typeof THREE === "undefined" || !DATA.nodes.length) {{
    wrap.innerHTML += '<div style="position:absolute;inset:0;display:grid;place-items:center;color:#b9b3c8;">3D WebGL unavailable. Switch to 2D PyVis view.</div>';
    return;
  }}

  const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  wrap.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(48, W / H, 0.1, 200);
  camera.position.set(0, 1.5, 13.5);

  scene.add(new THREE.AmbientLight(0xdad0f5, 0.85));
  const l1 = new THREE.PointLight(0xcbbaff, 3.0, 40);
  l1.position.set(8, 10, 10);
  scene.add(l1);
  const l2 = new THREE.PointLight(0xd9f797, 2.2, 36);
  l2.position.set(-9, -6, 8);
  scene.add(l2);

  const root = new THREE.Group();
  scene.add(root);

  // Deterministic 3D Fibonacci + group-radius initial layout, then quick force relaxation
  const nodes = DATA.nodes.map((n, i) => {{
    const phi = Math.acos(1 - 2 * (i + 0.5) / Math.max(DATA.nodes.length, 1));
    const theta = Math.PI * (1 + Math.sqrt(5)) * i;
    const baseR = n.group === "Article" ? 2.2 : (n.group === "Chunk" ? 3.8 : 5.4);
    return {{
      ...n,
      pos: new THREE.Vector3(
        baseR * Math.sin(phi) * Math.cos(theta),
        baseR * Math.cos(phi),
        baseR * Math.sin(phi) * Math.sin(theta)
      ),
      vel: new THREE.Vector3()
    }};
  }});
  const byId = new Map(nodes.map(n => [n.id, n]));
  const edges = DATA.edges
    .map(e => ({{ source: byId.get(e.source), target: byId.get(e.target), label: e.label }}))
    .filter(e => e.source && e.target);

  // Run 90 iterations of lightweight 3D spring-repulsion relaxation
  for (let iter = 0; iter < 90; iter++) {{
    for (let i = 0; i < nodes.length; i++) {{
      for (let j = i + 1; j < nodes.length; j++) {{
        const diff = new THREE.Vector3().subVectors(nodes[i].pos, nodes[j].pos);
        const distSq = Math.max(diff.lengthSq(), 0.25);
        const f = 0.65 / distSq;
        diff.normalize().multiplyScalar(f);
        nodes[i].vel.add(diff);
        nodes[j].vel.sub(diff);
      }}
    }}
    for (const e of edges) {{
      const diff = new THREE.Vector3().subVectors(e.target.pos, e.source.pos);
      const dist = diff.length() || 0.01;
      const force = (dist - 2.35) * 0.045;
      diff.normalize().multiplyScalar(force);
      e.source.vel.add(diff);
      e.target.vel.sub(diff);
    }}
    for (const n of nodes) {{
      n.vel.addScaledVector(n.pos, -0.012);
      n.vel.multiplyScalar(0.82);
      n.pos.add(n.vel);
    }}
  }}

  // Re-center graph centroid to (0,0,0) and auto-fit camera distance so nodes never clip edges
  const centroid = new THREE.Vector3();
  for (const n of nodes) centroid.add(n.pos);
  centroid.divideScalar(Math.max(nodes.length, 1));
  let maxRadius = 2.5;
  for (const n of nodes) {{
    n.pos.sub(centroid);
    maxRadius = Math.max(maxRadius, n.pos.length());
  }}
  const fitZ = Math.max(9.5, maxRadius * 2.65);
  camera.position.set(0, 0.5, fitZ);

  // Compute node degree for Knowledge Graph hub sizing
  const degMap = new Map(nodes.map(n => [n.id, 0]));
  for (const e of edges) {{
    degMap.set(e.source.id, (degMap.get(e.source.id) || 0) + 1);
    degMap.set(e.target.id, (degMap.get(e.target.id) || 0) + 1);
  }}

  // Helper: crisp high-DPI floating 3D label pill
  function makeLabelSprite(text, accentHex, isHub) {{
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    const fontSize = isHub ? 26 : 22;
    ctx.font = `600 ${{fontSize}}px "IBM Plex Mono", "Segoe UI", sans-serif`;
    const shortTxt = text.length > 24 ? text.slice(0, 22) + "…" : text;
    const tw = Math.ceil(ctx.measureText(shortTxt).width);
    const padX = 16, padY = 8;
    canvas.width = tw + padX * 2;
    canvas.height = fontSize + padY * 2 + 4;
    ctx.font = `600 ${{fontSize}}px "IBM Plex Mono", "Segoe UI", sans-serif`;
    ctx.fillStyle = "rgba(18, 16, 26, 0.86)";
    ctx.strokeStyle = accentHex;
    ctx.lineWidth = 2.5;
    const r = canvas.height / 2;
    ctx.beginPath();
    ctx.roundRect(2, 2, canvas.width - 4, canvas.height - 4, r);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#f5f3fa";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(shortTxt, canvas.width / 2, canvas.height / 2 + 1);
    const tex = new THREE.CanvasTexture(canvas);
    tex.minFilter = THREE.LinearFilter;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest: false }}));
    const scale = isHub ? 0.011 : 0.009;
    sprite.scale.set(canvas.width * scale, canvas.height * scale, 1);
    return sprite;
  }}

  // Helper: soft glowing aura behind each node
  function makeGlowSprite(hexColor, size) {{
    const c = document.createElement("canvas");
    c.width = 128; c.height = 128;
    const gctx = c.getContext("2d");
    const grad = gctx.createRadialGradient(64, 64, 6, 64, 64, 62);
    grad.addColorStop(0, hexColor);
    grad.addColorStop(0.35, hexColor + "66");
    grad.addColorStop(1, "rgba(0,0,0,0)");
    gctx.fillStyle = grad;
    gctx.fillRect(0, 0, 128, 128);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({{ map: new THREE.CanvasTexture(c), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }}));
    sp.scale.set(size, size, 1);
    return sp;
  }}

  // Build 3D Knowledge Graph node spheres + glow halos + floating text labels
  const sphereGeo = new THREE.SphereGeometry(1, 24, 24);
  const pickables = [];
  const labelSprites = [];

  nodes.forEach((n, idx) => {{
    const deg = degMap.get(n.id) || 1;
    const isHub = deg >= 3 || n.group === "Article";
    const radius = n.group === "Article"
      ? 0.38
      : (n.group === "Chunk" ? 0.24 : Math.min(0.42, 0.20 + deg * 0.04));

    const mat = new THREE.MeshStandardMaterial({{
      color: n.color,
      emissive: n.color,
      emissiveIntensity: isHub ? 0.72 : 0.52,
      roughness: 0.22,
      metalness: 0.18
    }});
    const mesh = new THREE.Mesh(sphereGeo, mat);
    mesh.position.copy(n.pos);
    mesh.scale.setScalar(radius);
    mesh.userData = {{ node: n, baseScale: radius, phase: idx * 0.6 }};
    root.add(mesh);
    pickables.push(mesh);

    const glow = makeGlowSprite(n.color, radius * 5.2);
    glow.position.copy(n.pos);
    root.add(glow);

    const lbl = makeLabelSprite(n.label, n.color, isHub);
    lbl.position.set(n.pos.x, n.pos.y + radius + 0.34, n.pos.z);
    root.add(lbl);
    labelSprites.push(lbl);
  }});

  // Build color-coded relationship edges (HAS_CHUNK=violet, MENTIONS=mint, SEMANTIC_SIMILAR=lime)
  const edgeColorsByType = {{
    "HAS_CHUNK": 0x9b82e8,
    "MENTIONS": 0x6ec7b8,
    "SEMANTIC_SIMILAR": 0xd9f797
  }};
  const edgeBuckets = new Map();
  for (const e of edges) {{
    const col = edgeColorsByType[e.label] || 0x8f82b0;
    if (!edgeBuckets.has(col)) edgeBuckets.set(col, []);
    edgeBuckets.get(col).push(
      e.source.pos.x, e.source.pos.y, e.source.pos.z,
      e.target.pos.x, e.target.pos.y, e.target.pos.z
    );
  }}
  edgeBuckets.forEach((coords, col) => {{
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(coords, 3));
    root.add(new THREE.LineSegments(
      g,
      new THREE.LineBasicMaterial({{ color: col, transparent: true, opacity: 0.48 }})
    ));
  }});

  // Travelling edge pulses
  const pulseCount = Math.min(34, edges.length);
  const pulseMeshes = [];
  const pGeo = new THREE.SphereGeometry(0.06, 10, 10);
  for (let k = 0; k < pulseCount; k++) {{
    const edge = edges[Math.floor((k / Math.max(pulseCount, 1)) * edges.length)];
    const pCol = edgeColorsByType[edge.label] || 0xd9f797;
    const mesh = new THREE.Mesh(pGeo, new THREE.MeshBasicMaterial({{ color: pCol }}));
    root.add(mesh);
    pulseMeshes.push({{ mesh, edge, t: Math.random(), speed: 0.25 + Math.random() * 0.42 }});
  }}

  // HUD toggle controls (Labels, Orbit, Reset)
  let showLabels = true;
  let autoSpin = true;
  const btnLabels = document.getElementById("btnLabels");
  const btnSpin = document.getElementById("btnSpin");
  const btnReset = document.getElementById("btnReset");
  btnLabels.addEventListener("click", () => {{
    showLabels = !showLabels;
    btnLabels.textContent = showLabels ? "Labels: ON" : "Labels: OFF";
    btnLabels.classList.toggle("active", showLabels);
    labelSprites.forEach(s => s.visible = showLabels);
  }});
  btnSpin.addEventListener("click", () => {{
    autoSpin = !autoSpin;
    btnSpin.textContent = autoSpin ? "Orbit: ON" : "Orbit: OFF";
    btnSpin.classList.toggle("active", autoSpin);
  }});
  btnReset.addEventListener("click", () => {{
    targetRotY = 0;
    targetRotX = 0.2;
    targetZ = fitZ;
  }});

  // Camera orbit & raycasting hover
  let dragging = false, lx = 0, ly = 0;
  let targetRotY = 0, targetRotX = 0.2;
  let targetZ = fitZ;
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2(-99, -99);

  renderer.domElement.addEventListener("pointerdown", e => {{
    dragging = true;
    lx = e.clientX;
    ly = e.clientY;
    // Allow tap-to-inspect on iOS/Android touch devices
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    tooltip.style.left = Math.min(rect.width - 280, Math.max(10, e.clientX - rect.left + 12)) + "px";
    tooltip.style.top = Math.min(rect.height - 90, Math.max(10, e.clientY - rect.top + 12)) + "px";
  }});
  window.addEventListener("pointerup", () => dragging = false);
  window.addEventListener("pointermove", e => {{
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    if (dragging) {{
      targetRotY += (e.clientX - lx) * 0.007;
      targetRotX = Math.max(-1.3, Math.min(1.3, targetRotX + (e.clientY - ly) * 0.007));
      lx = e.clientX; ly = e.clientY;
    }}
    if (tooltip.style.display === "block") {{
      tooltip.style.left = Math.min(rect.width - 320, Math.max(10, e.clientX - rect.left + 14)) + "px";
      tooltip.style.top = Math.min(rect.height - 90, Math.max(10, e.clientY - rect.top + 14)) + "px";
    }}
  }});
  renderer.domElement.addEventListener("wheel", e => {{
    e.preventDefault();
    targetZ = Math.max(5.5, Math.min(26, targetZ + e.deltaY * 0.008));
  }}, {{ passive: false }});

  let subPinchDist = 0;
  renderer.domElement.addEventListener("touchstart", e => {{
    if (e.touches.length === 2) {{
      subPinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
    }}
  }}, {{ passive: true }});
  renderer.domElement.addEventListener("touchmove", e => {{
    if (e.touches.length === 2 && subPinchDist > 0) {{
      e.preventDefault();
      const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
      targetZ = Math.max(5.5, Math.min(26, targetZ - (d - subPinchDist) * 0.025));
      subPinchDist = d;
    }}
  }}, {{ passive: false }});

  let hovered = null;
  const clock = new THREE.Clock();
  function animate() {{
    requestAnimationFrame(animate);
    const t = clock.getElapsedTime();

    if (!dragging && autoSpin) targetRotY += 0.0024;
    root.rotation.y += (targetRotY - root.rotation.y) * 0.12;
    root.rotation.x += (targetRotX - root.rotation.x) * 0.12;
    camera.position.z += (targetZ - camera.position.z) * 0.1;

    for (const p of pulseMeshes) {{
      p.t = (p.t + 0.007 * p.speed) % 1;
      p.mesh.position.lerpVectors(p.edge.source.pos, p.edge.target.pos, p.t);
    }}

    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(pickables, false);
    if (hits.length > 0) {{
      const obj = hits[0].object;
      if (hovered !== obj) {{
        if (hovered) hovered.scale.setScalar(hovered.userData.baseScale);
        hovered = obj;
        hovered.scale.setScalar(hovered.userData.baseScale * 1.45);
      }}
      const nd = obj.userData.node;
      tooltip.innerHTML = `<div class="tt-tag">${{nd.group}} · ${{nd.entity_type}}</div><div class="tt-title">${{nd.label}}</div><div style="color:#b9b3c8;margin-top:4px;font-size:11px;">${{nd.title.slice(0, 140)}}</div>`;
      tooltip.style.display = "block";
    }} else {{
      if (hovered) {{ hovered.scale.setScalar(hovered.userData.baseScale); hovered = null; }}
      tooltip.style.display = "none";
    }}

    renderer.render(scene, camera);
  }}
  animate();
}})();
</script>
</body>
</html>"""
