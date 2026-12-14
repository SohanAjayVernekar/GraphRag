"""Optional 3Dmol.js molecular structure viewer for verified PDB / mmCIF / SDF data."""

from __future__ import annotations

import json
from typing import Optional

from ui.runtime import get_vendor_script_tag

VERIFIED_PDB_EXAMPLES = {
    "4CFF — Human AMPK (Metformin pathway target)": ("4CFF", "AMP-activated protein kinase (X-ray crystallography, RCSB PDB)"),
    "4INS — Human Insulin Hexamer": ("4INS", "Human insulin hormone structure (RCSB PDB)"),
    "1TUP — Human p53 Tumor Suppressor–DNA Complex": ("1TUP", "TP53 core domain bound to DNA (RCSB PDB)"),
    "1M17 — EGFR Tyrosine Kinase Domain": ("1M17", "Epidermal growth factor receptor kinase (RCSB PDB)"),
    "1HHO — Human Oxyhemoglobin": ("1HHO", "Oxygen-transport metalloprotein (RCSB PDB)"),
}


def render_molecular_viewer(
    pdb_id: str = "4CFF",
    style: str = "Protein Ribbon",
    show_surface: bool = False,
    uploaded_data: Optional[str] = None,
    uploaded_format: str = "pdb",
    height_px: int = 520,
) -> str:
    """Render an interactive 3Dmol.js viewer for verified RCSB PDB or uploaded structure files."""
    cfg = json.dumps(
        {
            "pdb_id": pdb_id.strip().upper(),
            "style": style,
            "show_surface": bool(show_surface),
            "uploaded_data": uploaded_data,
            "uploaded_format": uploaded_format.lower(),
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
  }}
  #wrap {{
    position: relative; width: 100%; height: 100%;
    border-radius: 16px; border: 1px solid rgba(0, 217, 255, 0.24);
    overflow: hidden; background: #050810;
  }}
  #viewer {{ width: 100%; height: 100%; position: relative; }}
  #atomInfo {{
    position: absolute; left: 14px; bottom: 14px; z-index: 20;
    padding: 8px 12px; border-radius: 10px;
    background: rgba(11, 17, 32, 0.9); border: 1px solid rgba(0, 217, 255, 0.35);
    font-size: 11px; color: #CBD5E1;
  }}
  #status {{
    position: absolute; right: 14px; top: 14px; z-index: 20;
    padding: 6px 11px; border-radius: 999px;
    background: rgba(11, 17, 32, 0.85); border: 1px solid rgba(16, 185, 129, 0.35);
    font-size: 10.5px; color: #10B981;
  }}
</style>
</head>
<body>
<div id="wrap">
  <div id="status">Loading verified structure...</div>
  <div id="viewer"></div>
  <div id="atomInfo">Click any atom to inspect residue &amp; coordinates · Drag to rotate · Scroll to zoom</div>
</div>
{get_vendor_script_tag("3dmol")}
<script>
(function() {{
  const CFG = {cfg};
  const statusEl = document.getElementById("status");
  const atomEl = document.getElementById("atomInfo");
  if (typeof $3Dmol === "undefined") {{
    statusEl.textContent = "3Dmol.js CDN unavailable";
    return;
  }}
  const viewer = $3Dmol.createViewer("viewer", {{ backgroundColor: "#050810" }});

  function applyStyle() {{
    viewer.setStyle({{}}, {{}});
    if (CFG.style === "Ball-and-Stick") {{
      viewer.setStyle({{}}, {{ stick: {{ radius: 0.14 }}, sphere: {{ scale: 0.28 }} }});
    }} else if (CFG.style === "Space-Filling") {{
      viewer.setStyle({{}}, {{ sphere: {{ colorscheme: "Jmol" }} }});
    }} else {{
      viewer.setStyle({{}}, {{ cartoon: {{ color: "spectrum" }} }});
      viewer.addStyle({{ hetflag: true }}, {{ stick: {{ colorscheme: "greenCarbon", radius: 0.2 }} }});
    }}
    if (CFG.show_surface) {{
      viewer.addSurface($3Dmol.SurfaceType.VDW, {{ opacity: 0.45, color: "#00D9FF" }});
    }}
    viewer.setClickable({{}}, true, function(atom) {{
      if (!atom) return;
      atomEl.innerHTML = `<b style="color:#00D9FF">${{atom.resn || "HET"}} ${{atom.resi || ""}}</b> · Chain ${{atom.chain || "-"}} · Atom ${{atom.atom || atom.elem}} (${{atom.x.toFixed(1)}}, ${{atom.y.toFixed(1)}}, ${{atom.z.toFixed(1)}})`;
    }});
    viewer.zoomTo();
    viewer.render();
  }}

  if (CFG.uploaded_data) {{
    viewer.addModel(CFG.uploaded_data, CFG.uploaded_format);
    statusEl.textContent = `Uploaded ${{CFG.uploaded_format.toUpperCase()}} Structure`;
    applyStyle();
  }} else {{
    $3Dmol.download("pdb:" + CFG.pdb_id, viewer, {{}}, function() {{
      statusEl.textContent = `RCSB PDB: ${{CFG.pdb_id}} · ${{CFG.style}}`;
      applyStyle();
    }});
  }}
}})();
</script>
</body>
</html>"""
