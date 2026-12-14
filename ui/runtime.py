"""Centralized Streamlit iframe compatibility, local-first JS asset loading, and persistent UI settings."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = PROJECT_ROOT / "static" / "vendor"
PREFS_PATH = settings.data_dir / "ui_preferences.json"

VENDOR_ASSETS: dict[str, tuple[str, str]] = {
    "three": (
        "three/three.min.js",
        "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js",
    ),
    "chartjs": (
        "chartjs/chart.umd.min.js",
        "https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js",
    ),
    "3dmol": (
        "3dmol/3Dmol-min.js",
        "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js",
    ),
}

DEFAULT_PERF_SETTINGS: dict[str, Any] = {
    "perf_preset": "Balanced",
    "max_visible_nodes": 120,
    "max_visible_edges": 260,
    "embedding_preset": "Balanced (750)",
    "particle_effects": True,
    "bloom_effects": True,
    "animation_speed": 1.0,
    "label_density": 26,
    "reduced_motion": False,
    "gpu_preference": "high-performance",
    "theme_accent": "Scientific Cyan & Violet (Default)",
}


@lru_cache(maxsize=8)
def get_vendor_script_tag(asset_key: str, allow_cdn_fallback: bool = True) -> str:
    """Return a local-first inline <script> tag for a vendored JS library, with optional CDN fallback."""
    if asset_key not in VENDOR_ASSETS:
        raise KeyError(f"Unknown vendor asset key: {asset_key!r}")

    rel_path, cdn_url = VENDOR_ASSETS[asset_key]
    local_path = VENDOR_DIR / rel_path
    if local_path.exists():
        js_code = local_path.read_text(encoding="utf-8", errors="ignore")
        # Prevent premature closing of <script> if the bundle contains literal "</script"
        safe_js = js_code.replace("</script", "<\\/script")
        return f"<script data-vendor='{asset_key}' data-source='local'>\n{safe_js}\n</script>"
    if allow_cdn_fallback:
        return f'<script data-vendor="{asset_key}" data-source="cdn" src="{cdn_url}"></script>'
    return f"<!-- Vendor asset {asset_key} missing and CDN fallback disabled -->"


def vendor_assets_status() -> dict[str, bool]:
    """Return availability status of each local vendored JS library."""
    return {k: (VENDOR_DIR / rel).exists() for k, (rel, _) in VENDOR_ASSETS.items()}


def render_html_frame(html: str, height: int = 500, scrolling: bool = False) -> None:
    """Render trusted HTML/JS/WebGL content using st.iframe on modern Streamlit with legacy fallback."""
    if hasattr(st, "iframe"):
        # Wrap zero-height helper scripts safely so they remain invisible in st.iframe
        target_height: Any = max(1, int(height)) if height > 0 else 1
        st.iframe(html, height=target_height)
        return
    import streamlit.components.v1 as components

    components.html(html, height=height, scrolling=scrolling)


def load_ui_preferences() -> dict[str, Any]:
    """Load persisted UI & performance preferences from data/ui_preferences.json."""
    merged = dict(DEFAULT_PERF_SETTINGS)
    if PREFS_PATH.exists():
        try:
            stored = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                merged.update(stored)
        except Exception:
            pass
    return merged


def save_ui_preferences(prefs: dict[str, Any]) -> None:
    """Persist UI & performance preferences to data/ui_preferences.json (git-ignored)."""
    try:
        PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean = {k: prefs.get(k, v) for k, v in DEFAULT_PERF_SETTINGS.items()}
        PREFS_PATH.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    except Exception:
        pass
