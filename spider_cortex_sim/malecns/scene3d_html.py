"""Portable HTML export and live client for the MaleCNS ecology scene."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Mapping

_THREE_CDN = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
_ORBIT_CDN = "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"
_ASSETS = Path(__file__).with_name("scene_assets")


def render_scene3d_html(payload: Mapping[str, Any]) -> str:
    """Inline local UI assets so recordings still work as a single HTML file."""
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    link = '<a href="/compare" target="_blank" rel="noopener">Comparar cérebros</a>' if payload.get("runtime", {}).get("live") else ""
    return _render("scene.html", "dashboard.js", data).replace("__COMPARE_LINK__", link)


def render_comparison_html(token: str) -> str:
    return _render("comparison.html", "comparison.js", json.dumps(token))


def _render(page, script, data):
    return (
        (_ASSETS / page).read_text(encoding="utf-8")
        .replace("__THREE_CDN__", _THREE_CDN)
        .replace("__ORBIT_CDN__", _ORBIT_CDN)
        .replace("__CSS__", (_ASSETS / "scene.css").read_text(encoding="utf-8"))
        .replace("__WORLD_JS__", (_ASSETS / "world.js").read_text(encoding="utf-8"))
        .replace("__UI_JS__", (_ASSETS / script).read_text(encoding="utf-8"))
        .replace("__FLOOR_TEXTURE__", base64.b64encode((_ASSETS / "forest_floor.png").read_bytes()).decode("ascii"))
        .replace("__DATA__", data)
    )
