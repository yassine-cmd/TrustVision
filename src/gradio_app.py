"""
TrustVision - Industrial Vision Quality Telemetry Console (src/gradio_app.py)
===========================================================================
Production-grade machine vision telemetry and quality control interface
for automated hot-rolled steel strip surface defect inspection (NEU-CLS).

Integrates the full research & deployment pipeline (S0 through S5):
* 01  CLIP et attention: prompt scoring and attention maps of CLIP ViT-B/32.
* 02  SimCLR: contrastive pre-training vs a CNN from scratch, 1 to 100 % of labels.
* 03  Confiance et attaque: temperature scaling, FGSM, Grad-CAM, Integrated Gradients, OOD filter.
* 04  Apprentissage continu: EWC vs replay when going from 3 to 6 classes.
* 05  Ligne de tri 3D: optional Three.js line that calls the same S2 model.
"""

from __future__ import annotations

import html
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms

from src.data import NEU_CLASSES
from src.eval import load_model_checkpoint, load_s2_temperature
from src.factory_api import LineInspector, add_predict_route, load_tau_gate
from src.second_opinion import ClipSecondOpinion

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import FileResponse

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
TAU_GATE = load_tau_gate(ROOT)

S1_PROBE_PATTERN = "checkpoints/s1_simclr_probe_{fraction}pct.pt"
S1_SCRATCH_PATTERN = "checkpoints/s1_scratch_{fraction}pct.pt"

EWC_STRATEGIES = {
    "EWC régularisé (paramètre λ)": None,
    "EWC + Replay mémoire": "ewc_replay",
    "Replay d'expérience seul": "replay",
    "Ajustement naïf (sans mémoire)": "naive",
}
STRATEGY_TITLES = {"naive": "Sans protection", "ewc_replay": "EWC + rejeu", "replay": "Rejeu seul"}
EWC_LAMBDAS = [0.1, 1.0, 10.0, 100.0]

# Loading CLIP changes how PyTorch creates weights for every thread, so models load one at a time.
# RLock allows LineInspector.inspect() and get_auditor() to share the same lock without deadlocking.
MODEL_LOCK = threading.RLock()

# Test images (seed 42), chosen because S2 is right on them, FGSM at 0.03 fools it, and S3 holds.
SAMPLE_IMAGES = [
    [str(ROOT / f"data/NEU-CLS/{name}.jpg")]
    for name in (
        "crazing/crazing_178", "inclusion/inclusion_11", "patches/patches_1",
        "pitted_surface/pitted_surface_101", "rolled-in_scale/rolled-in_scale_10", "scratches/scratches_100",
    )
    if (ROOT / f"data/NEU-CLS/{name}.jpg").exists()
]
FIRST_IMAGE = SAMPLE_IMAGES[-1][0] if SAMPLE_IMAGES else None
# Test image on which S2 hesitates and is wrong, while CLIP is right.
HARD_CASE = [[str(path)] for path in [ROOT / "data/NEU-CLS/pitted_surface/pitted_surface_1.jpg"] if path.exists()]


# ---------------------------------------------------------------------------
# Visual theme: same colours, fonts and controls as the 3D line
# (factory_line/industrial-machine-vision-scene/src/styles.css)
# ---------------------------------------------------------------------------

BACKGROUND, SURFACE, SURFACE_UP, SCREEN = "#111518", "#151a1e", "#1b2125", "#101619"
BORDER, STRONG_BORDER = "#2c3439", "#3c4549"
INK, MUTED, SUBTLE = "#edf0ee", "#9ca7ab", "#79858a"
AMBER, MINT, WARM, STEEL_BLUE = "#f2b05f", "#99d5b5", "#f5a18b", "#7fb0cc"

CUSTOM_CSS = """
:root {
  --tv-background: #111518;
  --tv-surface: #151a1e;
  --tv-surface-up: #1b2125;
  --tv-screen: #101619;
  --tv-border: #2c3439;
  --tv-strong-border: #3c4549;
  --tv-ink: #edf0ee;
  --tv-muted: #9ca7ab;
  --tv-subtle: #79858a;
  --tv-amber: #f2b05f;
  --tv-mint: #99d5b5;
  --tv-warm: #f5a18b;
  --tv-blue: #7fb0cc;
  --tv-mono: "IBM Plex Mono", "Cascadia Mono", ui-monospace, Consolas, monospace;
  --tv-sans: Inter, system-ui, -apple-system, sans-serif;
  color-scheme: dark;
}

body, gradio-app, .gradio-container {
  background: var(--tv-background) !important;
  color: var(--tv-ink) !important;
  font-family: var(--tv-sans) !important;
  -webkit-font-smoothing: antialiased;
}
.gradio-container { max-width: none !important; padding: 0 !important; }
.gradio-container > .main, .gradio-container .wrap.app, .gradio-container .main.app { padding: 0 !important; max-width: none !important; }
.gradio-container ::selection { color: #21180e; background: var(--tv-amber); }
.gradio-container :focus-visible { outline: 2px solid var(--tv-amber); outline-offset: 2px; }
footer { display: none !important; }

/* Top bar */
.tv-topbar {
  display: flex; align-items: center; flex-wrap: wrap; gap: 14px 30px;
  min-height: 70px; padding: 10px 26px;
  background: #12171a; border-bottom: 1px solid var(--tv-border);
}
.tv-brand { display: flex; align-items: center; gap: 11px; }
.tv-brand-mark {
  width: 38px; height: 38px; border-radius: 6px; display: grid; place-items: center;
  background: var(--tv-amber); color: #272016; box-shadow: inset 0 1px 0 #ffd39f;
}
.gradio-container .tv-brand-mark svg, .gradio-container .tv-brand-mark svg * { color: #272016 !important; }
.tv-brand-mark svg { width: 24px; height: 24px; }
.tv-wordmark { font-size: 21px; font-weight: 680; letter-spacing: -.95px; line-height: 1.06; color: var(--tv-ink); }
.tv-brand-caption { font: 8px/1.2 var(--tv-mono); letter-spacing: .145em; margin-top: 5px; color: #99a2a5; }
.tv-page-title {
  margin: 0 !important; padding-left: 26px; border-left: 1px solid var(--tv-border);
  min-height: 32px; display: flex; align-items: center;
  font-size: 12px !important; font-weight: 600 !important; color: var(--tv-ink) !important;
}
.tv-top-actions { margin-left: auto; display: flex; align-items: center; flex-wrap: wrap; gap: 12px 23px; }
.tv-status { display: inline-flex; align-items: center; gap: 8px; font: 11px var(--tv-mono); color: var(--tv-muted); }
.tv-status i { width: 7px; height: 7px; border-radius: 50%; background: var(--tv-mint); box-shadow: 0 0 0 3px #99d5b51c; }

/* Links and buttons */
.tv-link-btn, .tv-launch-btn {
  display: inline-flex; align-items: center; gap: 8px; padding: 9px 14px; border-radius: 5px;
  font: 600 12px/1.25 var(--tv-sans); text-decoration: none !important;
  transition: border-color .18s ease, background .18s ease;
}
.tv-link-btn { border: 1px solid var(--tv-strong-border); background: #1a2024; color: var(--tv-ink) !important; }
.gradio-container .tv-link-btn svg, .gradio-container .tv-link-btn svg * { color: var(--tv-amber) !important; }
.gradio-container .tv-launch-btn, .gradio-container .tv-launch-btn * { color: #241b10 !important; }
.tv-link-btn:hover { border-color: #667277; background: #232b30; }
.tv-launch-btn, .gradio-container button.primary {
  background: var(--tv-amber) !important; border: 1px solid var(--tv-amber) !important; color: #241b10 !important;
}
.tv-launch-btn:hover, .gradio-container button.primary:hover { background: #ffc880 !important; border-color: #ffc880 !important; }
.gradio-container button.primary {
  font-family: var(--tv-sans) !important; font-size: 13px !important; font-weight: 640 !important;
  border-radius: 5px !important; padding: 10px 16px !important; box-shadow: none !important;
  transition: background .18s ease !important;
}

/* Tabs */
.gradio-container .tabs { padding: 0 26px 8px !important; }
.gradio-container .tab-nav {
  gap: 4px 26px !important; margin: 0 0 4px !important;
  border-bottom: 1px solid var(--tv-border) !important; background: transparent !important;
}
.gradio-container .tab-nav > button {
  font-family: var(--tv-sans) !important; font-size: 13px !important; font-weight: 580 !important;
  color: var(--tv-muted) !important; background: transparent !important;
  border: 0 !important; border-bottom: 2px solid transparent !important; border-radius: 0 !important;
  padding: 14px 0 12px !important; margin: 0 !important; transition: color .2s ease, border-color .2s ease !important;
}
.gradio-container .tab-nav > button:hover { color: var(--tv-ink) !important; }
.gradio-container .tab-nav > button.selected { color: var(--tv-amber) !important; border-bottom-color: var(--tv-amber) !important; }
.gradio-container .tabitem { border: 0 !important; padding: 0 !important; background: transparent !important; }

/* Heading of each tab */
.tv-heading { padding: 14px 0 2px; }
.tv-eyebrow { display: flex; align-items: center; gap: 8px; font: 650 10px/1.2 var(--tv-mono); letter-spacing: .145em; color: var(--tv-amber); }
.tv-eyebrow::before { content: ""; width: 13px; height: 1px; background: var(--tv-amber); }
.tv-heading h2 { margin: 8px 0 5px !important; font-size: 27px !important; font-weight: 625 !important; letter-spacing: -.035em; line-height: 1.1; color: var(--tv-ink) !important; }
.tv-heading p { margin: 0 !important; max-width: 120ch; font-size: 14px; line-height: 1.5; color: #bcc5c7; }

/* Gradio blocks */
.gradio-container .block:not(.tv-plain) { background: var(--tv-surface) !important; border: 1px solid var(--tv-border) !important; border-radius: 6px !important; box-shadow: none !important; }
.gradio-container .block.tv-plain, .gradio-container .block:has(> .prose > .tv-plain) { background: transparent !important; border: 0 !important; }
.gradio-container .form { border: 0 !important; background: transparent !important; box-shadow: none !important; gap: 12px !important; }
.gradio-container label > span, .gradio-container span[data-testid="block-info"] { color: var(--tv-muted); }
.gradio-container input[type="range"] { accent-color: var(--tv-amber); --neutral-200: var(--tv-strong-border); }
.gradio-container .block:has(> .gallery) { padding: 12px 14px !important; }
.gradio-container .block > .gallery { padding-top: 8px; }

/* Result cards */
.tv-card { background: var(--tv-surface); border: 1px solid var(--tv-border); border-radius: 6px; padding: 16px 18px; }
.tv-card-header { font: 590 10px/1.25 var(--tv-mono); letter-spacing: .085em; text-transform: uppercase; color: #9ba6a9; margin-bottom: 12px; }
.tv-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 16px; }
.tv-key { font-size: 12px; color: var(--tv-muted); }
.tv-value { font-size: 18px; font-weight: 640; letter-spacing: -.02em; color: var(--tv-ink); }
.tv-value.mono { font: 600 14px/1.6 var(--tv-mono); letter-spacing: 0; }
.tv-good { color: var(--tv-mint) !important; }
.tv-warn { color: var(--tv-amber) !important; }
.tv-bad { color: var(--tv-warm) !important; }
.tv-blue { color: var(--tv-blue) !important; }
.tv-decision { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--tv-border); font-size: 14px; color: var(--tv-ink); }
.tv-pill { display: inline-block; margin-right: 8px; padding: 3px 7px; border: 1px solid; border-radius: 3px; font: 650 11px/1.2 var(--tv-mono); letter-spacing: .05em; }
.tv-pill.good { color: #b0e5c8; border-color: #406154; background: #233a32; }
.tv-pill.warn { color: #ffcb91; border-color: #705234; background: #423122; }
.tv-pill.bad { color: #ffbeac; border-color: #704c42; background: #3c2823; }

/* Overview */
.tv-step { padding: 2px 2px 0; }
.tv-step-name { font-size: 15px; font-weight: 640; color: var(--tv-ink); }
.tv-step-name span { margin-right: 7px; font: 650 11px var(--tv-mono); color: var(--tv-amber); }
.tv-step-figure { margin: 8px 0 4px; font-size: 30px; font-weight: 640; letter-spacing: -.04em; line-height: 1.1; color: var(--tv-ink); }
.tv-step-text { min-height: 58px; font-size: 13px; line-height: 1.45; color: #bcc5c7; }
.gradio-container .tv-step-column { background: var(--tv-surface); border: 1px solid var(--tv-border); border-radius: 6px; padding: 14px 16px 16px; gap: 10px; }
.gradio-container .tv-step-column button { background: #1a2024 !important; border: 1px solid var(--tv-strong-border) !important; color: var(--tv-ink) !important; border-radius: 5px !important; font-size: 12px !important; font-weight: 600 !important; box-shadow: none !important; }
.gradio-container .tv-step-column button:hover { background: #232b30 !important; border-color: var(--tv-amber) !important; }
.gradio-container :is(table.tv-table, .tv-metrics table) tr { border: 0 !important; }
.gradio-container table.tv-table { width: 100%; margin: 4px 0 !important; border: 0 !important; border-collapse: collapse; font-size: 14px; }
.gradio-container table.tv-table th, .gradio-container table.tv-table td { padding: 8px 14px !important; border: 0 !important; border-bottom: 1px solid var(--tv-border) !important; text-align: right; font-variant-numeric: tabular-nums; }
.gradio-container table.tv-table th { font-size: 12px; font-weight: 580; color: var(--tv-muted) !important; background: transparent !important; }
.gradio-container table.tv-table td:first-child, .gradio-container table.tv-table th:first-child, .gradio-container table.tv-table td:last-child, .gradio-container table.tv-table th:last-child { text-align: left; }
.gradio-container table.tv-table td:last-child { color: var(--tv-muted); }
.tv-note { margin-top: 8px; font-size: 12.5px; line-height: 1.5; color: var(--tv-muted); }

/* Example images carry the true class */
.gradio-container .gallery:not(.container) { display: grid !important; grid-template-columns: repeat(auto-fit, minmax(50px, 1fr)); gap: 8px !important; }
.gradio-container .gallery-item > * { display: block !important; width: 100% !important; height: auto !important; aspect-ratio: 1; }
.gradio-container .gallery-item img { width: 100% !important; height: 100% !important; object-fit: cover; }
.gradio-container .gallery-item { position: relative; padding-bottom: 19px !important; border: 0 !important; background: transparent !important; overflow: visible !important; }
.gradio-container .gallery-item::after { position: absolute; left: 0; bottom: 0; font: 10.5px var(--tv-sans); color: var(--tv-muted); white-space: nowrap; }

/* Tables written in Markdown */
.gradio-container .tv-metrics { padding: 14px 18px !important; }
.gradio-container .tv-metrics table { width: 100%; border: 0 !important; margin: 6px 0 0 !important; }
.gradio-container .tv-metrics :is(th, td) { border: 0 !important; border-bottom: 1px solid var(--tv-border) !important; padding: 7px 2px !important; font-size: 13.5px; }
.gradio-container .tv-metrics :is(th, td):last-child { text-align: right; }
.gradio-container .tv-metrics thead { display: none; }

/* The two verdicts, side by side */
.tv-truth { margin-bottom: 12px; padding: 10px 16px; border: 1px solid var(--tv-border); border-radius: 6px; background: var(--tv-surface); font-size: 15px; }
.tv-verdicts { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.tv-verdict { background: var(--tv-surface); border: 1px solid var(--tv-border); border-radius: 6px; padding: 14px 16px; }
.tv-verdict.shown { border-color: #715034; }
.tv-verdict .tv-value { font-size: 23px; margin: 3px 0 9px; }
.tv-verdict .tv-value small { margin-left: 8px; font-size: 15px; font-weight: 560; letter-spacing: 0; color: var(--tv-muted); }
.tv-verdict p { margin: 7px 0 0 !important; font-size: 12.5px; color: var(--tv-muted); }
.tv-clip { margin-top: 10px; padding: 9px 11px; border: 1px solid #3f6f96; border-radius: 4px; background: #16242f; color: #9fd3ff; font-size: 14px; }

/* Tab 5: the 3D line */
.tv-dispatch-panel { padding: 14px 0 6px; }
.tv-spec-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 18px 0; }
.tv-spec-item { background: var(--tv-surface); border: 1px solid var(--tv-border); border-radius: 6px; padding: 14px 16px; }
.tv-spec-key { font-size: 12px; color: var(--tv-muted); }
.tv-spec-val { font-size: 22px; font-weight: 640; letter-spacing: -.03em; color: var(--tv-ink); margin: 5px 0; }
.tv-spec-desc { font-size: 12.5px; line-height: 1.45; color: var(--tv-muted); }
.tv-kbd-list { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 18px; padding-top: 4px; font-size: 12px; color: var(--tv-muted); }
.gradio-container kbd {
  background: #232b30 !important; border: 1px solid var(--tv-strong-border) !important; border-bottom-width: 2px !important; border-radius: 3px;
  padding: 1px 5px; font: 600 10px var(--tv-mono); color: var(--tv-ink);
}

.tv-footer {
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 12px; margin-top: 18px; padding: 16px 26px;
  border-top: 1px solid var(--tv-border); background: #12171a; font: 11px var(--tv-mono); color: var(--tv-subtle);
}
@media (max-width: 760px) {
  .tv-page-title { display: none; }
  .tv-topbar, .tv-footer { padding-left: 16px; padding-right: 16px; }
  .gradio-container .tabs { padding: 0 16px 8px !important; }
}
"""

LINE_ICON = (
    '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
    '<path d="M15 3h6v6M10 14 21 3"/></svg>'
)


def _heading(eyebrow: str, title: str, text: str) -> str:
    return f'<div class="tv-heading tv-plain"><div class="tv-eyebrow">{eyebrow}</div><h2>{title}</h2><p>{text}</p></div>'


def _cell(key: str, value: str, tone: str = "") -> str:
    return f'<div><div class="tv-key">{key}</div><div class="tv-value {tone}">{value}</div></div>'


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(SCREEN)
    ax.grid(axis="y", color=BORDER, linewidth=0.8)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(STRONG_BORDER)
    ax.tick_params(colors=MUTED, labelsize=9)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_color(MUTED)
    ax.title.set_color(INK)


def _build_theme() -> gr.themes.Base:
    amber = gr.themes.Color("#fff4e4", "#ffe6c5", "#ffd6a1", "#ffc880", "#f8bc70", AMBER, "#d9964a", "#a87038", "#715034", "#423122", "#33291f", name="tv_amber")
    steel = gr.themes.Color("#f4f6f5", INK, "#d4dcdc", "#bcc5c7", MUTED, SUBTLE, "#59666c", STRONG_BORDER, SURFACE_UP, SURFACE, BACKGROUND, name="tv_steel")
    theme = gr.themes.Default(
        primary_hue=amber, secondary_hue=amber, neutral_hue=steel,
        font=["Inter", "system-ui", "-apple-system", "sans-serif"],
        font_mono=["IBM Plex Mono", "Cascadia Mono", "Consolas", "monospace"],
    ).set(
        body_background_fill_dark=BACKGROUND,
        body_text_color_dark=INK,
        body_text_color_subdued_dark=MUTED,
        background_fill_primary_dark=SURFACE,
        background_fill_secondary_dark=BACKGROUND,
        border_color_primary_dark=BORDER,
        block_background_fill_dark=SURFACE,
        block_border_color_dark=BORDER,
        block_label_background_fill_dark=SURFACE_UP,
        block_label_text_color_dark=MUTED,
        block_title_text_color_dark=MUTED,
        input_background_fill_dark=SURFACE_UP,
        input_border_color_dark=STRONG_BORDER,
        button_primary_background_fill_dark=AMBER,
        button_primary_text_color_dark="#241b10",
        slider_color_dark=AMBER,
        stat_background_fill_dark=AMBER,
        table_even_background_fill_dark=SURFACE,
        table_odd_background_fill_dark=SURFACE_UP,
    )
    # The app is always dark, so the light values follow the dark ones.
    for name in [n for n in vars(theme) if n.endswith("_dark")]:
        if getattr(theme, name) is not None:
            setattr(theme, name[: -len("_dark")], getattr(theme, name))
    return theme


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _read_json(path: Union[str, Path]) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_json_safe(path: Union[str, Path]) -> Dict[str, Any]:
    """Empty when the file is missing, so the app still opens before the experiments have run."""
    return _read_json(path) if Path(path).exists() else {}


def _to_pil(value: Union[Image.Image, np.ndarray, torch.Tensor, None]) -> Optional[Image.Image]:
    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu()
        if array.ndim == 4:
            array = array[0]
        array = array.permute(1, 2, 0).numpy()
        value = array
    if isinstance(value, np.ndarray):
        array = value
        if array.dtype != np.uint8:
            array = np.clip(array, 0.0, 1.0) * 255.0
            array = array.astype(np.uint8)
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        return Image.fromarray(array).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(value)}")


def _overlay_heatmap(
    image: Union[Image.Image, np.ndarray, torch.Tensor],
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> Image.Image:
    """Blends a normalized saliency/attention map over the input image."""
    base = _to_pil(image)
    heat = np.asarray(heatmap, dtype=np.float32)
    heat = np.squeeze(heat)
    if heat.ndim != 2:
        heat = heat.reshape(heat.shape[-2], heat.shape[-1])
    heat = heat - float(np.nanmin(heat))
    heat = heat / (float(np.nanmax(heat)) + 1e-8)
    rgba = matplotlib.colormaps[colormap](heat)
    rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
    colored = Image.fromarray(rgb).resize(base.size, Image.BILINEAR)
    return Image.blend(base, colored, alpha=alpha)


def _image_preprocess(image: Union[Image.Image, np.ndarray], size: int = 96) -> torch.Tensor:
    pil = _to_pil(image)
    transform = transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
        ]
    )
    return transform(pil).unsqueeze(0)


def _probabilities(model: torch.nn.Module, image: torch.Tensor) -> Tuple[str, Dict[str, float], torch.Tensor]:
    model.eval()
    with torch.no_grad():
        logits = model(image)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()
    pred_idx = int(probs.argmax().item())
    return NEU_CLASSES[pred_idx], {
        name: round(float(probs[i].item()), 4) for i, name in enumerate(NEU_CLASSES)
    }, probs


def _effective_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Uses calibrated metrics only when the no-harm guard explicitly accepted the fit."""
    calibrated = metrics.get("calibrated") or {}
    if calibrated.get("calibration_accepted", False):
        merged = dict(metrics)
        for key in ("acc", "macro_f1", "ece", "nll", "brier", "temperature"):
            if calibrated.get(key) is not None:
                merged[key] = calibrated[key]
        return merged
    return dict(metrics)


def _metric_markdown(metrics: Dict[str, Any], title: str) -> str:
    effective = _effective_metrics(metrics)
    accepted = (metrics.get("calibrated") or {}).get("calibration_accepted", False)
    lines = [
        f"#### {title}",
        "",
        "| Mesure sur le test | Valeur |",
        "| :--- | ---: |",
        f"| Exactitude | **{effective['acc'] * 100:.2f} %** |",
    ]
    for key, name in (("old_acc", "Anciennes classes (1 à 3)"), ("new_acc", "Nouvelles classes (4 à 6)"), ("forgetting", "Oubli")):
        if metrics.get(key) is not None:
            lines.append(f"| {name} | {metrics[key] * 100:.2f} % |")
    lines += [
        f"| Macro-F1 | {effective['macro_f1']:.4f} |",
        f"| ECE {'après' if accepted else 'sans'} calibration | {effective['ece']:.4f} |",
        f"| Exactitude sous FGSM (ε = 0.03) | {metrics['rob_acc_003'] * 100:.2f} % |",
    ]
    return "\n".join(lines)


def _bar_figure(labels: List[str], values: List[float], title: str, ylabel: str = "%") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=140, facecolor=SURFACE)
    _style_axes(ax)
    colors = [AMBER, STEEL_BLUE, MINT, WARM, MUTED]
    bars = ax.bar(labels, values, color=colors[: len(labels)], width=0.48)
    ax.set_title(title, fontweight="bold", fontsize=10, pad=10)
    ax.set_ylabel(ylabel)
    upper = 115 if ylabel == "%" else max(max(values, default=0.0) * 1.18, 1.0)
    ax.set_ylim(0, upper)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{value:.1f} %" if ylabel == "%" else f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=INK,
        )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Tab 1 - CLIP & attention
# ---------------------------------------------------------------------------

class ClipAttentionTab:
    """Lazy CLIP loader so the demo starts instantly without downloading weights."""

    def __init__(self, root: Path):
        self.root = root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self.text_features = None
        self.current_prompt: Optional[str] = None
        self.s0 = _read_json(root / "results/s0_clip.json") if (root / "results/s0_clip.json").exists() else {}

    def get_model(self):
        from src.clip_attn import load_clip

        if self.model is None:
            self.model, self.processor = load_clip(device=self.device)
        return self.model

    def _ensure_model(self, prompt: str) -> None:
        from src.clip_attn import build_text_embeddings_for_prompts

        self.get_model()
        if self.text_features is None or prompt != self.current_prompt:
            self.text_features = build_text_embeddings_for_prompts(
                self.model,
                self.processor,
                prompt,
                class_names=NEU_CLASSES,
                device=self.device,
            )
            self.current_prompt = prompt

    def analyze(
        self, image, prompt: str, layer: int = 0, head: int = 0
    ) -> Tuple[Optional[Image.Image], Optional[Dict[str, float]], str]:
        """``layer`` and ``head`` go from 1 to 12; 0 means the average."""
        if image is None:
            return None, None, "Choisissez ou glissez une image pour lancer l'analyse."
        try:
            from src.clip_attn import _normalize_clip_images, extract_cls_patch_attention, extract_tensor_features

            pil = _to_pil(image).resize((224, 224), Image.BICUBIC)
            tensor = transforms.ToTensor()(pil).unsqueeze(0).to(self.device)

            with MODEL_LOCK:
                self._ensure_model(prompt)
                layers = extract_cls_patch_attention(self.model, tensor, layer_idx=None, head_idx=head - 1 if head else None)[0]
                with torch.no_grad():
                    raw = self.model.get_image_features(_normalize_clip_images(tensor))
                    features = extract_tensor_features(raw)
                    features = features / features.norm(dim=-1, keepdim=True)
                    logits = self.model.logit_scale.exp() * features @ self.text_features.t()
                    probs = F.softmax(logits, dim=1).squeeze(0).cpu()

            attention = layers[layer - 1] if layer else layers.mean(axis=0)
            overlay = _overlay_heatmap(pil, attention, alpha=0.45, colormap="jet")

            scores = {
                name: round(float(probs[i].item()), 4) for i, name in enumerate(NEU_CLASSES)
            }
            probe = (
                (self.s0.get("theme4_linear_probe", {}) or {}).get("calibrated", {}) or {}
            ).get("accuracy")
            from src.clip_attn import PROMPT_TEMPLATES

            known = {text: name for name, text in PROMPT_TEMPLATES.items()}.get(prompt)
            measured = self.s0.get("theme4_zero_shot", {}).get("test_ablation", {}).get(known, {}).get("accuracy")
            note = (
                '<div class="tv-card"><div class="tv-card-header">Sur les 360 images de test</div><div class="tv-grid">'
                + _cell("Avec cette phrase", f"{measured * 100:.2f} %" if measured is not None else "Phrase non mesurée", "tv-warn")
                + _cell("Au hasard", "16.67 %")
                + _cell("Sans texte, avec une sonde linéaire", f"{probe * 100:.2f} %" if probe is not None else "N/A", "tv-good")
                + "</div></div>"
            )
            return overlay, scores, note
        except Exception as exc:  # pragma: no cover
            safe_type = html.escape(type(exc).__name__)
            safe_msg = html.escape(str(exc))
            return None, None, f"Initialisation CLIP indisponible dans cet environnement ({safe_type}: {safe_msg}). Métriques de référence dans `results/s0_clip.json`."


# ---------------------------------------------------------------------------
# Tab 2 - SimCLR label efficiency
# ---------------------------------------------------------------------------

class SimCLRTab:
    def __init__(self, root: Path):
        self.root = root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data = _read_json_safe(root / "results/s1_simclr.json")
        # Same CNN trained for 200 steps: 15 epochs on 12 images are only 15 steps.
        budgets = _read_json_safe(root / "results/s1_scratch_check.json").get("budgets", {})
        self.control = {
            k: v["scratch_accuracy"]["42"]
            for k, v in budgets.items()
            if isinstance(v, dict) and "42" in (v.get("scratch_accuracy") or {})
        }
        self.models: Dict[str, torch.nn.Module] = {}
        self.choices = self._build_choices()

    def _build_choices(self) -> Dict[str, str]:
        choices: Dict[str, str] = {}
        simclr = (self.data.get("simclr") or {}).get("label_fractions", {})
        scratch = (self.data.get("supervised_from_scratch") or {}).get("label_fractions", {})
        for fraction in ("1pct", "5pct", "10pct", "100pct"):
            if fraction not in simclr:
                continue
            path = self.root / S1_PROBE_PATTERN.format(fraction=fraction.replace("pct", ""))
            acc = simclr[fraction]["acc"]
            share = fraction.replace("pct", " %")
            label = f"SimCLR, {share} des étiquettes : {acc * 100:.2f} %"
            if path.exists():
                choices[label] = str(path)
            if fraction in scratch:
                scratch_path = self.root / S1_SCRATCH_PATTERN.format(fraction=fraction.replace("pct", ""))
                scratch_acc = scratch[fraction]["acc"]
                label_s = f"CNN depuis zéro, {share} des étiquettes : {scratch_acc * 100:.2f} %"
                if scratch_path.exists():
                    choices[label_s] = str(scratch_path)
        return choices

    def label_efficiency_figure(self) -> plt.Figure:
        simclr_data = (self.data.get("simclr") or {}).get("label_fractions", {})
        scratch_data = (self.data.get("supervised_from_scratch") or {}).get("label_fractions", {})
        keys = [k for k in ("1pct", "5pct", "10pct", "100pct") if k in simclr_data and k in scratch_data]

        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=140, facecolor=SURFACE)
        for ax in axes:
            _style_axes(ax)
        if not keys:
            axes[0].set_title("Données SimCLR indisponibles", fontweight="bold", fontsize=11, pad=10)
            axes[1].set_title("Données de calibration indisponibles", fontweight="bold", fontsize=11, pad=10)
            fig.tight_layout()
            return fig

        xs = [int(k.replace("pct", "")) for k in keys]
        sim = [simclr_data[k]["acc"] * 100 for k in keys]
        scratch = [scratch_data[k]["acc"] * 100 for k in keys]

        # Subplot 1: Accuracy
        axes[0].plot(xs, sim, marker="o", linewidth=2.5, markersize=6, color=AMBER, label="SimCLR + sonde")
        axes[0].plot(xs, scratch, marker="s", linewidth=2.5, markersize=6, color=STEEL_BLUE, label="CNN depuis zéro, 15 époques")
        ctrl_keys = [k for k in ("1pct", "5pct") if k in self.control]
        if ctrl_keys:
            ctrl_xs = [int(k.replace("pct", "")) for k in ctrl_keys]
            ys = [self.control[k] * 100 for k in ctrl_keys]
            axes[0].plot(ctrl_xs, ys, marker="D", linewidth=2.5, markersize=6, color=MINT, label="CNN depuis zéro, 200 pas")
        axes[0].set_xscale("log")
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels([f"{x}%" for x in xs])
        axes[0].set_xlabel("Part des étiquettes utilisées")
        axes[0].set_ylabel("Exactitude test (%)")
        axes[0].set_title("Exactitude selon la part d'étiquettes", fontweight="bold", fontsize=11, pad=10)
        leg1 = axes[0].legend(fontsize=8, facecolor=SURFACE_UP, edgecolor=STRONG_BORDER)
        for text in leg1.get_texts():
            text.set_color(INK)

        # Subplot 2: ECE Calibration (respects calibration_accepted via _effective_metrics)
        sim_ece = [_effective_metrics(simclr_data[k])["ece"] for k in keys]
        scratch_ece = [_effective_metrics(scratch_data[k])["ece"] for k in keys]
        axes[1].plot(xs, sim_ece, marker="o", linewidth=2.5, markersize=6, color=AMBER, label="SimCLR + sonde")
        axes[1].plot(xs, scratch_ece, marker="s", linewidth=2.5, markersize=6, color=STEEL_BLUE, label="CNN depuis zéro, 15 époques")
        axes[1].set_xscale("log")
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels([f"{x}%" for x in xs])
        axes[1].set_xlabel("Part des étiquettes utilisées")
        axes[1].set_ylabel("Erreur de calibration (ECE)")
        axes[1].set_title("Erreur de calibration (ECE)", fontweight="bold", fontsize=11, pad=10)
        leg2 = axes[1].legend(fontsize=8, facecolor=SURFACE_UP, edgecolor=STRONG_BORDER)
        for text in leg2.get_texts():
            text.set_color(INK)

        fig.tight_layout()
        return fig

    def predict(self, image, choice: str) -> Tuple[Optional[Dict[str, float]], str]:
        if image is None:
            return None, "Sélectionnez un échantillon pour tester le modèle sélectionné."
        if not choice or choice not in self.choices:
            return None, "Aucun point de contrôle configuré pour cette sélection."
        path = self.choices[choice]
        with MODEL_LOCK:
            if choice not in self.models:
                self.models[choice] = load_model_checkpoint(path, device=self.device)
        tensor = _image_preprocess(image, size=96).to(self.device)
        pred, probs, _ = _probabilities(self.models[choice], tensor)

        detail = (
            '<div class="tv-card"><div class="tv-card-header">Résultat</div><div class="tv-grid">'
            + _cell("Défaut prédit", html.escape(pred))
            + _cell("Modèle chargé", html.escape(Path(path).name), "mono")
            + "</div></div>"
        )
        return probs, detail


# ---------------------------------------------------------------------------
# Tab 4 - EWC lambda slider
# ---------------------------------------------------------------------------

class EWCTab:
    def __init__(self, root: Path):
        self.root = root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data = _read_json_safe(root / "results/s4_ewc.json")
        self.strategies = self.data.get("strategies", {})
        self.models: Dict[str, torch.nn.Module] = {}

    def resolve(self, strategy_label: str, lambda_index: int) -> Tuple[str, Dict[str, Any], str]:
        if not self.strategies:
            return "unavailable", {}, "Données S4 indisponibles"
        lambda_value = EWC_LAMBDAS[int(round(lambda_index))]
        if strategy_label == "EWC régularisé (paramètre λ)":
            key = f"ewc_lambda_{lambda_value:g}"
            title = f"EWC, λ = {lambda_value:g}"
        else:
            key = EWC_STRATEGIES.get(strategy_label)
            title = STRATEGY_TITLES.get(key, str(key))
        strategy = self.strategies[key]
        if key == "ewc_replay":
            title += f" (λ = {strategy['ewc_lambda']:g})"
        return key, strategy, title

    def metrics_markdown(self, strategy_label: str, lambda_index: int) -> str:
        _, strategy, title = self.resolve(strategy_label, lambda_index)
        if not strategy:
            return "Données S4 indisponibles (`results/s4_ewc.json`)."
        metrics = strategy["metrics"]
        return _metric_markdown(metrics, title)

    def bar_figure(self, strategy_label: str, lambda_index: int) -> plt.Figure:
        _, strategy, title = self.resolve(strategy_label, lambda_index)
        if not strategy:
            return _bar_figure(["Anciennes classes", "Nouvelles classes", "Les six"], [0.0, 0.0, 0.0], title)
        metrics = strategy["metrics"]
        return _bar_figure(
            ["Anciennes classes", "Nouvelles classes", "Les six"],
            [metrics["old_acc"] * 100, metrics["new_acc"] * 100, metrics["acc"] * 100],
            f"{title} : exactitude sur le test",
        )

    def comparison_table(self) -> List[List[Any]]:
        labels_map = {
            **STRATEGY_TITLES,
            "ewc_lambda_0.1": "EWC, λ = 0.1",
            "ewc_lambda_1": "EWC, λ = 1",
            "ewc_lambda_10": "EWC, λ = 10",
            "ewc_lambda_100": "EWC, λ = 100",
        }
        rows: List[List[Any]] = []
        for key, strategy in self.strategies.items():
            metrics = _effective_metrics(strategy["metrics"])
            display_name = labels_map.get(key, key)
            rows.append(
                [
                    display_name,
                    f"{strategy.get('ewc_lambda', 0):g}",
                    f"{metrics['acc'] * 100:.2f} %",
                    f"{metrics['old_acc'] * 100:.2f} %",
                    f"{metrics['new_acc'] * 100:.2f} %",
                    f"{metrics['forgetting'] * 100:.2f} %",
                    f"{metrics['ece']:.4f}",
                ]
            )
        return rows

    def predict(self, image, strategy_label: str, lambda_index: int) -> Tuple[Optional[Dict[str, float]], str]:
        if image is None:
            return None, "Sélectionnez un échantillon pour tester la stratégie sélectionnée."
        key, strategy, title = self.resolve(strategy_label, lambda_index)
        checkpoint = strategy.get("checkpoint")
        if not checkpoint:
            return None, "Point de contrôle introuvable pour cette stratégie."
        path = self.root / checkpoint
        if not path.exists():
            return None, f"Point de contrôle absent : `{checkpoint}`."
        with MODEL_LOCK:
            if key not in self.models:
                self.models[key] = load_model_checkpoint(path, device=self.device)
        tensor = _image_preprocess(image, size=96).to(self.device)
        pred, probs, _ = _probabilities(self.models[key], tensor)
        metrics = _effective_metrics(strategy["metrics"])

        detail = (
            '<div class="tv-card"><div class="tv-card-header">Résultat</div><div class="tv-grid">'
            + _cell("Défaut prédit", html.escape(pred))
            + _cell("Classes 1 à 3 (test)", f"{metrics['old_acc'] * 100:.2f} %", "tv-good")
            + _cell("Classes 4 à 6 (test)", f"{metrics['new_acc'] * 100:.2f} %", "tv-blue")
            + _cell("Oubli", f"{metrics['forgetting'] * 100:.2f} %", "tv-warn")
            + "</div></div>"
        )
        return probs, detail


# ---------------------------------------------------------------------------
# Gradio Assembly
# ---------------------------------------------------------------------------

def _overview_rows(root: Path) -> List[Tuple[str, float, float, float, str]]:
    """Accuracy, ECE and FGSM accuracy of each stage, read from the result files."""
    cross_effects = _read_json_safe(root / "results/cross_effects_table.json")
    s4 = _read_json_safe(root / "results/s4_ewc.json")
    audit = _read_json_safe(root / "results/q3/audit.json")
    stages = {r["stage"]: r for r in cross_effects.get("rows", []) if "stage" in r}
    replay_raw = ((s4.get("strategies") or {}).get("replay") or {}).get("metrics")
    defended_ece = (
        ((audit.get("models") or {}).get("S3_CNN_Adv") or {}).get("calibrated") or {}
    ).get("ece")
    required = ("S0_CLIP_LinearProbe", "S1_SimCLR", "S2_CNN_Base_Calibrated", "S3_CNN_Adversarial_Defense", "S4_EWC_Continual")
    if not all(k in stages for k in required) or replay_raw is None or defended_ece is None:
        return []
    replay = {**_effective_metrics(replay_raw), "rob_acc_003": replay_raw["rob_acc_003"]}
    defended = {**stages["S3_CNN_Adversarial_Defense"], "ece": defended_ece}
    names = [
        ("S0  CLIP + sonde linéaire", stages["S0_CLIP_LinearProbe"], "Précis, mais lent et fragile"),
        ("S1  SimCLR + sonde", stages["S1_SimCLR"], "Utile surtout avec très peu d'étiquettes"),
        ("S2  CNN standard", stages["S2_CNN_Base_Calibrated"], "Le modèle principal"),
        ("S3  CNN défendu", defended, "Résiste à FGSM, perd 4 points"),
        ("S4  Rejeu seul", replay, "Apprend 3 classes de plus, reste fragile"),
        ("S4  EWC + rejeu", stages["S4_EWC_Continual"], "EWC n'apporte rien de plus que le rejeu"),
    ]
    return [(name, m["acc"], m["ece"], m["rob_acc_003"], text) for name, m, text in names]


def _overview_table(root: Path) -> str:
    rows = _overview_rows(root)
    if not rows:
        return '<div class="tv-card"><div class="tv-card-header">Résultats indisponibles</div><p class="tv-note">Vérifiez la présence des fichiers JSON dans <code>results/</code>.</p></div>'
    best = [max(r[1] for r in rows), min(r[2] for r in rows), max(r[3] for r in rows)]
    worst = [min(r[1] for r in rows), max(r[2] for r in rows), min(r[3] for r in rows)]

    def number(value: float, column: int, text: str) -> str:
        tone = "tv-good" if value == best[column] else "tv-bad" if value == worst[column] else ""
        return f'<td><b class="{tone}">{text}</b></td>'

    body = "".join(
        f"<tr><td>{name}</td>{number(acc, 0, f'{acc * 100:.2f} %')}{number(ece, 1, f'{ece:.4f}')}"
        f"{number(fgsm, 2, f'{fgsm * 100:.2f} %')}<td>{text}</td></tr>"
        for name, acc, ece, fgsm, text in rows
    )
    return (
        '<div class="tv-card"><div class="tv-card-header">Les mêmes 360 images de test à chaque étape (graine 42)</div>'
        '<table class="tv-table"><thead><tr><th>Modèle</th><th>Exactitude</th><th>Erreur de calibration (ECE)</th>'
        f"<th>Sous attaque FGSM</th><th>À retenir</th></tr></thead><tbody>{body}</tbody></table>"
        '<div class="tv-note">Vert : meilleure valeur. Orange : moins bonne. Au hasard : 16.67 %. '
        "ECE après calibration, ou brute si la calibration n'améliore rien.</div></div>"
    )


def build_demo(root: Union[str, Path] = ROOT):
    """Overview plus five tabs: inputs on the left, results on the right, updated on every change."""
    from src.clip_attn import PROMPT_TEMPLATES

    root = Path(root)
    clip_tab = ClipAttentionTab(root)
    simclr_tab = SimCLRTab(root)
    ewc_tab = EWCTab(root)
    s2_temp = load_s2_temperature(root)
    tau_gate = load_tau_gate(root)
    clip_expert = ClipSecondOpinion(root, clip_provider=clip_tab.get_model)
    auditor_holder: Dict[str, Any] = {}
    last_ewc_fig: Dict[str, Optional[plt.Figure]] = {"fig": None}

    # Build CSS captions strictly from the images actually present in SAMPLE_IMAGES.
    short_labels = {
        "crazing": "crazing",
        "inclusion": "inclusion",
        "patches": "patches",
        "pitted_surface": "pitted_surf.",
        "rolled-in_scale": "rolled-in",
        "scratches": "scratches",
    }
    sample_caption_css = "\n".join(
        f'.gradio-container .gallery-item:nth-child({idx})::after {{ content: "{short_labels.get(cls, cls)}"; }}'
        for idx, row in enumerate(SAMPLE_IMAGES, start=1)
        for cls in (Path(row[0]).parent.name,)
    )
    sample_caption_css += f'\n.gradio-container .gallery-item:nth-child({len(SAMPLE_IMAGES) + 1})::after {{ content: "pitted_surf.\\A CNN hésite"; white-space: pre; bottom: -13px; }}'
    app_css = f"{CUSTOM_CSS}\n{sample_caption_css}" if sample_caption_css else CUSTOM_CSS

    # Gradio passes the pixels, not the file name, so the test images are recognised by their pixels.
    true_classes = {_to_pil(Image.open(path)).tobytes(): Path(path).parent.name for (path,) in SAMPLE_IMAGES + HARD_CASE}

    def get_auditor():
        with MODEL_LOCK:
            if "auditor" not in auditor_holder:
                from src.gradio_tab3 import TrustVisionTab3Auditor

                auditor_holder["auditor"] = TrustVisionTab3Auditor(root=root)
        return auditor_holder["auditor"]

    def make_shared_inspector() -> LineInspector:
        return LineInspector(root=root, auditor_provider=get_auditor, lock=MODEL_LOCK, second_opinion=clip_expert)

    def ask_clip(image: Image.Image, cnn_class: str) -> str:
        try:
            with MODEL_LOCK:
                opinion = clip_expert.predict(image)
        except OSError:
            return "<p>Avis de CLIP indisponible.</p>"
        agreement = "d'accord avec le CNN" if opinion["predicted_class"] == cnn_class else "pas d'accord avec le CNN"
        return (
            f'<div class="tv-clip"><div class="tv-key">Deuxième avis : CLIP, {agreement}</div>'
            f'<b>{html.escape(opinion["predicted_class"])}</b> ({opinion["confidence"] * 100:.2f} %)</div>'
        )

    def verdict(result: Dict[str, Any], name: str, shown: bool, image: Optional[Image.Image] = None) -> str:
        confidence = result["confidence"]
        confidence_raw = float(result.get("confidence_raw", confidence))
        if result.get("is_ood"):
            decision = '<span class="tv-pill bad">OPÉRATEUR</span><p>Le filtre juge l\'image anormale.</p>'
        elif confidence_raw >= tau_gate:
            decision = f'<span class="tv-pill good">TRI AUTOMATIQUE</span><p>Confiance au-dessus du seuil de {tau_gate * 100:.2f} %.</p>'
        else:
            decision = f'<span class="tv-pill warn">OPÉRATEUR</span><p>Le modèle hésite : confiance sous le seuil de {tau_gate * 100:.2f} %.</p>'
            if image is not None:
                decision += ask_clip(image, result["predicted_class"])
        return (
            f'<div class="tv-verdict{" shown" if shown else ""}"><div class="tv-key">{html.escape(name)}</div>'
            f'<div class="tv-value">{html.escape(str(result["predicted_class"]))}<small>{confidence * 100:.2f} %</small></div>{decision}</div>'
        )

    def run_tab3(image, model_type, temperature, epsilon):
        if image is None:
            return "Choisissez une image pour lancer l'analyse.", None, None, None, None
        try:
            base = _to_pil(image)
            auditor = get_auditor()
            with MODEL_LOCK:
                results = {
                    key: auditor.audit(
                        base,
                        temperature=float(temperature),
                        epsilon=float(epsilon),
                        model_type=key,
                        include_ig=(key == model_type),
                    )
                    for key in ("base", "adv")
                }
            shown = results[model_type]
            seen = _to_pil(shown["perturbed_image"])
            true_class = true_classes.get(base.tobytes(), "inconnue (image importée)")
            cards = "".join(
                # CLIP advises on the line model (S2), on the image as photographed.
                verdict(results[key], name, key == model_type, base if key == "base" and epsilon == 0 else None)
                for key, name in (("base", "CNN standard (S2)"), ("adv", "CNN défendu (S3)"))
            )
            ig_overlay = (
                _overlay_heatmap(base, shown["integrated_gradients_map"], alpha=0.45, colormap="magma")
                if shown.get("integrated_gradients_map") is not None
                else None
            )
            return (
                f'<div class="tv-truth">Vraie classe de l\'image : <b>{true_class}</b></div><div class="tv-verdicts">{cards}</div>',
                seen.resize((288, 288), Image.NEAREST),
                _overlay_heatmap(base, shown["grad_cam_map"], alpha=0.45, colormap="jet"),
                ig_overlay,
                shown["class_probabilities"],
            )
        except Exception as exc:
            safe_type = html.escape(type(exc).__name__)
            safe_msg = html.escape(str(exc))
            return f"L'analyse a échoué ({safe_type}: {safe_msg}).", None, None, None, None

    def image_input(first: Optional[str] = FIRST_IMAGE, examples: List[List[str]] = SAMPLE_IMAGES) -> gr.Image:
        image = gr.Image(value=first, type="pil", label="Image à analyser", height=210, sources=["upload", "clipboard"])
        if examples:
            gr.Examples(examples=examples, inputs=image, label="Images de test, avec leur vraie classe")
        return image

    def bind_tab_lazy(tab_comp, components, fn, inputs, outputs) -> None:
        """Runs fn when a tab is first opened (not at initial '/' load) and on every input change."""
        loaded = gr.State(False)
        in_list = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        out_list = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]

        def _load_once(already_loaded: bool, *args):
            if already_loaded:
                return (True, *(gr.update() for _ in out_list))
            result = fn(*args)
            if len(out_list) == 1:
                return (True, result)
            return (True, *result)

        tab_comp.select(_load_once, inputs=[loaded, *in_list], outputs=[loaded, *out_list], show_progress="minimal")
        gr.on(
            [c.change for c in components],
            fn, inputs=in_list, outputs=out_list, trigger_mode="always_last", show_progress="minimal",
        )

    def render_ewc_panel(strategy: str, index: int):
        prev_fig = last_ewc_fig["fig"]
        if prev_fig is not None:
            plt.close(prev_fig)
        fig = ewc_tab.bar_figure(strategy, index)
        last_ewc_fig["fig"] = fig
        return ewc_tab.metrics_markdown(strategy, index), fig

    def _overview_cards_data() -> List[Tuple[str, str, str, str, str, str]]:
        s0 = clip_tab.s0
        s0_probe = (((s0.get("theme4_linear_probe") or {}).get("calibrated") or {}).get("accuracy"))
        s0_zs = (((s0.get("theme4_zero_shot") or {}).get("selected_test_metrics") or {}).get("accuracy"))
        s1_check = _read_json_safe(root / "results/s1_scratch_check.json").get("budgets", {}).get("1pct", {})
        s1_sim = (s1_check.get("simclr_published") or {}).get("mean")
        s1_scr = (s1_check.get("scratch") or {}).get("mean")
        s2_cal = _read_json_safe(root / "results/s2_calibration.json").get("temperature_scaling", {})
        s2_acc = (s2_cal.get("calibrated_test_metrics") or {}).get("accuracy")
        s2_ece = (s2_cal.get("calibrated_test_metrics") or {}).get("ece")
        cross_rows = {r["stage"]: r for r in _read_json_safe(root / "results/cross_effects_table.json").get("rows", []) if "stage" in r}
        s2_fgsm = (cross_rows.get("S2_CNN_Base_Calibrated") or {}).get("rob_acc_003")
        s3_fgsm = (cross_rows.get("S3_CNN_Adversarial_Defense") or {}).get("rob_acc_003")
        q3_seed42 = _read_json_safe(root / "results/q3/strong_attack.json").get("splits", {}).get("42", {})
        s3_pgd = q3_seed42.get("S3", {}).get("pgd10_0.03", {}).get("accuracy")
        s4_strats = _read_json_safe(root / "results/s4_ewc.json").get("strategies", {})
        s4_replay = ((s4_strats.get("replay") or {}).get("metrics") or {}).get("acc")
        s4_ewc_r = ((s4_strats.get("ewc_replay") or {}).get("metrics") or {}).get("acc")

        def _pct(value: Optional[float]) -> str:
            return "n/d" if value is None else f"{value * 100:.2f} %"

        ece_text = "n/d" if s2_ece is None else f"{s2_ece:.4f}"
        return [
            ("S0", "CLIP", _pct(s0_probe), f"avec une sonde linéaire, contre {_pct(s0_zs)} à partir de phrases. Donne un deuxième avis quand le CNN hésite", "clip", "Tester des phrases"),
            ("S1", "SimCLR", _pct(s1_sim), f"avec 12 images étiquetées. Un CNN entraîné assez longtemps : {_pct(s1_scr)}", "simclr", "Voir les courbes"),
            ("S2", "CNN calibré", _pct(s2_acc), f"avec 390 438 paramètres. Erreur de calibration (ECE) : {ece_text}", "confiance", "Analyser une image"),
            ("S3", "CNN défendu", _pct(s3_fgsm), f"sous attaque FGSM, contre {_pct(s2_fgsm)} sans défense. Face à PGD : {_pct(s3_pgd)}", "confiance", "Lancer l'attaque"),
            ("S4", "3 → 6 classes", _pct(s4_replay), f"en gardant 40 images par ancienne classe. Avec EWC en plus : {_pct(s4_ewc_r)}", "continu", "Comparer"),
        ]

    line_gate = _read_json_safe(root / "results/line_gate_summary.json")
    gate_text = "n/d"
    if line_gate:
        gate_text = (
            f"{line_gate['coverage'] * 100:.1f} % des images de test triées seules, dont "
            f"{line_gate['model_errors_sorted_automatically']} des {line_gate['model_errors']} erreurs du modèle"
        )

    device_name = "GPU" if torch.cuda.is_available() else "CPU"
    with gr.Blocks(
        title="TrustVision | Console d'inspection",
        theme=_build_theme(),
        css=app_css,
        js="() => { document.body.classList.add('dark'); }",
    ) as demo:
        gr.HTML(
            f"""
            <div class="tv-topbar tv-plain">
              <div class="tv-brand">
                <div class="tv-brand-mark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7 12 3l8 4v10l-8 4-8-4zM4 7l8 4 8-4m-8 4v10M8 5l8 4v5l-4 2"/></svg></div>
                <div><div class="tv-wordmark">TrustVision</div><div class="tv-brand-caption">INSPECTION DE SURFACES D'ACIER</div></div>
              </div>
              <h1 class="tv-page-title">Console d'inspection NEU-CLS</h1>
              <div class="tv-top-actions">
                <a href="factory-line" target="_blank" rel="noopener" class="tv-link-btn">Ligne de tri 3D {LINE_ICON}</a>
                <span class="tv-status"><i></i>Modèles sur {device_name}</span>
              </div>
            </div>
            """,
            elem_classes="tv-plain",
        )

        with gr.Tabs(selected="accueil") as tabs:
            with gr.Tab("Vue d'ensemble", id="accueil"):
                gr.HTML(
                    _heading(
                        "LE PROJET EN UNE PAGE",
                        "Un modèle précis ne suffit pas : on mesure aussi le doute, les attaques et l'oubli",
                        "Six défauts d'acier, 1 800 images (NEU-CLS), un seul découpage. Chaque étape répond à une question.",
                    ),
                    elem_classes="tv-plain",
                )
                steps = _overview_cards_data()
                shortcuts = []
                with gr.Row(equal_height=True):
                    for code, name, figure, text, target, action in steps:
                        with gr.Column(min_width=190, elem_classes="tv-step-column"):
                            gr.HTML(
                                f'<div class="tv-step tv-plain"><div class="tv-step-name"><span>{code}</span>{name}</div>'
                                f'<div class="tv-step-figure">{figure}</div><div class="tv-step-text">{text.replace(" %", "&nbsp;%").replace(" :", "&nbsp;:")}</div></div>',
                                elem_classes="tv-plain",
                            )
                            shortcuts.append((gr.Button(action, size="sm"), target, 0.03 if code == "S3" else 0.0))
                gr.HTML(_overview_table(root), elem_classes="tv-plain")

            with gr.Tab("01  CLIP et attention", id="clip") as clip_tab_ui:
                gr.HTML(
                    _heading(
                        "THÈMES 1 ET 4 · S0",
                        "CLIP voit les défauts, mais ne sait pas les nommer",
                        "Changez la phrase : la réponse bouge, sans devenir fiable. La carte montre où CLIP porte son attention, couche par couche et tête par tête.",
                    ),
                    elem_classes="tv-plain",
                )
                with gr.Row():
                    with gr.Column(scale=4, min_width=340):
                        clip_image = image_input()
                        clip_prompt = gr.Dropdown(
                            choices=list(PROMPT_TEMPLATES.values()),
                            value=PROMPT_TEMPLATES["P1_Minimal"],
                            allow_custom_value=True,
                            label="Phrase donnée à CLIP ({defect} devient chaque défaut)",
                        )
                        with gr.Row():
                            clip_layer = gr.Slider(0, 12, value=0, step=1, label="Couche (0 = toutes)", min_width=150)
                            clip_head = gr.Slider(0, 12, value=0, step=1, label="Tête (0 = toutes)", min_width=150)
                    with gr.Column(scale=7):
                        with gr.Row():
                            clip_overlay = gr.Image(type="pil", label="Attention de CLIP", height=330, interactive=False)
                            clip_scores = gr.Label(num_top_classes=6, label="Réponse de CLIP")
                        clip_note = gr.HTML(elem_classes="tv-plain")
                clip_inputs = [clip_image, clip_prompt, clip_layer, clip_head]
                bind_tab_lazy(clip_tab_ui, clip_inputs, clip_tab.analyze, clip_inputs, [clip_overlay, clip_scores, clip_note])

            with gr.Tab("02  SimCLR", id="simclr") as simclr_tab_ui:
                gr.HTML(
                    _heading(
                        "THÈME 8 · S1",
                        "SimCLR aide surtout avec très peu d'étiquettes",
                        "15 époques sur 12 images ne font que 15 pas de gradient : la comparaison juste est le CNN entraîné 200 pas (losanges verts).",
                    ),
                    elem_classes="tv-plain",
                )
                with gr.Row():
                    with gr.Column(scale=4, min_width=340):
                        simclr_image = image_input()
                        simclr_choice = gr.Dropdown(
                            choices=list(simclr_tab.choices.keys()) or ["Aucun modèle disponible"],
                            value=(list(simclr_tab.choices.keys())[0] if simclr_tab.choices else None),
                            label="Modèle, et son exactitude sur le test",
                        )
                    with gr.Column(scale=7):
                        gr.Plot(value=simclr_tab.label_efficiency_figure(), show_label=False)
                        simclr_probs = gr.Label(num_top_classes=3, label="Réponse du modèle choisi sur cette image")
                bind_tab_lazy(
                    simclr_tab_ui,
                    [simclr_image, simclr_choice],
                    lambda image, choice: simclr_tab.predict(image, choice)[0],
                    [simclr_image, simclr_choice], simclr_probs,
                )

            with gr.Tab("03  Confiance et attaque", id="confiance") as tab3_ui:
                gr.HTML(
                    _heading(
                        "THÈMES 9 ET 11 · S2 ET S3",
                        "Une image, deux modèles, une décision",
                        "Augmentez ε et regardez qui se trompe : les six premières images montrent bien l'effet (sur tout le test, le CNN défendu garde 76 % à ε = 0.03). Sur la dernière, la vraie classe est pitted_surface : le CNN hésite et se trompe, CLIP trouve la bonne réponse.",
                    ),
                    elem_classes="tv-plain",
                )
                with gr.Row():
                    with gr.Column(scale=4, min_width=340):
                        tab3_image = image_input(examples=SAMPLE_IMAGES + HARD_CASE)
                        with gr.Row():
                            tab3_epsilon = gr.Slider(0.0, 0.10, value=0.0, step=0.005, label="Attaque ε", min_width=150)
                            tab3_temperature = gr.Slider(0.1, 3.0, value=round(s2_temp, 2), step=0.01, label="Température T", min_width=150)
                        tab3_model = gr.Radio(
                            choices=[("CNN standard (S2)", "base"), ("CNN défendu (S3)", "adv")],
                            value="base",
                            label="Cartes et probabilités affichées pour",
                        )
                    with gr.Column(scale=7):
                        tab3_detail = gr.HTML(elem_classes="tv-plain")
                        with gr.Row():
                            tab3_perturbed = gr.Image(type="pil", label="Image vue par le modèle", height=230, interactive=False)
                            tab3_cam = gr.Image(type="pil", label="Grad-CAM", height=230, interactive=False)
                            tab3_ig_map = gr.Image(type="pil", label="Integrated Gradients", height=230, interactive=False)
                        tab3_probs = gr.Label(num_top_classes=3, label="Probabilités")
                tab3_inputs = [tab3_image, tab3_model, tab3_temperature, tab3_epsilon]
                bind_tab_lazy(tab3_ui, tab3_inputs, run_tab3, tab3_inputs, [tab3_detail, tab3_perturbed, tab3_cam, tab3_ig_map, tab3_probs])

            with gr.Tab("04  Apprentissage continu", id="continu") as tab4_ui:
                gr.HTML(
                    _heading(
                        "THÈME 13 · S4",
                        "Apprendre trois défauts de plus sans oublier les trois premiers",
                        "Essayez les stratégies dans l'ordre : sans protection tout s'efface, EWC seul ne suffit pas, le rejeu fonctionne.",
                    ),
                    elem_classes="tv-plain",
                )
                with gr.Row():
                    with gr.Column(scale=4, min_width=340):
                        ewc_strategy = gr.Radio(
                            choices=[
                                ("Sans protection", "Ajustement naïf (sans mémoire)"),
                                ("EWC", "EWC régularisé (paramètre λ)"),
                                ("EWC + rejeu", "EWC + Replay mémoire"),
                                ("Rejeu seul", "Replay d'expérience seul"),
                            ],
                            value="Ajustement naïf (sans mémoire)",
                            label="Stratégie",
                        )
                        ewc_lambda = gr.Radio(
                            choices=[(f"λ = {value:g}", i) for i, value in enumerate(EWC_LAMBDAS)],
                            value=2, label="Force de la pénalité EWC", visible=False,
                        )
                        # An old class: the forgetting shows at once.
                        ewc_image = image_input(SAMPLE_IMAGES[0][0] if SAMPLE_IMAGES else None)
                    with gr.Column(scale=7):
                        with gr.Row():
                            with gr.Column(scale=3, min_width=300):
                                ewc_plot = gr.Plot(show_label=False)
                            with gr.Column(scale=2, min_width=240):
                                ewc_metrics = gr.Markdown(elem_classes="tv-metrics")
                        ewc_probs = gr.Label(num_top_classes=3, label="Réponse du modèle sur cette image")
                with gr.Accordion("Comparer les sept stratégies", open=False):
                    gr.Dataframe(
                        headers=["Stratégie", "λ", "Exactitude", "Anciennes classes", "Nouvelles classes", "Oubli", "ECE"],
                        value=ewc_tab.comparison_table(),
                        interactive=False,
                    )
                ewc_strategy.change(
                    lambda strategy: gr.update(visible=strategy == "EWC régularisé (paramètre λ)"),
                    inputs=ewc_strategy, outputs=ewc_lambda, show_progress="hidden",
                )
                bind_tab_lazy(
                    tab4_ui,
                    [ewc_strategy, ewc_lambda],
                    render_ewc_panel,
                    [ewc_strategy, ewc_lambda], [ewc_metrics, ewc_plot],
                )
                ewc_inputs = [ewc_image, ewc_strategy, ewc_lambda]
                bind_tab_lazy(tab4_ui, ewc_inputs, lambda *values: ewc_tab.predict(*values)[0], ewc_inputs, ewc_probs)

            with gr.Tab("05  Ligne de tri 3D (bonus)", id="ligne"):
                gr.HTML(
                    _heading(
                        "BONUS",
                        "La même décision, sur une ligne de tri",
                        "24 tôles défilent, dont 17 portent une vraie image de test analysée par le modèle S2. La mécanique est simulée.",
                    )
                    + f"""
                    <div class="tv-dispatch-panel tv-plain">
                      <a href="factory-line" target="_blank" rel="noopener" class="tv-launch-btn">Ouvrir la ligne de tri {LINE_ICON}</a>
                      <div class="tv-spec-grid">
                        <div class="tv-spec-item"><div class="tv-spec-key">Seuil de confiance</div><div class="tv-spec-val tv-warn">{tau_gate * 100:.2f} %</div>
                          <div class="tv-spec-desc">{gate_text}</div></div>
                        <div class="tv-spec-item"><div class="tv-spec-key">Au-dessus du seuil</div><div class="tv-spec-val tv-good">Tri automatique</div>
                          <div class="tv-spec-desc">La tôle est poussée vers la baie de son défaut : retouche, outillage ou rebut</div></div>
                        <div class="tv-spec-item"><div class="tv-spec-key">En dessous, ou image anormale</div><div class="tv-spec-val tv-bad">Opérateur</div>
                          <div class="tv-spec-desc">La ligne s'arrête et vous décidez. Si le CNN hésite, CLIP donne un deuxième avis</div></div>
                      </div>
                      <div class="tv-kbd-list">
                        <span><kbd>1</kbd> à <kbd>9</kbd> vues caméra</span><span><kbd>Espace</kbd> pause</span><span><kbd>.</kbd> pas à pas</span><span><kbd>A</kbd> valider, <kbd>R</kbd> éjecter, <kbd>C</kbd> suivre CLIP</span>
                        <span><kbd>Clic droit</kbd> déplacer</span><span><kbd>Molette</kbd> zoom</span>
                      </div>
                    </div>
                    """,
                    elem_classes="tv-plain",
                )

        # S2 opens the audit without attack, S3 with it.
        for button, target, epsilon in shortcuts:
            button.click(
                lambda target=target, epsilon=epsilon: (gr.Tabs(selected=target), epsilon),
                outputs=[tabs, tab3_epsilon], show_progress="hidden",
            )

        gr.HTML(
            """
            <div class="tv-footer tv-plain">
              <div>TrustVision &middot; ENSA de Fès &middot; IA Avancée</div>
              <div>Yassine Elboukili &middot; Mohammed Boukharta &middot; Oussama El Hilali</div>
            </div>
            """,
            elem_classes="tv-plain",
        )

    def preload() -> None:
        """Loads every model, so that nothing is left to load during the demo."""
        if FIRST_IMAGE is None:
            return
        with Image.open(FIRST_IMAGE) as image:
            rgb = image.convert("RGB")
        clip_tab.analyze(rgb, PROMPT_TEMPLATES["P1_Minimal"])
        run_tab3(rgb, "adv", round(s2_temp, 2), 0.03)
        for choice in simclr_tab.choices:
            simclr_tab.predict(rgb, choice)
        for strategy, key in EWC_STRATEGIES.items():
            indices = range(len(EWC_LAMBDAS)) if key is None else (0,)
            for index in indices:
                ewc_tab.predict(rgb, strategy, index)

    demo.preload = preload
    demo.make_shared_inspector = make_shared_inspector

    # Notebooks start the demo with launch() instead of create_app().
    launch = demo.launch

    def launch_with_line(*args, prevent_thread_lock: bool = False, **kwargs):
        result = launch(*args, prevent_thread_lock=True, **kwargs)
        add_line_routes(demo.app, root, inspector=make_shared_inspector())
        if not prevent_thread_lock:
            demo.block_thread()
        return result

    demo.launch = launch_with_line
    return demo


def add_line_routes(
    app: FastAPI,
    root: Union[str, Path] = ROOT,
    inspector: Optional[LineInspector] = None,
) -> None:
    """Serves the 3D line on /factory-line and the inspection it calls on /predict."""
    root_path = Path(root)
    add_predict_route(app, inspector if inspector is not None else LineInspector(root_path))

    @app.api_route("/factory-line", methods=["GET", "HEAD"])
    def serve_factory_line():
        html_path = root_path / "factory_line/index.html"
        if not html_path.exists():
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="3D sorting line bundle not found")
        # Without this, browsers keep showing an older build of the line.
        return FileResponse(html_path, media_type="text/html", headers={"Cache-Control": "no-cache"})


def create_app(root: Union[str, Path] = ROOT, preload: bool = False) -> FastAPI:
    """FastAPI app: 3D line on /factory-line, inspection on /predict, Gradio on /."""
    demo = build_demo(root)
    if preload:
        demo.preload()
    app = FastAPI(title="TrustVision")
    add_line_routes(app, root, inspector=demo.make_shared_inspector())
    return gr.mount_gradio_app(app, demo, path="/")


def main() -> None:
    import uvicorn

    host = os.environ.get("TRUSTVISION_HOST", "127.0.0.1")
    port = int(os.environ.get("TRUSTVISION_PORT", "7860"))
    print("TrustVision : chargement des modèles...")
    app = create_app(preload=True)
    print(f"TrustVision : prêt sur http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
