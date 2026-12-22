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

import json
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
from src.eval import load_model_checkpoint
from src.factory_api import TAU_GATE, LineInspector, add_predict_route
# Backward-compatibility shim for gradio 4.44.1 under huggingface_hub >= 1.0.0
try:
    import huggingface_hub
    if not hasattr(huggingface_hub, "HfFolder"):
        class _HfFolderShim:
            @staticmethod
            def get_token():
                return getattr(huggingface_hub, "get_token", lambda: None)()
            @staticmethod
            def save_token(token):
                pass
            @staticmethod
            def delete_token():
                pass
        huggingface_hub.HfFolder = _HfFolderShim
except Exception:
    pass

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]

S1_PROBE_PATTERN = "checkpoints/s1_simclr_probe_{fraction}pct.pt"
S1_SCRATCH_PATTERN = "checkpoints/s1_scratch_{fraction}pct.pt"

EWC_STRATEGIES = {
    "EWC régularisé (paramètre λ)": None,
    "EWC + Replay mémoire (λ = 10)": "ewc_replay",
    "Replay d'expérience seul": "replay",
    "Ajustement naïf (sans mémoire)": "naive",
}
STRATEGY_TITLES = {"naive": "Sans protection", "ewc_replay": "EWC + rejeu", "replay": "Rejeu seul"}
EWC_LAMBDAS = [0.1, 1.0, 10.0, 100.0]

# Loading CLIP changes how PyTorch creates weights for every thread, so models load one at a time.
MODEL_LOCK = threading.Lock()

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
.gradio-container .gallery:not(.container) { display: grid !important; grid-template-columns: repeat(6, 1fr); gap: 8px !important; }
.gradio-container .gallery-item > * { display: block !important; width: 100% !important; height: auto !important; aspect-ratio: 1; }
.gradio-container .gallery-item img { width: 100% !important; height: 100% !important; object-fit: cover; }
.gradio-container .gallery-item { position: relative; padding-bottom: 19px !important; border: 0 !important; background: transparent !important; overflow: visible !important; }
.gradio-container .gallery-item::after { position: absolute; left: 0; bottom: 0; font: 10.5px var(--tv-sans); color: var(--tv-muted); white-space: nowrap; }
.gradio-container .gallery-item:nth-child(1)::after { content: "crazing"; }
.gradio-container .gallery-item:nth-child(2)::after { content: "inclusion"; }
.gradio-container .gallery-item:nth-child(3)::after { content: "patches"; }
.gradio-container .gallery-item:nth-child(4)::after { content: "pitted_surf."; }
.gradio-container .gallery-item:nth-child(5)::after { content: "rolled-in"; }
.gradio-container .gallery-item:nth-child(6)::after { content: "scratches"; }

/* Tables written in Markdown */
.gradio-container .tv-metrics { padding: 14px 18px !important; }
.gradio-container .tv-metrics table { width: 100%; border: 0 !important; margin: 6px 0 0 !important; }
.gradio-container .tv-metrics :is(th, td) { border: 0 !important; border-bottom: 1px solid var(--tv-border) !important; padding: 7px 2px !important; font-size: 13.5px; }
.gradio-container .tv-metrics :is(th, td):last-child { text-align: right; }
.gradio-container .tv-metrics thead { display: none; }

/* The two verdicts, side by side */
.tv-verdicts { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.tv-verdict { background: var(--tv-surface); border: 1px solid var(--tv-border); border-radius: 6px; padding: 14px 16px; }
.tv-verdict.shown { border-color: #715034; }
.tv-verdict .tv-value { font-size: 23px; margin: 3px 0 9px; }
.tv-verdict .tv-value small { margin-left: 8px; font-size: 15px; font-weight: 560; letter-spacing: 0; color: var(--tv-muted); }
.tv-verdict p { margin: 7px 0 0 !important; font-size: 12.5px; color: var(--tv-muted); }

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
    """Uses calibrated metrics only when the no-harm guard accepted the fit."""
    calibrated = metrics.get("calibrated") or {}
    if calibrated.get("calibration_accepted", True):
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
    ax.set_ylim(0, 115 if ylabel == "%" else max(values) * 1.18)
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

    def _ensure_model(self, prompt: str) -> None:
        from src.clip_attn import build_text_embeddings_for_prompts, load_clip

        if self.model is None:
            self.model, self.processor = load_clip(device=self.device)
        if self.text_features is None or prompt != self.current_prompt:
            self.text_features = build_text_embeddings_for_prompts(
                self.model,
                self.processor,
                prompt,
                class_names=NEU_CLASSES,
                device=self.device,
            )
            self.current_prompt = prompt

    def analyze(self, image, prompt: str) -> Tuple[Optional[Image.Image], Optional[Dict[str, float]], str]:
        if image is None:
            return None, None, "Choisissez ou glissez une image pour lancer l'analyse."
        try:
            from src.clip_attn import extract_cls_patch_attention, extract_tensor_features

            with MODEL_LOCK:
                self._ensure_model(prompt)
            pil = _to_pil(image).resize((224, 224), Image.BICUBIC)
            tensor = transforms.ToTensor()(pil).unsqueeze(0).to(self.device)

            attention = extract_cls_patch_attention(
                self.model, tensor, layer_idx=None, device=self.device
            )[0].mean(axis=0)
            overlay = _overlay_heatmap(pil, attention, alpha=0.45, colormap="jet")

            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
            with torch.no_grad():
                raw = self.model.get_image_features((tensor - mean) / std)
                features = extract_tensor_features(raw)
                features = features / features.norm(dim=-1, keepdim=True)
                logits = self.model.logit_scale.exp() * features @ self.text_features.t()
                probs = F.softmax(logits, dim=1).squeeze(0).cpu()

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
            return None, None, f"Initialisation CLIP indisponible dans cet environnement ({type(exc).__name__}: {exc}). Métriques de référence dans `results/s0_clip.json`."


# ---------------------------------------------------------------------------
# Tab 2 - SimCLR label efficiency
# ---------------------------------------------------------------------------

class SimCLRTab:
    def __init__(self, root: Path):
        self.root = root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data = _read_json(root / "results/s1_simclr.json")
        checkpoint_metrics_path = root / "results/s1_checkpoint_metrics.json"
        self.checkpoint_metrics = (
            _read_json(checkpoint_metrics_path) if checkpoint_metrics_path.exists() else {}
        )
        # Same CNN trained for 200 steps: 15 epochs on 12 images are only 15 steps.
        check_path = root / "results/s1_scratch_check.json"
        budgets = _read_json(check_path)["budgets"] if check_path.exists() else {}
        self.control = {k: v["scratch_accuracy"]["42"] for k, v in budgets.items()}
        self.models: Dict[str, torch.nn.Module] = {}
        self.choices = self._build_choices()

    def _display_acc(self, fraction: str, method: str, fallback: float) -> float:
        """Uses the re-evaluated checkpoint accuracy when available."""
        record = (
            self.checkpoint_metrics.get("checkpoints", {})
            .get(fraction, {})
            .get(method, {})
        )
        value = record.get("acc")
        return float(value) if value is not None else float(fallback)

    def _build_choices(self) -> Dict[str, str]:
        choices: Dict[str, str] = {}
        simclr = self.data["simclr"]["label_fractions"]
        scratch = self.data["supervised_from_scratch"]["label_fractions"]
        for fraction in ("1pct", "5pct", "10pct", "100pct"):
            if fraction not in simclr:
                continue
            path = self.root / S1_PROBE_PATTERN.format(fraction=fraction.replace("pct", ""))
            acc = self._display_acc(fraction, "probe", simclr[fraction]["acc"])
            share = fraction.replace("pct", " %")
            label = f"SimCLR, {share} des étiquettes : {acc * 100:.2f} %"
            if path.exists():
                choices[label] = str(path)
            if fraction in scratch:
                scratch_path = self.root / S1_SCRATCH_PATTERN.format(fraction=fraction.replace("pct", ""))
                scratch_acc = self._display_acc(fraction, "scratch", scratch[fraction]["acc"])
                label_s = f"CNN depuis zéro, {share} des étiquettes : {scratch_acc * 100:.2f} %"
                if scratch_path.exists():
                    choices[label_s] = str(scratch_path)
        return choices

    def label_efficiency_figure(self) -> plt.Figure:
        keys = [k for k in ("1pct", "5pct", "10pct", "100pct") if k in self.data["simclr"]["label_fractions"]]
        xs = [int(k.replace("pct", "")) for k in keys]
        sim = [self.data["simclr"]["label_fractions"][k]["acc"] * 100 for k in keys]
        scratch_data = self.data["supervised_from_scratch"]["label_fractions"]
        scratch = [scratch_data[k]["acc"] * 100 for k in keys]

        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=140, facecolor=SURFACE)
        for ax in axes:
            _style_axes(ax)

        # Subplot 1: Accuracy
        axes[0].plot(xs, sim, marker="o", linewidth=2.5, markersize=6, color=AMBER, label="SimCLR + sonde")
        axes[0].plot(xs, scratch, marker="s", linewidth=2.5, markersize=6, color=STEEL_BLUE, label="CNN depuis zéro, 15 époques")
        if self.control:
            ys = [self.control[k] * 100 for k in ("1pct", "5pct")]
            axes[0].plot([1, 5], ys, marker="D", linewidth=2.5, markersize=6, color=MINT, label="CNN depuis zéro, 200 pas")
        axes[0].set_xscale("log")
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels([f"{x}%" for x in xs])
        axes[0].set_xlabel("Part des étiquettes utilisées")
        axes[0].set_ylabel("Exactitude test (%)")
        axes[0].set_title("Exactitude selon la part d'étiquettes", fontweight="bold", fontsize=11, pad=10)
        leg1 = axes[0].legend(fontsize=8, facecolor=SURFACE_UP, edgecolor=STRONG_BORDER)
        for text in leg1.get_texts():
            text.set_color(INK)

        # Subplot 2: ECE Calibration
        sim_ece = [
            (self.data["simclr"]["label_fractions"][k].get("calibrated") or {}).get(
                "ece", self.data["simclr"]["label_fractions"][k]["ece"]
            )
            for k in keys
        ]
        scratch_ece = [
            (scratch_data[k].get("calibrated") or {}).get("ece", scratch_data[k]["ece"])
            for k in keys
        ]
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
            + _cell("Défaut prédit", pred)
            + _cell("Modèle chargé", Path(path).name, "mono")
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
        self.data = _read_json(root / "results/s4_ewc.json")
        self.strategies = self.data["strategies"]
        self.models: Dict[str, torch.nn.Module] = {}

    def resolve(self, strategy_label: str, lambda_index: int) -> Tuple[str, Dict[str, Any], str]:
        lambda_value = EWC_LAMBDAS[int(round(lambda_index))]
        if strategy_label == "EWC régularisé (paramètre λ)":
            key = f"ewc_lambda_{lambda_value:g}"
            title = f"EWC, λ = {lambda_value:g}"
        else:
            key = EWC_STRATEGIES[strategy_label]
            title = STRATEGY_TITLES[key]
        if key is None or key not in self.strategies:
            key = "ewc_replay"
            title = STRATEGY_TITLES[key]
        strategy = self.strategies[key]
        return key, strategy, title

    def metrics_markdown(self, strategy_label: str, lambda_index: int) -> str:
        key, strategy, title = self.resolve(strategy_label, lambda_index)
        metrics = strategy["metrics"]
        return _metric_markdown(metrics, title)

    def bar_figure(self, strategy_label: str, lambda_index: int) -> plt.Figure:
        _, strategy, title = self.resolve(strategy_label, lambda_index)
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
            + _cell("Défaut prédit", pred)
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
    stages = {r["stage"]: r for r in _read_json(root / "results/cross_effects_table.json")["rows"]}
    replay = _read_json(root / "results/s4_ewc.json")["strategies"]["replay"]["metrics"]
    replay = {**_effective_metrics(replay), "rob_acc_003": replay["rob_acc_003"]}
    defended = {
        **stages["S3_CNN_Adversarial_Defense"],
        "ece": _read_json(root / "results/q3/audit.json")["models"]["S3_CNN_Adv"]["calibrated"]["ece"],
    }
    names = [
        ("S0  CLIP + sonde linéaire", stages["S0_CLIP_LinearProbe"], "Précis, mais lent et fragile"),
        ("S1  SimCLR + sonde", stages["S1_SimCLR"], "Au niveau du CNN, pas au-dessus"),
        ("S2  CNN standard", stages["S2_CNN_Base_Calibrated"], "Le modèle principal"),
        ("S3  CNN défendu", defended, "Résiste à FGSM, perd 4 points"),
        ("S4  Rejeu seul", replay, "Apprend 3 classes de plus, ne résiste à rien"),
        ("S4  EWC + rejeu", stages["S4_EWC_Continual"], "EWC gêne les nouvelles classes"),
    ]
    return [(name, m["acc"], m["ece"], m["rob_acc_003"], text) for name, m, text in names]


def _overview_table(root: Path) -> str:
    rows = _overview_rows(root)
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
        "ECE après calibration, sauf EWC + rejeu (calibration refusée).</div></div>"
    )


def build_demo(root: Union[str, Path] = ROOT):
    """Overview plus five tabs: inputs on the left, results on the right, updated on every change."""
    from src.clip_attn import PROMPT_TEMPLATES

    root = Path(root)
    clip_tab = ClipAttentionTab(root)
    simclr_tab = SimCLRTab(root)
    ewc_tab = EWCTab(root)
    auditor_holder: Dict[str, Any] = {}

    def get_auditor():
        with MODEL_LOCK:
            if "auditor" not in auditor_holder:
                from src.gradio_tab3 import TrustVisionTab3Auditor

                auditor_holder["auditor"] = TrustVisionTab3Auditor(
                    base_checkpoint=str(root / "checkpoints/cnn_base_seed42.pt"),
                    adv_checkpoint=str(root / "checkpoints/cnn_adv_seed42.pt"),
                    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                )
        return auditor_holder["auditor"]

    def verdict(result: Dict[str, Any], name: str, shown: bool) -> str:
        confidence = result["confidence"]
        if result.get("is_ood"):
            decision = '<span class="tv-pill bad">OPÉRATEUR</span><p>Le filtre juge l\'image anormale.</p>'
        elif confidence >= TAU_GATE:
            decision = f'<span class="tv-pill good">TRI AUTOMATIQUE</span><p>Confiance au-dessus du seuil de {TAU_GATE * 100:.2f} %.</p>'
        else:
            decision = f'<span class="tv-pill warn">OPÉRATEUR</span><p>Confiance sous le seuil de {TAU_GATE * 100:.2f} %.</p>'
        return (
            f'<div class="tv-verdict{" shown" if shown else ""}"><div class="tv-key">{name}</div>'
            f'<div class="tv-value">{result["predicted_class"]}<small>{confidence * 100:.2f} %</small></div>{decision}</div>'
        )

    def run_tab3(image, model_type, temperature, epsilon):
        if image is None:
            return "Choisissez une image pour lancer l'analyse.", None, None, None, None
        try:
            base = _to_pil(image)
            results = {
                key: get_auditor().audit(
                    base, temperature=float(temperature), epsilon=float(epsilon), model_type=key, include_ig=key == model_type
                )
                for key in ("base", "adv")
            }
            shown = results[model_type]
            seen = _to_pil(shown["perturbed_image"])
            cards = "".join(
                verdict(results[key], name, key == model_type)
                for key, name in (("base", "CNN standard (S2)"), ("adv", "CNN défendu (S3)"))
            )
            return (
                f'<div class="tv-verdicts">{cards}</div>',
                seen.resize((288, 288), Image.NEAREST),
                _overlay_heatmap(base, shown["grad_cam_map"], alpha=0.45, colormap="jet"),
                _overlay_heatmap(base, shown["integrated_gradients_map"], alpha=0.45, colormap="magma"),
                shown["class_probabilities"],
            )
        except Exception as exc:
            return f"L'analyse a échoué ({type(exc).__name__}: {exc}).", None, None, None, None

    def image_input(first: Optional[str] = FIRST_IMAGE) -> gr.Image:
        image = gr.Image(value=first, type="pil", label="Image à analyser", height=210, sources=["upload", "clipboard"])
        if SAMPLE_IMAGES:
            gr.Examples(examples=SAMPLE_IMAGES, inputs=image, label="Images de test, avec leur vraie classe")
        return image

    def live(components, fn, inputs, outputs) -> None:
        """Runs fn when the page opens and whenever one of the components changes."""
        gr.on(
            [demo.load, *(c.change for c in components)],
            fn, inputs=inputs, outputs=outputs, trigger_mode="always_last", show_progress="minimal",
        )

    device_name = "GPU" if torch.cuda.is_available() else "CPU"
    with gr.Blocks(
        title="TrustVision | Console d'inspection",
        theme=_build_theme(),
        css=CUSTOM_CSS,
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
                steps = [
                    ("S0", "CLIP", "99.44 %", "avec une sonde linéaire, contre 25.56 % à partir de phrases", "clip", "Tester des phrases"),
                    ("S1", "SimCLR", "73.24 %", "avec 12 images étiquetées. Un CNN assez entraîné fait aussi bien : 73.70 %", "simclr", "Voir les courbes"),
                    ("S2", "CNN calibré", "98.06 %", "avec 390 438 paramètres, et une confiance fiable (ECE 0.0121)", "confiance", "Analyser une image"),
                    ("S3", "CNN défendu", "76.11 %", "sous attaque FGSM, contre 21.11 % sans défense. Face à PGD : 30.00 %", "confiance", "Lancer l'attaque"),
                    ("S4", "3 → 6 classes", "93.06 %", "en gardant 40 images par ancienne classe. Avec EWC en plus : 86.39 %", "continu", "Comparer"),
                ]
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

            with gr.Tab("01  CLIP et attention", id="clip"):
                gr.HTML(
                    _heading(
                        "THÈMES 1 ET 4 · S0",
                        "CLIP voit les défauts, mais ne sait pas les nommer",
                        "Changez la phrase : la réponse bouge, sans devenir fiable. La carte montre où CLIP porte son attention.",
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
                    with gr.Column(scale=7):
                        with gr.Row():
                            clip_overlay = gr.Image(type="pil", label="Attention de CLIP, moyenne des 12 couches", height=330, interactive=False)
                            clip_scores = gr.Label(num_top_classes=6, label="Réponse de CLIP")
                        clip_note = gr.HTML(elem_classes="tv-plain")
                live([clip_image, clip_prompt], clip_tab.analyze, [clip_image, clip_prompt], [clip_overlay, clip_scores, clip_note])

            with gr.Tab("02  SimCLR", id="simclr"):
                gr.HTML(
                    _heading(
                        "THÈME 8 · S1",
                        "SimCLR ne bat pas un CNN entraîné assez longtemps",
                        "15 époques sur 12 images ne font que 15 pas de gradient. Avec 200 pas, le CNN rattrape SimCLR (losanges verts).",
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
                live(
                    [simclr_image, simclr_choice],
                    lambda image, choice: simclr_tab.predict(image, choice)[0],
                    [simclr_image, simclr_choice], simclr_probs,
                )

            with gr.Tab("03  Confiance et attaque", id="confiance"):
                gr.HTML(
                    _heading(
                        "THÈMES 9 ET 11 · S2 ET S3",
                        "Une image, deux modèles, une décision",
                        "Augmentez ε et regardez qui se trompe. Ces six images montrent bien l'effet ; sur tout le test, le CNN défendu garde 76 % à ε = 0.03.",
                    ),
                    elem_classes="tv-plain",
                )
                with gr.Row():
                    with gr.Column(scale=4, min_width=340):
                        tab3_image = image_input()
                        with gr.Row():
                            tab3_epsilon = gr.Slider(0.0, 0.10, value=0.0, step=0.005, label="Attaque ε", min_width=150)
                            tab3_temperature = gr.Slider(0.1, 3.0, value=0.93, step=0.01, label="Température T", min_width=150)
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
                live(tab3_inputs, run_tab3, tab3_inputs, [tab3_detail, tab3_perturbed, tab3_cam, tab3_ig_map, tab3_probs])

            with gr.Tab("04  Apprentissage continu", id="continu"):
                gr.HTML(
                    _heading(
                        "THÈME 13 · S4",
                        "Apprendre trois défauts de plus sans oublier les trois premiers",
                        "Essayez les stratégies dans l'ordre : sans protection tout s'efface, EWC en sauve peu, le rejeu suffit.",
                    ),
                    elem_classes="tv-plain",
                )
                with gr.Row():
                    with gr.Column(scale=4, min_width=340):
                        ewc_strategy = gr.Radio(
                            choices=[
                                ("Sans protection", "Ajustement naïf (sans mémoire)"),
                                ("EWC", "EWC régularisé (paramètre λ)"),
                                ("EWC + rejeu", "EWC + Replay mémoire (λ = 10)"),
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
                live(
                    [ewc_strategy, ewc_lambda],
                    lambda strategy, index: (ewc_tab.metrics_markdown(strategy, index), ewc_tab.bar_figure(strategy, index)),
                    [ewc_strategy, ewc_lambda], [ewc_metrics, ewc_plot],
                )
                ewc_inputs = [ewc_image, ewc_strategy, ewc_lambda]
                live(ewc_inputs, lambda *values: ewc_tab.predict(*values)[0], ewc_inputs, ewc_probs)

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
                        <div class="tv-spec-item"><div class="tv-spec-key">Seuil de confiance</div><div class="tv-spec-val tv-warn">99.40 %</div>
                          <div class="tv-spec-desc">70 % des images de test triées seules, sans aucune des 7 erreurs du modèle</div></div>
                        <div class="tv-spec-item"><div class="tv-spec-key">Au-dessus du seuil</div><div class="tv-spec-val tv-good">Tri automatique</div>
                          <div class="tv-spec-desc">La tôle est poussée vers la baie de son défaut : retouche, outillage ou rebut</div></div>
                        <div class="tv-spec-item"><div class="tv-spec-key">En dessous, ou image anormale</div><div class="tv-spec-val tv-bad">Opérateur</div>
                          <div class="tv-spec-desc">La ligne s'arrête et attend votre décision</div></div>
                      </div>
                      <div class="tv-kbd-list">
                        <span><kbd>1</kbd> à <kbd>9</kbd> vues caméra</span><span><kbd>Espace</kbd> pause</span><span><kbd>.</kbd> pas à pas</span>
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
        image = Image.open(FIRST_IMAGE)
        clip_tab.analyze(image, PROMPT_TEMPLATES["P1_Minimal"])
        run_tab3(image, "adv", 0.93, 0.03)
        for choice in simclr_tab.choices:
            simclr_tab.predict(image, choice)
        for strategy in EWC_STRATEGIES:
            for index in range(len(EWC_LAMBDAS)):
                ewc_tab.predict(image, strategy, index)

    demo.preload = preload

    # Notebooks start the demo with launch() instead of create_app().
    launch = demo.launch

    def launch_with_line(*args, prevent_thread_lock: bool = False, **kwargs):
        result = launch(*args, prevent_thread_lock=True, **kwargs)
        add_line_routes(demo.app, root)
        if not prevent_thread_lock:
            demo.block_thread()
        return result

    demo.launch = launch_with_line
    return demo


def add_line_routes(app: FastAPI, root: Union[str, Path] = ROOT) -> None:
    """Serves the 3D line on /factory-line and the inspection it calls on /predict."""
    add_predict_route(app, LineInspector(root))

    @app.api_route("/factory-line", methods=["GET", "HEAD"])
    def serve_factory_line():
        html_path = ROOT / "factory_line/index.html"
        # Without this, browsers keep showing an older build of the line.
        return FileResponse(html_path, media_type="text/html", headers={"Cache-Control": "no-cache"})


def create_app(root: Union[str, Path] = ROOT, preload: bool = False) -> FastAPI:
    """FastAPI app: 3D line on /factory-line, inspection on /predict, Gradio on /."""
    demo = build_demo(root)
    if preload:
        demo.preload()
    app = FastAPI(title="TrustVision")
    add_line_routes(app, root)
    return gr.mount_gradio_app(app, demo, path="/")


def main() -> None:
    import uvicorn

    print("TrustVision : chargement des modèles...")
    app = create_app(preload=True)
    print("TrustVision : prêt sur http://localhost:7860")
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
