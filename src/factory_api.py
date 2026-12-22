"""
TrustVision - Inspection service for the 3D sorting line (src/factory_api.py)

Runs the calibrated S2 model and the OOD gate on one plate image and returns the
decision the line acts on. The /predict route and the dataset builder both use it,
so live and pre-computed results follow exactly the same rules.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]

# Confidence needed to sort a plate without an operator (tau_95 of the S0 probe).
TAU_GATE = 0.9940
CLASS_CODES = {
    "crazing": "Cr",
    "inclusion": "In",
    "patches": "Pa",
    "pitted_surface": "PS",
    "rolled-in_scale": "RS",
    "scratches": "Sc",
}
HEATMAP_SIZE = 28
MAX_DATA_URL_CHARS = 4_000_000
MAX_IMAGE_SIDE = 4096


class InspectionRequest(BaseModel):
    captureId: str = Field(max_length=64)
    imageDataUrl: str = Field(max_length=MAX_DATA_URL_CHARS)


def decode_data_url(data_url: str) -> Image.Image:
    """Decodes a base64 PNG or JPEG data URL into an RGB image."""
    header, _, body = data_url.partition(",")
    if header not in ("data:image/png;base64", "data:image/jpeg;base64") or not body:
        raise ValueError("Expected a base64 PNG or JPEG data URL")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(body, validate=True)))
        if max(image.size) > MAX_IMAGE_SIDE:
            raise ValueError("Image is too large")
        return image.convert("RGB")
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Unreadable image") from exc


def route(confidence: float, is_ood: bool, tau: float = TAU_GATE) -> str:
    """
    NEU-CLS only contains defects, so the model can never declare a plate sound:
    a confident defect is ejected to its bay, anything else goes to the operator.
    """
    return "review" if is_ood or confidence < tau else "reject"


class LineInspector:
    """Loads the S2 auditor on first use and serialises access to its hooks."""

    def __init__(self, root: Union[str, Path] = ROOT, auditor: Optional[Any] = None):
        self.root = Path(root)
        self._auditor = auditor
        self._lock = threading.Lock()
        with open(self.root / "results/s2_calibration.json", encoding="utf-8") as f:
            self.temperature = float(json.load(f)["temperature_scaling"]["optimal_temperature_T"])

    def _get_auditor(self):
        if self._auditor is None:
            from src.gradio_tab3 import TrustVisionTab3Auditor

            self._auditor = TrustVisionTab3Auditor(
                base_checkpoint=str(self.root / "checkpoints/cnn_base_seed42.pt"),
                adv_checkpoint=None,
                base_ood_checkpoint=str(self.root / "checkpoints/ood_base_seed42.pt"),
            )
        return self._auditor

    def inspect(self, image: Image.Image) -> Dict[str, Any]:
        with self._lock:
            result = self._get_auditor().audit(
                image, temperature=self.temperature, epsilon=0.0, model_type="base", include_ig=False
            )
        is_ood = bool(result["is_ood"])
        code = CLASS_CODES.get(result["predicted_class"])
        cam = torch.from_numpy(np.asarray(result["grad_cam_map"], dtype=np.float32))[None, None]
        cam = F.interpolate(cam, size=(HEATMAP_SIZE, HEATMAP_SIZE), mode="bilinear", align_corners=False)
        return {
            "predictedClass": code,
            "confidence": float(result["confidence"]),
            "disposition": route(float(result["confidence"]), is_ood),
            "isOod": is_ood,
            "oodReason": result["ood_reason"],
            "threshold": TAU_GATE,
            "latencyMs": float(result["latency_ms"]),
            "heatmap": {
                "width": HEATMAP_SIZE,
                "height": HEATMAP_SIZE,
                "values": [round(float(v), 3) for v in cam.clamp(0.0, 1.0).flatten()],
                "method": "Grad-CAM (Conv4)",
            }
            if code
            else None,
        }


def add_predict_route(app: FastAPI, inspector: LineInspector) -> None:
    """Registers POST /predict. Must be called before Gradio is mounted on '/'."""

    @app.post("/predict")
    def predict(request: InspectionRequest) -> Dict[str, Any]:
        try:
            image = decode_data_url(request.imageDataUrl)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"captureId": request.captureId, **inspector.inspect(image)}
