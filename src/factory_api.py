"""
TrustVision - Inspection service for the 3D sorting line (src/factory_api.py)

Runs the calibrated S2 model and the OOD gate on one plate image and returns the
decision the line acts on. When S2 hesitates, CLIP (S0) gives the operator a second
opinion. The /predict route and the dataset builder both use it,
so live and pre-computed results follow exactly the same rules.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from src.eval import load_s2_temperature
from src.second_opinion import ClipSecondOpinion

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


def load_tau_gate(root: Union[str, Path] = ROOT) -> float:
    """Threshold set on the S2 calibration images by scripts/calibrate_line_threshold.py."""
    path = Path(root) / "results/line_threshold.json"
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


# Confidence needed to sort a plate without an operator.
TAU_GATE = load_tau_gate(ROOT)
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
    captureId: str = Field(min_length=1, max_length=64)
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
    """Loads (or shares) the S2 auditor on first use and serialises access to its hooks."""

    def __init__(
        self,
        root: Union[str, Path] = ROOT,
        auditor: Optional[Any] = None,
        auditor_provider: Optional[Callable[[], Any]] = None,
        lock: Optional[Any] = None,
        second_opinion: Optional[Any] = None,
    ):
        self.root = Path(root)
        self._auditor = auditor
        self._auditor_provider = auditor_provider
        self._lock = lock if lock is not None else threading.Lock()
        self.temperature = load_s2_temperature(self.root)
        self.tau_gate = load_tau_gate(self.root)
        self._second_opinion = second_opinion if second_opinion is not None else ClipSecondOpinion(self.root)

    def _get_auditor(self):
        if self._auditor is not None:
            return self._auditor
        if self._auditor_provider is not None:
            return self._auditor_provider()
        from src.gradio_tab3 import TrustVisionTab3Auditor

        self._auditor = TrustVisionTab3Auditor(root=self.root, models=("base",))
        return self._auditor

    def _ask_clip(self, image: Image.Image) -> Optional[Dict[str, Any]]:
        """CLIP only advises the operator, so the line keeps working without it."""
        try:
            with self._lock:
                opinion = self._second_opinion.predict(image)
        except OSError as exc:
            logger.warning("CLIP second opinion unavailable: %s", exc)
            return None
        return {"predictedClass": CLASS_CODES[opinion["predicted_class"]], "confidence": opinion["confidence"]}

    def inspect(self, image: Image.Image) -> Dict[str, Any]:
        with self._lock:
            result = self._get_auditor().audit(
                image, temperature=self.temperature, epsilon=0.0, model_type="base", include_ig=False
            )
        is_ood = bool(result["is_ood"])
        code = CLASS_CODES.get(result["predicted_class"])
        cam = torch.from_numpy(np.asarray(result["grad_cam_map"], dtype=np.float32))[None, None]
        cam = F.interpolate(cam, size=(HEATMAP_SIZE, HEATMAP_SIZE), mode="bilinear", align_corners=False)
        cam = torch.nan_to_num(cam, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        forward_ms = float(result["latency_ms"])
        total_ms = float(result.get("total_pipeline_ms", forward_ms))
        confidence_raw = float(result.get("confidence_raw", result["confidence"]))
        disposition = route(confidence_raw, is_ood, tau=self.tau_gate)
        # CLIP was not tested on abnormal images, so it only answers when S2 hesitates.
        second_opinion = self._ask_clip(image) if disposition == "review" and not is_ood else None
        return {
            "predictedClass": code,
            "confidence": float(result["confidence"]),
            "confidenceRaw": confidence_raw,
            "disposition": disposition,
            "secondOpinion": second_opinion,
            "isOod": is_ood,
            "oodReason": result["ood_reason"],
            "threshold": self.tau_gate,
            "latencyMs": total_ms,
            "forwardLatencyMs": forward_ms,
            "xaiLatencyMs": float(result.get("xai_latency_ms", 0.0)),
            "heatmap": {
                "width": HEATMAP_SIZE,
                "height": HEATMAP_SIZE,
                "values": [round(float(v), 3) for v in cam.flatten()],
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
        try:
            return {"captureId": request.captureId, **inspector.inspect(image)}
        except FileNotFoundError as exc:
            logger.error("Model checkpoint unavailable for /predict: %s", exc)
            raise HTTPException(status_code=503, detail="Model checkpoint unavailable") from exc
        except Exception as exc:
            logger.exception("Inspection failed on /predict")
            raise HTTPException(status_code=503, detail="Inspection service temporarily unavailable") from exc
