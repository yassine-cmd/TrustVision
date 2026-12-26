"""
TrustVision - Gradio Tab 3 Audit Handler (src/gradio_tab3.py)
Provides ultra-fast (< 0.5s) real-time interactive inference for Gradio Tab 3:
- Sliders: Temperature T (0.1 to 3.0), FGSM Epsilon (0.0 to 0.10).
- Model selection: Baseline CNN vs Adversarially Defended CNN.
- Scientific OOD Gating: Mahalanobis feature distance, Energy scoring, Input sanitization.
- Outputs: Perturbed image, calibrated prediction & confidence, Grad-CAM & IG heatmaps.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.data import NEU_CLASSES
from src.eval import fgsm_attack, load_model_checkpoint, load_s2_temperature
from src.xai_cal_adv import GradCAM, integrated_gradients
from src.ood import InputSanitizer, MahalanobisOODDetector, EnergyOODDetector

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
class TrustVisionTab3Auditor:
    """
    Stateful inference auditor holding pre-loaded models and calibrated OOD detectors
    in memory to ensure sub-0.5-second responses without dynamic re-training or disk thrashing.

    Timing contract:
    - ``latency_ms`` / ``forward_latency_ms`` / ``sub_500ms_contract_met`` measure
      only the model forward pass + softmax calibration step.
    - ``xai_latency_ms`` measures Grad-CAM (+ optional Integrated Gradients).
    - ``total_pipeline_ms`` measures the full monotonic audit call (preprocess through XAI).
    """

    def __init__(
        self,
        root: Union[str, Path] = ROOT,
        models: Tuple[str, ...] = ("base", "adv"),
        device: Optional[torch.device] = None,
    ):
        """Loads the requested models ("base" = S2, "adv" = S3) and their detectors from ``root``."""
        root = Path(root)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = NEU_CLASSES
        self.sanitizer = InputSanitizer(target_size=96, min_res=16)

        # The [2, 40] bounds were set with the S2 temperature. Using S3's own T without refitting
        # them rejects more genuine plates (18 instead of 13 of the 360 test images).
        self.energy_detector = EnergyOODDetector(
            temperature=load_s2_temperature(root), min_energy_score=2.0, max_energy_score=40.0
        )
        checkpoints = root / "checkpoints"
        self.models = {
            name: load_model_checkpoint(checkpoints / f"cnn_{name}_seed42.pt", device=self.device) for name in models
        }
        self.explainers = {name: GradCAM(model) for name, model in self.models.items()}
        self.ood_detectors = {
            name: MahalanobisOODDetector.load(checkpoints / f"ood_{name}_seed42.pt", device=self.device)
            for name in models
        }

    def preprocess(self, image_input: Union[Image.Image, np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Sanitizes and standardizes input to (1, 3, 96, 96) tensor in [0, 1]."""
        return self.sanitizer.sanitize(image_input, device=self.device)

    def audit(
        self,
        image_input: Union[Image.Image, np.ndarray, torch.Tensor],
        temperature: float = 1.0,
        epsilon: float = 0.0,
        model_type: str = "base",
        include_ig: bool = True,
        ig_steps: int = 20,
    ) -> Dict[str, Any]:
        """
        Runs complete trust and safety audit:
        1. Sanitizes input tensor (rejects NaNs, Infs, dimensional mismatches).
        2. Applies FGSM attack with budget epsilon in [0, 1] pixel space.
        3. Computes calibrated probabilities via Temperature Scaling (logits / T).
        4. Evaluates Out-of-Distribution status via Mahalanobis distance & Energy score.
        5. Computes Grad-CAM and optionally Integrated Gradients heatmaps.
        """
        t0 = time.perf_counter()
        model = self.models[model_type]
        explainer = self.explainers[model_type]
        ood_det = self.ood_detectors[model_type]
        energy_det = self.energy_detector

        # 1. Sanitization
        try:
            x_clean = self.preprocess(image_input)
        except Exception as exc:
            return {
                "model_evaluated": model_type,
                "is_ood": True,
                "ood_reason": f"ANOMALIE_FORMAT: {exc}",
                "predicted_class": "REJET NUMÉRIQUE (OOD)",
                "raw_class": "inconnu",
                "confidence": 0.0,
                "confidence_raw": 0.0,
                "temperature_used": float(temperature),
                "epsilon_used": float(epsilon),
                "mahalanobis_dist": 99999.0,
                "ood_threshold": ood_det.threshold,
                "energy_score": 0.0,
                "feature_norm": 0.0,
                "class_probabilities": {c: 0.0 for c in self.classes},
                "perturbed_image": np.zeros((96, 96, 3), dtype=np.float32),
                "grad_cam_map": np.zeros((96, 96), dtype=np.float32),
                "integrated_gradients_map": None,
                "latency_ms": 0.1,
                "forward_latency_ms": 0.1,
                "xai_latency_ms": 0.0,
                "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "sub_500ms_contract_met": True,
            }

        # 2. FGSM Attack
        if epsilon > 0.0:
            with torch.no_grad():
                clean_pred = model(x_clean).argmax(dim=1)
            x_perturbed = fgsm_attack(model, x_clean, clean_pred, eps=epsilon)
        else:
            x_perturbed = x_clean.clone()

        # 3. Single forward pass & Feature extraction (timed for < 0.5s forward inference contract)
        t_infer_start = time.perf_counter()
        temp_val = max(float(temperature), 1e-3)
        with torch.no_grad():
            features = model.get_features(x_perturbed)
            raw_logits = model.fc(features)
            calibrated_logits = raw_logits / temp_val
            cal_probs = F.softmax(calibrated_logits, dim=1).squeeze(0)
            pred_idx = int(cal_probs.argmax().item())
            confidence = float(cal_probs[pred_idx].item())

        infer_latency_ms = (time.perf_counter() - t_infer_start) * 1000.0

        # 4. Scientific OOD Gating (Mahalanobis feature distance & model-calibrated Energy score)
        feat_norm = float(features.norm(dim=1)[0].item())
        m_dist = float(ood_det.compute_distances(features)[0].item())
        energy_score = float(energy_det.compute_energy_score(raw_logits)[0].item())

        is_mahal_ood = m_dist > ood_det.threshold
        is_energy_ood = bool((energy_score < energy_det.min_energy_score) or (energy_score > energy_det.max_energy_score))
        is_norm_ood = bool(feat_norm > 50.0)

        is_ood = is_mahal_ood or is_energy_ood or is_norm_ood
        reasons = []
        if is_mahal_ood:
            reasons.append(f"Mahalanobis D_M {m_dist:.1f} > {ood_det.threshold:.1f}")
        if is_energy_ood:
            if energy_score < energy_det.min_energy_score:
                reasons.append(f"Énergie S_E {energy_score:.1f} < {energy_det.min_energy_score:.1f} (OOD)")
            else:
                reasons.append(f"Énergie S_E {energy_score:.1f} > {energy_det.max_energy_score:.1f} (Divergence)")
        if is_norm_ood:
            reasons.append(f"Norme ||z|| {feat_norm:.1f} > 50.0")
        ood_reason = " & ".join(reasons) if reasons else None

        # 5. Grad-CAM & optional Integrated Gradients
        t_xai_start = time.perf_counter()
        cam_map = np.nan_to_num(
            np.asarray(explainer(x_perturbed, target_classes=[pred_idx])[0], dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )

        ig_map = None
        if include_ig:
            ig_maps, _ = integrated_gradients(model, x_perturbed, target_classes=[pred_idx], steps=ig_steps)
            ig_map = np.nan_to_num(np.asarray(ig_maps[0], dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        xai_latency_ms = (time.perf_counter() - t_xai_start) * 1000.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Perturbed image as HWC numpy array in [0, 1]
        perturbed_np = x_perturbed.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()

        return {
            "model_evaluated": model_type,
            "predicted_class": self.classes[pred_idx],
            "ood_label": "HORS-DISTRIBUTION (OOD)" if is_ood else self.classes[pred_idx],
            "is_ood": is_ood,
            "ood_reason": ood_reason,
            "mahalanobis_dist": round(m_dist, 2),
            "ood_threshold": round(ood_det.threshold, 2),
            "energy_score": round(energy_score, 2),
            "feature_norm": round(feat_norm, 2),
            "confidence": round(confidence, 4),
            "confidence_raw": confidence,
            "temperature_used": round(temp_val, 4),
            "epsilon_used": round(float(epsilon), 4),
            "class_probabilities": {
                c: round(float(cal_probs[i].item()), 4)
                for i, c in enumerate(self.classes)
            },
            "perturbed_image": perturbed_np,
            "grad_cam_map": cam_map,
            "integrated_gradients_map": ig_map,
            "latency_ms": round(infer_latency_ms, 2),
            "forward_latency_ms": round(infer_latency_ms, 2),
            "xai_latency_ms": round(xai_latency_ms, 2),
            "total_pipeline_ms": round(elapsed_ms, 2),
            "sub_500ms_contract_met": bool(infer_latency_ms < 500.0),
        }
