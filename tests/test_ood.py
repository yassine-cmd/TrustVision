"""
TrustVision - Automated Test Suite for Scientific OOD Detection & Input Sanitization
===================================================================================
Tests:
1. InputSanitizer numerical anomaly guards (NaN, Inf, dimensional bounds).
2. MahalanobisOODDetector feature distance thresholding & checkpoint serialization.
3. EnergyOODDetector free-energy scoring and anomaly limits.
4. The complete filter used by the application, and its latency (< 30 ms).
5. Interception of synthetic adversarial/OOD inputs (noise, checkerboard, random pictures).
"""

import json
from pathlib import Path
import time
import numpy as np
import pytest
import torch
from PIL import Image

from src.data import NEU_CLASSES
from src.eval import load_model_checkpoint
from src.gradio_tab3 import TrustVisionTab3Auditor
from src.ood import (
    InputSanitizer,
    MahalanobisOODDetector,
    EnergyOODDetector,
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "configs/splits.json"
CHECKPOINT_BASE = ROOT / "checkpoints/cnn_base_seed42.pt"
CHECKPOINT_OOD_BASE = ROOT / "checkpoints/ood_base_seed42.pt"


def _first_test_sample_path(seed: str = "42") -> Path:
    """Returns the first seed-42 test-split image path from configs/splits.json."""
    if not SPLITS_PATH.exists():
        return ROOT / "data/NEU-CLS/__missing_splits__"
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    rel = splits["seeds"][seed]["test_files"][0]
    return ROOT / "data/NEU-CLS" / rel


REAL_TEST_SAMPLE = _first_test_sample_path("42")


# ==============================================================================
# 1. Input Sanitizer Tests
# ==============================================================================

def test_input_sanitizer_rejects_nan():
    sanitizer = InputSanitizer()
    nan_tensor = torch.full((1, 3, 96, 96), float("nan"))
    with pytest.raises(ValueError, match="NUMERICAL_ANOMALY"):
        sanitizer.sanitize(nan_tensor)


def test_input_sanitizer_rejects_inf():
    sanitizer = InputSanitizer()
    inf_tensor = torch.full((1, 3, 96, 96), float("inf"))
    with pytest.raises(ValueError, match="NUMERICAL_ANOMALY"):
        sanitizer.sanitize(inf_tensor)


@pytest.mark.unit
def test_input_sanitizer_rejects_low_resolution():
    torch.manual_seed(42)
    sanitizer = InputSanitizer(min_res=16)
    low_res = torch.rand(1, 3, 8, 8)
    with pytest.raises(ValueError, match="RESOLUTION_TOO_LOW"):
        sanitizer.sanitize(low_res)


def test_input_sanitizer_accepts_valid_pil():
    sanitizer = InputSanitizer()
    pil_img = Image.new("RGB", (128, 128), color=(128, 128, 128))
    tensor = sanitizer.sanitize(pil_img)
    assert tensor.shape == (1, 3, 96, 96)
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0


def test_input_sanitizer_accepts_numpy_uint8():
    sanitizer = InputSanitizer()
    arr = np.full((100, 100, 3), 128, dtype=np.uint8)
    tensor = sanitizer.sanitize(arr)
    assert tensor.shape == (1, 3, 96, 96)
    assert tensor.dtype == torch.float32


# ==============================================================================
# 2. Mahalanobis OOD Detector Tests
# ==============================================================================

def test_mahalanobis_detector_load_and_predict():
    assert CHECKPOINT_OOD_BASE.exists(), "Pre-fitted OOD detector checkpoint missing."
    detector = MahalanobisOODDetector.load(CHECKPOINT_OOD_BASE)
    assert detector.centroids is not None
    assert detector.inv_cov is not None
    assert detector.threshold > 0.0
    assert detector.centroids.shape == (len(NEU_CLASSES), 256)


@pytest.mark.contract
def test_mahalanobis_detects_pure_noise():
    torch.manual_seed(42)
    model = load_model_checkpoint(str(CHECKPOINT_BASE), device=torch.device("cpu"))
    detector = MahalanobisOODDetector.load(CHECKPOINT_OOD_BASE)

    # Pure noise in [0, 1]
    noise = torch.clamp(torch.randn(5, 3, 96, 96) * 0.25 + 0.5, 0.0, 1.0)
    with torch.no_grad():
        feats = model.get_features(noise)
        is_ood_mask, dists = detector.is_ood(feats)

    assert is_ood_mask.all().item(), "Pure Gaussian noise must be classified as OOD."
    assert (dists > detector.threshold * 5.0).all().item(), "Noise distance must far exceed threshold."


def test_mahalanobis_detects_checkerboard():
    model = load_model_checkpoint(str(CHECKPOINT_BASE), device=torch.device("cpu"))
    detector = MahalanobisOODDetector.load(CHECKPOINT_OOD_BASE)

    # 8x8 checkerboard pattern
    chk = torch.zeros(1, 3, 96, 96)
    for i in range(12):
        for j in range(12):
            if (i + j) % 2 == 0:
                chk[:, :, i * 8 : (i + 1) * 8, j * 8 : (j + 1) * 8] = 1.0

    with torch.no_grad():
        feats = model.get_features(chk)
        is_ood_mask, dists = detector.is_ood(feats)

    assert is_ood_mask[0].item() is True, "Checkerboard pattern must be classified as OOD."


# ==============================================================================
# 3. Energy OOD Detector Tests
# ==============================================================================

def test_energy_ood_detector():
    energy_det = EnergyOODDetector(temperature=0.9276, min_energy_score=2.0, max_energy_score=40.0)
    normal_logits = torch.tensor([[5.0, 1.0, -1.0, 0.0, -2.0, 0.5]])
    is_ood, score = energy_det.is_ood(normal_logits)
    assert is_ood[0].item() is False
    assert 2.0 <= score[0].item() <= 40.0

    # Test standard low-energy OOD (flat/uncertain logits from Liu et al. 2020)
    flat_logits = torch.zeros((1, 6))  # S_E = T * ln(6) ≈ 1.66 < 2.0
    is_ood_flat, score_flat = energy_det.is_ood(flat_logits)
    assert is_ood_flat[0].item() is True
    assert score_flat[0].item() < 2.0

    # Test high-energy anomalous divergence
    exploded_logits = torch.tensor([[70.0, -50.0, 10.0, -30.0, -50.0, -20.0]])
    is_ood_exp, score_exp = energy_det.is_ood(exploded_logits)
    assert is_ood_exp[0].item() is True
    assert score_exp[0].item() > 40.0


# ==============================================================================
# 4. Complete filter, as used by the application and the 3D line
# ==============================================================================

@pytest.fixture(scope="module")
def auditor():
    return TrustVisionTab3Auditor(models=("base",), device=torch.device("cpu"))


@pytest.mark.contract
@pytest.mark.skipif(not REAL_TEST_SAMPLE.exists(), reason="NEU-CLS test-split sample not present")
def test_filter_accepts_a_real_test_plate(auditor):
    with Image.open(REAL_TEST_SAMPLE) as img:
        result = auditor.audit(img, include_ig=False)
    assert result["is_ood"] is False
    assert result["mahalanobis_dist"] <= result["ood_threshold"]


@pytest.mark.contract
def test_filter_rejects_noise(auditor):
    torch.manual_seed(42)
    noise = torch.clamp(torch.randn(3, 96, 96) * 0.25 + 0.5, 0.0, 1.0)
    result = auditor.audit(noise, include_ig=False)
    assert result["is_ood"] is True
    assert result["ood_reason"]


@pytest.mark.contract
def test_filter_rejects_nan_without_crashing(auditor):
    result = auditor.audit(torch.full((3, 96, 96), float("nan")), include_ig=False)
    assert result["is_ood"] is True
    assert result["confidence"] == 0.0


@pytest.mark.perf
def test_classification_and_filter_latency(auditor):
    model, mahalanobis = auditor.models["base"], auditor.ood_detectors["base"]
    image = torch.rand(1, 3, 96, 96)

    def classify_and_filter():
        with torch.no_grad():
            features = model.get_features(image)
            auditor.energy_detector.compute_energy_score(model.fc(features))
            mahalanobis.compute_distances(features)

    for _ in range(5):
        classify_and_filter()
    latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        classify_and_filter()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    assert np.percentile(latencies, 50) < 30.0
