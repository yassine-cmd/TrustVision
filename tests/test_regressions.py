"""
TrustVision - Root-Cause Unit Regression Tests (tests/test_regressions.py)
==========================================================================
Fast, offline, synthetic-tensor regression tests guarding every root-cause fix:
1. EWC diagonal Fisher equals manual per-sample sum(g_i^2)/N (not (sum g_i)^2/N)
   and is invariant to batch size and loader shuffle order.
2. SimCLR augmentation draws independent random transforms per image in a batch.
3. load_model_checkpoint raises ValueError on incompatible dicts instead of
   silently returning random TrustVisionCNN weights.
4. Gradio Tab 3 anchors OOD checkpoints (and /factory-line) to root even off-CWD,
   escapes HTML/script tags in error messages, and defaults calibration_accepted
   fail-closed (False).
5. Tab 3 & LineInspector route on unrounded confidence_raw (not rounded confidence).
6. scripts/run_s1_multiseed.py CI clamping keeps intervals in [0, 1] / [-1, 1].
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.eval import ModelWithTemperature, load_model_checkpoint
from src.ewc import compute_fisher_diagonal
from src.factory_api import TAU_GATE, LineInspector, route
from src.gradio_app import _effective_metrics, _metric_markdown, add_line_routes, build_demo
from src.model import TrustVisionCNN
from src.simclr import build_simclr_augmentation
from scripts.run_s1_multiseed import clamp_ci, summarize

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def _copy_app_settings(root: Path) -> None:
    """Copies the two result files the app needs to start."""
    (root / "results").mkdir(parents=True, exist_ok=True)
    for name in ("s0_clip.json", "s2_calibration.json", "line_threshold.json"):
        shutil.copy(ROOT / "results" / name, root / "results" / name)


def _find_demo_fn(demo, name: str):
    matches = [bf.fn for bf in demo.fns.values() if getattr(bf.fn, "__name__", None) == name]
    assert matches, f"Callback '{name}' not found in Gradio Blocks."
    return matches[0]


# ---------------------------------------------------------------------------
# 1. EWC Diagonal Fisher Math
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fisher_diagonal_matches_manual_per_sample_squared_gradients():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
    images = torch.randn(6, 4)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    loader = DataLoader(TensorDataset(images, labels), batch_size=6, shuffle=False)

    # Reference: exact empirical diagonal Fisher sum_i g_i^2 / N
    manual = {name: torch.zeros_like(p) for name, p in model.named_parameters() if p.requires_grad}
    model.eval()
    for i in range(len(images)):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images[i : i + 1]), labels[i : i + 1], reduction="sum")
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                manual[name] += p.grad.detach() ** 2
    for name in manual:
        manual[name] /= len(images)

    # Buggy batch-summed gradient squared: (sum_i g_i)^2 / N
    model.zero_grad(set_to_none=True)
    batch_loss = F.cross_entropy(model(images), labels, reduction="sum")
    batch_loss.backward()
    buggy = {
        name: (p.grad.detach() ** 2) / len(images)
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    got = compute_fisher_diagonal(model, loader, device=CPU)

    for name in manual:
        assert torch.allclose(got[name], manual[name], rtol=1e-5, atol=1e-6), (
            f"Fisher mismatch for {name}: must equal per-sample sum(g_i^2)/N."
        )
    assert any(not torch.allclose(manual[name], buggy[name], rtol=1e-2, atol=1e-4) for name in manual), (
        "Synthetic test must distinguish per-sample Fisher from buggy (sum g_i)^2/N."
    )


@pytest.mark.unit
def test_fisher_diagonal_invariant_to_batch_size_and_order():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    images = torch.randn(6, 4)
    labels = torch.tensor([0, 1, 2, 2, 1, 0])
    ds = TensorDataset(images, labels)

    f_bs1 = compute_fisher_diagonal(model, DataLoader(ds, batch_size=1, shuffle=False), device=CPU)
    f_bs3 = compute_fisher_diagonal(model, DataLoader(ds, batch_size=3, shuffle=False), device=CPU)
    f_bs6 = compute_fisher_diagonal(model, DataLoader(ds, batch_size=6, shuffle=False), device=CPU)

    torch.manual_seed(999)
    f_shuffled = compute_fisher_diagonal(model, DataLoader(ds, batch_size=2, shuffle=True), device=CPU)

    for name in f_bs1:
        assert torch.allclose(f_bs1[name], f_bs3[name], rtol=1e-5, atol=1e-6)
        assert torch.allclose(f_bs1[name], f_bs6[name], rtol=1e-5, atol=1e-6)
        assert torch.allclose(f_bs1[name], f_shuffled[name], rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. SimCLR Per-Image Augmentations
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_simclr_augmentation_applies_independent_transforms_per_image():
    torch.manual_seed(42)
    # Build a strongly asymmetric gradient image so flips/crops/rotations/jitter differ
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(0.0, 1.0, 96),
        torch.linspace(0.0, 1.0, 96),
        indexing="ij",
    )
    single = torch.stack([grid_x, grid_y, (grid_x * (1.0 - grid_y))], dim=0)
    batch = single.unsqueeze(0).repeat(4, 1, 1, 1)

    aug = build_simclr_augmentation(img_size=96)
    out = aug(batch)

    assert out.shape == batch.shape
    assert torch.isfinite(out).all()
    assert not torch.allclose(out[0], out[1]), (
        "Two identical images in one SimCLR batch received identical augmented views."
    )
    distinct_pairs = sum(
        not torch.allclose(out[i], out[j])
        for i in range(out.size(0))
        for j in range(i + 1, out.size(0))
    )
    assert distinct_pairs >= 5, f"Expected independent per-image augmentations, got {distinct_pairs}/6 distinct pairs."


# ---------------------------------------------------------------------------
# 3. load_model_checkpoint Strict Schema Validation
# ---------------------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize(
    "payload_name,payload",
    [
        ("linear_probe", {"linear_probe_state_dict": {"weight": torch.zeros(6, 512), "bias": torch.zeros(6)}}),
        ("fisher", {"fisher": {"fc.weight": torch.ones(6, 256)}, "old_params": {"fc.weight": torch.zeros(6, 256)}}),
        ("ood", {"centroids": torch.zeros(6, 256), "inv_cov": torch.eye(256), "threshold": 100.0}),
        ("empty", {}),
        ("partial_fc", {"fc.weight": torch.zeros(6, 256)}),
    ],
)
def test_load_model_checkpoint_rejects_incompatible_dicts(tmp_path, payload_name, payload):
    ckpt = tmp_path / f"{payload_name}.pt"
    torch.save(payload, ckpt)
    with pytest.raises(ValueError):
        load_model_checkpoint(ckpt, device=CPU)


@pytest.mark.unit
def test_load_model_checkpoint_rejects_wrapped_temperature_state_dict(tmp_path):
    torch.manual_seed(42)
    wrapped = ModelWithTemperature(TrustVisionCNN(num_classes=6))
    ckpt = tmp_path / "wrapped_temp.pt"
    torch.save(wrapped.state_dict(), ckpt)
    with pytest.raises(ValueError):
        load_model_checkpoint(ckpt, device=CPU)


@pytest.mark.unit
def test_load_model_checkpoint_accepts_valid_cnn_and_wrapped_state_dict(tmp_path):
    torch.manual_seed(42)
    model = TrustVisionCNN(num_classes=6)
    ckpt_raw = tmp_path / "cnn_raw.pt"
    ckpt_wrap = tmp_path / "cnn_wrap.pt"
    torch.save(model.state_dict(), ckpt_raw)
    torch.save({"state_dict": model.state_dict()}, ckpt_wrap)

    loaded_raw = load_model_checkpoint(ckpt_raw, device=CPU)
    loaded_wrap = load_model_checkpoint(ckpt_wrap, device=CPU)

    x = torch.rand(2, 3, 96, 96)
    with torch.no_grad():
        assert torch.allclose(loaded_raw(x), loaded_wrap(x))


# ---------------------------------------------------------------------------
# 4. Gradio Tab 3 Root Anchoring, HTML Escaping & Fail-Closed Calibration
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab3_anchors_ood_checkpoints_to_root_off_cwd(tmp_path, monkeypatch):
    import src.gradio_tab3 as gradio_tab3

    fake_root = tmp_path / "fake_repo"
    other_cwd = tmp_path / "elsewhere"
    (fake_root / "factory_line").mkdir(parents=True)
    (fake_root / "factory_line/index.html").write_text("<html><body>fake-line</body></html>", encoding="utf-8")
    other_cwd.mkdir()
    _copy_app_settings(fake_root)

    captured = {}

    class _SpyAuditor:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def audit(self, *args, **kwargs):
            raise RuntimeError("spy-stop")

    monkeypatch.setattr(gradio_tab3, "TrustVisionTab3Auditor", _SpyAuditor)
    monkeypatch.chdir(other_cwd)

    demo = build_demo(fake_root)
    run_tab3 = _find_demo_fn(demo, "run_tab3")
    sample = Image.new("RGB", (96, 96), color=(128, 128, 128))
    _ = run_tab3(sample, "base", 1.0, 0.0)

    assert captured["root"] == fake_root
    # Verify add_line_routes honors root even when CWD is elsewhere
    app = FastAPI()
    add_line_routes(app, fake_root)
    resp = TestClient(app).get("/factory-line")
    assert resp.status_code == 200
    assert "fake-line" in resp.text


@pytest.mark.ui
def test_gradio_error_html_escapes_script_tags(tmp_path, monkeypatch):
    import src.gradio_tab3 as gradio_tab3

    class _ExplodingAuditor:
        def __init__(self, **kwargs):
            pass

        def audit(self, *args, **kwargs):
            raise RuntimeError("<script>alert(1)</script>")

    monkeypatch.setattr(gradio_tab3, "TrustVisionTab3Auditor", _ExplodingAuditor)
    _copy_app_settings(tmp_path)
    demo = build_demo(tmp_path)
    run_tab3 = _find_demo_fn(demo, "run_tab3")
    sample = Image.new("RGB", (96, 96), color=(100, 100, 100))

    html_out, perturbed, cam, ig, probs = run_tab3(sample, "base", 1.0, 0.0)
    assert perturbed is None and cam is None and ig is None and probs is None
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out


@pytest.mark.unit
def test_effective_metrics_calibration_accepted_defaults_fail_closed():
    raw_metrics = {
        "acc": 0.91,
        "macro_f1": 0.90,
        "ece": 0.042,
        "nll": 0.31,
        "brier": 0.14,
        "rob_acc_003": 0.25,
        "calibrated": {
            "acc": 0.91,
            "macro_f1": 0.90,
            "ece": 0.999,
            "nll": 9.99,
            "brier": 0.99,
            # calibration_accepted intentionally omitted -> must default to False
        },
    }
    eff_missing = _effective_metrics(raw_metrics)
    assert eff_missing["ece"] == pytest.approx(0.042)
    assert eff_missing["nll"] == pytest.approx(0.31)
    md = _metric_markdown(raw_metrics, "Test Stage")
    assert "0.0420" in md
    assert "0.999" not in md and "9.99" not in md

    accepted_metrics = {
        **raw_metrics,
        "calibrated": {**raw_metrics["calibrated"], "ece": 0.015, "calibration_accepted": True},
    }
    assert _effective_metrics(accepted_metrics)["ece"] == pytest.approx(0.015)


@pytest.mark.unit
def test_line_routing_uses_unrounded_confidence_boundary():
    # Regression first seen on crazing_271.jpg: a value rounded up to the threshold must not pass.
    just_below = TAU_GATE - 2e-5
    assert route(just_below, is_ood=False, tau=TAU_GATE) == "review"
    assert route(TAU_GATE, is_ood=False, tau=TAU_GATE) == "reject"

    # LineInspector must route on confidence_raw, not on the 4-decimal value it displays.
    class StubAuditor:
        def audit(self, *args, **kwargs):
            return {
                "predicted_class": "crazing", "confidence": TAU_GATE, "confidence_raw": just_below,
                "is_ood": False, "ood_reason": "", "latency_ms": 1.0,
                "grad_cam_map": np.zeros((96, 96), dtype=np.float32),
            }

    class StubClip:
        def predict(self, image):
            return {"predicted_class": "crazing", "confidence": 0.9}

    inspector = LineInspector(root=ROOT, auditor=StubAuditor(), second_opinion=StubClip())
    assert inspector.inspect(Image.new("RGB", (96, 96)))["disposition"] == "review"


# ---------------------------------------------------------------------------
# 5. scripts/run_s1_multiseed.py CI Clamping
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_run_s1_multiseed_clamp_ci_and_summarize_bounds():
    assert clamp_ci(-0.12, 1.05, bounds=(0.0, 1.0)) == (0.0, 1.0)
    assert clamp_ci(-1.35, 1.18, bounds=(-1.0, 1.0)) == (-1.0, 1.0)
    assert clamp_ci(-0.2, 1.8, bounds=(0.0, None)) == (0.0, 1.8)

    # Raw 95% Student-t upper bound exceeds 1.0 for [0.75, 0.92, 0.97] (df=2, t=4.303)
    acc_stats = summarize([0.75, 0.92, 0.97], bounds=(0.0, 1.0))
    assert 0.0 <= acc_stats["ci95_low"] <= acc_stats["mean"] <= acc_stats["ci95_high"] <= 1.0
    assert acc_stats["ci95_high"] == 1.0

    diff_stats = summarize([-0.9, 0.2, 0.9], bounds=(-1.0, 1.0))
    assert -1.0 <= diff_stats["ci95_low"] <= diff_stats["mean"] <= diff_stats["ci95_high"] <= 1.0

    nll_stats = summarize([0.05, 0.30, 0.80], bounds=(0.0, None))
    assert nll_stats["ci95_low"] >= 0.0
    assert nll_stats["ci95_high"] > 1.0
