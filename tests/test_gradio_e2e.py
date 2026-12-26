"""
TrustVision - Full-Stack End-to-End Gradio Integration Suite (tests/test_gradio_e2e.py)
========================================================================================
Tests all 5 telemetry tabs and UI callbacks WITHOUT launching a live web server:
1. Tab 1: CLIP ViT Zero-Shot & 12-layer attention overlay callback.
2. Tab 2: SimCLR label efficiency curve & checkpoint inference callback.
3. Tab 3: Trust & Audit Toolkit (Temperature scaling, FGSM, XAI, OOD gate).
4. Tab 4: Continual Learning (EWC lambda slider & stability-plasticity curves).
5. Tab 5 / Blocks: Complete gr.Blocks wiring, dependency graph, and input/output contracts.
"""

import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
import gradio as gr
import matplotlib.pyplot as plt

from src.data import NEU_CLASSES
from src.gradio_app import (
    ClipAttentionTab,
    SimCLRTab,
    EWCTab,
    build_demo,
)
from src.gradio_tab3 import TrustVisionTab3Auditor

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Tab 1: CLIP Attention & Zero-Shot Prompt Slider Tests
# ---------------------------------------------------------------------------

@pytest.mark.ui
@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize("prompt_tpl", [
    "a photo of {class}",
    "hot-rolled steel surface showing {class} defect",
])
def test_tab1_clip_prompt_slider_contract(sample_steel_pil, prompt_tpl):
    tab = ClipAttentionTab(ROOT)
    overlay, scores, note = tab.analyze(sample_steel_pil, prompt_tpl)

    assert overlay is not None, "CLIP attention heatmap overlay must be generated."
    assert isinstance(overlay, Image.Image), "Overlay must be a valid PIL Image."
    assert overlay.size == (224, 224), "Overlay must match CLIP input resolution (224, 224)."

    assert scores is not None, "Class probability scores dictionary must be generated."
    assert len(scores) == len(NEU_CLASSES), f"Scores must cover all {len(NEU_CLASSES)} classes."
    prob_sum = sum(scores.values())
    assert abs(prob_sum - 1.0) < 0.01, f"Zero-shot probabilities must sum to 1.0 (got {prob_sum})."

    assert isinstance(note, str) and len(note) > 0, "Telemetry card note must be non-empty."
    assert "Avec cette phrase" in note

    one_head, same_scores, _ = tab.analyze(sample_steel_pil, prompt_tpl, layer=1, head=3)
    assert one_head.tobytes() != overlay.tobytes(), "The layer and head sliders must change the map."
    assert same_scores == scores, "Choosing a map must not change CLIP's answer."


@pytest.mark.ui
def test_tab1_clip_handles_none_image():
    tab = ClipAttentionTab(ROOT)
    overlay, scores, note = tab.analyze(None, "a photo of {class}")
    assert overlay is None
    assert scores is None
    assert "Choisissez" in note


# ---------------------------------------------------------------------------
# 2. Tab 2: SimCLR Label Efficiency & Probe Inference Tests
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab2_simclr_label_efficiency_figure():
    tab = SimCLRTab(ROOT)
    fig = tab.label_efficiency_figure()
    assert isinstance(fig, plt.Figure), "Must generate a matplotlib Figure."
    assert len(fig.axes) == 2, "Must contain exactly 2 subplots (Accuracy and ECE)."
    plt.close(fig)


@pytest.mark.ui
def test_tab2_simclr_predict_contract(sample_steel_pil):
    tab = SimCLRTab(ROOT)
    assert len(tab.choices) > 0, "SimCLRTab must discover available probe/scratch checkpoints."

    first_choice = list(tab.choices.keys())[0]
    probs, detail = tab.predict(sample_steel_pil, first_choice)

    assert probs is not None, "Class probabilities must be returned."
    assert len(probs) == len(NEU_CLASSES)
    assert abs(sum(probs.values()) - 1.0) < 0.01
    assert "Défaut prédit" in detail


@pytest.mark.ui
def test_tab2_simclr_handles_empty_input():
    tab = SimCLRTab(ROOT)
    probs, detail = tab.predict(None, "invalid")
    assert probs is None
    assert "Sélectionnez un échantillon" in detail


# ---------------------------------------------------------------------------
# 3. Tab 3: Trust & Audit Toolkit (Temperature, FGSM, XAI, OOD)
# ---------------------------------------------------------------------------

@pytest.mark.ui
@pytest.mark.parametrize("temperature", [0.5, 0.9276, 2.0])
def test_tab3_temperature_scaling_preserves_ranking(sample_steel_pil, temperature):
    auditor = TrustVisionTab3Auditor()
    res_ref = auditor.audit(sample_steel_pil, temperature=1.0, epsilon=0.0)
    res_t = auditor.audit(sample_steel_pil, temperature=temperature, epsilon=0.0)

    assert res_ref["predicted_class"] == res_t["predicted_class"], (
        "Temperature scaling must strictly preserve argmax prediction."
    )
    assert abs(sum(res_t["class_probabilities"].values()) - 1.0) < 0.01


@pytest.mark.ui
@pytest.mark.parametrize("epsilon", [0.0, 0.03])
@pytest.mark.parametrize("model_type", ["base", "adv"])
def test_tab3_adversarial_epsilon_bounds(sample_steel_pil, epsilon, model_type):
    auditor = TrustVisionTab3Auditor()
    res = auditor.audit(sample_steel_pil, epsilon=epsilon, model_type=model_type, include_ig=True)
    assert res["model_evaluated"] == model_type

    pert_np = res["perturbed_image"]  # (96, 96, 3) float32 in [0, 1]
    clean_arr = np.asarray(sample_steel_pil.resize((96, 96), Image.BICUBIC), dtype=np.float32) / 255.0

    assert pert_np.min() >= 0.0 and pert_np.max() <= 1.0
    assert np.max(np.abs(pert_np - clean_arr)) <= epsilon + 1e-4

    assert res["grad_cam_map"] is not None
    assert res["integrated_gradients_map"] is not None
    assert np.isfinite(res["grad_cam_map"]).all()
    assert np.isfinite(res["integrated_gradients_map"]).all()


@pytest.mark.ui
def test_tab3_ood_rejection_trigger():
    auditor = TrustVisionTab3Auditor()
    # Severe anomalous input (pure noise)
    rng = np.random.RandomState(42)
    pure_noise = Image.fromarray((rng.rand(200, 200, 3) * 255).astype(np.uint8))
    res = auditor.audit(pure_noise, temperature=0.9276, epsilon=0.0)

    assert res["is_ood"] is True, "Pure noise anomaly must be flagged as OOD."
    assert "OOD" in res.get("ood_label", "")


# ---------------------------------------------------------------------------
# 4. Tab 4: Continual Learning (EWC & Lambda Slider)
# ---------------------------------------------------------------------------

@pytest.mark.ui
@pytest.mark.parametrize("lambda_idx", [0, 1, 2, 3])
def test_tab4_ewc_lambda_slider_contract(lambda_idx):
    tab = EWCTab(ROOT)
    key, strategy, title = tab.resolve("EWC régularisé (paramètre λ)", lambda_idx)
    metrics = strategy["metrics"]

    assert key.startswith("ewc_lambda_"), f"Resolved key must be an EWC lambda variant (got {key})."
    assert "acc" in metrics and "old_acc" in metrics and "new_acc" in metrics
    assert "λ" in title


@pytest.mark.ui
def test_tab4_bar_figure():
    tab = EWCTab(ROOT)
    fig = tab.bar_figure("EWC régularisé (paramètre λ)", 1)
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) >= 1
    plt.close(fig)


@pytest.mark.ui
def test_tab4_comparison_table():
    tab = EWCTab(ROOT)
    table = tab.comparison_table()
    assert len(table) >= 4, "Must contain rows for naive, replay, EWC variants, and ewc_replay."
    for row in table:
        assert len(row) == 7, "Each table row must have 7 metrics."


# ---------------------------------------------------------------------------
# 5. Full Gradio Blocks Architecture & Event Wiring (Zero Server)
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_gradio_blocks_architecture_and_wiring():
    """Validates that build_demo constructs a valid Blocks UI with all tabs wired without launching."""
    demo = build_demo(ROOT)
    assert isinstance(demo, gr.Blocks), "build_demo must return a gradio.Blocks instance."

    # Verify Blocks configuration graph
    config = demo.config
    assert "components" in config, "Gradio config must contain registered components."
    assert "dependencies" in config, "Gradio config must contain registered event dependencies."

    dependencies = config.get("dependencies", [])
    assert len(dependencies) >= 4, "Must have interactive callbacks for each of the core tabs."

    # Validate each callback wiring references real components and connects inputs/outputs
    component_ids = {comp["id"] for comp in config["components"]}
    for dep in dependencies:
        inputs = dep.get("inputs")
        outputs = dep.get("outputs")
        assert isinstance(inputs, list) and isinstance(outputs, list)
        assert len(inputs) + len(outputs) > 0, "Event dependency must bind at least one component."
        assert set(inputs).issubset(component_ids), "Dependency references unknown input component."
        assert set(outputs).issubset(component_ids), "Dependency references unknown output component."


@pytest.mark.ui
@pytest.mark.skipif(not (ROOT / "data/NEU-CLS").exists(), reason="NEU-CLS dataset not present")
def test_example_images_come_from_the_test_split():
    from src.gradio_app import HARD_CASE, SAMPLE_IMAGES

    split = json.loads((ROOT / "configs/splits.json").read_text(encoding="utf-8"))["seeds"]["42"]
    names = ["/".join(Path(row[0]).parts[-2:]) for row in SAMPLE_IMAGES + HARD_CASE]
    assert len(names) == 7
    assert set(names) <= set(split["test_files"])


@pytest.mark.ui
def test_overview_matches_the_result_files():
    from src.gradio_app import _overview_rows, _overview_table

    def load(rel):
        return json.loads((ROOT / rel).read_text(encoding="utf-8"))

    # Expected values are read from the JSON files, so the test survives a retraining
    # but still fails if the overview picks the wrong stage, split or calibration.
    stages = {r["stage"]: r for r in load("results/cross_effects_table.json")["rows"]}
    s2 = stages["S2_CNN_Base_Calibrated"]
    s3 = stages["S3_CNN_Adversarial_Defense"]
    s3_ece = load("results/q3/audit.json")["models"]["S3_CNN_Adv"]["calibrated"]["ece"]
    replay = load("results/s4_ewc.json")["strategies"]["replay"]["metrics"]
    calibrated = replay["calibrated"]
    replay_ece = calibrated["ece"] if calibrated["calibration_accepted"] else replay["ece"]

    rows = {name: (acc, ece, fgsm) for name, acc, ece, fgsm, _ in _overview_rows(ROOT)}
    assert len(rows) == 6
    assert rows["S2  CNN standard"] == pytest.approx((s2["acc"], s2["ece"], s2["rob_acc_003"]), abs=1e-4)
    assert rows["S3  CNN défendu"] == pytest.approx((s3["acc"], s3_ece, s3["rob_acc_003"]), abs=1e-4)
    assert rows["S4  Rejeu seul"] == pytest.approx(
        (replay["acc"], replay_ece, replay["rob_acc_003"]), abs=1e-4
    )
    assert f"{replay['acc'] * 100:.2f} %" in _overview_table(ROOT)


@pytest.mark.ui
def test_overview_shows_every_result():
    """The overview prints "n/d" when a value cannot be read; with the published results none should be."""
    page = json.dumps(build_demo().get_config_file(), default=str, ensure_ascii=False).replace("&nbsp;", " ")
    assert "Face à PGD : " in page
    assert "n/d" not in page


@pytest.mark.ui
@pytest.mark.skipif(not (ROOT / "data/NEU-CLS").exists(), reason="NEU-CLS dataset not present")
def test_tab3_shows_the_true_class_of_the_test_images():
    from src.gradio_app import HARD_CASE

    demo = build_demo(ROOT)
    run_tab3 = next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "run_tab3")

    known = run_tab3(Image.open(HARD_CASE[0][0]), "base", 1.0, 0.03)[0]
    assert "Vraie classe de l'image : <b>pitted_surface</b>" in known
    unknown = run_tab3(Image.new("RGB", (200, 200), (128, 128, 128)), "base", 1.0, 0.03)[0]
    assert "<b>inconnue (image importée)</b>" in unknown
