"""
TrustVision - Experiment Execution & JSON Exporter (src/run_experiments.py)
Generates:
1. results/s2_calibration.json
2. results/s3_adversarial.json
3. results/cross_effects_table.json
"""

import json
import warnings
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch

from src.data import get_dataloaders
from src.eval import (
    evaluate_all,
    load_model_checkpoint,
    compute_xai_similarity,
    compute_intra_pipeline_stability,
    ModelWithTemperature,
    cross_effects_row,
)
from src.xai_cal_adv import (
    GradCAM,
    compare_xai_methods,
    fit_and_evaluate_temperature_scaling,
    compare_clean_vs_adversarial,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_repo_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else (REPO_ROOT / path)


def _compute_clip_vit_xai_sim(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> Optional[float]:
    clip_attn_file = REPO_ROOT / "results" / "clip_attn_test.npy"
    if seed != 42:
        warnings.warn(
            f"Skipping CLIP ViT attention alignment for seed={seed}: "
            f"{clip_attn_file} is indexed for seed=42 only.",
            UserWarning,
            stacklevel=2,
        )
        return None
    if not clip_attn_file.exists():
        return None

    vit_maps = np.load(str(clip_attn_file))
    if vit_maps.ndim == 4:
        vit_maps = vit_maps.mean(axis=1)
    if len(vit_maps) != num_samples:
        raise ValueError(
            f"CLIP attention map count ({len(vit_maps)}) does not match test loader "
            f"sample count ({num_samples})."
        )

    cams = []
    with GradCAM(model) as explainer:
        for images, _ in test_loader:
            cams.append(explainer(images.to(device)))
    cams_cat = np.concatenate(cams, axis=0)
    if len(cams_cat) != len(vit_maps):
        raise ValueError(
            f"Grad-CAM count ({len(cams_cat)}) does not match CLIP attention count ({len(vit_maps)})."
        )
    sim_scores = [
        compute_xai_similarity(cams_cat[i], vit_maps[i], method="cosine")
        for i in range(len(cams_cat))
    ]
    return round(float(np.mean(sim_scores)), 4)


def run_stage_s2_calibration(
    base_checkpoint: str = "checkpoints/cnn_base_seed42.pt",
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Runs all S2 Calibration & XAI experiments on the baseline CNN across all test samples."""
    print("[S2] Running Calibration and XAI evaluation...")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root_dir = REPO_ROOT / "data" / "NEU-CLS"
    _, cal_loader, test_loader, test_files = get_dataloaders(
        root_dir=str(root_dir), batch_size=32, seed=seed, img_size=96
    )
    model = load_model_checkpoint(_resolve_repo_path(base_checkpoint), device=device)

    # 1. Bounded temperature scaling on cal set & evaluation on test set
    ts_results = fit_and_evaluate_temperature_scaling(model, cal_loader, test_loader, device=device)

    # 2. XAI Grad-CAM vs Integrated Gradients comparison on ALL test samples (all 6 classes)
    print("[S2] Comparing Grad-CAM and Integrated Gradients on full test split...")
    xai_comp = compare_xai_methods(model, test_loader, device=device)

    # 3. Alignment with Member A's ViT Attention maps (results/clip_attn_test.npy, seed 42 only)
    clip_xai_sim = _compute_clip_vit_xai_sim(model, test_loader, len(test_files), seed, device)
    if clip_xai_sim is not None:
        print(f"[S2] Alignment score with CLIP ViT attention: {clip_xai_sim}")

    output_s2 = {
        "stage": "S2_CALIBRATION_AND_XAI",
        "model": "TrustVisionCNN_Baseline",
        "checkpoint": base_checkpoint,
        "seed": seed,
        "temperature_scaling": {
            "optimal_temperature_T": ts_results["temperature"],
            "temperature_fitted": ts_results["temperature_fitted"],
            "calibration_accepted": ts_results["calibration_accepted"],
            "calibration_nll": ts_results["calibration_nll"],
            "calibration_nll_fitted": ts_results["calibration_nll_fitted"],
            "argmax_invariant": ts_results["argmax_invariant"],
            "uncalibrated_test_metrics": ts_results["uncalibrated"],
            "calibrated_test_metrics": ts_results["calibrated"],
            "ece_reduction": ts_results["ece_reduction"],
            "nll_reduction": ts_results["nll_reduction"],
        },
        "xai_methods_comparison": {
            "num_compared": xai_comp["num_compared"],
            "class_counts": xai_comp["class_counts"],
            "gradcam_vs_ig_mean_cosine": xai_comp["mean_cosine_similarity"],
            "gradcam_vs_ig_std_cosine": xai_comp["std_cosine_similarity"],
            "ig_mean_completeness_rel_error": xai_comp["mean_ig_completeness_rel_error"],
        },
        "xai_clip_vit_attention_alignment": {
            "reference_file": "results/clip_attn_test.npy" if clip_xai_sim is not None else None,
            "mean_cosine_similarity": clip_xai_sim,
        },
    }

    out_path = REPO_ROOT / "results" / "s2_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_s2, f, indent=2)
    print(f"[S2] Saved results to {out_path}")
    return output_s2


def run_stage_s3_adversarial(
    clean_checkpoint: str = "checkpoints/cnn_base_seed42.pt",
    adv_checkpoint: str = "checkpoints/cnn_adv_seed42.pt",
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Runs all S3 Adversarial experiments comparing clean vs robust CNN."""
    print("[S3] Running Adversarial Robustness evaluation...")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root_dir = REPO_ROOT / "data" / "NEU-CLS"
    _, _, test_loader, _ = get_dataloaders(
        root_dir=str(root_dir), batch_size=32, seed=seed, img_size=96
    )

    comparison = compare_clean_vs_adversarial(
        clean_checkpoint=_resolve_repo_path(clean_checkpoint),
        adv_checkpoint=_resolve_repo_path(adv_checkpoint),
        test_loader=test_loader,
        device=device,
        epsilons=[0.0, 0.01, 0.03, 0.05, 0.10],
        compute_explanation_stability=True,
    )

    output_s3 = {
        "stage": "S3_ADVERSARIAL_ROBUSTNESS",
        "clean_checkpoint": clean_checkpoint,
        "adv_checkpoint": adv_checkpoint,
        "seed": seed,
        "epsilon_sweep": [0.0, 0.01, 0.03, 0.05, 0.10],
        "clean_model_sweep": comparison["clean_model_sweep"],
        "adv_model_sweep": comparison["adv_model_sweep"],
        "rob_acc_003_comparison": {
            "clean_baseline": comparison["clean_rob_acc_003"],
            "adv_trained": comparison["adv_rob_acc_003"],
            "absolute_gain": comparison["robustness_gain_003"],
        },
        "defense_effect_on_explanations": {
            "intra_pipeline_stability": {
                "gradcam_cosine_similarity": comparison["explanation_stability"]["gradcam_stability_cosine"],
                "ig_cosine_similarity": comparison["explanation_stability"]["ig_stability_cosine"],
                "num_samples_evaluated": comparison["explanation_stability"]["n_samples"],
            }
        },
    }

    out_path = REPO_ROOT / "results" / "s3_adversarial.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_s3, f, indent=2)
    print(f"[S3] Saved results to {out_path}")
    return output_s3


def _load_result(name: str) -> Dict[str, Any]:
    with open(REPO_ROOT / "results" / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _evaluate_cnn_stage(stage: str, model: torch.nn.Module, loaders, seed: int, device: torch.device, **extra):
    """Evaluates a CNN before and after temperature scaling and returns its table row."""
    cal_loader, test_loader, test_files = loaders
    scaling = fit_and_evaluate_temperature_scaling(model, cal_loader, test_loader, device=device)
    raw = {**evaluate_all(model, test_loader, device=device), **scaling["uncalibrated"]}

    calibrated_model = ModelWithTemperature(model).to(device)
    with torch.no_grad():
        calibrated_model.temperature.fill_(scaling["temperature"])
    return cross_effects_row(
        stage,
        raw,
        {**scaling, **scaling["calibrated"]},
        rob_acc_003_cal=evaluate_all(calibrated_model, test_loader, device=device)["rob_acc_003"],
        xai_sim=_compute_clip_vit_xai_sim(model, test_loader, len(test_files), seed, device),
        **extra,
    )


def _gradcam_maps(model: torch.nn.Module, loader, device: torch.device) -> np.ndarray:
    with GradCAM(model) as explainer:
        return np.concatenate([explainer(images.to(device)) for images, _ in loader], axis=0)


def build_cross_effects_table(
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Builds the S0 to S4 comparative table (results/cross_effects_table.json).

    S0, S1 and S4 come from their result files; S2 and S3 are evaluated from their checkpoints.
    """
    print("[Cross-Effects] Building comparative table across available artifacts...")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, *loaders = get_dataloaders(
        root_dir=str(REPO_ROOT / "data" / "NEU-CLS"), batch_size=32, seed=seed, img_size=96
    )

    # S0: only the calibrated CLIP probe was attacked with FGSM
    probe = _load_result("s0_clip.json")["theme4_linear_probe"]
    row_s0 = cross_effects_row(
        "S0_CLIP_LinearProbe",
        {**probe["uncalibrated"], "acc": probe["uncalibrated"]["accuracy"], "rob_acc_003": probe["rob_acc_003"]},
        {**probe["calibrated"], "temperature": probe["optimal_temperature"]},
        rob_acc_003_raw=None,
        rob_acc_003_cal=probe["rob_acc_003"],
    )

    s1 = _load_result("s1_simclr.json")
    s1_probe = s1["simclr"]["label_fractions"]["100pct"]
    row_s1 = cross_effects_row("S1_SimCLR", s1_probe, s1_probe["calibrated"], xai_sim=s1.get("xai_sim"))

    base_model = load_model_checkpoint(REPO_ROOT / "checkpoints" / f"cnn_base_seed{seed}.pt", device=device)
    adv_model = load_model_checkpoint(REPO_ROOT / "checkpoints" / f"cnn_adv_seed{seed}.pt", device=device)
    row_s2 = _evaluate_cnn_stage("S2_CNN_Base_Calibrated", base_model, loaders, seed, device)
    test_loader = loaders[1]
    stability = compute_intra_pipeline_stability(
        _gradcam_maps(base_model, test_loader, device), _gradcam_maps(adv_model, test_loader, device), method="cosine"
    )
    row_s3 = _evaluate_cnn_stage(
        "S3_CNN_Adversarial_Defense", adv_model, loaders, seed, device, intra_xai_stab=round(stability, 4)
    )

    s4 = _load_result("s4_ewc.json")
    s4_metrics = s4["best_ewc"]["metrics"]
    row_s4 = cross_effects_row("S4_EWC_Continual", s4_metrics, s4_metrics["calibrated"], xai_sim=s4.get("xai_sim"))

    out_path = REPO_ROOT / "results" / "cross_effects_table.json"
    summary = {
        "title": "TrustVision Cross-Effects Comparative Matrix (S0 to S4)",
        "split_distribution": "70% train (1260) / 10% cal (180) / 20% test (360)",
        "seed": seed,
        "rows": [row_s0, row_s1, row_s2, row_s3, row_s4],
    }
    if out_path.exists():  # section written by src/run_member_c.py
        summary["member_c"] = _load_result(out_path.name).get("member_c")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Cross-Effects] Saved cross-effects table to {out_path}")
    return summary


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Run] Starting experiment pipeline on {device}...")
    run_stage_s2_calibration(device=device)
    run_stage_s3_adversarial(device=device)
    build_cross_effects_table(device=device)
    print("[Run] All experiments completed successfully!")
