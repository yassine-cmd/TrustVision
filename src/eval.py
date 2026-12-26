"""
TrustVision - Evaluation & Metrics Module (src/eval.py)
Shared Evaluation Contract:
- Unified evaluation entrypoint: evaluate_all(model, loader, device, fgsm_eps=0.03)
- Produces standardized metric dict: accuracy, macro_f1, confusion_matrix, ece, nll,
  brier, rob_acc_003, xai_sim, forgetting (plus the legacy `acc` alias).
- FGSM adversarial attack operating in [0, 1] pixel space
- Expected Calibration Error (ECE) and Temperature Scaling
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix


def compute_ece(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, Any]]:
    """
    Computes Expected Calibration Error (ECE) and reliability diagram statistics.

    Args:
        probs: (N, C) predicted probabilities after softmax.
        labels: (N,) ground-truth class labels.
        n_bins: Number of equal-width confidence bins (default 10).

    Returns:
        (ece_score, bin_details_dict)
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    probs = probs.detach().cpu()
    labels = labels.detach().cpu()

    if probs.ndim != 2:
        raise ValueError(f"probs must be 2D (N, C), got shape {tuple(probs.shape)}.")
    if labels.ndim != 1 or labels.size(0) != probs.size(0):
        raise ValueError(
            f"labels must be 1D of length {probs.size(0)}, got shape {tuple(labels.shape)}."
        )

    bin_stats = {
        "accuracies": [],
        "confidences": [],
        "counts": [],
    }
    if labels.numel() == 0:
        bin_stats["accuracies"] = [0.0] * n_bins
        bin_stats["confidences"] = [0.0] * n_bins
        bin_stats["counts"] = [0] * n_bins
        return 0.0, bin_stats

    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(labels)

    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=confidences.device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0

    for idx, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
        if idx == 0:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean().item()

        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean().item()
            avg_confidence_in_bin = confidences[in_bin].mean().item()
            ece += abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

            bin_stats["accuracies"].append(accuracy_in_bin)
            bin_stats["confidences"].append(avg_confidence_in_bin)
            bin_stats["counts"].append(int(in_bin.sum().item()))
        else:
            bin_stats["accuracies"].append(0.0)
            bin_stats["confidences"].append(0.0)
            bin_stats["counts"].append(0)

    return float(ece), bin_stats


def _maybe_round(value: float, round_digits: Optional[int]) -> float:
    return float(value) if round_digits is None else round(float(value), round_digits)


def compute_classification_metrics(
    probs: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray],
    n_bins: int = 10,
    round_digits: Optional[int] = 4,
) -> Dict[str, Any]:
    """
    Computes unified classification and calibration metrics:
    Accuracy, Macro-F1, ECE, Negative Log-Likelihood (NLL), Brier score, and Confusion Matrix.

    Scalar metrics are rounded to ``round_digits`` (default 4) for JSON compatibility;
    pass ``round_digits=None`` when computing downstream differences to avoid compounding rounding.
    """
    if isinstance(probs, np.ndarray):
        probs = torch.from_numpy(probs).float()
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels).long()

    probs = probs.detach().cpu()
    labels = labels.detach().cpu()

    if probs.ndim != 2 or probs.size(0) == 0:
        raise ValueError(f"probs must be a non-empty 2D tensor (N, C), got {tuple(probs.shape)}.")
    if labels.ndim != 1 or labels.size(0) != probs.size(0):
        raise ValueError(
            f"labels must be 1D of length {probs.size(0)}, got {tuple(labels.shape)}."
        )

    _, preds = torch.max(probs, dim=1)
    acc = preds.eq(labels).float().mean().item()

    preds_np = preds.numpy()
    labels_np = labels.numpy()
    num_classes = probs.shape[1]
    macro_f1 = float(f1_score(labels_np, preds_np, average="macro", zero_division=0))
    cm = confusion_matrix(labels_np, preds_np, labels=list(range(num_classes))).tolist()

    ece, bin_stats = compute_ece(probs, labels, n_bins=n_bins)

    eps = 1e-12
    probs_clamped = torch.clamp(probs, min=eps, max=1.0)
    nll = F.nll_loss(torch.log(probs_clamped), labels).item()

    one_hot = F.one_hot(labels, num_classes=num_classes).float()
    brier = torch.mean(torch.sum((probs - one_hot) ** 2, dim=1)).item()

    return {
        "accuracy": _maybe_round(acc, round_digits),
        "macro_f1": _maybe_round(macro_f1, round_digits),
        "ece": _maybe_round(ece, round_digits),
        "nll": _maybe_round(nll, round_digits),
        "brier": _maybe_round(brier, round_digits),
        "confusion_matrix": cm,
        "bin_stats": bin_stats,
    }


def fgsm_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 0.03,
) -> torch.Tensor:
    """
    Generates Fast Gradient Sign Method (FGSM) adversarial examples.
    Assumes images are in [0, 1]. Result is strictly clamped to [0, 1].
    Forces eval mode during attack generation and restores the model's prior mode.

    Args:
        model: Target neural network.
        images: Batch of clean images in [0, 1].
        labels: True target labels.
        eps: Attack budget (must be >= 0; standard contract specifies eps=0.03).

    Returns:
        Adversarially perturbed images clamped to [0, 1].
    """
    if eps < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}.")
    if eps == 0.0:
        return images.clone().detach()

    was_training = model.training
    model.eval()
    try:
        images_adv = images.clone().detach().requires_grad_(True)
        outputs = model(images_adv)
        loss = F.cross_entropy(outputs, labels)

        model.zero_grad()
        loss.backward()

        if images_adv.grad is None:
            raise RuntimeError(
                "FGSM attack failed: gradient w.r.t. input images is None. "
                "Ensure the model forward pass keeps input gradients connected."
            )

        data_grad = images_adv.grad.detach()
        perturbed_images = images_adv.detach() + eps * data_grad.sign()

        # Keep valid pixel range [0, 1]
        perturbed_images = torch.clamp(perturbed_images, 0.0, 1.0)
        model.zero_grad()
        return perturbed_images.detach()
    finally:
        model.train(was_training)


TEMPERATURE_MIN = 0.1
TEMPERATURE_MAX = 10.0


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, Dict[str, Any]]:
    """
    Finds the temperature T in [0.1, 10] that minimises the NLL of softmax(logits / T).

    T is the image of a free variable through a sigmoid, so the optimizer cannot leave the
    bounds. If T does not improve the NLL of the calibration split, T = 1 is returned instead.
    """
    logits = logits.detach()
    labels = labels.to(logits.device)

    def temperature(x: torch.Tensor) -> torch.Tensor:
        return TEMPERATURE_MIN + (TEMPERATURE_MAX - TEMPERATURE_MIN) * torch.sigmoid(x)

    start = (1.0 - TEMPERATURE_MIN) / (TEMPERATURE_MAX - TEMPERATURE_MIN)  # corresponds to T = 1
    x = torch.logit(logits.new_tensor([start])).requires_grad_()
    optimizer = torch.optim.LBFGS([x], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature(x), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted = float(temperature(x).item())
    nll = float(F.cross_entropy(logits, labels).item())
    nll_fitted = float(F.cross_entropy(logits / fitted, labels).item())
    accepted = nll_fitted < nll * (1 - 1e-4)
    info = {
        "temperature_fitted": fitted,
        "calibration_accepted": accepted,
        "calibration_nll": nll,
        "calibration_nll_fitted": nll_fitted,
    }
    return (fitted if accepted else 1.0), info


def load_s2_temperature(root: Union[str, Path]) -> float:
    """Temperature of the S2 model, measured by src/run_experiments.py."""
    with open(Path(root) / "results" / "s2_calibration.json", "r", encoding="utf-8") as f:
        return float(json.load(f)["temperature_scaling"]["optimal_temperature_T"])


class TemperatureScaler(nn.Module):
    """Divides logits by a temperature fitted on the calibration split."""

    def __init__(self, initial_temp: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * initial_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        value, _ = fit_temperature(logits, labels)
        with torch.no_grad():
            self.temperature.fill_(value)
        return value


class ModelWithTemperature(nn.Module):
    """Wraps a model so that it returns temperature-scaled logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x) / self.temperature

    def set_temperature(self, cal_loader: DataLoader, device: torch.device) -> float:
        """Fits the temperature on the calibration images."""
        self.eval()
        self.to(device)
        with torch.no_grad():
            batches = [(self.model(images.to(device)), labels) for images, labels in cal_loader]
        value, _ = fit_temperature(
            torch.cat([logits for logits, _ in batches]), torch.cat([labels for _, labels in batches])
        )
        with torch.no_grad():
            self.temperature.fill_(value)
        return value


def _extract_map_batch(
    maps: Union[np.ndarray, torch.Tensor],
    num_samples: int,
) -> np.ndarray:
    """Normalizes XAI map batches to (N, H, W); averages a layer axis if present."""
    if isinstance(maps, torch.Tensor):
        maps = maps.detach().cpu().numpy()
    arr = np.asarray(maps)
    if arr.ndim == 4:
        arr = arr.mean(axis=1)
    if arr.ndim != 3 or arr.shape[0] != num_samples:
        raise ValueError(
            "Expected XAI maps with shape (N, H, W) or (N, L, H, W) where "
            f"N={num_samples}; got {arr.shape}."
        )
    return arr


def _build_cnn(state_dict: Dict[str, Any], ckpt_path: Path, num_classes: int) -> nn.Module:
    """Rebuilds the TrustVisionCNN stored in a state_dict (a backbone alone, without fc, is accepted)."""
    from src.model import TrustVisionCNN

    has_head = "fc.weight" in state_dict
    if has_head:
        num_classes = state_dict["fc.weight"].shape[0]
    model = TrustVisionCNN(num_classes=num_classes, normalize_input="norm.mean" in state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in missing if has_head or not key.startswith("fc.")]
    if missing or unexpected:
        raise ValueError(
            f"{ckpt_path} is not a TrustVisionCNN checkpoint: missing={missing}, unexpected={unexpected}."
        )
    return model


def load_backbone(model: nn.Module, checkpoint: Union[str, Path], device: torch.device) -> None:
    """Copies the convolutional layers of a checkpoint into the model; its classifier (fc) is untouched."""
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    layers = {key: value for key, value in state.items() if not key.startswith("fc.")}
    missing, unexpected = model.load_state_dict(layers, strict=False)
    missing = [key for key in missing if not key.startswith("fc.")]
    if missing or unexpected:
        raise ValueError(f"{checkpoint} is not a backbone checkpoint: missing={missing}, unexpected={unexpected}.")


def load_model_checkpoint(
    checkpoint_or_model: Union[str, Path, nn.Module],
    device: Optional[torch.device] = None,
    num_classes: int = 6,
) -> nn.Module:
    """
    Returns a ready-to-use model from an ``nn.Module`` or from the path of a ``.pt`` file
    that contains a TrustVisionCNN ``state_dict`` (or ``{"state_dict": ...}``).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(checkpoint_or_model, nn.Module):
        model = checkpoint_or_model
    elif isinstance(checkpoint_or_model, (str, Path)):
        ckpt_path = Path(checkpoint_or_model)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

        loaded = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = _build_cnn(loaded.get("state_dict", loaded), ckpt_path, num_classes)
    else:
        raise TypeError(f"Expected nn.Module or path, got {type(checkpoint_or_model)}")

    model.to(device)
    model.eval()
    return model


def compute_intra_pipeline_stability(
    maps_stage_a: Union[np.ndarray, torch.Tensor],
    maps_stage_b: Union[np.ndarray, torch.Tensor],
    method: str = "cosine",
) -> float:
    """
    Computes intra-pipeline XAI stability: average similarity between explanation maps
    of the same images before vs after defense (e.g. S2 baseline vs S3 adversarial or S4 EWC).
    """
    if isinstance(maps_stage_a, torch.Tensor):
        maps_stage_a = maps_stage_a.detach().cpu().numpy()
    if isinstance(maps_stage_b, torch.Tensor):
        maps_stage_b = maps_stage_b.detach().cpu().numpy()

    a_arr = np.asarray(maps_stage_a)
    b_arr = np.asarray(maps_stage_b)

    if a_arr.ndim == 4:
        a_arr = a_arr.mean(axis=1)
    if b_arr.ndim == 4:
        b_arr = b_arr.mean(axis=1)

    if a_arr.shape[0] != b_arr.shape[0]:
        raise ValueError(f"Sample count mismatch: {a_arr.shape[0]} vs {b_arr.shape[0]}")

    n = a_arr.shape[0]
    sims = [
        compute_xai_similarity(a_arr[i], b_arr[i], method=method)
        for i in range(n)
    ]
    return float(np.mean(sims))


def cross_effects_row(stage: str, raw: Dict[str, Any], calibrated: Dict[str, Any], **extra) -> Dict[str, Any]:
    """
    One row of the cross-effects table.

    ECE, NLL and Brier are the calibrated values if temperature scaling improved the
    calibration split, and the raw values otherwise. FGSM accuracy is that of the raw model.
    """
    accepted = calibrated.get("calibration_accepted", True)
    cal = calibrated if accepted else {}
    best = calibrated if accepted else raw
    row = {
        "stage": stage,
        "acc": raw["acc"],
        "macro_f1": raw["macro_f1"],
        "ece": best["ece"],
        "nll": best["nll"],
        "brier": best["brier"],
        "ece_raw": raw["ece"],
        "ece_cal": cal.get("ece"),
        "nll_raw": raw["nll"],
        "nll_cal": cal.get("nll"),
        "brier_raw": raw["brier"],
        "brier_cal": cal.get("brier"),
        "rob_acc_003": raw["rob_acc_003"],
        "rob_acc_003_raw": raw["rob_acc_003"],
        "rob_acc_003_cal": None,
        "temperature": cal.get("temperature", 1.0),
        "calibration_accepted": accepted,
        "xai_sim": raw.get("xai_sim"),
        "intra_xai_stab": raw.get("intra_xai_stab"),
        "forgetting": raw.get("forgetting"),
        "status": "COMPLETED",
    }
    if not accepted:
        row["calibration_note"] = (
            f"Fitted T={calibrated.get('temperature_fitted')} rejected: calibration NLL "
            f"{calibrated.get('calibration_nll_fitted')} vs {calibrated.get('calibration_nll')} at T=1; "
            "raw probabilities reported."
        )
    row.update(extra)
    return row


def evaluate_all(
    model: Union[nn.Module, str, Path],
    dataloader: DataLoader,
    device: Optional[torch.device] = None,
    fgsm_eps: float = 0.03,
    xai_reference_maps: Optional[np.ndarray] = None,
    xai_saliency_maps: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Unified evaluation function required by the TrustVision repo contract.
    Computes the full classification/calibration suite, robust accuracy at eps=0.03,
    and XAI agreement when both sets of maps are given. Accepts a .pt path or an nn.Module.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model_checkpoint(model, device=device)
    model.eval()
    model.to(device)

    if (xai_saliency_maps is None) != (xai_reference_maps is None):
        raise ValueError("Provide both xai_saliency_maps and xai_reference_maps, or neither.")

    total_samples = 0
    correct_clean = 0
    correct_rob = 0

    all_probs = []
    all_targets = []

    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)
        batch_size = images.size(0)
        total_samples += batch_size

        # 1. Clean forward pass
        with torch.no_grad():
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            correct_clean += (preds == targets).sum().item()

            all_probs.append(probs.detach().cpu())
            all_targets.append(targets.detach().cpu())

        # 2. Adversarial forward pass (FGSM eps=0.03)
        images_adv = fgsm_attack(model, images, targets, eps=fgsm_eps)
        with torch.no_grad():
            adv_outputs = model(images_adv)
            adv_preds = adv_outputs.argmax(dim=1)
            correct_rob += (adv_preds == targets).sum().item()

    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty dataloader.")

    # Aggregate probabilities & labels
    all_probs_cat = torch.cat(all_probs, dim=0)
    all_targets_cat = torch.cat(all_targets, dim=0)

    clean_acc = correct_clean / total_samples
    rob_acc = correct_rob / total_samples

    metrics = compute_classification_metrics(all_probs_cat, all_targets_cat, n_bins=10)

    # XAI agreement (computed only when both map batches are supplied)
    xai_similarity = None
    if xai_saliency_maps is not None:
        saliency = _extract_map_batch(xai_saliency_maps, total_samples)
        reference = _extract_map_batch(xai_reference_maps, total_samples)
        xai_similarity = float(np.mean([
            compute_xai_similarity(saliency[i], reference[i], method="cosine")
            for i in range(total_samples)
        ]))

    metrics.update({
        "acc": round(clean_acc, 4),
        "rob_acc_003": round(rob_acc, 4),
        "xai_sim": xai_similarity,
        "intra_xai_stab": None,  # filled by the stages that compare two models
        "num_samples": total_samples,
        "forgetting": None,  # filled by S4
    })
    return metrics


def _resize_explanation_map(map_2d: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Bilinearly resizes a 2D explanation map to the target spatial grid with antialiasing."""
    if map_2d.shape == target_shape:
        return map_2d
    tensor = torch.from_numpy(map_2d).float().view(1, 1, *map_2d.shape)
    is_downsampling = target_shape[0] < map_2d.shape[0] or target_shape[1] < map_2d.shape[1]
    resized = F.interpolate(
        tensor,
        size=target_shape,
        mode="bilinear",
        align_corners=False,
        antialias=is_downsampling,
    )
    return resized.view(*target_shape).numpy().astype(np.float64)


def compute_xai_similarity(
    saliency_map: Union[torch.Tensor, np.ndarray],
    reference_map: Union[torch.Tensor, np.ndarray],
    method: str = "cosine",
    eps: float = 1e-8,
) -> float:
    """
    Computes scale-invariant or normalized alignment between an explanation map (e.g. Grad-CAM)
    and a reference attention map (e.g. ViT CLS-to-patch attention from clip_attn_test.npy).

    If the two grids differ (e.g. 96x96 Grad-CAM vs 7x7 ViT patches), the saliency map is
    bilinearly resized onto the reference grid before comparison, as required by the cahier.

    Note for Member B & Cross-Effects:
      In ViT attention maps, [CLS]-to-patch attention excludes the [CLS] self-attention token,
      leaving spatial patch values in [0.001, 0.09] (sum ~ 0.35).
      Grad-CAM heatmaps are typically normalized to [0, 1].
      'cosine' similarity is inherently scale-invariant and ideal for comparing shapes.
      'normalized_l1' min-max normalizes both maps to [0, 1] before computing 1 - mean(|A - B|).

    Args:
        saliency_map: 2D array or tensor of shape (H, W).
        reference_map: 2D array or tensor of shape (H_ref, W_ref), e.g. (7, 7).
        method: 'cosine' (default) or 'normalized_l1'.
        eps: Small numerical constant for division stability.

    Returns:
        Scalar similarity score in [-1.0, 1.0] (for cosine) or [0.0, 1.0] (for normalized_l1).
    """
    if isinstance(saliency_map, torch.Tensor):
        saliency_map = saliency_map.detach().cpu().numpy()
    if isinstance(reference_map, torch.Tensor):
        reference_map = reference_map.detach().cpu().numpy()

    saliency_map = np.asarray(saliency_map, dtype=np.float64)
    reference_map = np.asarray(reference_map, dtype=np.float64)
    if saliency_map.ndim != 2 or reference_map.ndim != 2:
        raise ValueError(
            "compute_xai_similarity expects 2D maps; got "
            f"{saliency_map.shape} and {reference_map.shape}."
        )

    if saliency_map.shape != reference_map.shape:
        saliency_map = _resize_explanation_map(saliency_map, reference_map.shape)

    a = saliency_map.reshape(-1)
    b = reference_map.reshape(-1)

    if method == "cosine":
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < eps or norm_b < eps:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
    elif method == "normalized_l1":
        a_norm = (a - a.min()) / (a.max() - a.min() + eps)
        b_norm = (b - b.min()) / (b.max() - b.min() + eps)
        return float(1.0 - np.mean(np.abs(a_norm - b_norm)))
    else:
        raise ValueError(f"Unknown similarity method: {method}. Choose 'cosine' or 'normalized_l1'.")

