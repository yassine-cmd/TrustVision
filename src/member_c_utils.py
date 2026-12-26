"""
TrustVision - Member C shared utilities (src/member_c_utils.py)
==============================================================
Helpers shared by the SimCLR (S1) and EWC (S4) experiment code:

* temperature-scaling calibration on the shared calibration split,
* logits collection for post-hoc metrics,
* formatting helpers for the cross-effects table.

These helpers deliberately reuse ``src.eval.fit_temperature`` and
``src.eval.compute_classification_metrics`` so Member C reports exactly the
same metric contract as S0/S2/S3.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.eval import compute_classification_metrics, fit_temperature

@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns concatenated (logits, labels) for a full DataLoader pass."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model.to(device)

    logits_list = []
    labels_list = []
    for images, targets in loader:
        images = images.to(device)
        logits_list.append(model(images).detach().cpu())
        labels_list.append(targets.cpu())

    if not logits_list:
        raise ValueError("Cannot collect logits from an empty DataLoader.")

    return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)


def fit_temperature_and_evaluate(
    model: torch.nn.Module,
    cal_loader: DataLoader,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Fits temperature scaling on the calibration split (collected in a single pass)
    and returns calibrated test metrics (accuracy, macro-F1, ECE, NLL, Brier).

    Temperature scaling preserves the argmax, so accuracy and adversarial
    robustness are unchanged; only the probability quality is affected.
    If the fitted temperature does not help on the calibration split, T = 1 is kept.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model.to(device)

    cal_logits, cal_labels = collect_logits(model, cal_loader, device=device)
    cal_acc = float((cal_logits.argmax(dim=1) == cal_labels).float().mean().item())
    temperature, info = fit_temperature(cal_logits, cal_labels)

    logits, labels = collect_logits(model, test_loader, device=device)
    probs = F.softmax(logits / temperature, dim=1)
    metrics = compute_classification_metrics(probs, labels)
    metrics["cal_acc"] = round(cal_acc, 4)
    metrics["temperature"] = round(float(temperature), 4)
    metrics["temperature_fitted"] = round(info["temperature_fitted"], 4)
    metrics["calibration_accepted"] = info["calibration_accepted"]
    metrics["calibration_nll"] = round(info["calibration_nll"], 4)
    metrics["calibration_nll_fitted"] = round(info["calibration_nll_fitted"], 4)
    return metrics


def calibrated_summary(calibrated: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes a calibrated metric dict to the cross-effects column names."""
    return {
        "acc": calibrated.get("accuracy"),
        "cal_acc": calibrated.get("cal_acc"),
        "macro_f1": calibrated.get("macro_f1"),
        "ece": calibrated.get("ece"),
        "nll": calibrated.get("nll"),
        "brier": calibrated.get("brier"),
        "temperature": calibrated.get("temperature"),
        "temperature_fitted": calibrated.get("temperature_fitted"),
        "calibration_accepted": calibrated.get("calibration_accepted"),
        "calibration_nll": calibrated.get("calibration_nll"),
        "calibration_nll_fitted": calibrated.get("calibration_nll_fitted"),
    }
