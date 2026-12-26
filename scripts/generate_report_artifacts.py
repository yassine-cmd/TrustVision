"""
TrustVision - Report Artifacts & Diagnostic Benchmark Generator
Produces missing report-ready measurements, normalized confusion matrices,
train-vs-calibration curves, vector (.pdf) figures, and OOD diagnostics
without modifying any locked S0-S4 checkpoints or official stage JSONs.

Outputs:
  - results/report_artifacts.json
  - results/figures/train_vs_cal_curves.{pdf,png}
  - results/figures/confusion_matrices_grid.{pdf,png}
  - results/figures/ood_mahalanobis_distribution.{pdf,png}
  - results/figures/appendix_b_error_examples.{pdf,png}
  - results/figures/s1_simclr_label_efficiency.pdf
  - results/figures/s1_multiseed_ci.pdf
  - results/figures/s4_ewc_lambda_sweep.pdf

Usage:
  python -m scripts.generate_report_artifacts
  python scripts/generate_report_artifacts.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import transformers
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from src.data import NEU_CLASSES, get_dataloaders
from src.eval import fgsm_attack, load_model_checkpoint, load_s2_temperature
from src.model import SimCLRProjectionHead, TrustVisionCNN
from src.ood import EnergyOODDetector, InputSanitizer, MahalanobisOODDetector
from src.train import set_seed
from src.xai_cal_adv import GradCAM


FIG_DIR = REPO_ROOT / "results" / "figures"
SHORT_CLASSES = ["Cr", "In", "Pa", "PS", "RS", "Sc"]


def _has_stochastic_transforms(dataset: Any) -> bool:
    """Return True if a dataset (unwrapping Subset) contains stochastic transforms."""
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    transform = getattr(dataset, "transform", None)
    if transform is None:
        return False
    ops = getattr(transform, "transforms", [transform])
    deterministic_types = (
        torchvision.transforms.Resize,
        torchvision.transforms.CenterCrop,
        torchvision.transforms.ToTensor,
        torchvision.transforms.Normalize,
        torchvision.transforms.Grayscale,
        torchvision.transforms.ConvertImageDtype,
    )
    for op in ops:
        if not isinstance(op, deterministic_types):
            return True
    return False


def collect_environment_info() -> Dict[str, Any]:
    """Collects exact host OS, CPU, RAM, and library versions."""
    ram_gb = None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        ram_gb = None

    import sklearn
    import gradio
    import PIL

    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cpu_cores_logical": os.cpu_count(),
        "ram_gb": ram_gb,
        "cuda_available": bool(torch.cuda.is_available()),
        "libraries": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "gradio": gradio.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "pillow": PIL.__version__,
        },
    }


def summarize_model_params() -> Dict[str, Any]:
    """Computes exact total/trainable parameters and layer-by-layer shapes."""
    def inspect_module(mod: nn.Module, dummy_input: torch.Tensor) -> Dict[str, Any]:
        mod.eval()
        shapes: List[Dict[str, Any]] = []
        hooks = []

        for name, sub in mod.named_modules():
            if name == "" or len(list(sub.children())) > 0:
                continue

            def _hook_fn(n):
                def _h(_m, _inp, out):
                    out_shape = list(out.shape) if isinstance(out, torch.Tensor) else str(type(out))
                    p_total = sum(p.numel() for p in _m.parameters())
                    p_train = sum(p.numel() for p in _m.parameters() if p.requires_grad)
                    shapes.append({
                        "layer": n,
                        "type": _m.__class__.__name__,
                        "output_shape": out_shape,
                        "params": int(p_total),
                        "trainable_params": int(p_train),
                    })
                return _h

            hooks.append(sub.register_forward_hook(_hook_fn(name)))

        with torch.no_grad():
            _ = mod(dummy_input)
        for h in hooks:
            h.remove()

        return {
            "total_params": int(sum(p.numel() for p in mod.parameters())),
            "trainable_params": int(sum(p.numel() for p in mod.parameters() if p.requires_grad)),
            "buffers": int(sum(b.numel() for b in mod.buffers())),
            "layers": shapes,
        }

    cnn6 = TrustVisionCNN(num_classes=6)
    cnn3 = TrustVisionCNN(num_classes=3)
    proj = SimCLRProjectionHead(256, 256, 128)
    clip_probe = nn.Linear(512, 6)

    summary = {
        "TrustVisionCNN_6cls": inspect_module(cnn6, torch.zeros(1, 3, 96, 96)),
        "TrustVisionCNN_3cls": inspect_module(cnn3, torch.zeros(1, 3, 96, 96)),
        "SimCLRProjectionHead": inspect_module(proj, torch.zeros(1, 256)),
        "CLIP_LinearProbe_Head": {
            "total_params": int(sum(p.numel() for p in clip_probe.parameters())),
            "trainable_params": int(sum(p.numel() for p in clip_probe.parameters() if p.requires_grad)),
        },
    }

    clip_model = transformers.CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    summary["CLIP_ViT_B32_Backbone"] = {
        "total_params": int(sum(p.numel() for p in clip_model.parameters())),
        "vision_model_params": int(sum(p.numel() for p in clip_model.vision_model.parameters())),
        "visual_projection_params": int(sum(p.numel() for p in clip_model.visual_projection.parameters())),
    }
    return summary


def benchmark_inference_latencies() -> Dict[str, Any]:
    """Benchmarks real single-image CPU inference latency."""
    device = torch.device("cpu")
    cnn = load_model_checkpoint(str(ROOT / "checkpoints/cnn_base_seed42.pt"), device=device)
    cnn.eval()

    maha = MahalanobisOODDetector.load(REPO_ROOT / "checkpoints/ood_base_seed42.pt", device=device)
    energy = EnergyOODDetector(temperature=load_s2_temperature(REPO_ROOT))
    x_cnn = torch.rand(1, 3, 96, 96)

    def _bench(fn, warmup: int = 10, runs: int = 100) -> Dict[str, float]:
        for _ in range(warmup):
            fn()
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        return {
            "mean_ms": round(float(arr.mean()), 3),
            "median_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
        }

    def cnn_and_filter():  # like the application: the features are computed once
        features = cnn.get_features(x_cnn)
        energy.compute_energy_score(cnn.fc(features))
        maha.compute_distances(features)

    with torch.no_grad():
        lat_cnn = _bench(lambda: cnn(x_cnn))
        lat_cnn_ood = _bench(cnn_and_filter)

    clip_model = transformers.CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    probe = nn.Linear(512, 6)
    x_clip = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        lat_clip = _bench(
            lambda: probe(nn.functional.normalize(clip_model.get_image_features(pixel_values=x_clip), dim=-1))
        )

    return {
        "cpu_cnn_only": lat_cnn,
        "cpu_cnn_plus_ood": lat_cnn_ood,
        "cpu_clip_vit_b32_probe": lat_clip,
    }


@torch.no_grad()
def _eval_split_loss_acc(model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    crit = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        out = model(imgs)
        loss = crit(out, lbls)
        total_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(dim=1) == lbls).sum().item()
        total += imgs.size(0)
    return round(total_loss / total, 4), round(correct / total, 4)


def run_diagnostic_train_val_curves(epochs: int = 15) -> Dict[str, Any]:
    """
    Re-runs diagnostic 15-epoch trainings in memory (does NOT overwrite checkpoints)
    logging train AND calibration loss/accuracy per epoch + time/epoch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, cal_loader, _, _ = get_dataloaders(
        root_dir=str(ROOT / "data/NEU-CLS"), batch_size=32, seed=42, img_size=96, auto_download=False
    )

    # Preload tensors into RAM only when dataset transforms are strictly deterministic
    # so stochastic augmentations are never frozen across epochs.
    can_preload_train = not _has_stochastic_transforms(train_loader.dataset)
    if can_preload_train:
        train_x, train_y = [], []
        for imgs, lbls in torch.utils.data.DataLoader(train_loader.dataset, batch_size=128, shuffle=False):
            train_x.append(imgs)
            train_y.append(lbls)
        train_ds_ram = torch.utils.data.TensorDataset(torch.cat(train_x), torch.cat(train_y))
    else:
        train_ds_ram = None

    cal_x, cal_y = [], []
    for imgs, lbls in torch.utils.data.DataLoader(cal_loader.dataset, batch_size=128, shuffle=False):
        cal_x.append(imgs)
        cal_y.append(lbls)
    cal_loader_ram = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.cat(cal_x), torch.cat(cal_y)), batch_size=32, shuffle=False
    )

    # Measure 1 true disk-backed epoch latency for Baseline CNN for faithful I/O benchmark
    t_disk0 = time.perf_counter()
    for _imgs, _lbls in train_loader:
        pass
    disk_dataloader_pass_s = round(time.perf_counter() - t_disk0, 3)

    results = {}
    for mode_name, adv in [("baseline_cnn_s2", False), ("adversarial_cnn_s3", True)]:
        set_seed(42)
        if train_ds_ram is not None:
            epoch_loader = torch.utils.data.DataLoader(train_ds_ram, batch_size=32, shuffle=True)
        else:
            epoch_loader = train_loader
        model = TrustVisionCNN(num_classes=6, feature_dim=256, normalize_input=True).to(device)
        crit = nn.CrossEntropyLoss()
        # Matches src/train.py optimizer & scheduler (Adam + CosineAnnealingLR).
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        hist = {
            "epoch": [],
            "train_loss": [],
            "train_acc": [],
            "cal_loss": [],
            "cal_acc": [],
            "epoch_compute_time_s": [],
        }

        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            t_loss, t_corr, t_tot = 0.0, 0, 0
            for imgs, lbls in epoch_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                if adv:
                    n_adv = int(imgs.size(0) * 0.5)
                    clean_x, clean_y = imgs[n_adv:], lbls[n_adv:]
                    targ_x, targ_y = imgs[:n_adv], lbls[:n_adv]
                    model.eval()
                    delta = torch.empty_like(targ_x).uniform_(-0.03, 0.03)
                    adv_init = torch.clamp(targ_x + delta, 0.0, 1.0)
                    adv_x = fgsm_attack(model, adv_init, targ_y, eps=0.03)
                    adv_x = torch.max(torch.min(adv_x, targ_x + 0.03), targ_x - 0.03).clamp(0.0, 1.0)
                    model.train()
                    bx = torch.cat([clean_x, adv_x], dim=0)
                    by = torch.cat([clean_y, targ_y], dim=0)
                else:
                    bx, by = imgs, lbls

                opt.zero_grad()
                out = model(bx)
                loss = crit(out, by)
                loss.backward()
                opt.step()

                t_loss += loss.item() * bx.size(0)
                t_corr += (out.argmax(dim=1) == by).sum().item()
                t_tot += bx.size(0)

            sched.step()
            cal_loss, cal_acc = _eval_split_loss_acc(model, cal_loader_ram, device)
            dt = time.perf_counter() - t0
            hist["epoch"].append(ep)
            hist["train_loss"].append(round(t_loss / t_tot, 4))
            hist["train_acc"].append(round(t_corr / t_tot, 4))
            hist["cal_loss"].append(cal_loss)
            hist["cal_acc"].append(cal_acc)
            hist["epoch_compute_time_s"].append(round(dt, 3))
            print(
                f"  [{mode_name}] epoch {ep}/{epochs}: {dt:.2f}s | train_loss={hist['train_loss'][-1]}, cal_acc={cal_acc}",
                flush=True,
            )

        hist["mean_epoch_compute_time_s"] = round(float(np.mean(hist["epoch_compute_time_s"])), 3)
        hist["device"] = str(device)
        hist["disk_dataloader_pass_s"] = disk_dataloader_pass_s
        hist["total_compute_time_s"] = round(float(np.sum(hist["epoch_compute_time_s"])), 2)
        results[mode_name] = hist
        print(
            f"[DiagCurves] {mode_name}: mean compute {hist['mean_epoch_compute_time_s']}s/epoch (+{disk_dataloader_pass_s}s I/O), "
            f"final train_acc={hist['train_acc'][-1]}, cal_acc={hist['cal_acc'][-1]}",
            flush=True,
        )
    return results


@torch.no_grad()
def evaluate_s2_s3_confusion_and_per_class() -> Dict[str, Any]:
    """Computes exact [6x6] confusion matrices & per-class P/R/F1 for S2 & S3."""
    device = torch.device("cpu")
    _, _, test_loader, _ = get_dataloaders(
        root_dir=str(ROOT / "data/NEU-CLS"), batch_size=32, seed=42, img_size=96, auto_download=False
    )

    out_dict = {}
    for key, ckpt_name in [("S2_CNN_Base", "cnn_base_seed42.pt"), ("S3_CNN_Adv", "cnn_adv_seed42.pt")]:
        model = load_model_checkpoint(str(ROOT / "checkpoints" / ckpt_name), device=device)
        model.eval()
        y_true, y_pred, probs_list = [], [], []
        for imgs, lbls in test_loader:
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=1)
            y_true.extend(lbls.tolist())
            y_pred.extend(probs.argmax(dim=1).tolist())
            probs_list.append(probs.cpu().numpy())

        cm = confusion_matrix(y_true, y_pred, labels=list(range(6))).tolist()
        rep = classification_report(
            y_true, y_pred, target_names=NEU_CLASSES, output_dict=True, zero_division=0
        )
        out_dict[key] = {
            "confusion_matrix": cm,
            "per_class": {
                cls: {
                    "precision": round(rep[cls]["precision"], 4),
                    "recall": round(rep[cls]["recall"], 4),
                    "f1": round(rep[cls]["f1-score"], 4),
                    "support": int(rep[cls]["support"]),
                }
                for cls in NEU_CLASSES
            },
            "accuracy": round(float(rep["accuracy"]), 4),
            "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        }
    return out_dict


@torch.no_grad()
def evaluate_ood_benchmarks() -> Dict[str, Any]:
    """Evaluates Mahalanobis + Energy OOD detector on clean NEU test vs synthetic OOD batches."""
    device = torch.device("cpu")
    model = load_model_checkpoint(str(ROOT / "checkpoints/cnn_base_seed42.pt"), device=device)
    model.eval()
    ckpt_ood = torch.load(str(REPO_ROOT / "checkpoints/ood_base_seed42.pt"), map_location=device, weights_only=True)
    maha = MahalanobisOODDetector(
        centroids=ckpt_ood["centroids"],
        inv_cov=ckpt_ood["inv_cov"],
        threshold=ckpt_ood["threshold"],
        device=device,
    )
    energy = EnergyOODDetector(temperature=load_s2_temperature(REPO_ROOT), min_energy_score=2.0, max_energy_score=40.0)

    _, _, test_loader, _ = get_dataloaders(
        root_dir=str(REPO_ROOT / "data/NEU-CLS"), batch_size=32, seed=42, img_size=96, auto_download=False
    )

    id_imgs = torch.cat([imgs for imgs, _ in test_loader], dim=0)
    id_feats = model.get_features(id_imgs)
    id_logits = model.fc(id_feats)
    id_maha = maha.compute_distances(id_feats).numpy()
    id_energy_flag, id_energy_t = energy.is_ood(id_logits)
    id_energy = id_energy_t.numpy()
    id_energy_fpr = float(id_energy_flag.float().mean().item())

    rng = torch.Generator().manual_seed(42)
    ood_sets = {
        "gaussian_noise_035": (id_imgs + torch.randn(id_imgs.shape, generator=rng) * 0.35).clamp(0.0, 1.0),
        "uniform_random_texture": torch.rand(id_imgs.shape, generator=rng),
        "inverted_high_contrast": (1.0 - id_imgs).clamp(0.0, 1.0),
    }

    ood_summary = {}
    for name, ood_x in ood_sets.items():
        feats = model.get_features(ood_x)
        logits = model.fc(feats)
        dists = maha.compute_distances(feats).numpy()
        en_flag, en_t = energy.is_ood(logits)
        en = en_t.numpy()

        y_bin = np.concatenate([np.zeros(len(id_maha)), np.ones(len(dists))])
        scores_maha = np.concatenate([id_maha, dists])
        scores_energy = np.concatenate([id_energy, en])
        auroc_maha = float(roc_auc_score(y_bin, scores_maha))
        auroc_energy_upper = float(roc_auc_score(y_bin, scores_energy))
        auroc_energy_lower = float(roc_auc_score(y_bin, -scores_energy))
        tpr_at_tau = float((dists > maha.threshold).mean())
        tpr_energy = float(en_flag.float().mean().item())

        ood_summary[name] = {
            "num_samples": int(len(ood_x)),
            "maha_mean": round(float(dists.mean()), 2),
            "maha_median": round(float(np.median(dists)), 2),
            "energy_mean": round(float(en.mean()), 3),
            "tpr_at_tau": round(tpr_at_tau, 4),
            "auroc_mahalanobis": round(auroc_maha, 4),
            "tpr_energy_at_bounds": round(tpr_energy, 4),
            "auroc_energy_upper": round(auroc_energy_upper, 4),
            "auroc_energy_lower": round(auroc_energy_lower, 4),
            "raw_distances": dists.tolist(),
        }

    # Check sanitizer edge rejections
    sanitizer = InputSanitizer(target_size=96, min_res=16)
    nan_rejected = not sanitizer.validate_tensor(torch.full((1, 3, 96, 96), float("nan")))[0]
    lowres_rejected = not sanitizer.validate_tensor(torch.zeros((1, 3, 8, 8)))[0]

    return {
        "mahalanobis_threshold_tau": float(maha.threshold),
        "energy_bounds": [float(energy.min_energy_score), float(energy.max_energy_score)],
        "in_distribution_test": {
            "num_samples": int(len(id_maha)),
            "maha_mean": round(float(id_maha.mean()), 2),
            "maha_p95": round(float(np.percentile(id_maha, 95)), 2),
            "energy_mean": round(float(id_energy.mean()), 3),
            "false_positive_rate_at_tau": round(float((id_maha > maha.threshold).mean()), 4),
            "energy_false_positive_rate_at_bounds": round(id_energy_fpr, 4),
            "raw_distances": id_maha.tolist(),
        },
        "synthetic_ood": ood_summary,
        "sanitizer_checks": {
            "nan_rejected": nan_rejected,
            "low_res_rejected": lowres_rejected,
        },
    }


def plot_train_vs_cal_curves(diag: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), dpi=300)
    configs = [
        ("baseline_cnn_s2", "CNN Standard (S2)"),
        ("adversarial_cnn_s3", r"CNN Défense Adversariale (S3, $\epsilon=0.03$)"),
    ]
    for col, (key, label) in enumerate(configs):
        h = diag[key]
        ep = h["epoch"]

        # Loss
        ax_l = axes[0, col]
        ax_l.plot(ep, h["train_loss"], "o-", color="#1f77b4", lw=2, label="Perte Entraînement")
        ax_l.plot(ep, h["cal_loss"], "s--", color="#e67e22", lw=2, label="Perte Calibration (Val)")
        ax_l.set_title(f"{label} — Courbes de Perte", fontweight="bold", fontsize=11)
        ax_l.set_xlabel("Époque")
        ax_l.set_ylabel("Cross-Entropy Loss")
        ax_l.grid(True, linestyle=":", alpha=0.6)
        ax_l.legend(fontsize=9)

        # Accuracy
        ax_a = axes[1, col]
        ax_a.plot(ep, [v * 100 for v in h["train_acc"]], "o-", color="#1f77b4", lw=2, label="Exactitude Entraînement")
        ax_a.plot(ep, [v * 100 for v in h["cal_acc"]], "s--", color="#27ae60", lw=2, label="Exactitude Calibration (Val)")
        ax_a.set_title(f"{label} — Courbes d'Exactitude", fontweight="bold", fontsize=11)
        ax_a.set_xlabel("Époque")
        ax_a.set_ylabel("Exactitude (%)")
        ax_a.set_ylim(0, 105)
        ax_a.grid(True, linestyle=":", alpha=0.6)
        ax_a.legend(fontsize=9, loc="lower right")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"train_vs_cal_curves.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices_grid(s2_s3: Dict[str, Any]) -> None:
    s0 = json.loads((ROOT / "results/s0_clip.json").read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / "results/s1_simclr.json").read_text(encoding="utf-8"))
    s4 = json.loads((ROOT / "results/s4_ewc.json").read_text(encoding="utf-8"))

    ewc_replay = s4["strategies"]["ewc_replay"]
    panels = [
        ("S0 · CLIP Linear Probe", s0["theme4_linear_probe"]["calibrated"]["confusion_matrix"]),
        ("S1 · SimCLR 100% Probe", s1["simclr"]["label_fractions"]["100pct"]["confusion_matrix"]),
        ("S2 · CNN Standard Base", s2_s3["S2_CNN_Base"]["confusion_matrix"]),
        ("S3 · CNN Défense Adv", s2_s3["S3_CNN_Adv"]["confusion_matrix"]),
        ("S4 · Replay Seul", s4["strategies"]["replay"]["metrics"]["confusion_matrix"]),
        (f"S4 · EWC + Replay λ={ewc_replay['ewc_lambda']:g}", ewc_replay["metrics"]["confusion_matrix"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=300)
    for ax, (title, cm_raw) in zip(axes.flat, panels):
        cm = np.array(cm_raw, dtype=np.float64)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0)
        accuracy = 100.0 * np.trace(cm) / cm.sum()
        ax.set_title(f"{title} ({accuracy:.2f}%)", fontsize=10, fontweight="bold")
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(SHORT_CLASSES, fontsize=8)
        ax.set_yticklabels(SHORT_CLASSES, fontsize=8)
        ax.set_xlabel("Classe prédite", fontsize=8.5)
        ax.set_ylabel("Classe réelle", fontsize=8.5)

        for i in range(6):
            for j in range(6):
                val = cm_norm[i, j]
                cnt = int(cm[i, j])
                if cnt > 0 or i == j:
                    color = "white" if val > 55.0 else "#1a1a1a"
                    ax.text(j, i, f"{val:.0f}%\n({cnt})", ha="center", va="center", color=color, fontsize=6.5)

    fig.subplots_adjust(right=0.92, hspace=0.35, wspace=0.25)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Taux de rappel par classe (%)")
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"confusion_matrices_grid.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_ood_distribution(ood_res: Dict[str, Any]) -> None:
    id_d = np.clip(np.array(ood_res["in_distribution_test"]["raw_distances"]), 1.0, None)
    tau = ood_res["mahalanobis_threshold_tau"]
    g_d = np.clip(np.array(ood_res["synthetic_ood"]["gaussian_noise_035"]["raw_distances"]), 1.0, None)
    u_d = np.clip(np.array(ood_res["synthetic_ood"]["uniform_random_texture"]["raw_distances"]), 1.0, None)
    inv_d = np.clip(np.array(ood_res["synthetic_ood"]["inverted_high_contrast"]["raw_distances"]), 1.0, None)

    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=300)
    lo = max(10.0, min(id_d.min(), inv_d.min()) * 0.8)
    hi = max(id_d.max(), g_d.max(), u_d.max(), inv_d.max()) * 1.15
    bins = np.logspace(np.log10(lo), np.log10(hi), 50)
    ax.hist(id_d, bins=bins, alpha=0.70, color="#2ecc71", label=f"NEU-CLS Test ID (moy={id_d.mean():.0f})")
    ax.hist(inv_d, bins=bins, alpha=0.55, color="#f39c12", label=f"Contraste Inversé (moy={inv_d.mean():.0f})")
    ax.hist(g_d, bins=bins, alpha=0.55, color="#e74c3c", label=f"Bruit Gaussien σ=0.35 (moy={g_d.mean():.0f})")
    ax.hist(u_d, bins=bins, alpha=0.55, color="#8e44ad", label=f"Texture Aléatoire Uniforme (moy={u_d.mean():.0f})")
    ax.axvline(tau, color="#1a1a1a", linestyle="--", lw=2.0, label=rf"Seuil calibré $\tau_{{ood}} = {tau:.2f}$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Distance de Mahalanobis $D_M(z)$ (échelle logarithmique)", fontweight="bold")
    ax.set_ylabel("Nombre d'échantillons (n = 360)", fontweight="bold")
    ax.set_title("Sécurité OOD : Distribution des distances de Mahalanobis (ID vs Anomalies Synthétiques)", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper center")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"ood_mahalanobis_distribution.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_appendix_b_examples() -> None:
    device = torch.device("cpu")
    model = load_model_checkpoint(str(ROOT / "checkpoints/cnn_base_seed42.pt"), device=device)
    model.eval()
    _, _, test_loader, _ = get_dataloaders(
        root_dir=str(ROOT / "data/NEU-CLS"), batch_size=32, seed=42, img_size=96, auto_download=False
    )

    T = load_s2_temperature(REPO_ROOT)
    correct_items, error_items = [], []
    seen_correct_cls = set()

    for imgs, lbls in test_loader:
        with torch.no_grad():
            logits = model(imgs)
            probs = torch.softmax(logits / T, dim=1)
            confs, preds = probs.max(dim=1)
        for i in range(imgs.size(0)):
            yt, yp, c = int(lbls[i]), int(preds[i]), float(confs[i])
            if yt == yp and yt not in seen_correct_cls and len(correct_items) < 4:
                seen_correct_cls.add(yt)
                correct_items.append((imgs[i], yt, yp, c))
            elif yt != yp and len(error_items) < 4:
                error_items.append((imgs[i], yt, yp, c))
        if len(correct_items) == 4 and len(error_items) == 4:
            break

    items = correct_items + error_items
    gradcam = GradCAM(model)
    imgs_t = torch.stack([x[0] for x in items])
    cams = gradcam(imgs_t)
    gradcam.remove_hooks()

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8), dpi=300)
    for idx, (ax, (img, yt, yp, c)) in enumerate(zip(axes.flat, items)):
        img_np = img.permute(1, 2, 0).numpy()
        ax.imshow(img_np)
        ax.imshow(cams[idx], cmap="jet", alpha=0.45)
        status = "CORRECT" if yt == yp else "ERREUR"
        color = "#1e8449" if yt == yp else "#c0392b"
        ax.set_title(
            f"[{status}] Réel: {NEU_CLASSES[yt]}\nPrédit: {NEU_CLASSES[yp]} ({c*100:.1f}%)",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )
        ax.axis("off")

    fig.suptitle(
        f"Annexe B — Prédictions Correctes (haut) vs Erreurs de Classification (bas) avec Grad-CAM (CNN Base T={T:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"appendix_b_error_examples.{ext}", bbox_inches="tight")
    plt.close(fig)


def export_member_c_vector_pdfs() -> None:
    """Re-renders Member C figures as crisp vector PDFs alongside existing PNGs."""
    from src.run_member_c import plot_s1_label_efficiency, plot_s4_lambda_sweep
    from scripts.run_s1_multiseed import plot_ci

    s1 = json.loads((ROOT / "results/s1_simclr.json").read_text(encoding="utf-8"))
    s4 = json.loads((ROOT / "results/s4_ewc.json").read_text(encoding="utf-8"))
    s1_ci = json.loads((ROOT / "results/s1_multiseed_ci.json").read_text(encoding="utf-8"))

    plot_s1_label_efficiency(
        s1["simclr"]["label_fractions"],
        s1["supervised_from_scratch"]["label_fractions"],
        FIG_DIR / "s1_simclr_label_efficiency.pdf",
    )
    plot_s4_lambda_sweep(s4, FIG_DIR / "s4_ewc_lambda_sweep.pdf")
    plot_ci(s1_ci["aggregates"], [0.01, 0.05], FIG_DIR / "s1_multiseed_ci.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency-only", action="store_true",
                        help="only remeasure the environment and CPU latencies on this machine")
    out_path = ROOT / "results" / "report_artifacts.json"
    if parser.parse_args().latency_only:
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        payload["environment"] = collect_environment_info()
        payload["inference_latencies"] = benchmark_inference_latencies()
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload["inference_latencies"], indent=2))
        return

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/7] Collecting environment & model parameters...", flush=True)
    env = collect_environment_info()
    params = summarize_model_params()

    print("[2/7] Benchmarking CPU inference latencies...", flush=True)
    latencies = benchmark_inference_latencies()

    print("[3/7] Running 15-epoch diagnostic train-vs-cal curves...", flush=True)
    diag_curves = run_diagnostic_train_val_curves(epochs=15)

    print("[4/7] Evaluating S2 & S3 confusion matrices + per-class metrics...", flush=True)
    s2_s3_cm = evaluate_s2_s3_confusion_and_per_class()

    print("[5/7] Evaluating OOD Mahalanobis/Energy benchmark...", flush=True)
    ood_res = evaluate_ood_benchmarks()

    print("[6/7] Plotting new report figures (PDF + PNG)...", flush=True)
    plot_train_vs_cal_curves(diag_curves)
    plot_confusion_matrices_grid(s2_s3_cm)
    plot_ood_distribution(ood_res)
    plot_appendix_b_examples()

    print("[7/7] Generating vector PDFs for existing S0-S4 figures...", flush=True)
    from src.generate_figures import generate_all_figures
    generate_all_figures()
    export_member_c_vector_pdfs()

    # Strip raw per-sample OOD arrays before saving compact JSON
    ood_compact = json.loads(json.dumps(ood_res))
    ood_compact["in_distribution_test"].pop("raw_distances", None)
    for k in ood_compact["synthetic_ood"]:
        ood_compact["synthetic_ood"][k].pop("raw_distances", None)

    out_payload = {
        "environment": env,
        "model_parameters": params,
        "inference_latencies": latencies,
        "diagnostic_train_vs_cal_curves": diag_curves,
        "s2_s3_confusion_and_per_class": s2_s3_cm,
        "ood_benchmark": ood_compact,
    }
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[Done] Saved {out_path}")


if __name__ == "__main__":
    main()
