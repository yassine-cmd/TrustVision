"""
TrustVision - Q3 audit: what does FGSM adversarial training change?

Runs the experiments behind the mini-article "Robustesse adversariale,
calibration et effondrement des predictions". Every number reported in the
article is produced here and written to results/q3/.

Stages
------
main       seed 42: clean / calibrated / robust metrics, CIs, McNemar, sweep
multiseed  train (if needed) and evaluate splits 123 and 999, then aggregate
extra      fine eps sweep, Grad-CAM inter-model baseline, post-hoc calibration
           under attack, attack-time calibration diagnostics
strong     PGD-10 / PGD-20 and random-sign noise controls on the three splits
variants   train and evaluate the training-budget controls (eps, mix, noise)

`--stage all` runs main, then multiseed (which may train the 123/999
checkpoints), then extra, then the strong-attack and variant stages.

Usage
-----
    python scripts/run_q3_audit.py --stage all
    python scripts/run_q3_audit.py --stage main

The script only reads existing checkpoints and the locked splits; it never
modifies src/ or any previously published result file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import get_dataloaders
from src.eval import (
    TemperatureScaler,
    compute_classification_metrics,
    compute_ece,
    fgsm_attack,
    load_model_checkpoint,
)
from src.member_c_utils import fit_temperature_and_evaluate
from src.train import train_cnn
from src.xai_cal_adv import GradCAM, compute_intra_pipeline_stability

DATA = REPO_ROOT / "data" / "NEU-CLS"
CKPT = REPO_ROOT / "checkpoints"
OUT = REPO_ROOT / "results" / "q3"
SPLITS_PATH = REPO_ROOT / "configs" / "splits.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPS = 0.03
EPSILONS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10]
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261213
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
MODEL_PATHS = {
    "S2_CNN_Base": CKPT / "cnn_base_seed42.pt",
    "S3_CNN_Adv": CKPT / "cnn_adv_seed42.pt",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def to_py(obj):
    """Recursively convert numpy/torch scalars and arrays to JSON-safe Python."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def splits_sha256() -> str:
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"Missing splits file: {SPLITS_PATH}")
    return file_sha256(SPLITS_PATH)


def load_s2_calibrated_temperature() -> float | None:
    s2_path = REPO_ROOT / "results" / "s2_calibration.json"
    if not s2_path.exists():
        return None
    data = json.loads(s2_path.read_text(encoding="utf-8"))
    return float(data["temperature_scaling"]["optimal_temperature_T"])


def build_cache_meta(checkpoints: list[Path], extra: dict | None = None) -> dict:
    ckpt_hashes = {}
    for ckpt in sorted(checkpoints, key=lambda p: p.name):
        if ckpt.exists():
            ckpt_hashes[ckpt.name] = file_sha256(ckpt)
    meta = {
        "splits_sha256": splits_sha256(),
        "checkpoints_sha256": ckpt_hashes,
    }
    if extra is not None:
        meta["config"] = extra
    return meta


def cache_meta_matches(payload: dict, expected_meta: dict, label: str) -> bool:
    cached = payload.get("cache_meta")
    if not isinstance(cached, dict):
        print(
            f"[cache] {label}: missing cache_meta (splits/checkpoint fingerprint); recomputing.",
            flush=True,
        )
        return False
    if cached.get("splits_sha256") != expected_meta["splits_sha256"]:
        print(f"[cache] {label}: splits_sha256 mismatch; recomputing.", flush=True)
        return False
    if cached.get("checkpoints_sha256") != expected_meta["checkpoints_sha256"]:
        print(f"[cache] {label}: checkpoint SHA-256 mismatch; recomputing.", flush=True)
        return False
    if expected_meta.get("config") is not None and cached.get("config") != expected_meta["config"]:
        print(f"[cache] {label}: config mismatch; recomputing.", flush=True)
        return False
    return True


def dump(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(to_py(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {path.relative_to(REPO_ROOT)}", flush=True)


def loaders(seed: int):
    return get_dataloaders(
        root_dir=str(DATA), batch_size=32, seed=seed, img_size=96, num_workers=0
    )


def load_model(path: Path) -> torch.nn.Module:
    model = load_model_checkpoint(str(path), device=DEVICE)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_clean(model, loader):
    logits_all, labels_all = [], []
    for images, labels in loader:
        logits_all.append(model(images.to(DEVICE)).cpu())
        labels_all.append(labels.cpu())
    return torch.cat(logits_all), torch.cat(labels_all)


def collect_adv(model, loader, eps: float):
    preds_all, labels_all, logits_all = [], [], []
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        adv = fgsm_attack(model, images, labels, eps=eps)
        with torch.no_grad():
            logits = model(adv)
        preds_all.append(logits.argmax(1).cpu())
        labels_all.append(labels.cpu())
        logits_all.append(logits.cpu())
    return torch.cat(preds_all), torch.cat(labels_all), torch.cat(logits_all)


def pgd_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = EPS,
    alpha: float | None = None,
    steps: int = 10,
    random_start: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """PGD in the L_inf ball, with a random start (Madry et al.)."""
    if alpha is None:
        alpha = eps / 4.0
    model.eval()
    x = images.detach().clone()
    if random_start:
        noise = torch.rand(x.shape, generator=generator, device=x.device)
        x = torch.clamp(x + (2.0 * noise - 1.0) * eps, 0.0, 1.0)
    for _ in range(steps):
        x = x.detach().requires_grad_(True)
        loss = F.cross_entropy(model(x), labels)
        grad = torch.autograd.grad(loss, x)[0]
        x = x.detach() + alpha * grad.sign()
        x = torch.max(torch.min(x, images + eps), images - eps)
        x = torch.clamp(x, 0.0, 1.0)
    return x.detach()


def random_sign_noise(
    images: torch.Tensor, eps: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Rademacher (+/- eps) noise, same L_inf budget as the attack."""
    noise = (
        torch.randint(0, 2, images.shape, generator=generator, device=images.device).float()
        * 2.0
        - 1.0
    )
    return torch.clamp(images + eps * noise, 0.0, 1.0)


def collect_perturbed(
    model,
    loader,
    kind: str,
    eps: float = EPS,
    steps: int = 10,
    seed: int = 20261213,
):
    """Collect predictions under FGSM, PGD, or random sign noise."""
    preds_all, labels_all, logits_all = [], [], []
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        if kind == "fgsm":
            perturbed = fgsm_attack(model, images, labels, eps=eps)
        elif kind == "pgd":
            perturbed = pgd_attack(
                model, images, labels, eps=eps, steps=steps, generator=generator
            )
        elif kind == "noise":
            perturbed = random_sign_noise(images, eps, generator=generator)
        else:
            raise ValueError(f"unknown perturbation {kind!r}")
        with torch.no_grad():
            logits = model(perturbed)
        preds_all.append(logits.argmax(1).cpu())
        labels_all.append(labels.cpu())
        logits_all.append(logits.cpu())
    return torch.cat(preds_all), torch.cat(labels_all), torch.cat(logits_all)


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def bootstrap_ci_accuracy(correct, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, dtype=np.float64)
    n = len(correct)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = correct[rng.integers(0, n, size=n)].mean()
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def bootstrap_ci_ece(probs, labels, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    probs_t = torch.as_tensor(probs, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.long)
    n = labels_t.shape[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = torch.as_tensor(rng.integers(0, n, size=n), dtype=torch.long)
        vals[b] = compute_ece(probs_t[idx], labels_t[idx], n_bins=10)[0]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def mcnemar(labels, preds_a, preds_b):
    """Exact two-sided McNemar test for two paired classifiers."""
    labels = np.asarray(labels)
    a_ok = np.asarray(preds_a) == labels
    b_ok = np.asarray(preds_b) == labels
    a_wrong_b_right = int(np.sum(~a_ok & b_ok))
    a_right_b_wrong = int(np.sum(a_ok & ~b_ok))
    discordant = a_wrong_b_right + a_right_b_wrong
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                min(a_wrong_b_right, a_right_b_wrong), discordant, 0.5, alternative="two-sided"
            ).pvalue
        )
    return {
        "a_wrong_b_right": a_wrong_b_right,
        "a_right_b_wrong": a_right_b_wrong,
        "discordant": discordant,
        "p_value_exact": p_value,
    }


def per_class(labels, preds):
    labels = labels.numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    preds = preds.numpy() if isinstance(preds, torch.Tensor) else np.asarray(preds)
    ids = list(range(len(CLASS_NAMES)))
    f1 = f1_score(labels, preds, average=None, labels=ids, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=ids)
    out = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        predicted = int(cm[:, i].sum())
        support = int(cm[i, :].sum())
        out[name] = {
            "precision": round(tp / predicted, 4) if predicted else 0.0,
            "recall": round(tp / support, 4) if support else 0.0,
            "f1": round(float(f1[i]), 4),
            "support": support,
        }
    return out, cm.tolist()


def metric_block(probs, labels, preds):
    block = compute_classification_metrics(probs, labels)
    block.pop("confusion_matrix", None)
    block.pop("bin_stats", None)
    block["accuracy"] = round(float((preds == labels).float().mean()), 4)
    block["accuracy_ci95"] = bootstrap_ci_accuracy((preds == labels).numpy())
    block["ece_ci95"] = bootstrap_ci_ece(probs, labels)
    block["per_class"], block["confusion_matrix"] = per_class(labels, preds)
    conf = probs.max(1).values
    correct = preds == labels
    block["mean_confidence"] = round(float(conf.mean()), 4)
    block["mean_confidence_wrong"] = (
        round(float(conf[~correct].mean()), 4) if (~correct).any() else None
    )
    block["prediction_histogram"] = torch.bincount(preds, minlength=len(CLASS_NAMES)).tolist()
    return block


def fit_temperature(logits, labels) -> float:
    return float(TemperatureScaler().fit(logits, labels))


# --------------------------------------------------------------------------- #
# stage: main (seed 42)
# --------------------------------------------------------------------------- #
def stage_main():
    print("[main] seed 42", flush=True)
    _, cal_loader, test_loader, _ = loaders(42)
    result = {
        "protocol": {
            "seed": 42,
            "splits_sha256": splits_sha256(),
            "test_size": len(test_loader.dataset),
            "cal_size": len(cal_loader.dataset),
            "attack": "single-step FGSM on raw model logits, images in [0,1]",
            "robust_accuracy_epsilon": EPS,
            "temperature_scaling": "fitted on the 180-image calibration split only",
            "bootstrap_resamples": BOOTSTRAP_N,
            "device": str(DEVICE),
        },
        "cache_meta": build_cache_meta(
            list(MODEL_PATHS.values()),
            extra={"eps": EPS, "epsilons": EPSILONS, "bootstrap_n": BOOTSTRAP_N},
        ),
        "models": {},
    }

    clean_preds, clean_labels, robust_preds, robust_labels = {}, None, {}, None
    for name, path in MODEL_PATHS.items():
        print(f"[main] {name}", flush=True)
        model = load_model(path)
        logits, labels = collect_clean(model, test_loader)
        probs = F.softmax(logits, 1)
        raw = metric_block(probs, labels, probs.argmax(1))
        clean_preds[name], clean_labels = probs.argmax(1).numpy(), labels.numpy()

        calibrated = fit_temperature_and_evaluate(
            model, cal_loader, test_loader, device=DEVICE
        )
        calibrated.pop("confusion_matrix", None)
        calibrated.pop("bin_stats", None)
        calibrated["ece_ci95"] = bootstrap_ci_ece(
            F.softmax(logits / calibrated["temperature"], 1), labels
        )

        sweep = {}
        for eps in EPSILONS:
            preds, eps_labels, eps_logits = collect_adv(model, test_loader, eps)
            eps_probs = F.softmax(eps_logits, 1)
            sweep[f"{eps}"] = {
                "accuracy": round(float((preds == eps_labels).float().mean()), 4),
                "accuracy_ci95": bootstrap_ci_accuracy((preds == eps_labels).numpy()),
                "nll": round(float(F.cross_entropy(eps_logits, eps_labels)), 4),
                "correct": int((preds == eps_labels).sum()),
                "total": int(eps_labels.numel()),
            }
            if eps == EPS:
                robust = metric_block(eps_probs, eps_labels, preds)
                robust_preds[name], robust_labels = preds.numpy(), eps_labels.numpy()

        result["models"][name] = {
            "raw": raw,
            "calibrated": calibrated,
            "robust_at_0.03": robust,
            "fgsm_sweep": sweep,
        }

    result["paired_tests"] = {
        "clean_S2_vs_S3": mcnemar(clean_labels, clean_preds["S2_CNN_Base"], clean_preds["S3_CNN_Adv"]),
        "robust_0.03_S2_vs_S3": mcnemar(
            robust_labels, robust_preds["S2_CNN_Base"], robust_preds["S3_CNN_Adv"]
        ),
    }

    s2, s3 = result["models"]["S2_CNN_Base"], result["models"]["S3_CNN_Adv"]
    result["summary"] = {
        "clean_accuracy_delta": round(s3["raw"]["accuracy"] - s2["raw"]["accuracy"], 4),
        "robust_accuracy_delta": round(
            s3["robust_at_0.03"]["accuracy"] - s2["robust_at_0.03"]["accuracy"], 4
        ),
        "raw_ece_delta": round(s3["raw"]["ece"] - s2["raw"]["ece"], 4),
        "calibrated_ece_delta": round(s3["calibrated"]["ece"] - s2["calibrated"]["ece"], 4),
        "raw_nll_delta": round(s3["raw"]["nll"] - s2["raw"]["nll"], 4),
        "calibrated_nll_delta": round(s3["calibrated"]["nll"] - s2["calibrated"]["nll"], 4),
        "raw_brier_delta": round(s3["raw"]["brier"] - s2["raw"]["brier"], 4),
        "calibrated_brier_delta": round(s3["calibrated"]["brier"] - s2["calibrated"]["brier"], 4),
        "s2_temperature": s2["calibrated"]["temperature"],
        "s3_temperature": s3["calibrated"]["temperature"],
    }
    dump("audit.json", result)


# --------------------------------------------------------------------------- #
# stage: extra controls
# --------------------------------------------------------------------------- #
def stage_extra():
    _, cal_loader, test_loader, _ = loaders(42)
    print("[extra] accuracy vs epsilon, all splits", flush=True)
    sweep = {"epsilons": EPSILONS, "accuracy": {}}
    for seed in (42, 123, 999):
        loader = test_loader if seed == 42 else loaders(seed)[2]
        sweep["accuracy"][str(seed)] = {}
        for key, stem in [("S2", "cnn_base"), ("S3", "cnn_adv")]:
            path = CKPT / f"{stem}_seed{seed}.pt"
            if not path.exists():
                continue
            model = load_model(path)
            sweep["accuracy"][str(seed)][key] = {}
            for eps in EPSILONS:
                preds, labels, _ = collect_adv(model, loader, eps)
                sweep["accuracy"][str(seed)][key][f"{eps}"] = round(
                    float((preds == labels).float().mean()), 4
                )
    dump("sweep_all_splits.json", sweep)
    stage_posthoc()


def stage_xai():
    """Grad-CAM similarity: headline pair plus same-recipe baselines.

    All three unordered pairs of the three split models are reported for each
    recipe, so a cross-model value can be compared with a proper null range.
    """
    print("[xai] Grad-CAM inter-model baseline", flush=True)
    _, _, test_loader, _ = loaders(42)
    cams = {}
    for name, path in MODEL_PATHS.items():
        cam = GradCAM(load_model(path))
        maps = [cam(images.to(DEVICE)) for images, _ in test_loader]
        cam.remove_hooks()
        cams[name] = np.concatenate(maps, axis=0)
    for seed in (123, 999):
        base = CKPT / f"cnn_base_seed{seed}.pt"
        if base.exists():
            cam = GradCAM(load_model(base))
            maps = [cam(images.to(DEVICE)) for images, _ in test_loader]
            cam.remove_hooks()
            cams[f"S2@{seed}"] = np.concatenate(maps, axis=0)
        adv = CKPT / f"cnn_adv_seed{seed}.pt"
        if adv.exists():
            cam = GradCAM(load_model(adv))
            maps = [cam(images.to(DEVICE)) for images, _ in test_loader]
            cam.remove_hooks()
            cams[f"S3@{seed}"] = np.concatenate(maps, axis=0)
    pairs = [("S2_CNN_Base", "S3_CNN_Adv", "defense effect (headline)")]
    for recipe, members in [
        ("S2", ["S2_CNN_Base", "S2@123", "S2@999"]),
        ("S3", ["S3_CNN_Adv", "S3@123", "S3@999"]),
    ]:
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if a in cams and b in cams:
                    pairs.append((a, b, f"same {recipe} recipe, different splits"))
    xai = {"num_samples": int(next(iter(cams.values())).shape[0]), "pairs": {}}
    for a, b, label in pairs:
        xai["pairs"][f"{a}_vs_{b}"] = {
            "cosine": round(float(compute_intra_pipeline_stability(cams[a], cams[b])), 4),
            "label": label,
        }
    dump("xai_baseline.json", xai)


def stage_posthoc():
    print("[extra] post-hoc calibration under attack", flush=True)
    _, cal_loader, test_loader, _ = loaders(42)
    s2_ref_t = load_s2_calibrated_temperature()
    posthoc = {
        "eps": EPS,
        "splits_sha256": splits_sha256(),
        "s2_calibration_json_T": s2_ref_t,
        "models": {},
    }
    for name, path in MODEL_PATHS.items():
        model = load_model(path)
        # Use the exact same fit_temperature_and_evaluate path as stage_main/stage_multiseed
        # so T_clean stays consistent across audit.json and posthoc_attack.json.
        cal_eval = fit_temperature_and_evaluate(
            model, cal_loader, test_loader, device=DEVICE
        )
        t_clean = float(cal_eval["temperature"])
        _, adv_labels, adv_logits = collect_adv(model, test_loader, EPS)
        t_oracle = fit_temperature(adv_logits, adv_labels)
        posthoc["models"][name] = {
            "robust_accuracy": round(float((adv_logits.argmax(1) == adv_labels).float().mean()), 4),
            "T_clean": round(t_clean, 4),
            "T_oracle": round(t_oracle, 4),
            "ece_T1": round(float(compute_ece(F.softmax(adv_logits, 1), adv_labels)[0]), 4),
            "ece_Tclean": round(
                float(compute_ece(F.softmax(adv_logits / t_clean, 1), adv_labels)[0]), 4
            ),
            "ece_Toracle": round(
                float(compute_ece(F.softmax(adv_logits / t_oracle, 1), adv_labels)[0]), 4
            ),
            "nll_T1": round(float(F.cross_entropy(adv_logits, adv_labels)), 4),
            "nll_Tclean": round(float(F.cross_entropy(adv_logits / t_clean, adv_labels)), 4),
        }
    dump("posthoc_attack.json", posthoc)

    print("[extra] attack-time calibration diagnostics", flush=True)
    adv_cal = {"eps": EPS}
    for name, path in MODEL_PATHS.items():
        model = load_model(path)
        clean_logits, clean_labels = collect_clean(model, test_loader)
        _, adv_labels, adv_logits = collect_adv(model, test_loader, EPS)
        entry = {}
        for tag, logits, labels in [
            ("clean", clean_logits, clean_labels),
            ("adv_eps_0.03", adv_logits, adv_labels),
        ]:
            probs = F.softmax(logits, 1)
            preds = probs.argmax(1)
            conf = probs.max(1).values
            correct = preds == labels
            entry[tag] = {
                "accuracy": round(float(correct.float().mean()), 4),
                "ece": round(float(compute_ece(probs, labels)[0]), 4),
                "ece_ci95": bootstrap_ci_ece(probs, labels),
                "nll": round(float(F.cross_entropy(logits, labels)), 4),
                "brier": round(
                    float(
                        (
                            (probs - F.one_hot(labels, probs.shape[1]).float()) ** 2
                        ).sum(1).mean()
                    ),
                    4,
                ),
                "mean_confidence": round(float(conf.mean()), 4),
                "mean_confidence_wrong": (
                    round(float(conf[~correct].mean()), 4) if (~correct).any() else None
                ),
                "n_wrong": int((~correct).sum()),
            }
        adv_cal[name] = entry
    dump("adv_calibration.json", adv_cal)


# --------------------------------------------------------------------------- #
# stage: strong attacks and noise control
# --------------------------------------------------------------------------- #
def stage_strong():
    print("[strong] PGD-10 / PGD-20 and random-sign noise", flush=True)
    result = {
        "eps": EPS,
        "pgd": {"steps": 10, "alpha": round(EPS / 4, 5), "random_start": True},
        "splits": {},
    }
    for seed in (42, 123, 999):
        print(f"[strong] seed {seed}", flush=True)
        loader = loaders(seed)[2]
        result["splits"][str(seed)] = {}
        for key, stem in [("S2", "cnn_base"), ("S3", "cnn_adv")]:
            path = CKPT / f"{stem}_seed{seed}.pt"
            if not path.exists():
                continue
            model = load_model(path)
            entry = {}
            checks = [
                ("fgsm_0.03", "fgsm", EPS, 1),
                ("pgd10_0.03", "pgd", EPS, 10),
                ("noise_0.03", "noise", EPS, 1),
            ]
            if seed == 42:
                checks += [
                    ("pgd20_0.03", "pgd", EPS, 20),
                    ("pgd10_0.05", "pgd", 0.05, 10),
                ]
            for label, kind, eps, steps in checks:
                preds, labels, logits = collect_perturbed(
                    model, loader, kind, eps=eps, steps=steps
                )
                entry[label] = metric_block(F.softmax(logits, 1), labels, preds)
            result["splits"][str(seed)][key] = entry
    ckpts = [CKPT / f"{stem}_seed{s}.pt" for s in (42, 123, 999) for stem in ("cnn_base", "cnn_adv")]
    result["cache_meta"] = build_cache_meta(ckpts, extra={"eps": EPS, "pgd": result["pgd"]})
    dump("strong_attack.json", result)


# --------------------------------------------------------------------------- #
# stage: training variants (eps, mix, noise baseline)
# --------------------------------------------------------------------------- #
VARIANTS = {
    "eps0.01": {
        "path": CKPT / "cnn_adv_seed42_eps0.01.pt",
        "kwargs": dict(adversarial=True, adv_eps=0.01, adv_ratio=0.5, perturbation="fgsm"),
    },
    "mix1.0": {
        "path": CKPT / "cnn_adv_seed42_mix1.0.pt",
        "kwargs": dict(adversarial=True, adv_eps=EPS, adv_ratio=1.0, perturbation="fgsm"),
    },
    "noise": {
        "path": CKPT / "cnn_noise_seed42.pt",
        "kwargs": dict(adversarial=True, adv_eps=EPS, adv_ratio=0.5, perturbation="noise"),
    },
}


def stage_variants():
    print("[variants] training controls and robustness trade-off", flush=True)
    _, cal_loader, test_loader, _ = loaders(42)
    result = {"reference": "seed 42", "variants": {}}
    for name, spec in VARIANTS.items():
        path = spec["path"]
        if not path.exists():
            print(f"[variants] training {path.name}", flush=True)
            train_cnn(
                seed=42,
                epochs=15,
                batch_size=32,
                lr=1e-3,
                weight_decay=1e-4,
                device=DEVICE,
                save_path=str(path),
                random_start=True,
                root_dir=str(DATA),
                **spec["kwargs"],
            )
        model = load_model(path)
        logits, labels = collect_clean(model, test_loader)
        entry = {"clean": metric_block(F.softmax(logits, 1), labels, logits.argmax(1))}
        for label, kind, eps, steps in [
            ("fgsm_0.03", "fgsm", EPS, 1),
            ("pgd10_0.03", "pgd", EPS, 10),
            ("noise_0.03", "noise", EPS, 1),
        ]:
            preds, labels, adv_logits = collect_perturbed(
                model, test_loader, kind, eps=eps, steps=steps
            )
            entry[label] = metric_block(F.softmax(adv_logits, 1), labels, preds)
        result["variants"][name] = entry
    result["cache_meta"] = build_cache_meta(
        [spec["path"] for spec in VARIANTS.values()],
        extra={"eps": EPS, "seed": 42},
    )
    dump("variants.json", result)


# --------------------------------------------------------------------------- #
# stage: multiseed
# --------------------------------------------------------------------------- #
def evaluate_split(seed: int):
    _, cal_loader, test_loader, _ = loaders(seed)
    test_labels = np.concatenate([labels.numpy() for _, labels in test_loader])
    result = {}
    clean_preds = {}
    robust_preds = {}
    for name, adversarial in [("S2_CNN_Base", False), ("S3_CNN_Adv", True)]:
        path = CKPT / f"{'cnn_base' if not adversarial else 'cnn_adv'}_seed{seed}.pt"
        if not path.exists():
            print(f"[multiseed] training {path.name}", flush=True)
            train_cnn(
                seed=seed,
                epochs=15,
                batch_size=32,
                lr=1e-3,
                weight_decay=1e-4,
                device=DEVICE,
                save_path=str(path),
                adversarial=adversarial,
                adv_eps=EPS,
                adv_ratio=0.5,
                random_start=True,
                root_dir=str(DATA),
            )
        model = load_model(path)
        logits, labels = collect_clean(model, test_loader)
        probs = F.softmax(logits, 1)
        raw = metric_block(probs, labels, probs.argmax(1))

        calibrated = fit_temperature_and_evaluate(
            model, cal_loader, test_loader, device=DEVICE
        )
        calibrated.pop("confusion_matrix", None)
        calibrated.pop("bin_stats", None)

        preds, eps_labels, eps_logits = collect_adv(model, test_loader, EPS)
        robust_block = metric_block(F.softmax(eps_logits, 1), eps_labels, preds)

        clean_preds[name] = probs.argmax(1).numpy()
        robust_preds[name] = preds.numpy()
        result[name] = {"raw": raw, "calibrated": calibrated, "robust_at_0.03": robust_block}

    result["paired_tests"] = {
        "clean_S2_vs_S3": mcnemar(
            test_labels, clean_preds["S2_CNN_Base"], clean_preds["S3_CNN_Adv"]
        ),
        "robust_0.03_S2_vs_S3": mcnemar(
            test_labels, robust_preds["S2_CNN_Base"], robust_preds["S3_CNN_Adv"]
        ),
    }
    return result


def stage_multiseed(use_cache: bool = True):
    print("[multiseed] splits 123 and 999", flush=True)
    per_seed = {}
    for seed in (123, 999):
        print(f"[multiseed] seed {seed}", flush=True)
        per_seed[f"seed_{seed}"] = evaluate_split(seed)

    audit_path = OUT / "audit.json"
    aggregates = {
        "clean_acc": {"S2": [], "S3": []},
        "robust_acc": {"S2": [], "S3": []},
        "ece_raw": {"S2": [], "S3": []},
        "ece_cal": {"S2": [], "S3": []},
    }
    seed42_entry = None
    if use_cache and audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        expected_meta = build_cache_meta(
            list(MODEL_PATHS.values()),
            extra={"eps": EPS, "epsilons": EPSILONS, "bootstrap_n": BOOTSTRAP_N},
        )
        if cache_meta_matches(audit, expected_meta, "audit.json"):
            seed42_entry = audit["models"]
    if seed42_entry is None:
        print("[multiseed] evaluating seed 42 directly (no-cache or fingerprint mismatch)", flush=True)
        seed42_entry = evaluate_split(42)

    for tag, key in [("S2_CNN_Base", "S2"), ("S3_CNN_Adv", "S3")]:
        entry = seed42_entry[tag]
        aggregates["clean_acc"][key].append(entry["raw"]["accuracy"])
        aggregates["robust_acc"][key].append(entry["robust_at_0.03"]["accuracy"])
        aggregates["ece_raw"][key].append(entry["raw"]["ece"])
        aggregates["ece_cal"][key].append(entry["calibrated"]["ece"])
    for seed in (123, 999):
        for tag, key in [("S2_CNN_Base", "S2"), ("S3_CNN_Adv", "S3")]:
            entry = per_seed[f"seed_{seed}"][tag]
            aggregates["clean_acc"][key].append(entry["raw"]["accuracy"])
            aggregates["robust_acc"][key].append(entry["robust_at_0.03"]["accuracy"])
            aggregates["ece_raw"][key].append(entry["raw"]["ece"])
            aggregates["ece_cal"][key].append(entry["calibrated"]["ece"])

    summary = {}
    for metric, values in aggregates.items():
        s2 = np.array(values["S2"], dtype=float)
        s3 = np.array(values["S3"], dtype=float)
        summary[metric] = {
            "S2_mean": round(float(s2.mean()), 4),
            "S2_std": round(float(s2.std(ddof=1)), 4),
            "S3_mean": round(float(s3.mean()), 4),
            "S3_std": round(float(s3.std(ddof=1)), 4),
            "delta_mean": round(float((s3 - s2).mean()), 4),
            "delta_std": round(float((s3 - s2).std(ddof=1)), 4),
            "n": int(len(s2)),
            "per_split_S2": [round(float(v), 4) for v in s2],
            "per_split_S3": [round(float(v), 4) for v in s3],
        }
    ckpts = [CKPT / f"{stem}_seed{s}.pt" for s in (42, 123, 999) for stem in ("cnn_base", "cnn_adv")]
    dump(
        "multiseed.json",
        {
            "cache_meta": build_cache_meta(ckpts, extra={"eps": EPS, "seeds": [42, 123, 999]}),
            "per_seed": per_seed,
            "summary": summary,
        },
    )


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="TrustVision Q3 audit")
    parser.add_argument(
        "--stage",
        choices=["main", "extra", "xai", "multiseed", "strong", "variants", "all"],
        default="all",
        help="which experiment group to run",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="ignore cached audit.json when aggregating multi-seed results",
    )
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    t0 = time.perf_counter()
    if args.stage in ("main", "all"):
        stage_main()
    # `multiseed` first: it trains the 123/999 checkpoints that `extra` reads.
    if args.stage in ("multiseed", "all"):
        stage_multiseed(use_cache=not args.no_cache)
    if args.stage in ("extra", "all"):
        stage_extra()
        stage_xai()
    elif args.stage == "xai":
        stage_xai()
    if args.stage in ("strong", "all"):
        stage_strong()
    if args.stage in ("variants", "all"):
        stage_variants()
    print(f"\n[done] {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
