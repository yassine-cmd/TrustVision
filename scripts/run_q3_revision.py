"""
TrustVision - Q3 revision audit (reviewer-driven complements).

Produces the artefacts backing the revised mini-article:
  attacks      PGD-20 @0.03 and PGD-10 @0.05 on all three splits, plus
               multi-restart PGD-10 (3 restarts, worst-case per image)
               -> results/q3/revision_attacks.json
  corruptions  natural corruptions (Gaussian noise, blur, JPEG, brightness,
               contrast) for S2/S3 on all three splits
               -> results/q3/corruptions.json
  mechanism    why does S2 collapse on `crazing`? final-layer bias, logit
               shifts under FGSM/noise, bias ablation, and high- vs
               low-frequency noise at matched RMS
               -> results/q3/mechanism.json
  xai_attack   Grad-CAM clean vs FGSM-attacked (true-class target), raw and
               centred/pooled cosines -> results/q3/xai_attack.json
  bn           clean-only BatchNorm re-estimation (cumulative averages) on
               all splits -> results/q3/bn_recalibration.json
  variants_multi  eps=0.01 / mix-100% / noise training on splits 123/999
               (seed 42 merged from variants.json)
               -> results/q3/variants_multiseed.json
  aug          ordinary augmentation baseline (flips + photometric jitter),
               standard training, three splits
               -> results/q3/aug_baseline.json
  transfer     cross-model PGD-10 transfer (S2 -> S3 and S3 -> S2) on all
               splits, a black-box check for gradient masking
               -> results/q3/transfer_attack.json
  freq_sweep   low-, band- and high-pass perturbations at matched RMS, S2/S3
               on all splits -> results/q3/freq_sweep.json
  pgd010       PGD-10 at eps=0.10 on S2/S3, all splits
               -> results/q3/pgd_eps010.json
  signed_calib signed calibration gaps (confidence - accuracy) from the
               stored clean/FGSM/PGD metrics -> results/q3/signed_calibration.json

Usage
-----
    python scripts/run_q3_revision.py --stage corruptions
    python scripts/run_q3_revision.py --stage aug

Existing Q3 artefacts and checkpoints are never modified; new checkpoints
(cnn_aug_seed*.pt, cnn_*_seed123/999 variant files) may be trained.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location("q3audit", REPO_ROOT / "scripts" / "run_q3_audit.py")
q = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(q)

from src.eval import compute_classification_metrics, fgsm_attack
from src.train import train_cnn
from src.xai_cal_adv import GradCAM

CKPT = REPO_ROOT / "checkpoints"
OUT = REPO_ROOT / "results" / "q3"
DEVICE = q.DEVICE
EPS = q.EPS
SEEDS = (42, 123, 999)
CL = q.CLASS_NAMES


def dump(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(q.to_py(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {path.relative_to(REPO_ROOT)}", flush=True)


def loader128(seed: int) -> DataLoader:
    test_loader = q.loaders(seed)[2]
    return DataLoader(test_loader.dataset, batch_size=128, shuffle=False, num_workers=0)


def get_Xy(seed: int):
    xs, ys = [], []
    with torch.no_grad():
        for images, labels in loader128(seed):
            xs.append(images.cpu())
            ys.append(labels.cpu())
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def predict_logits(model, X: torch.Tensor, bs: int = 128) -> torch.Tensor:
    outs = [model(X[i : i + bs].to(DEVICE)).cpu() for i in range(0, len(X), bs)]
    return torch.cat(outs)


def light_block(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Accuracy/F1/ECE/NLL/Brier + per-class + histogram, without bootstrap CIs."""
    probs = F.softmax(logits, 1)
    preds = probs.argmax(1)
    block = compute_classification_metrics(probs, labels)
    block.pop("confusion_matrix", None)
    block.pop("bin_stats", None)
    block["per_class"], block["confusion_matrix"] = q.per_class(labels, preds)
    conf = probs.max(1).values
    correct = preds == labels
    block["mean_confidence_wrong"] = (
        round(float(conf[~correct].mean()), 4) if (~correct).any() else None
    )
    block["prediction_histogram"] = torch.bincount(preds, minlength=len(CL)).tolist()
    return block


def model_path(stem: str, seed: int) -> Path:
    return CKPT / f"{stem}_seed{seed}.pt"


# --------------------------------------------------------------------------- #
# natural corruptions
# --------------------------------------------------------------------------- #
def gaussian_kernel1d(sigma: float, size: int = 5, device="cpu") -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    k = torch.exp(-(coords**2) / (2 * sigma**2))
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float = 1.0, size: int = 5) -> torch.Tensor:
    k = gaussian_kernel1d(sigma, size, device=x.device)
    pad = size // 2
    channels = x.shape[1]
    kh = k.view(1, 1, 1, size).repeat(channels, 1, 1, 1)
    kw = k.view(1, 1, size, 1).repeat(channels, 1, 1, 1)
    y = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    y = F.conv2d(y, kh, groups=channels)
    y = F.conv2d(y, kw, groups=channels)
    return y


def jpeg_compress(x: torch.Tensor, quality: int) -> torch.Tensor:
    outs = []
    for img in x:
        arr = (img[0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        dec = Image.open(buf).convert("L")
        tensor = torch.from_numpy(np.asarray(dec).astype(np.float32) / 255.0)
        outs.append(tensor.repeat(3, 1, 1))
    return torch.stack(outs)


def build_corruptions(X: torch.Tensor, seed: int) -> dict:
    """The eight natural-corruption conditions applied to a test tensor."""
    conds = {}
    for name, sigma, offset in [("gauss_0.05", 0.05, 11), ("gauss_0.10", 0.10, 23)]:
        g = torch.Generator().manual_seed(20261213 + seed * 1000 + offset)
        noise = torch.randn(X.shape, generator=g)
        conds[name] = torch.clamp(X + sigma * noise, 0.0, 1.0)
    conds["blur"] = gaussian_blur(X, sigma=1.0, size=5).clamp(0.0, 1.0)
    conds["jpeg50"] = jpeg_compress(X, quality=50)
    conds["jpeg25"] = jpeg_compress(X, quality=25)
    conds["bright_1.2"] = torch.clamp(X * 1.2, 0.0, 1.0)
    conds["bright_0.8"] = torch.clamp(X * 0.8, 0.0, 1.0)
    mean = X.mean(dim=(2, 3), keepdim=True)
    conds["contrast_0.6"] = torch.clamp((X - mean) * 0.6 + mean, 0.0, 1.0)
    return conds


CORRUPTION_DESCR = {
    "gauss_0.05": "additive Gaussian noise, sigma=0.05",
    "gauss_0.10": "additive Gaussian noise, sigma=0.10",
    "blur": "Gaussian blur, kernel 5, sigma=1.0",
    "jpeg50": "JPEG compression, quality 50",
    "jpeg25": "JPEG compression, quality 25",
    "bright_1.2": "brightness x1.2 (clipped)",
    "bright_0.8": "brightness x0.8",
    "contrast_0.6": "contrast x0.6 around per-image mean",
}


def evaluate_corruptions_for(seed: int, models: dict) -> dict:
    """models: {key: checkpoint path}. Returns {key: {condition: block}}."""
    X, y = get_Xy(seed)
    conds = build_corruptions(X, seed)
    out = {}
    for key, path in models.items():
        model = q.load_model(path)
        entry = {"clean": light_block(predict_logits(model, X), y)}
        for cname, cx in conds.items():
            entry[cname] = light_block(predict_logits(model, cx), y)
        out[key] = entry
        del model
    return out


def stage_corruptions():
    print("[corruptions] natural corruptions, S2/S3, three splits", flush=True)
    result = {"conditions": CORRUPTION_DESCR, "splits": {}}
    for seed in SEEDS:
        print(f"[corruptions] seed {seed}", flush=True)
        result["splits"][str(seed)] = evaluate_corruptions_for(
            seed, {"S2": model_path("cnn_base", seed), "S3": model_path("cnn_adv", seed)}
        )
    dump("corruptions.json", result)


# --------------------------------------------------------------------------- #
# stronger attacks on all splits
# --------------------------------------------------------------------------- #
def stage_attacks(use_cache: bool = True):
    print("[attacks] PGD-20 @0.03, PGD-10 @0.05, PGD-10 x3 restarts (worst-case)", flush=True)
    expected_ckpts = [model_path(stem, s) for s in SEEDS for _, stem in (("S2", "cnn_base"), ("S3", "cnn_adv"))]
    expected_meta = q.build_cache_meta(
        expected_ckpts,
        extra={
            "eps": EPS,
            "pgd_alpha": round(EPS / 4, 5),
            "random_start": True,
            "restarts": 3,
            "selection": "highest CE loss among fooling restarts, else highest CE loss overall",
        },
    )
    result = {
        "eps": EPS,
        "pgd": {"alpha": round(EPS / 4, 5), "random_start": True},
        "multirestart": {
            "steps": 10,
            "restarts": 3,
            "selection": "highest CE loss among fooling restarts, else highest CE loss overall",
        },
        "cache_meta": expected_meta,
        "splits": {},
    }
    cache_path = OUT / "revision_attacks.json"
    if use_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if q.cache_meta_matches(cached, expected_meta, "revision_attacks.json"):
            result = cached
    for seed in SEEDS:
        print(f"[attacks] seed {seed}", flush=True)
        loader = loader128(seed)
        result["splits"].setdefault(str(seed), {})
        for key, stem in [("S2", "cnn_base"), ("S3", "cnn_adv")]:
            model = q.load_model(model_path(stem, seed))
            entry = result["splits"][str(seed)].setdefault(key, {})
            for label, eps, steps in [("pgd20_0.03", EPS, 20), ("pgd10_0.05", 0.05, 10)]:
                if use_cache and label in entry:
                    print(f"  [{seed} {key} {label}] cached", flush=True)
                    continue
                t0 = time.perf_counter()
                preds, labels, logits = q.collect_perturbed(
                    model, loader, "pgd", eps=eps, steps=steps
                )
                entry[label] = q.metric_block(F.softmax(logits, 1), labels, preds)
                print(f"  [{seed} {key} {label}] {time.perf_counter()-t0:.0f}s "
                      f"acc={entry[label]['accuracy']:.4f}", flush=True)
            # multi-restart PGD-10, worst case per image (deterministic max-loss selection)
            if use_cache and "pgd10_mr3_worst" in entry:
                print(f"  [{seed} {key} pgd10_mr3] cached", flush=True)
                del model
                continue
            restart_logits, restart_accs = [], []
            labels_ref = None
            for r in range(3):
                t0 = time.perf_counter()
                _, labels_r, logits_r = q.collect_perturbed(
                    model, loader, "pgd", eps=EPS, steps=10, seed=20261213 + 7919 * r
                )
                labels_ref = labels_r
                restart_logits.append(logits_r)
                restart_accs.append(round(float((logits_r.argmax(1) == labels_r).float().mean()), 4))
                print(f"  [{seed} {key} pgd10 restart {r}] {time.perf_counter()-t0:.0f}s "
                      f"acc={restart_accs[-1]:.4f}", flush=True)
            stacked = torch.stack(restart_logits, dim=0)  # (R, N, C)
            losses = torch.stack(
                [F.cross_entropy(lg, labels_ref, reduction="none") for lg in restart_logits],
                dim=0,
            )  # (R, N)
            fooled = stacked.argmax(dim=2) != labels_ref.unsqueeze(0)  # (R, N)
            any_fooled = fooled.any(dim=0)
            masked_losses = torch.where(fooled, losses, torch.full_like(losses, float("-inf")))
            best_idx = torch.where(
                any_fooled, masked_losses.argmax(dim=0), losses.argmax(dim=0)
            )  # (N,)
            sample_idx = torch.arange(labels_ref.size(0))
            worst = stacked[best_idx, sample_idx]
            entry["pgd10_mr3_worst"] = q.metric_block(
                F.softmax(worst, 1), labels_ref, worst.argmax(1)
            )
            entry["pgd10_restart_accuracies"] = restart_accs
            print(f"  [{seed} {key} pgd10_mr3_worst] acc={entry['pgd10_mr3_worst']['accuracy']:.4f}",
                  flush=True)
            result["splits"][str(seed)][key] = entry
            dump("revision_attacks.json", result)  # incremental safety
            del model
    dump("revision_attacks.json", result)


# --------------------------------------------------------------------------- #
# mechanism of the crazing sink
# --------------------------------------------------------------------------- #
def smoothed_sign_noise(X: torch.Tensor, eps: float, seed: int) -> torch.Tensor:
    """Sign noise blurred (sigma=1), rescaled per image to RMS = eps."""
    g = torch.Generator().manual_seed(seed)
    sign = torch.randint(0, 2, X.shape, generator=g).float() * 2.0 - 1.0
    smooth = gaussian_blur(sign, sigma=1.0, size=5)
    rms = smooth.flatten(1).pow(2).mean(1).sqrt().view(-1, 1, 1, 1)
    scaled = smooth * (eps / rms.clamp(min=1e-8))
    return torch.clamp(X + scaled, 0.0, 1.0)


def stage_mechanism():
    print("[mechanism] crazing sink: bias, logit shifts, frequency, bias ablation", flush=True)
    result = {"eps": EPS, "models": {}}
    for seed in SEEDS:
        loader = loader128(seed)
        X, y = get_Xy(seed)
        for key, stem in [("S2", "cnn_base"), ("S3", "cnn_adv")]:
            print(f"[mechanism] seed {seed} {key}", flush=True)
            model = q.load_model(model_path(stem, seed))
            entry = {
                "fc_bias": [round(float(v), 4) for v in model.fc.bias.detach()],
                "fc_weight_row_norm": [
                    round(float(v), 4) for v in model.fc.weight.detach().norm(dim=1)
                ],
            }
            clean_logits, labels_c = q.collect_clean(model, loader)
            entry["labels_identical"] = bool(torch.equal(labels_c, y))
            logits_by = {}
            for kind in ("fgsm", "noise"):
                _, _, lg = q.collect_perturbed(model, loader, kind, eps=EPS)
                logits_by[kind] = lg
            entry["mean_logits_clean"] = [round(float(v), 3) for v in clean_logits.mean(0)]
            non_craz = y != 0
            for kind, lg in logits_by.items():
                delta = lg - clean_logits
                entry[f"mean_logits_{kind}"] = [round(float(v), 3) for v in lg.mean(0)]
                entry[f"delta_{kind}"] = [round(float(v), 3) for v in delta.mean(0)]
                entry[f"delta_{kind}_true_not_crazing"] = [
                    round(float(v), 3) for v in delta[non_craz].mean(0)
                ]
                incl = y == 1
                entry[f"delta_{kind}_true_inclusion"] = [
                    round(float(v), 3) for v in delta[incl].mean(0)
                ]
                entry[f"share_pred_crazing_true_not_crazing_{kind}"] = round(
                    float((lg[non_craz].argmax(1) == 0).float().mean()), 4
                )
            # frequency control: matched-RMS Gaussian and smoothed (low-pass) sign noise
            g = torch.Generator().manual_seed(20261213 + seed)
            gauss = torch.clamp(X + EPS * torch.randn(X.shape, generator=g), 0.0, 1.0)
            entry["gauss_sigma_eps"] = light_block(predict_logits(model, gauss), y)
            smooth = smoothed_sign_noise(X, EPS, seed=20261213 + seed * 7)
            entry["smoothed_sign_rms_eps"] = light_block(predict_logits(model, smooth), y)
            result["models"][f"{key}_seed{seed}"] = entry
            del model
    # bias ablation (seed 42): equalise final-layer biases, re-evaluate
    print("[mechanism] bias ablation, seed 42", flush=True)
    loader = loader128(42)
    for key, stem in [("S2", "cnn_base"), ("S3", "cnn_adv")]:
        model = q.load_model(model_path(stem, 42))
        orig_bias = model.fc.bias.detach().clone()
        with torch.no_grad():
            model.fc.bias.fill_(float(orig_bias.mean()))
        entry = {}
        logits_c, labels_c = q.collect_clean(model, loader)
        entry["clean"] = light_block(logits_c, labels_c)
        for kind in ("fgsm", "noise"):
            preds, labels_p, lg = q.collect_perturbed(model, loader, kind, eps=EPS)
            entry[kind] = light_block(lg, labels_p)
        entry["equalised_bias_value"] = round(float(orig_bias.mean()), 4)
        result["models"][f"{key}_seed42_bias_ablation"] = entry
        del model
    dump("mechanism.json", result)


# --------------------------------------------------------------------------- #
# Grad-CAM under attack (seed 42)
# --------------------------------------------------------------------------- #
def _cosine_per_image(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    af = a.reshape(a.shape[0], -1).astype(np.float64)
    bf = b.reshape(b.shape[0], -1).astype(np.float64)
    num = (af * bf).sum(1)
    den = np.linalg.norm(af, axis=1) * np.linalg.norm(bf, axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def _pool_center(maps: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(maps).unsqueeze(1)
    pooled = F.avg_pool2d(t, kernel_size=16, stride=16).squeeze(1).numpy()
    return pooled.reshape(pooled.shape[0], -1)


def _summ(flat: np.ndarray) -> dict:
    return {
        "mean": round(float(np.mean(flat)), 4),
        "median": round(float(np.median(flat)), 4),
        "std": round(float(np.std(flat)), 4),
    }


def stage_xai_attack():
    print("[xai_attack] Grad-CAM clean vs FGSM (true-class target), seed 42", flush=True)
    _, _, test_loader, _ = q.loaders(42)
    data = {}
    for key, path in [("S2", model_path("cnn_base", 42)), ("S3", model_path("cnn_adv", 42))]:
        model = q.load_model(path)
        cam = GradCAM(model)
        clean_maps, adv_true_maps, adv_pred_maps, labels_all = [], [], [], []
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            clean_maps.append(cam(images, target_classes=labels))
            adv = fgsm_attack(model, images, labels, eps=EPS)
            adv_true_maps.append(cam(adv, target_classes=labels))
            adv_pred_maps.append(cam(adv))
            labels_all.append(labels.cpu())
        cam.remove_hooks()
        data[key] = {
            "clean": np.concatenate(clean_maps),
            "adv_true": np.concatenate(adv_true_maps),
            "adv_pred": np.concatenate(adv_pred_maps),
            "labels": torch.cat(labels_all).numpy(),
        }
        del model
    def centred(maps):
        """Centre each 6x6-pooled map (Pearson-style cosine, not inflated by the mean)."""
        p = _pool_center(maps)
        return p - p.mean(1, keepdims=True)

    result = {"n": int(len(data["S2"]["labels"])), "models": {}}
    for key in ("S2", "S3"):
        clean, adv_true, adv_pred = data[key]["clean"], data[key]["adv_true"], data[key]["adv_pred"]
        result["models"][key] = {
            "clean_vs_adv_true_raw": _summ(_cosine_per_image(clean, adv_true)),
            "clean_vs_adv_pred_raw": _summ(_cosine_per_image(clean, adv_pred)),
            "clean_vs_adv_true_centered6x6": _summ(
                _cosine_per_image(centred(clean), centred(adv_true))
            ),
            "clean_vs_adv_pred_centered6x6": _summ(
                _cosine_per_image(centred(clean), centred(adv_pred))
            ),
        }
    result["inter_model"] = {
        "clean_raw": _summ(_cosine_per_image(data["S2"]["clean"], data["S3"]["clean"])),
        "adv_true_raw": _summ(_cosine_per_image(data["S2"]["adv_true"], data["S3"]["adv_true"])),
    }
    result["inter_model"]["clean_centered6x6"] = _summ(
        _cosine_per_image(centred(data["S2"]["clean"]), centred(data["S3"]["clean"]))
    )
    result["inter_model"]["adv_true_centered6x6"] = _summ(
        _cosine_per_image(centred(data["S2"]["adv_true"]), centred(data["S3"]["adv_true"]))
    )
    result["protocol"] = (
        "FGSM eps=0.03 on seed-42 test split; Grad-CAM target = true label "
        "(adv_true) or attacked argmax (adv_pred); centred6x6 = average-pooled "
        "to the native 6x6 grid, mean-centred per map, then cosine"
    )
    dump("xai_attack.json", result)


# --------------------------------------------------------------------------- #
# BatchNorm running statistics: shared clean/adversarial batches
# --------------------------------------------------------------------------- #
def stage_bn():
    """Post-hoc BN recalibration test.

    S3's mixed batches estimate one set of BatchNorm running statistics from
    both clean and adversarial inputs. We reset the running stats and
    re-estimate them on clean training data only, then re-evaluate. If clean
    accuracy recovers, shared BN statistics are part of the clean cost; if it
    does not, the cost is in the weights, not the normalisation statistics.
    """
    print("[bn] clean-only BatchNorm recalibration", flush=True)
    result = {"protocol": "reset BN running stats, one clean pass over the 1260 "
                          "training images, then evaluate; no retraining", "models": {}}
    for seed in SEEDS:
        train_loader, _, test_loader, _ = q.loaders(seed)
        for key, stem in [("S2", "cnn_base"), ("S3", "cnn_adv")]:
            model = q.load_model(model_path(stem, seed))
            before = q.metric_block(
                *_clean_block_args(model, test_loader)
            )
            for module in model.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.reset_running_stats()
                    # cumulative average over the 40 training batches: no
                    # momentum-induced transient with only one clean pass
                    module.momentum = None
            model.train()
            with torch.no_grad():
                for images, _ in train_loader:
                    model(images.to(DEVICE))
            model.eval()
            after = q.metric_block(*_clean_block_args(model, test_loader))
            result["models"][f"{key}_seed{seed}"] = {
                "clean_before": before, "clean_after": after,
            }
            print(f"  [{key} {seed}] clean {before['accuracy']:.4f} -> {after['accuracy']:.4f}",
                  flush=True)
            del model
    dump("bn_recalibration.json", result)


def _clean_block_args(model, test_loader):
    logits, labels = q.collect_clean(model, test_loader)
    return F.softmax(logits, 1), labels, logits.argmax(1)


# --------------------------------------------------------------------------- #
# training variants on all splits + augmentation baseline
# --------------------------------------------------------------------------- #
def evaluate_trainset(model, loader) -> dict:
    logits, labels = q.collect_clean(model, loader)
    entry = {"clean": q.metric_block(F.softmax(logits, 1), labels, logits.argmax(1))}
    for label, kind, eps, steps in [
        ("fgsm_0.03", "fgsm", EPS, 1),
        ("pgd10_0.03", "pgd", EPS, 10),
        ("noise_0.03", "noise", EPS, 1),
    ]:
        preds, labels_p, lg = q.collect_perturbed(model, loader, kind, eps=eps, steps=steps)
        entry[label] = q.metric_block(F.softmax(lg, 1), labels_p, preds)
    return entry


VARIANT_SPECS = {
    "eps0.01": dict(adversarial=True, adv_eps=0.01, adv_ratio=0.5, perturbation="fgsm"),
    "mix1.0": dict(adversarial=True, adv_eps=EPS, adv_ratio=1.0, perturbation="fgsm"),
    "noise": dict(adversarial=True, adv_eps=EPS, adv_ratio=0.5, perturbation="noise"),
}


def variant_path(name: str, seed: int) -> Path:
    if name == "noise":
        return CKPT / f"cnn_noise_seed{seed}.pt"
    suffix = "eps0.01" if name == "eps0.01" else "mix1.0"
    return CKPT / f"cnn_adv_seed{seed}_{suffix}.pt"


def stage_variants_multi(use_cache: bool = True):
    print("[variants_multi] eps/mix/noise training on splits 123/999 (+ seed 42 merge)", flush=True)
    seed42_ckpts = [variant_path(name, 42) for name in VARIANT_SPECS]
    expected_v42_meta = q.build_cache_meta(seed42_ckpts, extra={"eps": EPS, "seed": 42})
    all_ckpts = [variant_path(name, s) for s in SEEDS for name in VARIANT_SPECS]
    result = {
        "cache_meta": q.build_cache_meta(all_ckpts, extra={"eps": EPS, "seeds": list(SEEDS)}),
        "per_seed": {},
    }
    existing = OUT / "variants.json"
    reused_42 = False
    if use_cache and existing.exists():
        cached_v42 = json.loads(existing.read_text(encoding="utf-8"))
        if q.cache_meta_matches(cached_v42, expected_v42_meta, "variants.json"):
            result["per_seed"]["42"] = cached_v42["variants"]
            reused_42 = True
            dump("variants_multiseed.json", result)

    seeds_to_run = (123, 999) if reused_42 else SEEDS
    for seed in seeds_to_run:
        _, _, test_loader, _ = q.loaders(seed)
        entry_seed = {}
        for name, kwargs in VARIANT_SPECS.items():
            path = variant_path(name, seed)
            if not path.exists():
                print(f"[variants_multi] training {path.name}", flush=True)
                t0 = time.perf_counter()
                train_cnn(
                    seed=seed, epochs=15, batch_size=32, lr=1e-3, weight_decay=1e-4,
                    device=DEVICE, save_path=str(path), random_start=True,
                    root_dir=str(q.DATA), **kwargs,
                )
                print(f"  trained in {time.perf_counter()-t0:.0f}s", flush=True)
            model = q.load_model(path)
            entry_seed[name] = evaluate_trainset(model, test_loader)
            print(f"  [{seed} {name}] clean={entry_seed[name]['clean']['accuracy']:.4f} "
                  f"fgsm={entry_seed[name]['fgsm_0.03']['accuracy']:.4f} "
                  f"pgd={entry_seed[name]['pgd10_0.03']['accuracy']:.4f}", flush=True)
            result["per_seed"][str(seed)] = entry_seed
            dump("variants_multiseed.json", result)  # incremental safety
            del model
    result["cache_meta"] = q.build_cache_meta(all_ckpts, extra={"eps": EPS, "seeds": list(SEEDS)})
    dump("variants_multiseed.json", result)


def stage_aug():
    print("[aug] standard training + ordinary augmentation, three splits", flush=True)
    result = {"protocol": "flips (h/v, p=0.5) + brightness +/-0.1, contrast 0.8-1.2; "
                          "15 epochs, otherwise identical to S2", "per_seed": {}}
    for seed in SEEDS:
        path = CKPT / f"cnn_aug_seed{seed}.pt"
        if not path.exists():
            print(f"[aug] training {path.name}", flush=True)
            t0 = time.perf_counter()
            train_cnn(
                seed=seed, epochs=15, batch_size=32, lr=1e-3, weight_decay=1e-4,
                device=DEVICE, save_path=str(path), adversarial=False,
                augment=True, root_dir=str(q.DATA),
            )
            print(f"  trained in {time.perf_counter()-t0:.0f}s", flush=True)
        _, _, test_loader, _ = q.loaders(seed)
        model = q.load_model(path)
        entry = evaluate_trainset(model, test_loader)
        entry["corruptions"] = evaluate_corruptions_for(seed, {"AUG": path})["AUG"]
        result["per_seed"][str(seed)] = entry
        print(f"  [{seed} AUG] clean={entry['clean']['accuracy']:.4f} "
              f"fgsm={entry['fgsm_0.03']['accuracy']:.4f} "
              f"pgd={entry['pgd10_0.03']['accuracy']:.4f} "
              f"noise={entry['noise_0.03']['accuracy']:.4f}", flush=True)
        dump("aug_baseline.json", result)  # incremental safety
        del model
    dump("aug_baseline.json", result)


# --------------------------------------------------------------------------- #
# reviewer complements: transfer, frequency sweep, larger budget, signed gaps
# --------------------------------------------------------------------------- #
def collect_transfer(source, target, loader, eps: float = EPS, steps: int = 10,
                     seed: int = 20261213):
    """Craft PGD examples on ``source`` and evaluate them on ``target``."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    preds_all, labels_all, logits_all = [], [], []
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        adv = q.pgd_attack(source, images, labels, eps=eps, steps=steps, generator=generator)
        with torch.no_grad():
            logits = target(adv)
        preds_all.append(logits.argmax(1).cpu())
        labels_all.append(labels.cpu())
        logits_all.append(logits.cpu())
    return torch.cat(preds_all), torch.cat(labels_all), torch.cat(logits_all)


def stage_transfer():
    print("[transfer] PGD-10 transfer S2 -> S3 and S3 -> S2, all splits", flush=True)
    result = {
        "protocol": "PGD-10, eps=0.03, alpha=0.0075, random start; examples crafted "
                    "on the source model and evaluated on the other model",
        "splits": {},
    }
    for seed in SEEDS:
        print(f"[transfer] seed {seed}", flush=True)
        loader = loader128(seed)
        models = {
            "S2": q.load_model(model_path("cnn_base", seed)),
            "S3": q.load_model(model_path("cnn_adv", seed)),
        }
        entry = {}
        for src, tgt in (("S2", "S3"), ("S3", "S2")):
            t0 = time.perf_counter()
            preds, labels, logits = collect_transfer(
                models[src], models[tgt], loader, seed=20261213 + seed
            )
            entry[f"{src}_to_{tgt}"] = q.metric_block(F.softmax(logits, 1), labels, preds)
            print(f"  [{seed} {src}->{tgt}] {time.perf_counter()-t0:.0f}s "
                  f"acc={entry[f'{src}_to_{tgt}']['accuracy']:.4f}", flush=True)
        result["splits"][str(seed)] = entry
        dump("transfer_attack.json", result)
        del models
    dump("transfer_attack.json", result)


def _normalise_rms(noise: torch.Tensor, eps: float):
    rms = noise.flatten(1).pow(2).mean(1).sqrt().view(-1, 1, 1, 1)
    return noise * (eps / rms.clamp(min=1e-8)), rms


def frequency_conditions(X: torch.Tensor, eps: float, seed: int):
    """Low-, band- and high-pass sign perturbations at matched per-image RMS."""
    g = torch.Generator().manual_seed(seed)
    sign = torch.randint(0, 2, X.shape, generator=g).float() * 2.0 - 1.0
    low = gaussian_blur(sign, sigma=2.0, size=9)
    mid = gaussian_blur(sign, sigma=0.7, size=5)
    band = mid - low
    high = sign - mid
    conds, meta = {}, {}
    for name, noise in (("sign", sign), ("lowpass", low), ("bandpass", band),
                        ("highpass", high)):
        scaled, rms = _normalise_rms(noise, eps)
        conds[name] = torch.clamp(X + scaled, 0.0, 1.0)
        meta[name] = {"target_rms": eps, "mean_rms": round(float(rms.mean()), 5)}
    return conds, meta


def stage_freq_sweep():
    print("[freq_sweep] low/band/high-pass noise at matched RMS, all splits", flush=True)
    result = {
        "eps": EPS,
        "protocol": "Rademacher noise split by Gaussian filters: low-pass sigma=2, "
                    "band-pass sigma=0.7 minus sigma=2, high-pass residual; each "
                    "perturbation rescaled per image to RMS=eps before clamping",
        "splits": {},
    }
    for seed in SEEDS:
        print(f"[freq_sweep] seed {seed}", flush=True)
        X, y = get_Xy(seed)
        conds, meta = frequency_conditions(X, EPS, seed=20261213 + seed * 31)
        entry = {"perturbations": meta, "models": {}}
        for key, stem in (("S2", "cnn_base"), ("S3", "cnn_adv")):
            model = q.load_model(model_path(stem, seed))
            blocks = {"clean": light_block(predict_logits(model, X), y)}
            for name, cx in conds.items():
                blocks[name] = light_block(predict_logits(model, cx), y)
            entry["models"][key] = blocks
            print(f"  [{seed} {key}] " + " ".join(
                f"{name}={blocks[name]['accuracy']:.3f}" for name in conds
            ), flush=True)
            del model
        result["splits"][str(seed)] = entry
        dump("freq_sweep.json", result)
    dump("freq_sweep.json", result)


def stage_pgd010():
    print("[pgd010] PGD-10 at eps=0.10, all splits", flush=True)
    result = {"eps": 0.10, "alpha": 0.025, "steps": 10, "splits": {}}
    for seed in SEEDS:
        loader = loader128(seed)
        result["splits"].setdefault(str(seed), {})
        for key, stem in (("S2", "cnn_base"), ("S3", "cnn_adv")):
            model = q.load_model(model_path(stem, seed))
            preds, labels, logits = q.collect_perturbed(
                model, loader, "pgd", eps=0.10, steps=10, seed=20261213 + seed
            )
            result["splits"][str(seed)][key] = q.metric_block(
                F.softmax(logits, 1), labels, preds
            )
            print(f"  [{seed} {key}] acc={result['splits'][str(seed)][key]['accuracy']:.4f}",
                  flush=True)
            del model
        dump("pgd_eps010.json", result)
    dump("pgd_eps010.json", result)


def _calib_fields(block: dict) -> dict:
    return {
        "accuracy": block["accuracy"],
        "mean_confidence": block["mean_confidence"],
        "gap": round(block["mean_confidence"] - block["accuracy"], 4),
        "ece": block["ece"],
        "nll": block["nll"],
        "brier": block["brier"],
    }


def stage_signed_calib():
    print("[signed_calib] confidence - accuracy, clean/FGSM/PGD, all splits", flush=True)
    expected_sha = q.splits_sha256()
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))
    multi = json.loads((OUT / "multiseed.json").read_text(encoding="utf-8"))
    strong = json.loads((OUT / "strong_attack.json").read_text(encoding="utf-8"))
    for label, payload in (("audit.json", audit), ("multiseed.json", multi), ("strong_attack.json", strong)):
        meta_sha = (payload.get("cache_meta") or {}).get("splits_sha256") or (payload.get("protocol") or {}).get("splits_sha256")
        if meta_sha and meta_sha != expected_sha:
            raise ValueError(f"{label} splits_sha256 mismatch: {meta_sha} != {expected_sha}")
    strong_splits = strong["splits"]
    result = {
        "note": "positive gap = overconfidence; ECE is unsigned",
        "splits_sha256": expected_sha,
        "per_seed": {},
    }
    for seed in SEEDS:
        result["per_seed"][str(seed)] = {}
        for key in ("S2", "S3"):
            model = "S2_CNN_Base" if key == "S2" else "S3_CNN_Adv"
            if seed == 42:
                clean = audit["models"][model]["raw"]
                fgsm = audit["models"][model]["robust_at_0.03"]
            else:
                clean = multi["per_seed"][f"seed_{seed}"][model]["raw"]
                fgsm = multi["per_seed"][f"seed_{seed}"][model]["robust_at_0.03"]
            result["per_seed"][str(seed)][key] = {
                "clean": _calib_fields(clean),
                "fgsm": _calib_fields(fgsm),
                "pgd": _calib_fields(strong_splits[str(seed)][key]["pgd10_0.03"]),
            }
        dump("signed_calibration.json", result)
    summary = {}
    for key in ("S2", "S3"):
        summary[key] = {}
        for cond in ("clean", "fgsm", "pgd"):
            vals = [result["per_seed"][str(s)][key][cond]["gap"] for s in SEEDS]
            summary[key][cond] = {
                "gap_mean": round(float(np.mean(vals)), 4),
                "gap_std": round(float(np.std(vals, ddof=1)), 4),
            }
    result["summary"] = summary
    dump("signed_calibration.json", result)


def main():
    parser = argparse.ArgumentParser(description="TrustVision Q3 revision audit")
    parser.add_argument(
        "--stage",
        choices=["attacks", "corruptions", "mechanism", "xai_attack", "bn",
                 "variants_multi", "aug", "transfer", "freq_sweep", "pgd010",
                 "signed_calib", "all"],
        default="all",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="recompute attacks and seed-42 variant entries instead of reusing cached JSONs",
    )
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    use_cache = not args.no_cache
    t0 = time.perf_counter()
    if args.stage in ("corruptions", "all"):
        stage_corruptions()
    if args.stage in ("mechanism", "all"):
        stage_mechanism()
    if args.stage in ("xai_attack", "all"):
        stage_xai_attack()
    if args.stage in ("bn", "all"):
        stage_bn()
    if args.stage in ("attacks", "all"):
        stage_attacks(use_cache=use_cache)
    if args.stage in ("variants_multi", "all"):
        stage_variants_multi(use_cache=use_cache)
    if args.stage in ("aug", "all"):
        stage_aug()
    if args.stage in ("transfer", "all"):
        stage_transfer()
    if args.stage in ("freq_sweep", "all"):
        stage_freq_sweep()
    if args.stage in ("pgd010", "all"):
        stage_pgd010()
    if args.stage in ("signed_calib", "all"):
        stage_signed_calib()
    print(f"\n[done] {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
