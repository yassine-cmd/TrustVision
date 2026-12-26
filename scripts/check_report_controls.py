"""
TrustVision - Control measurements quoted in the report.

1. Grad-CAM vs CLIP attention: the same cosine on shuffled images and on a flat map.
2. The full line gate on inputs the detector was not tuned for.

Usage:
    python scripts/check_report_controls.py            # writes results/report_controls.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import get_dataloaders  # noqa: E402
from src.eval import compute_xai_similarity, load_model_checkpoint, load_s2_temperature  # noqa: E402
from src.factory_api import TAU_GATE  # noqa: E402
from src.ood import EnergyOODDetector, MahalanobisOODDetector  # noqa: E402
from src.xai_cal_adv import GradCAM  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batched(fn, x):
    with torch.no_grad():
        return torch.cat([fn(part.to(DEVICE)).cpu() for part in x.split(60)])


def xai_control(model, x):
    clip = np.load(REPO_ROOT / "results/clip_attn_test.npy")
    clip = clip.mean(axis=1) if clip.ndim == 4 else clip
    cam = GradCAM(model)
    maps = np.concatenate([cam(part.to(DEVICE)) for part in x.split(60)])
    cam.remove_hooks()
    order = np.random.default_rng(0).permutation(len(x))

    def cosine(a, b):
        return round(float(np.mean([compute_xai_similarity(i, j) for i, j in zip(a, b)])), 4)

    small = F.adaptive_avg_pool2d(torch.tensor(maps)[:, None].float(), 7).flatten(1).numpy()
    flat = clip.reshape(len(clip), -1)
    corr = [np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0 for a, b in zip(small, flat)]
    return {
        "same_image": cosine(maps, clip),
        "shuffled_images": cosine(maps, clip[order]),
        "flat_map": cosine(np.ones_like(maps), clip),
        "mean_centred_correlation": round(float(np.mean(corr)), 4),
    }


def gate(model, x, t_s2: float):
    maha = MahalanobisOODDetector.load(str(REPO_ROOT / "checkpoints/ood_base_seed42.pt"), device=torch.device("cpu"))
    energy = EnergyOODDetector(temperature=t_s2)
    noise = torch.Generator().manual_seed(0)
    inputs = {
        "test": x,
        "inverted": 1 - x,
        "brightness_0.5": x * 0.5,
        "brightness_1.5": (x * 1.5).clamp(0, 1),
        "rotated_90": torch.rot90(x, 1, (2, 3)),
        "flat_grey": x.mean((2, 3), keepdim=True).expand_as(x),
        "noise_0.35": (x + 0.35 * torch.randn(x.shape, generator=noise)).clamp(0, 1),
    }
    out = {}
    for name, images in inputs.items():
        z = batched(model.get_features, images)
        logits = batched(model.fc, z)
        ood = maha.is_ood(z)[0] | energy.is_ood(logits)[0] | (z.norm(dim=1) > 50)
        conf = F.softmax(logits / t_s2, 1).max(1).values
        out[name] = {
            "flagged_ood": round(float(ood.float().mean()), 4),
            "sorted_automatically": round(float((~ood & (conf >= TAU_GATE)).float().mean()), 4),
        }
    return out


def main() -> None:
    if DEVICE.type == "cpu":
        torch.set_num_threads(4)
    t_s2 = load_s2_temperature(REPO_ROOT)
    _, _, test, _ = get_dataloaders(root_dir=str(REPO_ROOT / "data/NEU-CLS"), batch_size=60, seed=42)
    x = torch.cat([batch[0] for batch in test])
    model = load_model_checkpoint(str(REPO_ROOT / "checkpoints/cnn_base_seed42.pt"), device=DEVICE)
    model.eval()
    report = {
        "split": "test, seed 42",
        "device": str(DEVICE),
        "t_s2": t_s2,
        "tau_gate": TAU_GATE,
        "gradcam_vs_clip_attention": xai_control(model, x),
        "line_gate": gate(model, x, t_s2),
    }
    out = REPO_ROOT / "results/report_controls.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
