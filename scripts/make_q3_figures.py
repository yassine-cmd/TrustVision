"""
TrustVision - Q3 figures.

Reads results/q3/*.json and writes the two-panel single-column figure used by
the mini-article, plus PNG/PDF copies for the repository gallery.

    python scripts/make_q3_figures.py

Panel (a): accuracy vs FGSM budget, mean and min-max band over the three splits.
Panel (b): per-class recall under FGSM (S2 and S3) and under PGD-10 (S3),
which shows what the predicted-class histogram hides.

Also writes ``fig_q3_confusion.pdf`` (full width): seed-42 confusion matrices
(counts, 60 test images per true class) for S2 under FGSM and S3 under PGD-10,
which the predicted-class histogram alone cannot show.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Q3 = ROOT / "results" / "q3"
FIG = ROOT / "docs" / "mini article" / "article" / "figures"
GALLERY = ROOT / "results" / "figures"

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surf.",
    "rolled-in",
    "scratches",
]
# Exact JSON keys (unicode-safe, no abbreviations), aligned with CLASS_NAMES.
CUR_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
BLUE = "#0072B2"   # S2, standard training
RED = "#D55E00"    # S3, adversarial training
GREY = "#666666"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load(name):
    return json.loads((Q3 / name).read_text(encoding="utf-8"))


def splits():
    """Return {seed: {'S2': {...}, 'S3': {...}}} for seeds 42, 123, 999."""
    audit = load("audit.json")
    out = {
        42: {
            "S2": audit["models"]["S2_CNN_Base"],
            "S3": audit["models"]["S3_CNN_Adv"],
        }
    }
    multi = load("multiseed.json")
    for seed in (123, 999):
        entry = multi["per_seed"][f"seed_{seed}"]
        out[seed] = {"S2": entry["S2_CNN_Base"], "S3": entry["S3_CNN_Adv"]}
    return out


def panel_sweep(ax, sweeps):
    epsilons = sweeps["epsilons"]
    # epsilon = 0 cannot live on a log axis: place it at a small offset.
    x = np.array([3e-4] + list(epsilons[1:]))
    for key, color, label in [
        ("S2", BLUE, "S2 — standard"),
        ("S3", RED, "S3 — FGSM-AT"),
    ]:
        curves = np.array(
            [
                [sweeps["accuracy"][split][key][f"{e}"] * 100 for e in epsilons]
                for split in sweeps["accuracy"]
            ]
        )
        mean = curves.mean(axis=0)
        ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.18, lw=0)
        ax.plot(x, mean, color=color, lw=1.4, marker="o", ms=2.6, label=label)

    ax.axhline(100 / 6, color=GREY, ls=":", lw=0.8)

    i03 = list(epsilons).index(0.03) + 1
    ax.axvline(x[i03], color=GREY, ls="--", lw=0.6, alpha=0.7)
    ax.text(x[i03] * 1.08, 8, r"$\varepsilon=0{,}03$", fontsize=6, color=GREY)

    ax.set_xscale("log")
    ax.set_xlim(2.2e-4, 1.4e-1)
    ax.set_ylim(0, 103)
    ax.set_xticks([3e-4, 1e-3, 5e-3, 1e-2, 3e-2, 1e-1])
    ax.set_xticklabels(["0", "0,001", "0,005", "0,01", "0,03", "0,1"])
    ax.set_xlabel(r"Budget FGSM $\varepsilon$ (valeurs de pixel, $[0,1]$)")
    ax.set_ylabel("Précision de test (%)")
    ax.legend(loc="lower left", frameon=False, handlelength=1.6)
    ax.grid(axis="y", lw=0.3, alpha=0.35)
    ax.set_title("(a) Précision selon le budget de perturbation", loc="left", pad=4)


def panel_recall(ax, data, strong):
    """Per-class recall under FGSM (S2/S3) and PGD-10 (S3).

    S2's PGD-10 recall is zero on all six classes and all splits, so it is
    omitted and stated in the caption. Bars: mean over splits, whiskers min--max.
    """
    idx = np.arange(len(CLASS_NAMES))
    width = 0.27
    series = [
        ("S2", "fgsm", BLUE, "S2, FGSM"),
        ("S3", "fgsm", RED, "S3, FGSM"),
        ("S3", "pgd", "#F0A070", "S3, PGD-10"),
    ]
    for i, (model, kind, color, label) in enumerate(series):
        if kind == "fgsm":
            vals = np.array([
                [data[s][model]["robust_at_0.03"]["per_class"][c]["recall"] for c in CUR_CLASSES]
                for s in data
            ])
        else:
            vals = np.array([
                [strong["splits"][str(s)][model]["pgd10_0.03"]["per_class"][c]["recall"]
                 for c in CUR_CLASSES]
                for s in data
            ])
        mean = vals.mean(axis=0) * 100
        lo = vals.min(axis=0) * 100
        hi = vals.max(axis=0) * 100
        ax.bar(
            idx + (i - 1) * width,
            mean,
            width,
            color=color,
            label=label,
            yerr=[mean - lo, hi - mean],
            error_kw=dict(lw=0.6, capsize=1.2, ecolor=GREY),
        )
    ax.set_xticks(idx)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax.set_ylabel("Rappel par classe (%)")
    ax.set_ylim(0, 104)
    ax.grid(axis="y", lw=0.3, alpha=0.35)
    ax.set_title(r"(b) Rappel par classe sous attaque ($\varepsilon=0{,}03$)",
                 loc="left", pad=4)


def panel_confusion(ax, cm, title, colorbar_label=None):
    """One confusion matrix as annotated counts (rows = true, cols = predicted)."""
    cm = np.asarray(cm)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=60, aspect="equal")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            if value:
                dark = value > 30
                ax.text(
                    j, i, str(value), ha="center", va="center", fontsize=6,
                    color="white" if dark else "black",
                )
    ax.set_title(title, loc="left", pad=4)
    return im


def make_confusion_figure():
    """S2 under FGSM vs S3 under PGD-10, seed 42: the histogram cannot show this."""
    audit = load("audit.json")
    strong = load("strong_attack.json")
    cm_s2 = audit["models"]["S2_CNN_Base"]["robust_at_0.03"]["confusion_matrix"]
    cm_s3 = strong["splits"]["42"]["S3"]["pgd10_0.03"]["confusion_matrix"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05))
    panel_confusion(ax1, cm_s2, "(a) S2 standard, FGSM $\\varepsilon=0{,}03$")
    im = panel_confusion(ax2, cm_s3, "(b) S3 FGSM-AT, PGD-10 $\\varepsilon=0{,}03$")
    cax = fig.add_axes([0.92, 0.16, 0.017, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Images (60 par classe réelle)")
    cb.ax.tick_params(labelsize=6)
    fig.subplots_adjust(left=0.16, right=0.90, top=0.90, bottom=0.20, wspace=0.45)
    fig.savefig(FIG / "fig_q3_confusion.pdf", bbox_inches="tight")
    fig.savefig(GALLERY / "q3_confusion_pgd_fgsm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / 'fig_q3_confusion.pdf'}")


def main():
    data = splits()
    sweeps = load("sweep_all_splits.json")

    strong = load("strong_attack.json")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.45, 4.1))
    panel_sweep(ax1, sweeps)
    panel_recall(ax2, data, strong)
    fig.tight_layout(pad=0.3, h_pad=0.9)

    FIG.mkdir(parents=True, exist_ok=True)
    GALLERY.mkdir(parents=True, exist_ok=True)
    for target in (FIG / "fig_q3.pdf", GALLERY / "q3_robustness_and_collapse.pdf"):
        fig.savefig(target, bbox_inches="tight")
    for target in (GALLERY / "q3_robustness_and_collapse.png",):
        fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / 'fig_q3.pdf'}")
    print(f"wrote {GALLERY / 'q3_robustness_and_collapse.pdf'}")

    make_confusion_figure()


if __name__ == "__main__":
    main()
