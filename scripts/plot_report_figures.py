"""
TrustVision - Figures of the French report, drawn at their printed size.

Reads results/*.json and the checkpoints; writes results/figures/rapport_*.pdf.
The other files of results/figures are not touched.

Usage:
    python scripts/plot_report_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import NEU_CLASSES, get_dataloaders  # noqa: E402
from src.eval import load_model_checkpoint, load_s2_temperature  # noqa: E402
from src.xai_cal_adv import GradCAM, integrated_gradients  # noqa: E402

OUT = ROOT / "results/figures"
WIDTH = 6.5  # text width of the report, in inches
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
SHORT = ["Cr", "In", "Pa", "PS", "RS", "Sc"]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "lines.linewidth": 1.8, "lines.markersize": 5, "pdf.fonttype": 42, "savefig.dpi": 200,
})


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def fr(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def comma(axis, digits=2):
    axis.set_major_formatter(FuncFormatter(lambda v, _: fr(v, digits)))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"rapport_{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"rapport_{name}.pdf")


def legend_below(fig, ax, y=0.0, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)


def label_efficiency():
    s1, ci, check = load("s1_simclr.json"), load("s1_multiseed_ci.json")["per_seed"], load("s1_scratch_check.json")
    budgets = ["1pct", "5pct", "10pct", "100pct"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.5), layout="constrained")
    for block, color, marker, name in (
        (s1["simclr"], BLUE, "o", "SimCLR + sonde linéaire"),
        (s1["supervised_from_scratch"], ORANGE, "s", "Depuis zéro, 15 époques"),
    ):
        left.plot([1, 5, 10, 100], [block["label_fractions"][b]["accuracy"] * 100 for b in budgets],
                  marker + "-", color=color, label=name)
    left.set(xscale="log", ylim=(0, 104), xlabel="Part des étiquettes utilisées", ylabel="Exactitude test (%)",
             title="Graine 42")
    left.set_xticks([1, 5, 10, 100], ["1 %", "5 %", "10 %", "100 %"])
    left.xaxis.set_minor_locator(NullLocator())
    left.legend(loc="lower right")

    seeds = ("42", "123", "999")
    for i, b in enumerate(("1pct", "5pct")):
        series = (
            ([ci[s]["simclr"][b]["accuracy"] for s in seeds], BLUE, "SimCLR"),
            ([ci[s]["supervised_from_scratch"][b]["accuracy"] for s in seeds], ORANGE, "Zéro, 15 époques"),
            ([check["budgets"][b]["scratch_accuracy"][s] for s in seeds], AQUA, f"Zéro, {check['steps']} pas"),
        )
        for j, (values, color, name) in enumerate(series):
            x, values = i + (j - 1) * 0.27, np.array(values) * 100
            right.bar(x, values.mean(), 0.25, color=color, label=name if i == 0 else None)
            right.plot([x] * 3, values, "o", ms=2.8, color=INK, mew=0)
            right.text(x, values.max() + 2.5, fr(values.mean(), 1), ha="center", fontsize=7.5)
    right.set(ylim=(0, 124), title="Moyenne de 3 graines (points : chaque graine)")
    right.set_xticks([0, 1], ["1 % (12 images)", "5 % (60 images)"])
    right.set_yticks(range(0, 101, 20))
    right.grid(axis="x", visible=False)
    right.legend(loc="upper center", ncol=3, columnspacing=1, handlelength=1, handletextpad=0.4, fontsize=7)
    save(fig, "s1")


def training_curves():
    data = load("report_artifacts.json")["diagnostic_train_vs_cal_curves"]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.7), sharex=True, layout="constrained")
    for col, (key, title) in enumerate((("baseline_cnn_s2", "S2 : CNN standard"), ("adversarial_cnn_s3", "S3 : défense FGSM"))):
        h = data[key]
        for ax, metric, scale in ((axes[0, col], "loss", 1), (axes[1, col], "acc", 100)):
            ax.plot(h["epoch"], np.array(h[f"train_{metric}"]) * scale, "o-", ms=3.5, color=BLUE, label="Entraînement")
            ax.plot(h["epoch"], np.array(h[f"cal_{metric}"]) * scale, "s--", ms=3.5, color=ORANGE, label="Calibration")
        axes[0, col].set(title=title, ylim=(0, 1.6))
        comma(axes[0, col].yaxis, 1)
        axes[1, col].set(xlabel="Époque", ylim=(40, 101))
    axes[0, 0].set_ylabel("Perte")
    axes[1, 0].set_ylabel("Exactitude (%)")
    axes[0, 1].legend(loc="upper right")
    save(fig, "courbes")


def confusion():
    s0, s1, s4 = load("s0_clip.json"), load("s1_simclr.json"), load("s4_ewc.json")["strategies"]
    cnn = load("report_artifacts.json")["s2_s3_confusion_and_per_class"]
    panels = (
        ("S0 : sonde CLIP", s0["theme4_linear_probe"]["calibrated"]["confusion_matrix"]),
        ("S1 : SimCLR, 100 %", s1["simclr"]["label_fractions"]["100pct"]["confusion_matrix"]),
        ("S2 : CNN standard", cnn["S2_CNN_Base"]["confusion_matrix"]),
        ("S3 : défense FGSM", cnn["S3_CNN_Adv"]["confusion_matrix"]),
        ("S4 : Replay seul", s4["replay"]["metrics"]["confusion_matrix"]),
        ("S4 : EWC + Replay", s4["ewc_replay"]["metrics"]["confusion_matrix"]),
    )
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.7), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.08)
    for k, (ax, (name, matrix)) in enumerate(zip(axes.flat, panels)):
        m = np.array(matrix)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=60)
        for r, c in zip(*np.nonzero(m)):
            ax.text(c, r, m[r, c], ha="center", va="center", fontsize=8, color="white" if m[r, c] > 32 else INK)
        ax.set_title(f"{name} ({fr(100 * np.trace(m) / m.sum())} %)")
        ax.set_xticks(range(6), SHORT)
        ax.set_yticks(range(6), SHORT)
        ax.grid(False)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        if k % 3 == 0:
            ax.set_ylabel("Classe réelle")
        if k >= 3:
            ax.set_xlabel("Classe prédite")
    save(fig, "confusion")


def reliability():
    ts = load("s2_calibration.json")["temperature_scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, layout="constrained")
    for ax, key, name in ((axes[0], "uncalibrated_test_metrics", "Avant (T = 1)"),
                          (axes[1], "calibrated_test_metrics", f"Après (T = {fr(ts['optimal_temperature_T'], 4)})")):
        m, x = ts[key], np.arange(0.05, 1, 0.1)
        acc, count = np.array(m["bin_stats"]["accuracies"]), np.array(m["bin_stats"]["counts"])
        ax.bar(x[count > 0], acc[count > 0], 0.085, color=BLUE, label="Exactitude observée")
        ax.plot([0.4, 1], [0.4, 1], "--", color=MUTED, lw=1.2, label="Calibration parfaite")
        for xi, a, n in zip(x, acc, count):
            if n:
                ax.text(xi, 0.03, f"n = {n}", ha="center", fontsize=7, color="white")
        ax.set(xlim=(0.4, 1.01), ylim=(0, 1.02), xlabel="Confiance", title=f"{name} : ECE = {fr(m['ece'], 4)}")
        ax.grid(axis="x", visible=False)
        comma(ax.xaxis, 1)
        comma(ax.yaxis, 1)
    axes[0].set_ylabel("Exactitude")
    legend_below(fig, axes[0])
    save(fig, "calibration")


def robustness():
    s3, strong = load("s3_adversarial.json"), load("q3/strong_attack.json")["splits"]["42"]
    eps = s3["epsilon_sweep"]
    fig, ax = plt.subplots(figsize=(4.9, 2.7), layout="constrained")
    for sweep, key, color, marker, name in (("clean_model_sweep", "S2", ORANGE, "s", "S2 standard"),
                                            ("adv_model_sweep", "S3", BLUE, "o", "S3 défendu")):
        ax.plot(eps, [s3[sweep][str(e)]["accuracy"] * 100 for e in eps], marker + "-", color=color, label=f"{name}, FGSM")
        ax.plot(0.03, strong[key]["pgd10_0.03"]["accuracy"] * 100, "X", ms=8, color=color, mec="white", mew=0.8,
                clip_on=False, zorder=5, label=f"{name}, PGD à 10 pas")
    ax.axvline(0.03, color=MUTED, ls=":", lw=1)
    ax.text(0.0315, 100, "ε = 0,03", color=MUTED, va="top", fontsize=7.5)
    ax.set(xlabel="Amplitude de la perturbation ε", ylabel="Exactitude test (%)", ylim=(0, 103))
    ax.legend(loc="upper right")
    comma(ax.xaxis)
    save(fig, "robustesse")


def forgetting():
    s4 = load("s4_ewc.json")["strategies"]
    ewc = sorted((v for k, v in s4.items() if k.startswith("ewc_lambda_")), key=lambda v: v["ewc_lambda"])
    lam = [v["ewc_lambda"] for v in ewc]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True, layout="constrained")
    for ax, key, name in ((axes[0], "old_acc", "3 anciennes classes"), (axes[1], "new_acc", "3 nouvelles classes")):
        ax.plot(lam, [v["metrics"][key] * 100 for v in ewc], "o-", color=ORANGE, label="EWC seul", clip_on=False, zorder=3)
        ax.axhline(s4["replay"]["metrics"][key] * 100, color=BLUE, label="Replay seul")
        ax.axhline(s4["ewc_replay"]["metrics"][key] * 100, color=AQUA, ls="--",
                   label=f"EWC (λ = {fr(s4['ewc_replay']['ewc_lambda'], 1).removesuffix(',0')}) + Replay")
        ax.set(xscale="log", ylim=(0, 104), title=name, xlabel="Coefficient EWC λ")
        ax.set_xticks([0.1, 1, 10, 100], ["0,1", "1", "10", "100"])
        ax.xaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel("Exactitude test (%)")
    legend_below(fig, axes[0])
    save(fig, "s4")


def ood():
    from scripts.generate_report_artifacts import evaluate_ood_benchmarks

    res = evaluate_ood_benchmarks()
    synth, tau = res["synthetic_ood"], res["mahalanobis_threshold_tau"]
    rows = (
        ("Images de test", res["in_distribution_test"], BLUE),
        ("Contraste inversé", synth["inverted_high_contrast"], ORANGE),
        ("Bruit gaussien", synth["gaussian_noise_035"], AQUA),
        ("Texture aléatoire", synth["uniform_random_texture"], AQUA),
    )
    bins = np.logspace(1, 6, 70)
    fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 2.7), sharex=True, layout="constrained")
    for ax, (name, block, color) in zip(axes, rows):
        d = np.array(block["raw_distances"])
        ax.hist(d, bins=bins, color=color)
        ax.axvline(tau, color=INK, ls="--", lw=1)
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        right = d.mean() > 1e5
        ax.text(12 if right else 9e5, ax.get_ylim()[1] * 0.75, f"{fr(100 * (d > tau).mean(), 1)} % rejetées",
                ha="left" if right else "right", va="top", fontsize=7.5)
    axes[0].text(tau * 1.12, axes[0].get_ylim()[1], f"seuil {fr(tau, 0)}", va="top", fontsize=7.5)
    axes[-1].set(xscale="log", xlim=(10, 1e6), xlabel="Distance de Mahalanobis (échelle logarithmique)")
    save(fig, "ood")


def test_images():
    _, _, loader, _ = get_dataloaders(root_dir=str(ROOT / "data/NEU-CLS"), batch_size=60, seed=42)
    batches = [(b[0], b[1]) for b in loader]
    return torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])


def cams(model, x):
    cam = GradCAM(model)
    maps = cam(x)
    cam.remove_hooks()
    return maps


def picture(ax, image, heat=None):
    ax.imshow(image.permute(1, 2, 0).numpy())
    if heat is not None:
        ax.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.axis("off")


def explanations(base, adv, x, y):
    with torch.no_grad():
        right = torch.cat([base(b).argmax(1) for b in x.split(60)]) == y
    pick = [int(((y == c) & right).nonzero()[0]) for c in (0, 1, 3, 5)]
    images = x[pick]
    plain, defended, (ig, _) = cams(base, images), cams(adv, images), integrated_gradients(base, images, steps=30)
    fig, axes = plt.subplots(4, 4, figsize=(5.2, 5.35), layout="constrained")
    for r in range(4):
        picture(axes[r, 0], images[r])
        picture(axes[r, 1], images[r], plain[r])
        axes[r, 2].imshow(ig[r], cmap="magma")
        axes[r, 2].axis("off")
        picture(axes[r, 3], images[r], defended[r])
        axes[r, 0].text(-0.06, 0.5, NEU_CLASSES[int(y[pick[r]])], rotation=90, ha="right", va="center",
                        transform=axes[r, 0].transAxes)
    for c, title in enumerate(("Image", "Grad-CAM (S2)", "IG (S2)", "Grad-CAM (S3)")):
        axes[0, c].set_title(title)
    save(fig, "xai")


def examples(base, x, y):
    t_s2 = load_s2_temperature(REPO_ROOT)
    with torch.no_grad():
        prob = torch.cat([torch.softmax(base(b) / t_s2, 1) for b in x.split(60)])
    conf, pred = prob.max(1)
    good = [int(((y == c) & (pred == y)).nonzero()[0]) for c in range(4)]
    bad = (pred != y).nonzero().flatten()[:4].tolist()
    maps = cams(base, x[good + bad])
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.9), layout="constrained")
    for ax, i, heat in zip(axes.flat, good + bad, maps):
        picture(ax, x[i], heat)
        ax.set_title(f"{NEU_CLASSES[int(y[i])]}\nprédit {NEU_CLASSES[int(pred[i])]}, {fr(100 * float(conf[i]), 1)} %",
                     fontsize=7.5, fontweight="normal")
    for ax, name in zip(axes[:, 0], ("Correct", "Erreur")):
        ax.text(-0.06, 0.5, name, rotation=90, ha="right", va="center", fontweight="bold", transform=ax.transAxes)
    save(fig, "exemples")


def main() -> None:
    torch.set_num_threads(4)
    label_efficiency()
    training_curves()
    confusion()
    reliability()
    robustness()
    forgetting()
    ood()
    models = [load_model_checkpoint(str(ROOT / f"checkpoints/cnn_{n}_seed42.pt"), device=torch.device("cpu")) for n in ("base", "adv")]
    for model in models:
        model.eval()
    x, y = test_images()
    explanations(*models, x, y)
    examples(models[0], x, y)


if __name__ == "__main__":
    main()
