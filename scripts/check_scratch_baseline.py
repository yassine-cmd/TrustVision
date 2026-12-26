"""
TrustVision - Training-length check of the S1 "from scratch" baseline.

S1 trains the supervised CNN for 15 epochs whatever the label budget. With 12 or
60 images that is only 15 or 30 gradient steps. This script retrains the same
network on the same images with one fixed number of steps for both budgets (no
search for the best value) to see how much of the SimCLR gain comes from that.

Usage:
    python scripts/check_scratch_baseline.py            # writes results/s1_scratch_check.json
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import get_dataloaders  # noqa: E402
from src.model import TrustVisionCNN  # noqa: E402
from src.train import set_seed  # noqa: E402

SEEDS = (42, 123, 999)
BUDGETS = {"1pct": 0.01, "5pct": 0.05}
BATCH = 32
T_975_DF2 = 4.303


def stack(loader):
    return tuple(torch.cat(parts) for parts in zip(*((batch[0], batch[1]) for batch in loader)))


def run(seed: int, budget: str, steps: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    start = time.time()
    set_seed(seed)
    train, _, test, _ = get_dataloaders(
        root_dir=str(REPO_ROOT / "data/NEU-CLS"), batch_size=60, seed=seed, label_fraction=BUDGETS[budget]
    )
    (x, y), (xt, yt) = stack(train), stack(test)
    x, y, xt, yt = x.to(device), y.to(device), xt.to(device), yt.to(device)
    model = TrustVisionCNN(num_classes=6).to(device)
    # Same optimiser, schedule and clipping as src/run_member_c.py.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    model.train()
    for _ in range(steps):
        # Note: for 1% (12 images < BATCH=32) this uses full-batch GD every step;
        # for 5% (60 images > BATCH=32) it draws a random 32-image subset per step.
        idx = torch.randperm(len(x), device=device)[:BATCH]
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[idx]), y[idx]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(b).argmax(1) for b in xt.split(60)])
    acc = round(float((pred == yt).float().mean()), 4)
    print(
        f"{budget} seed {seed}: {len(x)} images, {steps} steps, test acc {acc:.4f} ({time.time() - start:.0f}s, {device})",
        flush=True,
    )
    return budget, seed, acc


def ci(values, bounds=(0.0, 1.0)):
    mean, half = float(np.mean(values)), T_975_DF2 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    lo = max(bounds[0], min(bounds[1], mean - half))
    hi = max(bounds[0], min(bounds[1], mean + half))
    return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    published = json.loads((REPO_ROOT / "results/s1_multiseed_ci.json").read_text(encoding="utf-8"))["per_seed"]
    jobs = [(seed, budget, args.steps) for budget in BUDGETS for seed in SEEDS]
    if torch.cuda.is_available() or args.workers <= 1:
        done = [run(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(run, *zip(*jobs)))

    report = {"question": "Is the S1 scratch baseline trained long enough?", "steps": args.steps, "budgets": {}}
    for budget, fraction in BUDGETS.items():
        acc = {seed: a for b, seed, a in done if b == budget}
        simclr = {s: published[str(s)]["simclr"][budget]["accuracy"] for s in SEEDS}
        report["budgets"][budget] = {
            "scratch_accuracy": {str(s): acc[s] for s in SEEDS},
            "scratch": ci([acc[s] for s in SEEDS], bounds=(0.0, 1.0)),
            "simclr_published": ci([simclr[s] for s in SEEDS], bounds=(0.0, 1.0)),
            "paired_gain_simclr_minus_scratch": ci([simclr[s] - acc[s] for s in SEEDS], bounds=(-1.0, 1.0)),
        }
    out = REPO_ROOT / "results/s1_scratch_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["budgets"], indent=2))


if __name__ == "__main__":
    main()
