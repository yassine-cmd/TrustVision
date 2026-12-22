"""
TrustVision - CLIP against SimCLR with few labels (S0 x S1).

The project brief asks whether contrastive pre-training on steel beats the general
features of CLIP when labels are scarce. This script fits the probe used for SimCLR
(standardised logistic regression, C=1) on frozen CLIP features, with the same images,
seeds and test sets as results/s1_multiseed_ci.json.

Usage:
    python scripts/check_clip_few_labels.py        # writes results/s0_clip_few_labels.json
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.clip_attn import extract_all_clip_embeddings, load_clip  # noqa: E402
from src.data import NEUCLSDataset, load_splits_config  # noqa: E402

SEEDS = ("42", "123", "999")
BUDGETS = ("1pct", "5pct")
T_975_DF2 = 4.303


def embed(part: int, parts: int):
    torch.set_num_threads(2)
    data = NEUCLSDataset(root_dir=str(ROOT / "data/NEU-CLS"), img_size=224)
    index = np.array_split(np.arange(len(data)), parts)[part].tolist()
    model, _ = load_clip(device=torch.device("cpu"))
    return extract_all_clip_embeddings(model, DataLoader(Subset(data, index), batch_size=30))


def ci(values):
    mean, half = float(np.mean(values)), T_975_DF2 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return {"mean": round(mean, 4), "ci95": [round(mean - half, 4), round(min(1.0, mean + half), 4)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache", help="optional .npz file for the CLIP features")
    args = parser.parse_args()

    if args.cache and Path(args.cache).exists():
        stored = np.load(args.cache)
        x, y = stored["x"], stored["y"]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(embed, range(args.workers), [args.workers] * args.workers))
        x, y = (np.concatenate(p) for p in zip(*done))
        if args.cache:
            np.savez(args.cache, x=x, y=y)

    splits = load_splits_config(None)["seeds"]
    published = json.loads((ROOT / "results/s1_multiseed_ci.json").read_text(encoding="utf-8"))["per_seed"]
    scratch = json.loads((ROOT / "results/s1_scratch_check.json").read_text(encoding="utf-8"))["budgets"]
    report = {
        "question": "With few labels, do CLIP features beat SimCLR features trained on steel?",
        "probe": "StandardScaler + LogisticRegression(C=1), as for SimCLR",
        "budgets": {},
    }
    for budget in BUDGETS:
        clip = {}
        for seed in SEEDS:
            train, test = splits[seed]["subsets_train"][budget], splits[seed]["test"]
            probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(x[train], y[train])
            clip[seed] = round(float(probe.score(x[test], y[test])), 4)
        simclr = {s: published[s]["simclr"][budget]["accuracy"] for s in SEEDS}
        report["budgets"][budget] = {
            "num_train_labels": len(train),
            "clip_accuracy": clip,
            "clip": ci(list(clip.values())),
            "simclr_published": ci(list(simclr.values())),
            "paired_gain_simclr_minus_clip": ci([simclr[s] - clip[s] for s in SEEDS]),
            "paired_gain_clip_minus_scratch_200_steps": ci(
                [clip[s] - scratch[budget]["scratch_accuracy"][s] for s in SEEDS]
            ),
        }
    out = ROOT / "results/s0_clip_few_labels.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["budgets"], indent=2))


if __name__ == "__main__":
    main()
