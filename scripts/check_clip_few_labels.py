"""
TrustVision - CLIP against SimCLR with few labels (S0 x S1).

The project brief asks whether contrastive pre-training on steel beats the general
features of CLIP when labels are scarce. This script fits the probe used for SimCLR
(standardised logistic regression, C=1) on frozen CLIP features, with the same images,
seeds and test sets as results/s1_multiseed_ci.json.

Usage:
    python scripts/check_clip_few_labels.py        # writes results/s0_clip_few_labels.json
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import export_clip_embeddings  # noqa: E402
from scripts.check_scratch_baseline import SEEDS, ci  # noqa: E402
from src.data import load_splits_config  # noqa: E402


def load_embeddings():
    path = export_clip_embeddings.OUTPUT
    if not path.exists():
        export_clip_embeddings.main()
    with np.load(path) as stored:
        if str(stored["splits_sha256"]) != hashlib.sha256(export_clip_embeddings.SPLITS.read_bytes()).hexdigest():
            raise RuntimeError(f"{path.name} was built with other splits: run export_clip_embeddings.py again.")
        return stored["features"], stored["labels"]


def main() -> None:
    x, y = load_embeddings()
    splits = load_splits_config()["seeds"]
    simclr_runs = json.loads((ROOT / "results/s1_multiseed_ci.json").read_text(encoding="utf-8"))["per_seed"]
    scratch_runs = json.loads((ROOT / "results/s1_scratch_check.json").read_text(encoding="utf-8"))["budgets"]
    report = {
        "question": "With few labels, do CLIP features beat SimCLR features trained on steel?",
        "probe": "StandardScaler + LogisticRegression(C=1), as for SimCLR",
        "budgets": {},
    }
    for budget in ("1pct", "5pct"):
        clip, simclr, scratch = {}, {}, {}
        for seed in map(str, SEEDS):
            train, test = splits[seed]["subsets_train"][budget], splits[seed]["test"]
            probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(x[train], y[train])
            clip[seed] = round(float(probe.score(x[test], y[test])), 4)
            simclr[seed] = simclr_runs[seed]["simclr"][budget]["accuracy"]
            scratch[seed] = scratch_runs[budget]["scratch_accuracy"][seed]
        report["budgets"][budget] = {
            "num_train_labels": len(train),
            "clip_accuracy": clip,
            "clip": ci(list(clip.values())),
            "simclr_published": ci(list(simclr.values())),
            "paired_gain_simclr_minus_clip": ci([simclr[s] - clip[s] for s in clip], bounds=(-1.0, 1.0)),
            "paired_gain_clip_minus_scratch_200_steps": ci([clip[s] - scratch[s] for s in clip], bounds=(-1.0, 1.0)),
        }
    out = ROOT / "results/s0_clip_few_labels.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["budgets"], indent=2))


if __name__ == "__main__":
    main()
