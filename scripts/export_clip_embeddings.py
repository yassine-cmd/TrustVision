"""
TrustVision - CLIP image embeddings of the 1,800 NEU-CLS images.

Usage:
    python scripts/export_clip_embeddings.py       # writes results/clip_embeddings.npz
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clip_attn import extract_all_clip_embeddings, load_clip  # noqa: E402
from src.data import NEUCLSDataset, load_splits_config  # noqa: E402

SPLITS = ROOT / "configs/splits.json"
OUTPUT = ROOT / "results/clip_embeddings.npz"


def main() -> None:
    dataset = NEUCLSDataset(root_dir=str(ROOT / "data/NEU-CLS"), img_size=224)
    paths = [sample[2] for sample in dataset.samples]
    if paths != load_splits_config(str(SPLITS))["all_files"]:
        raise RuntimeError("Dataset order does not match configs/splits.json.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip, _ = load_clip(device=device)
    features, labels = extract_all_clip_embeddings(clip, DataLoader(dataset, batch_size=64), device=device)
    np.savez_compressed(
        OUTPUT,
        features=features.astype(np.float32),
        labels=labels.astype(np.int64),
        paths=np.array(paths),
        splits_sha256=hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
    )
    print(f"{OUTPUT.name}: {features.shape}")


if __name__ == "__main__":
    main()
