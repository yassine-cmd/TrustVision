"""
TrustVision - Confidence threshold of the sorting line.

The CNN (S2) sorts a plate alone only above the confidence of its worst mistake on the
180 calibration images, rounded up to the next hundredth. The test split is not used.

Usage:
    python scripts/calibrate_line_threshold.py       # writes results/line_threshold.json
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import get_dataloaders  # noqa: E402
from src.eval import load_model_checkpoint, load_s2_temperature  # noqa: E402


def threshold_above_worst_error(confidence: torch.Tensor, correct: torch.Tensor) -> float:
    """Smallest hundredth strictly above the most confident mistake."""
    if bool(correct.all()):
        raise ValueError("No mistake on the calibration images: this rule cannot set a threshold.")
    return (math.floor(float(confidence[~correct].max()) * 100) + 1) / 100


def main() -> None:
    temperature = load_s2_temperature(ROOT)
    model = load_model_checkpoint(str(ROOT / "checkpoints/cnn_base_seed42.pt"), device=torch.device("cpu")).eval()
    _, cal, _, _ = get_dataloaders(root_dir=str(ROOT / "data/NEU-CLS"), batch_size=60, seed=42)
    with torch.no_grad():
        logits = torch.cat([model(batch[0]) for batch in cal])
    labels = torch.cat([batch[1] for batch in cal])
    confidence, predicted = F.softmax(logits / temperature, dim=1).max(dim=1)
    correct = predicted == labels
    threshold = threshold_above_worst_error(confidence, correct)
    report = {
        "model": "cnn_base_seed42.pt (S2)",
        "split": "cal, seed 42",
        "rule": "smallest hundredth above the most confident mistake",
        "n": len(labels),
        "mistakes": int((~correct).sum()),
        "worst_mistake_confidence": round(float(confidence[~correct].max()), 4),
        "threshold": threshold,
        "sorted_automatically": int((confidence >= threshold).sum()),
    }
    (ROOT / "results/line_threshold.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
