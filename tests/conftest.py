"""
TrustVision - Global Pytest Fixtures & Session Setup (tests/conftest.py)
========================================================================
Shared, session-scoped fixtures to avoid redundant disk I/O and weight loading.
"""

import json
from pathlib import Path
import pytest
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _first_test_sample_path(root: Path, seed: str = "42") -> Path | None:
    splits_path = root / "configs/splits.json"
    if not splits_path.exists():
        return None
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    test_files = splits.get("seeds", {}).get(seed, {}).get("test_files", [])
    if not test_files:
        return None
    candidate = root / "data/NEU-CLS" / test_files[0]
    return candidate if candidate.exists() else None


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def sample_steel_pil(project_root: Path) -> Image.Image:
    """Returns a real test-split 200x200 sample image (never train) for UI and inspection tests."""
    test_sample = _first_test_sample_path(project_root, seed="42")
    if test_sample is not None:
        with Image.open(test_sample) as img:
            return img.convert("RGB")

    # Deterministic synthetic fallback if data directory not present
    rng = np.random.RandomState(42)
    arr = (rng.rand(200, 200) * 200 + 30).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")
