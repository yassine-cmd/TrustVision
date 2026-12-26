"""
TrustVision - Builds the plates shown on the 3D line.

Every defect plate is an original test image of split seed 42, stored with the
decision that src/factory_api.py gives for those exact bytes. The page shows this
stored decision only when the live /predict route is not available.

Usage:
    python scripts/build_simulation_dataset.py
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.factory_api import CLASS_CODES, TAU_GATE, LineInspector  # noqa: E402

DATA_DIR = ROOT / "data/NEU-CLS"
JS_PATH = ROOT / "factory_line/industrial-machine-vision-scene/src/scene/dataset_samples.js"
MANIFEST_PATH = ROOT / "factory_line/data/test_manifest.json"
SUMMARY_PATH = ROOT / "results/line_gate_summary.json"


def data_uri(raw: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def load_test_files():
    splits = json.loads((ROOT / "configs/splits.json").read_text(encoding="utf-8"))["seeds"]["42"]
    test = splits["test_files"]
    if set(test) & (set(splits["train_files"]) | set(splits["cal_files"])):
        raise RuntimeError("Test files overlap with train or cal")
    return test


def build_catalog(inspector: LineInspector):
    """Inspects the whole test split, most confident first within each class."""
    catalog = {name: [] for name in CLASS_CODES}
    for rel in load_test_files():
        raw = (DATA_DIR / rel).read_bytes()
        gt_class = rel.split("/")[0]
        result = inspector.inspect(Image.open(io.BytesIO(raw)).convert("RGB"))
        catalog[gt_class].append(
            {
                "filename": Path(rel).name,
                "gt_class": gt_class,
                "gt_code": CLASS_CODES[gt_class],
                "pred_code": result["predictedClass"],
                "confidence": result["confidence"],
                "disposition": result["disposition"],
                "is_ood": result["isOod"],
                "second_opinion": result["secondOpinion"],
                "heatmap": result["heatmap"],
                "data_uri": data_uri(raw),
            }
        )
    for items in catalog.values():
        items.sort(key=lambda x: x["confidence"], reverse=True)
    return catalog


def reference_plate():
    """
    Synthetic plain plate. NEU-CLS has no defect-free class, so the model cannot
    judge it: it carries no prediction and simply passes through the line.
    """
    rng = np.random.default_rng(42)
    rows = 180 + (np.sin(np.arange(200) / 5.0) * 3).astype(int) + rng.integers(-2, 3, size=200)
    canvas = np.repeat(rows[:, None], 200, axis=1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(canvas).convert("RGB").save(buf, format="JPEG", quality=92)
    return {
        "filename": "reference_plate.jpg",
        "gt_class": "reference",
        "gt_code": "OK",
        "pred_code": None,
        "confidence": None,
        "disposition": "pass",
        "is_ood": False,
        "heatmap": None,
        "data_uri": data_uri(buf.getvalue()),
    }


def summarize(catalog):
    items = [x for group in catalog.values() for x in group]
    errors = [x for x in items if x["pred_code"] != x["gt_code"]]
    auto = [x for x in items if x["disposition"] == "reject"]
    asked = [x for x in items if x["second_opinion"]]
    clip_right = [x for x in asked if x["second_opinion"]["predictedClass"] == x["gt_code"]]
    cnn_right = [x for x in asked if x["pred_code"] == x["gt_code"]]
    return {
        "split": "test, seed 42",
        "threshold": TAU_GATE,
        "n": len(items),
        "sorted_automatically": len(auto),
        "coverage": round(len(auto) / len(items), 4),
        "sent_to_operator": len(items) - len(auto),
        "flagged_ood": sum(x["is_ood"] for x in items),
        "model_errors": len(errors),
        "model_errors_sorted_automatically": sum(x["disposition"] == "reject" for x in errors),
        "coverage_per_class": {
            name: round(sum(x["disposition"] == "reject" for x in group) / len(group), 4)
            for name, group in catalog.items()
        },
        "clip_second_opinion": {
            "asked": len(asked),
            "cnn_correct": len(cnn_right),
            "clip_correct": len(clip_right),
            "cnn_errors_corrected": sum(x["pred_code"] != x["gt_code"] for x in clip_right),
            "both_wrong": sum(
                x["pred_code"] != x["gt_code"] and x["second_opinion"]["predictedClass"] != x["gt_code"] for x in asked
            ),
        },
    }


def select_plates(catalog, ref):
    """24 plates: clear defects, uncertain ones, one real model error (the first stop), 7 references."""

    def top(name, i):
        return catalog[name][i]

    def unsure(name):
        return next(
            x for x in catalog[name] if x["disposition"] == "review" and x["confidence"] < 0.90 and x["pred_code"] == x["gt_code"]
        )

    error = next(x for x in catalog["pitted_surface"] if x["pred_code"] != x["gt_code"])
    return [
        ref, top("scratches", 0), ref, error,
        top("patches", 0), top("rolled-in_scale", 0), ref, top("crazing", 0),
        top("inclusion", 0), unsure("inclusion"), ref, top("pitted_surface", 0),
        top("scratches", 1), ref, top("rolled-in_scale", 1), unsure("patches"),
        top("crazing", 1), ref, top("inclusion", 1), top("patches", 1),
        unsure("pitted_surface"), ref, top("scratches", 2), top("crazing", 2),
    ]  # fmt: skip


def main() -> None:
    catalog = build_catalog(LineInspector(ROOT))
    ref = reference_plate()
    plates = select_plates(catalog, ref)
    stock = {"OK": [ref], **{CLASS_CODES[name]: items[:4] for name, items in catalog.items()}}

    JS_PATH.write_text(
        "// Generated by scripts/build_simulation_dataset.py - do not edit.\n"
        "// Original NEU-CLS test images (seed 42) with the decision of src/factory_api.py.\n"
        "// The 'OK' plate is synthetic and is not judged by the model.\n\n"
        f"export const TEST_DATASET_PLATES = {json.dumps(plates)};\n\n"
        f"export const REAL_DATASET_TEXTURES = {json.dumps(stock)};\n",
        encoding="utf-8",
        newline="\n",
    )
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    hidden = ("heatmap", "data_uri")
    MANIFEST_PATH.write_text(
        json.dumps([{k: v for k, v in p.items() if k not in hidden} for p in plates], indent=2), encoding="utf-8"
    )
    summary = summarize(catalog)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    for i, p in enumerate(plates, 1):
        print(i, p["gt_code"], "->", p["pred_code"], p["confidence"], p["disposition"], p["filename"])


if __name__ == "__main__":
    main()
