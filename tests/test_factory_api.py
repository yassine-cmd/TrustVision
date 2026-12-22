"""Tests for the inspection service behind the 3D sorting line."""

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.factory_api import CLASS_CODES, TAU_GATE, LineInspector, add_predict_route, decode_data_url, route

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "factory_line/industrial-machine-vision-scene/src"


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    add_predict_route(app, LineInspector(ROOT))
    return TestClient(app)


@pytest.fixture(scope="module")
def plates():
    source = (SCENE / "scene/dataset_samples.js").read_text(encoding="utf-8")
    return json.loads(re.search(r"TEST_DATASET_PLATES = (\[.*?\]);\n", source, re.S).group(1))


def png_url(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_live_decisions_match_the_stored_ones(client, plates):
    """The page must show the same decision with and without the server."""
    judged = [p for p in plates if p["gt_code"] != "OK"]
    assert len(judged) == 17
    for i, plate in enumerate(judged):
        body = client.post("/predict", json={"captureId": f"1:{i}", "imageDataUrl": plate["data_uri"]}).json()
        assert body["captureId"] == f"1:{i}"
        assert body["predictedClass"] == plate["pred_code"], plate["filename"]
        assert body["confidence"] == pytest.approx(plate["confidence"], abs=2e-3)
        assert body["disposition"] == plate["disposition"]
        assert len(body["heatmap"]["values"]) == 28 * 28
        assert body["latencyMs"] > 0


def test_noise_is_sent_to_the_operator(client):
    noise = np.random.default_rng(0).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    body = client.post("/predict", json={"captureId": "1:1", "imageDataUrl": png_url(noise)}).json()
    assert body["isOod"] is True
    assert body["disposition"] == "review"


@pytest.mark.parametrize("url", ["", "hello", "data:image/png;base64,AAAA", "data:text/html;base64,AAAA"])
def test_bad_images_are_refused(client, url):
    assert client.post("/predict", json={"captureId": "1:1", "imageDataUrl": url}).status_code == 400


def test_oversized_image_is_refused():
    with pytest.raises(ValueError):
        decode_data_url(png_url(np.zeros((1, 5000), dtype=np.uint8)))


def test_route_never_declares_a_plate_sound():
    assert route(TAU_GATE, False) == "reject"
    assert route(TAU_GATE - 1e-4, False) == "review"
    assert route(1.0, True) == "review"


def test_page_uses_the_same_threshold_and_classes():
    bridge = (SCENE / "bridge.js").read_text(encoding="utf-8")
    assert float(re.search(r"TAU_GATE = ([\d.]+)", bridge).group(1)) == TAU_GATE
    mechanics = (SCENE / "scene/mechanics.js").read_text(encoding="utf-8")
    codes = re.search(r"NEU = \[(.*?)\]", mechanics).group(1)
    assert set(re.findall(r"'(\w+)'", codes)) == set(CLASS_CODES.values())


def test_app_serves_the_line_and_the_model():
    from src.gradio_app import create_app

    app = create_app(ROOT)
    assert "/predict" in {getattr(r, "path", None) for r in app.routes}
    page = TestClient(app).get("/factory-line")
    assert page.status_code == 200
    assert page.headers["cache-control"] == "no-cache"


def test_the_button_opens_the_line_instead_of_downloading_it():
    import re
    from urllib.parse import urljoin

    from src.gradio_app import build_demo

    demo = build_demo(ROOT)
    href = re.search(r'<a href="([^"]+)"[^>]*class="tv-launch-btn"', str(demo.get_config_file()["components"])).group(1)
    try:
        # Notebooks start the app this way, without create_app().
        demo.launch(prevent_thread_lock=True, quiet=True, show_api=False)
        page = TestClient(demo.app).get(urljoin("/", href))
    finally:
        demo.close()
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "attachment" not in page.headers.get("content-disposition", "")
    assert "<canvas" in page.text or "WebGLRenderer" in page.text
