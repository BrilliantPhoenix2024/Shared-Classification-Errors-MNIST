"""Synthetic reviewer responses and images used only in temporary test fixtures."""

import json
from http.server import HTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest

from src import hard_examples as he
from src.review_server import ReviewStore, make_handler
from src.review_ui import review_page

RESPONSE = {"interpretation": "7", "alternative": "1", "confidence": "medium", "unusual": "yes", "notes": "Synthetic test"}
CATEGORY = {"category": "uncertain", "notes": "Synthetic test"}


@pytest.fixture
def packet(tmp_path):
    masks = pd.DataFrame({"sample_id": range(6), "models_wrong": [0, 3, 4, 2, 4, 3]})
    labels = np.array([4, 8, 2, 5, 0, 6])
    h4, h3plus = he.extract_hard_examples(masks)
    mapping = he.review_mapping(h3plus, labels, masks, 42)
    file = tmp_path / "review_id_mapping.csv"
    mapping.to_csv(file, index=False)
    images = {}
    for row in mapping.itertuples(index=False):
        pixels = np.full((28, 28), row.sample_id, dtype=np.uint8)
        path = tmp_path / "blind_images" / f"{row.review_id}.png"
        he.write_bytes(path, he.review_image_bytes(pixels))
        images[row.review_id] = he.sha256_file(path)
    he.write_json(tmp_path / "hard_example_metadata.json",
                  dict(mapping_sha256=he.sha256_file(file), image_sha256=images, h3_plus_count=4))
    for stage in ("a", "b"):
        (tmp_path / f"review_stage_{stage}.html").write_text(review_page(stage), encoding="utf-8")
    return tmp_path, labels, masks, h4, h3plus, mapping


def test_extraction_mapping_and_pixels(packet):
    directory, labels, masks, h4, h3plus, mapping = packet
    assert h4.tolist() == [2, 4] and h3plus.tolist() == [1, 2, 4, 5]
    assert set(h4) < set(h3plus)
    assert mapping["review_id"].is_unique and list(mapping["sample_id"]) != list(h3plus)
    pd.testing.assert_frame_equal(mapping, he.review_mapping(h3plus[::-1], labels, masks, 42))
    for row in mapping.itertuples(index=False):
        assert row.original_label == labels[row.sample_id]
        with he.Image.open(directory / "blind_images" / f"{row.review_id}.png") as image:
            assert image.mode == "L" and image.size == (28, 28)
            assert not image.info
            np.testing.assert_array_equal(np.asarray(image), np.full((28, 28), row.sample_id))


@pytest.mark.parametrize("target", ["image", "mapping"])
def test_checksum_tampering_is_rejected(packet, target):
    directory = packet[0]
    path = (next((directory / "blind_images").iterdir()) if target == "image"
            else directory / "review_id_mapping.csv")
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="mismatched artifact"):
        ReviewStore(directory)


def test_http_blinding_lock_resume_and_export(packet):
    directory = packet[0]
    store = ReviewStore(directory)
    with HTTPServer(("127.0.0.1", 0), make_handler(store)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def http(path, body=None, raw=None):
            data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
            req = Request(base + path, data=data,
                          headers={"Content-Type": "application/json", "X-Review-Request": "1"})
            try:
                with urlopen(req, timeout=5) as response:
                    return response.status, response.read()
            except HTTPError as error:
                return error.code, error.read()

        try:
            key = store.ids[0]
            status, html = http("/stage-a")
            assert status == 200 and b"Your interpretation" in html
            for forbidden in (b"original_label", b"sample_id", b"model_predictions", b"models_wrong", b"probably_mislabeled"):
                assert forbidden not in html
                assert forbidden not in http("/gallery")[1]
            assert not store.progress.exists()
            assert json.loads(http(f"/api/a/{key}")[1]) == {"response": None}
            assert http(f"/image/{key}.png")[1] == store.image_path(key).read_bytes()
            for path in ("/stage-b", f"/api/b/{key}", "/export"):
                assert http(path)[0] == 403
            for path in ("/review_id_mapping.csv", "/review_progress.json", "/review_stage_b.html",
                         "/results/predictions/test_predictions.csv", "/%2e%2e/review_id_mapping.csv"):
                assert http(path)[0] == 404
            assert http("/api/finish/a", {"prior_exposure": "no"})[0] == 400
            assert http(f"/api/b/{key}", CATEGORY)[0] == 400
            assert http(f"/api/a/{key}", raw=b'{"notes":"","notes":""}')[0] == 400
            for key in store.ids:
                assert http(f"/api/a/{key}", RESPONSE)[0] == 200
            assert ReviewStore(directory).read()["stage_a"][key] == RESPONSE
            assert http("/api/finish/a", {"prior_exposure": "no"})[0] == 200
            assert http("/stage-b")[0] == 200
            item = json.loads(http(f"/api/b/{key}")[1])
            assert item == {"response": None, "original_label": int(store.labels[key]), "stage_a": RESPONSE}
            assert http(f"/api/a/{key}", {**RESPONSE, "notes": "tampered"})[0] == 400
            assert http("/api/finish/b", {})[0] == 400
            assert http(f"/api/b/{key}", {"category": "unrecognized", "notes": ""})[0] == 400
            for key in store.ids:
                assert http(f"/api/b/{key}", CATEGORY)[0] == 200
            assert http("/api/finish/b", {})[0] == 200
            assert http(f"/api/b/{key}", CATEGORY)[0] == 400
            status, exported = http("/export")
            assert status == 200
            path = directory / "completed.json"
            path.write_bytes(exported)
            state = he.import_annotations(path, directory / "review_id_mapping.csv", store.progress)
            assert state["stage_a"][key] == RESPONSE and state["stage_b"][key] == CATEGORY
            state["stage_b"].pop(key)
            he.write_json(path, state)
            with pytest.raises(ValueError, match="missing Stage B"):
                he.import_annotations(path, directory / "review_id_mapping.csv", store.progress)
            path.write_bytes(exported.replace(b'"stage_a": {', b'"stage_a": {}, "stage_a": {', 1))
            with pytest.raises(ValueError, match="Duplicate"):
                he.import_annotations(path, directory / "review_id_mapping.csv", store.progress)
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_stage_a_lock_detects_changes(packet):
    store = ReviewStore(packet[0])
    state = store.read()
    for key in store.ids:
        store.respond(state, "a", key, RESPONSE.copy())
    store.finish(state, "a", {"prior_exposure": "unsure"})
    state["stage_a"][store.ids[0]]["notes"] = "Changed after lock"
    with pytest.raises(ValueError, match="Locked Stage A responses have changed"):
        store.save(state)


@pytest.mark.parametrize("patch", [
    {"interpretation": ""}, {"alternative": "7"}, {"confidence": "certain"}, {"unusual": ""},
])
def test_invalid_stage_a_values(patch):
    with pytest.raises(ValueError):
        he.validate_response({**RESPONSE, **patch}, "a")
