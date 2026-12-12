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

@pytest.fixture
def analysis_packet(packet):
    directory, labels, masks, _, _, mapping = packet
    ids = mapping["review_id"].tolist()
    digits = mapping.set_index("review_id")["original_label"].to_dict()
    state = {
        "stage_a": {key: {**RESPONSE, "interpretation": str(digits[key]), "alternative": "",
                          "notes": "line one\nline two, exactly"} for key in ids},
        "stage_b": {key: {**CATEGORY, "category": he.CATEGORIES[i]} for i, key in enumerate(ids)},
        "prior_exposure": "unsure",
    }
    state["stage_a"][ids[0]]["interpretation"] = "undecidable"
    state["stage_a"][ids[1]]["interpretation"] = str((digits[ids[1]] + 1) % 10)
    state["stage_a"][ids[1]]["alternative"] = str(digits[ids[1]])
    predictions = pd.DataFrame({"sample_id": range(len(labels)), "y_true": labels})
    for i, key in enumerate(("knn", "tree", "svm", "cnn")):
        predictions[key] = (labels + (masks["models_wrong"] > i)) % 10
    from src.error_analysis import error_masks
    from src import hard_example_analysis as analysis
    return analysis, directory, state, mapping, predictions, error_masks(predictions)


def test_analysis_join_and_descriptive_counts(analysis_packet):
    analysis, _, state, mapping, predictions, masks = analysis_packet
    joined = analysis.join_annotations(state, mapping, predictions.iloc[::-1], masks.iloc[::-1])
    assert joined["review_id"].tolist() == mapping["review_id"].tolist()
    for row in joined.itertuples(index=False):
        assert row.original_label == predictions.loc[row.sample_id, "y_true"]
        assert row.stage_a_notes == state["stage_a"][row.review_id]["notes"]
        assert row.stage_b_notes == state["stage_b"][row.review_id]["notes"]
    tables, summary = analysis.describe_review(joined)
    counts = tables["hard_example_category_counts"]
    assert counts.groupby("group")["count"].sum().to_dict() == {"H3+": 4, "H4": 2, "Exactly three": 2}
    assert counts.groupby("group")["percent"].sum().to_dict() == {"H3+": 100, "H4": 100, "Exactly three": 100}
    assert tables["annotation_confidence_distribution"]["medium"].tolist() == [1, 1, 1, 1]
    assert tables["annotation_category_by_digit"]["total"].sum() == 4
    assert summary["agreement"] == dict(group="H3+", total=4, decidable=3, undecidable=1, agree=2,
                                        disagree=1, percent_agree_all=50, percent_agree_decidable=200/3)
    assert summary["alternative_digit_responses"] == 1
    assert summary["agreement_by_category"][he.CATEGORIES[0]] == {
        "agree": 0, "disagree": 0, "undecidable": 1,
    }
    altered = predictions.copy()
    altered.loc[mapping["sample_id"].iloc[0], "y_true"] = 99
    with pytest.raises(AssertionError):
        analysis.join_annotations(state, mapping, altered, masks)
    with pytest.raises(ValueError, match="missing"):
        analysis.join_annotations(state, mapping, predictions.iloc[0:1], masks)


def test_analysis_writes_complete_output_manifest(analysis_packet, monkeypatch):
    analysis, directory, state, mapping, predictions, masks = analysis_packet
    source = directory / "synthetic_evidence.json"
    he.write_json(source, state)
    digest = he.sha256_file(source)
    locked_state = {**state, "stage_a_sha256": "synthetic", "stage_b_sha256": "synthetic"}
    monkeypatch.setattr(analysis, "PROJECT_ROOT", directory)
    monkeypatch.setattr(analysis, "load_evidence", lambda *_: (
        locked_state, mapping, predictions, masks, np.zeros((len(predictions), 28, 28), dtype=np.uint8),
        {"export": source},
    ))
    paths = analysis.run_analysis(source, {"paths": {"annotations": "annotations", "metrics": "metrics",
                                                     "figures": "figures"}, "random_seed": 42})
    metadata = json.loads((paths["metrics"] / "hard_example_analysis_metadata.json").read_text())
    assert metadata["input_sha256"] == {"export": digest}
    assert he.sha256_file(source) == digest
    assert len(metadata["outputs"]) == 15
    for name, checksum in metadata["outputs"].items():
        assert he.sha256_file(directory / name) == checksum
    with (paths["annotations"] / "reviewed_annotations.csv").open(newline="", encoding="utf-8") as file:
        text = file.read()
    assert "line one\nline two, exactly" in text
