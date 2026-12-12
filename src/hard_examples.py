"""Prepare and validate the hard-example review without generating human responses."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.classical_models import atomic_target, canonical_json, sha256_file, write_json
from src.data_loader import MNIST_SHA256, PROJECT_ROOT, load_config, validate_split
from src.error_analysis import error_masks, load_frozen_predictions
from src.evaluation import read_json, require, verify_hash, write_frame

DIGIT_VALUES = tuple(str(i) for i in range(10))
CATEGORIES = ("genuinely_ambiguous", "unusual_but_readable", "probably_mislabeled", "uncertain")
STAGE_A_FIELDS = ("interpretation", "alternative", "confidence", "unusual", "notes")
STAGE_B_FIELDS = ("category", "notes")
EXPOSURE = ("yes", "no", "unsure")


def extract_hard_examples(masks):
    """Return original sample IDs for H4 and H3+ in test order."""
    return tuple(masks.loc[masks["models_wrong"] >= threshold, "sample_id"].to_numpy()
                 for threshold in (4, 3))


def review_mapping(ids, labels, masks, seed):
    """Assign stable pseudonyms and shuffle independently of error group and label."""
    order = np.random.default_rng(seed).permutation(np.sort(ids))
    by_id = masks.set_index("sample_id")["models_wrong"]
    rows = [{
        "review_id": "R-" + hashlib.sha256(f"MNIST-review-v1:{seed}:{i}".encode()).hexdigest()[:16],
        "sample_id": int(i), "original_label": int(labels[i]), "models_wrong": int(by_id[i]),
    } for i in order]
    require(len({row["review_id"] for row in rows}) == len(rows), "Review ID collision")
    return pd.DataFrame(rows)


def review_image_bytes(pixels):
    content = io.BytesIO()
    Image.fromarray(pixels).save(content, format="PNG")
    return content.getvalue()


def write_bytes(path, data):
    with atomic_target(path) as target:
        target.write_bytes(data)


def text_digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_response(response, stage):
    fields = STAGE_A_FIELDS if stage == "a" else STAGE_B_FIELDS
    require(isinstance(response, dict) and set(response) == set(fields), "Incorrect response fields")
    require(isinstance(response["notes"], str) and len(response["notes"]) <= 2000, "Notes must be text of at most 2,000 characters")
    if stage == "a":
        digit, alternative = response["interpretation"], response["alternative"]
        require(digit in (*DIGIT_VALUES, "undecidable"), "Choose a digit or undecidable")
        require(alternative in ("", *DIGIT_VALUES) and alternative != digit, "Choose a different alternative digit or leave it blank")
        require(response["confidence"] in ("low", "medium", "high"), "Choose a confidence")
        require(response["unusual"] in ("yes", "no", "unsure"), "Answer the unusual handwriting question")
    else:
        require(response["category"] in CATEGORIES, "Choose one valid category")


def missing_ids(responses, ids):
    require(isinstance(responses, dict), "Responses must be keyed by review ID")
    unexpected = set(responses) - set(ids)
    require(not unexpected, f"Unexpected review IDs: {sorted(unexpected)}")
    return [key for key in ids if key not in responses]


def stage_a_digest(state):
    return text_digest({"mapping_sha256": state["mapping_sha256"],
                        "prior_exposure": state["prior_exposure"], "stage_a": state["stage_a"]})


def validate_state(state, ids, mapping_hash, *, completed=False):
    require(isinstance(state, dict) and set(state) == {
        "mapping_sha256", "stage_a", "stage_b", "prior_exposure",
        "stage_a_sha256", "stage_b_sha256", "finalized",
    }, "Invalid annotation export schema")
    require(state.get("mapping_sha256") == mapping_hash, "Review mapping has changed")
    require(type(state.get("finalized")) is bool, "Invalid finalization flag")
    require(state.get("prior_exposure") in ("", *EXPOSURE), "Invalid exposure declaration")
    a, b = state["stage_a"], state["stage_b"]
    missing_a, missing_b = missing_ids(a, ids), missing_ids(b, ids)
    for response in a.values():
        validate_response(response, "a")
    for response in b.values():
        validate_response(response, "b")
    lock = state["stage_a_sha256"]
    if lock is None:
        require(not b and not state["finalized"], "Stage B requires a locked Stage A")
    else:
        require(not missing_a and state["prior_exposure"] in EXPOSURE, f"Unfinished Stage A: {missing_a}")
        require(lock == stage_a_digest(state), "Locked Stage A responses have changed")
    if completed or state["finalized"]:
        require(lock is not None and not missing_a and not missing_b and state["finalized"],
                f"Review unfinished. Missing Stage A: {missing_a}; missing Stage B: {missing_b}")
        require(state.get("stage_b_sha256") == text_digest(b), "Finalized Stage B responses have changed")
    return missing_a, missing_b


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate field or review ID: {key}")
        result[key] = value
    return result


def import_annotations(path, mapping_path, snapshot_path):
    """Validate a completed export against the independently preserved local lock."""
    mapping = pd.read_csv(mapping_path)
    ids = mapping["review_id"].tolist()
    require(len(set(ids)) == len(ids), "Duplicate IDs in review mapping")
    mapping_hash = sha256_file(mapping_path)
    state = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"), object_pairs_hook=strict_object)
    validate_state(state, ids, mapping_hash, completed=True)
    validate_state(snapshot, ids, mapping_hash)
    require(snapshot["stage_a_sha256"] is not None
            and snapshot["stage_a_sha256"] == state["stage_a_sha256"]
            and snapshot["stage_a"] == state["stage_a"], "Export differs from the original locked Stage A responses")
    return state


def prepare_review(config=None):
    """Verify frozen inputs and generate the blind packet and private mapping."""
    from src.review_ui import review_page

    config = load_config() if config is None else config
    paths = {key: PROJECT_ROOT / value for key, value in config["paths"].items()}
    review, settings = paths["annotations"], config["hard_examples"]
    predictions_path = paths["predictions"] / "test_predictions.csv"
    overlap_path = paths["metrics"] / "error_overlap_metadata.json"
    verify_hash(overlap_path, settings["overlap_metadata_sha256"])
    overlap = read_json(overlap_path)
    require(all(overlap["consistency_checks"].values()), "Phase 06 consistency checks did not pass")
    frozen = config["error_overlap"]
    require(overlap["prediction_sha256"] == frozen["prediction_sha256"]
            and overlap["model_error_counts"] == frozen["expected_errors"], "Phase 06 provenance mismatch")
    size = config["dataset"]["official_test_size"]
    predictions = load_frozen_predictions(predictions_path, frozen["prediction_sha256"], size, frozen["expected_errors"])
    masks = error_masks(predictions)
    for record in overlap["outputs"].values():
        verify_hash(PROJECT_ROOT / record["path"], record["sha256"])
    pd.testing.assert_frame_equal(pd.read_csv(paths["predictions"] / "test_error_masks.csv"), masks)
    split = paths["processed_data"] / "split_indices.npz"
    verify_hash(split, config["evaluation"]["split_sha256"])
    evaluation = read_json(paths["metrics"] / "evaluation_metadata.json")
    require(evaluation["prediction_sha256"] == frozen["prediction_sha256"]
            and evaluation["identity"]["split_sha256"] == config["evaluation"]["split_sha256"]
            and evaluation["identity"]["dataset_sha256"] == MNIST_SHA256
            and evaluation["identity"]["test_samples"] == size, "Phase 05 provenance mismatch")
    for key, record in evaluation["identity"]["models"].items():
        require(record["sha256"] == config["evaluation"]["model_sha256"][key], "Model provenance mismatch")
        verify_hash(PROJECT_ROOT / record["artifact"], record["sha256"])
    require(set(evaluation["identity"]["models"]) == set(config["evaluation"]["model_sha256"]),
            "Incomplete frozen model metadata")
    archive = paths["raw_data"] / "mnist.npz"
    require(settings["archive_sha256"] == MNIST_SHA256, "Official archive provenance mismatch")
    verify_hash(archive, MNIST_SHA256)
    with np.load(archive, allow_pickle=False) as data:
        images, labels = data["x_test"], data["y_test"]
    validate_split(images, labels, size, "test")
    np.testing.assert_array_equal(predictions["y_true"], labels)
    with np.load(split, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["test_indices"], predictions["sample_id"])

    h4, h3plus = extract_hard_examples(masks)
    require(len(h4) == settings["expected_all_four"] == overlap["h4_count"]
            and len(h3plus) == len(h4) + settings["expected_exactly_three"] == overlap["h3_plus_count"]
            and len(set(h3plus)) == len(h3plus) and set(h4) <= set(h3plus), "Unexpected hard-example counts")
    mapping = review_mapping(h3plus, labels, masks, config["random_seed"])
    mapping_path = review / "review_id_mapping.csv"
    mapping_bytes = mapping.to_csv(index=False, lineterminator="\n").encode()
    mapping_hash = hashlib.sha256(mapping_bytes).hexdigest()
    if mapping_path.exists():
        verify_hash(mapping_path, mapping_hash)
    if (review / "review_progress.json").exists():
        validate_state(read_json(review / "review_progress.json"), mapping["review_id"].tolist(), mapping_hash)
    write_bytes(mapping_path, mapping_bytes)
    for name, ids in (("all_four", h4), ("at_least_three", h3plus)):
        write_frame(paths["predictions"] / f"hard_examples_{name}.csv",
                    masks.loc[masks["sample_id"].isin(ids), ["sample_id", "models_wrong"]], lineterminator="\n")
    template = mapping[["review_id"]].assign(**{field: "" for field in STAGE_A_FIELDS})
    write_frame(review / "blind_review_template.csv", template, lineterminator="\n")
    image_hashes = {}
    for row in mapping.itertuples(index=False):
        pixels = images[row.sample_id]
        encoded = review_image_bytes(pixels)
        with Image.open(io.BytesIO(encoded)) as decoded:
            require(decoded.mode == "L", "Unexpected PNG color mode")
            np.testing.assert_array_equal(np.asarray(decoded), pixels)
        write_bytes(review / "blind_images" / f"{row.review_id}.png", encoded)
        image_hashes[row.review_id] = hashlib.sha256(encoded).hexdigest()
    for stage in ("a", "b"):
        write_bytes(review / f"review_stage_{stage}.html", review_page(stage).encode("utf-8"))
    write_bytes(review / "review_protocol.md", (PROJECT_ROOT / "docs" / "blind_review_protocol.md").read_bytes())
    metadata = {
        "prediction_sha256": frozen["prediction_sha256"], "archive_sha256": MNIST_SHA256,
        "error_overlap_metadata_sha256": settings["overlap_metadata_sha256"],
        "split_sha256": config["evaluation"]["split_sha256"],
        "model_sha256": config["evaluation"]["model_sha256"], "seed": config["random_seed"],
        "h4_count": len(h4), "exactly_three_count": len(h3plus) - len(h4), "h3_plus_count": len(h3plus),
        "mapping_sha256": mapping_hash, "image_sha256": image_hashes,
        "review_status_at_preparation": "awaiting human review",
    }
    write_json(review / "hard_example_metadata.json", metadata)
    return metadata


if __name__ == "__main__":
    print(json.dumps({key: value for key, value in prepare_review().items() if key.endswith("_count")}, indent=2))
