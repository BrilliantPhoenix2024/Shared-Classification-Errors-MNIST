"""Verify and reproduce frozen numerical analyses from the private submission package."""

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.ambiguity_analysis import build_tables as ambiguity_tables
from src.classical_models import sha256_file
from src.data_loader import PROJECT_ROOT, load_config
from src.error_analysis import build_tables as overlap_tables, load_frozen_predictions
from src.evaluation import read_json, require, verify_hash, verify_saved_metrics
from src.hard_example_analysis import describe_review, join_annotations, verify_expected_responses
from src.hard_examples import review_mapping, validate_state


def verify_package(directory, config):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "MANIFEST.json")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
              if p.is_file() and p != directory / "MANIFEST.json"}
    require(actual == set(manifest["files"]), "Package has missing or unlisted files")
    for name, record in manifest["files"].items():
        path = directory / name
        verify_hash(path, record["sha256"])
        require(path.stat().st_size == record["bytes"], f"Wrong size: {name}")

    predictions = directory / "predictions"
    metrics = directory / "metrics"
    settings = config["error_overlap"]
    pred = load_frozen_predictions(predictions / "test_predictions.csv", settings["prediction_sha256"],
                                   config["dataset"]["official_test_size"], settings["expected_errors"])
    evaluation = read_json(metrics / "evaluation_metadata.json")
    require(evaluation["prediction_sha256"] == settings["prediction_sha256"], "Evaluation provenance mismatch")
    verify_saved_metrics(pred, metrics, evaluation["test_prediction_seconds"])

    def compare(path, table):
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False, check_names=False,
                                      atol=1e-12, rtol=0)

    overlap, _ = overlap_tables(pred)
    masks = overlap.pop("test_error_masks")
    compare(predictions / "test_error_masks.csv", masks)
    for name, frame in overlap.items():
        compare(metrics / f"{name}.csv", frame)

    annotation = directory / "annotations"
    export = annotation / "completed_annotations.json"
    verify_hash(export, config["hard_examples"]["completed_annotations_sha256"])
    state = read_json(export)
    ids = masks.loc[masks["models_wrong"] >= 3, "sample_id"].to_numpy()
    mapping = review_mapping(ids, pred["y_true"].to_numpy(), masks, config["random_seed"])
    compare(annotation / "review_id_to_sample_id.csv", mapping[["review_id", "sample_id"]])
    mapping_hash = sha256(mapping.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    validate_state(state, mapping["review_id"].tolist(), mapping_hash, completed=True)
    verify_expected_responses(state, len(mapping))
    reviewed = join_annotations(state, mapping, pred, masks)
    tables, summary = describe_review(reviewed)
    for name, table in tables.items():
        compare(metrics / f"{name}.csv", table)
    require(read_json(metrics / "human_review_summary.json") == {**summary, "prior_exposure": state["prior_exposure"]},
            "Human summary does not match the finalized export")

    names = ("ambiguity_ceiling_primary", "ambiguity_ceiling_sensitivity",
             "ambiguity_scenario_comparison", "dataset_hard_example_frequencies")
    for name, table in zip(names, ambiguity_tables(masks, reviewed), strict=True):
        compare(metrics / f"{name}.csv", table)
    return len(manifest["files"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, nargs="?", default=PROJECT_ROOT / "reports/reproducibility")
    args = parser.parse_args()
    count = verify_package(args.package, load_config())
    print(f"Verified {count} packaged files and reproduced held-out metrics, overlap, human-review and Phase 09 results.")


if __name__ == "__main__":
    main()
