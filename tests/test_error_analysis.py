"""Exercise overlap and frozen-input contracts on synthetic predictions."""

import numpy as np
import pandas as pd
import pytest

from src import error_analysis as ea


def predictions(codes):
    rows = []
    for sample, code in enumerate(codes):
        true = sample % 10
        rows.append({"sample_id": sample, "y_true": true, **{
            key: (true + bool(code & (1 << bit))) % 10 for bit, key in enumerate(ea.KEYS)
        }})
    return pd.DataFrame(rows)


def test_masks_and_sets_preserve_original_ids():
    source = predictions([0, 3, 10, 15, 5])
    source.index = [2, 4, 6, 8, 10]
    masks = ea.error_masks(source)
    assert masks["sample_id"].tolist() == [0, 1, 2, 3, 4]
    assert all(masks[key].dtype == bool for key in ea.KEYS)
    assert masks["models_wrong"].tolist() == [0, 2, 2, 4, 2]
    assert ea.error_sets(masks) == {"knn": {1, 3, 4}, "tree": {1, 2, 3}, "svm": {3, 4}, "cnn": {2, 3}}


def test_jaccard_directionality_and_pairwise_only_counts():
    left, right = {1, 2, 3}, {2, 4}
    assert ea.intersection_union(left, right) == ({2}, {1, 2, 3, 4})
    assert ea.jaccard(left, right) == ea.jaccard(right, left) == 0.25
    assert ea.jaccard(set(), set()) == 1
    assert ea.jaccard(set(), left) == 0
    pairs, matrix = ea.pairwise_overlaps(dict(knn=left, tree=right, svm={1}, cnn=set()))
    knn_tree = pairs.iloc[0]
    assert (knn_tree["a_only"], knn_tree["b_only"]) == (2, 1)
    assert (knn_tree["fraction_a_also_b"], knn_tree["fraction_b_also_a"]) == (1 / 3, 1 / 2)
    assert np.isnan(pairs.loc[pairs["model_b"] == "cnn", "fraction_b_also_a"]).all()
    pd.testing.assert_frame_equal(matrix, matrix.T)
    assert set(np.diag(matrix)) == {1}
    unique = ea.unique_shared(dict(knn=left, tree=right, svm={1}, cnn=set())).set_index("model")
    assert tuple(unique.loc["knn", ["unique_errors", "shared_errors"]]) == (1, 2)
    assert np.isnan(unique.loc["cnn", "percent_shared"])


def test_all_patterns_counts_and_saved_roundtrip(tmp_path):
    source = predictions([*range(16), 0, 1, 1, 15])
    tables, checks = ea.build_tables(source)
    patterns = tables["exact_error_patterns"]
    assert patterns["pattern_id"].tolist() == list(range(16))
    assert patterns["images"].tolist() == [2, 3, *([1] * 13), 2]
    assert patterns.iloc[0]["failed"] == patterns.iloc[15]["succeeded"] == "none"
    assert patterns.iloc[5]["failed"] == "knn+svm" and patterns.iloc[5]["succeeded"] == "tree+cnn"
    frequency = tables["error_frequency"]
    assert frequency["images"].tolist() == [2, 6, 6, 4, 2]
    assert frequency["images"].sum() == 20
    assert frequency["images"] @ frequency["models_wrong"] == 38
    assert all(checks.values())
    paths = {"metrics": tmp_path / "metrics", "predictions": tmp_path / "predictions"}
    outputs = ea.save_tables(paths, tables)
    saved = pd.read_csv(outputs["test_error_masks.csv"])
    assert saved["sample_id"].tolist() == source["sample_id"].tolist()
    pd.testing.assert_frame_equal(saved, tables["test_error_masks"])
    pd.testing.assert_frame_equal(pd.read_csv(outputs["exact_error_patterns.csv"]), patterns)


def test_zero_errors_includes_all_empty_patterns(tmp_path):
    tables, checks = ea.build_tables(predictions([0, 0]))
    assert all(checks.values())
    assert tables["error_frequency"]["images"].tolist() == [2, 0, 0, 0, 0]
    assert tables["exact_error_patterns"]["images"].tolist() == [2] + [0] * 15
    assert (tables["pairwise_error_overlap"]["jaccard"] == 1).all()
    ea.save_tables({"metrics": tmp_path, "predictions": tmp_path}, tables)


@pytest.mark.parametrize("problem", ["order", "missing", "digit", "column", "duplicate"])
def test_invalid_frozen_input_rejected_even_with_matching_hash(tmp_path, problem):
    source = predictions([0, 1, 2])
    if problem == "order":
        source = source.iloc[::-1]
    elif problem == "missing":
        source.loc[1, "knn"] = np.nan
    elif problem == "digit":
        source.loc[1, "cnn"] = -1
    elif problem == "column":
        source = source.drop(columns="cnn")
    else:
        source.loc[1, "sample_id"] = 0
    path = tmp_path / "pred.csv"
    source.to_csv(path, index=False)
    with pytest.raises(ValueError):
        ea.load_frozen_predictions(path, ea.sha256_file(path), 3, dict(knn=1, tree=1, svm=0, cnn=0))


def test_frozen_hash_and_expected_counts(tmp_path):
    path = tmp_path / "pred.csv"
    predictions([0, 1, 2]).to_csv(path, index=False)
    h = ea.sha256_file(path)
    expected = dict(knn=1, tree=1, svm=0, cnn=0)
    assert len(ea.load_frozen_predictions(path, h, 3, expected)) == 3
    with pytest.raises(ValueError, match="error counts"):
        ea.load_frozen_predictions(path, h, 3, {**expected, "knn": 2})
    with pytest.raises(ValueError, match="shape"):
        ea.load_frozen_predictions(path, h, 4, expected)
    with path.open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="mismatched artifact"):
        ea.load_frozen_predictions(path, h, 3, expected)


def test_analysis_metadata_keeps_csv_and_png_with_shared_stem(tmp_path, monkeypatch):
    monkeypatch.setattr(ea, "PROJECT_ROOT", tmp_path)
    source = tmp_path / "test_predictions.csv"
    predictions([0, 1, 2, 15]).to_csv(source, index=False)
    checksum = ea.sha256_file(source)
    ea.run_analysis({
        "paths": {"predictions": ".", "metrics": "tables", "figures": "figures"},
        "dataset": {"official_test_size": 4},
        "error_overlap": {"prediction_sha256": checksum,
                          "expected_errors": dict(knn=2, tree=2, svm=1, cnn=1)},
    })
    metadata = pd.read_json(tmp_path / "tables/error_overlap_metadata.json", typ="series")
    outputs = metadata["outputs"]
    assert len(outputs) == 11
    for name in ("unique_shared_errors.csv", "unique_shared_errors.png"):
        assert outputs[name]["sha256"] == ea.sha256_file(tmp_path / outputs[name]["path"])
    assert ea.sha256_file(source) == checksum
