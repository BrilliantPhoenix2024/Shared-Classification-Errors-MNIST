"""Exercise held-out inference, reporting, and integrity checks on synthetic inputs."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src import evaluation as ev


@pytest.fixture
def aligned():
    labels = np.array([0, 0, 1, 2])
    predictions = {
        "knn": np.array([0, 1, 1, 2]),
        "tree": np.array([0, 0, 1, 1]),
        "svm": labels.copy(),
        "cnn": np.array([2, 0, 1, 2]),
    }
    return ev.aligned_predictions(np.arange(len(labels)), labels, predictions), labels


def test_model_loading_and_predict_interface(tmp_path, monkeypatch):
    x = np.zeros((4, 784), dtype=np.float32)
    y = np.arange(10).repeat(2)
    settings = {"criterion": "entropy", "max_depth": 20}
    model = DecisionTreeClassifier(**settings).fit(np.eye(20, 784, dtype=np.float32), y)
    path = tmp_path / "decision_tree.joblib"
    joblib.dump(model, path)
    monkeypatch.setattr(ev, "PROJECT_ROOT", tmp_path)
    record = dict(artifact=path.name, sha256=ev.sha256_file(path), parameters=settings, training_samples=len(y))
    restored = ev.load_verified_model("tree", record)
    outputs, seconds = ev.timed_predict(restored.predict, x)
    assert outputs.shape == (len(x),) and set(outputs) <= set(range(10))
    assert seconds >= 0
    with pytest.raises(ValueError, match="hyperparameters"):
        ev.load_verified_model("tree", {**record, "parameters": {"max_depth": 1}})
    with pytest.raises(ValueError, match="fitted sample"):
        ev.load_verified_model("tree", {**record, "training_samples": 21})


def test_timed_prediction_rejects_invalid_outputs():
    x = np.zeros((2, 784), dtype=np.float32)
    for result in (np.array([[0], [1]]), np.array([0, 10]), np.array([0.0, 1.0])):
        with pytest.raises(ValueError, match="model predictions"):
            ev.timed_predict(lambda _: result, x)


def test_metrics_counts_and_normalization(aligned):
    frame, labels = aligned
    metrics, per_class, raw, normalized = ev.evaluation_metrics(labels, frame["knn"].to_numpy(), 2.0)
    assert metrics == pytest.approx(dict(
        test_samples=4, test_accuracy=0.75, test_macro_f1=(2 / 3 + 2 / 3 + 1) / 10,
        test_error_rate=0.25, test_correct=3, test_errors=1, test_prediction_seconds=2.0,
        mean_prediction_seconds_per_image=0.5,
    ))
    assert raw.shape == (10, 10) and raw.sum() == 4
    np.testing.assert_array_equal(raw[0, :3], [1, 1, 0])
    np.testing.assert_array_equal(normalized[0, :3], [0.5, 0.5, 0])
    np.testing.assert_array_equal(normalized.sum(axis=1), [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert tuple(per_class) == tuple(map(str, range(10)))
    assert per_class["0"]["support"] == 2 and per_class["9"]["support"] == 0


@pytest.mark.parametrize("problem", ["columns", "order", "duplicate", "missing", "label", "range", "float"])
def test_prediction_schema_rejects_misalignment(aligned, problem):
    frame, labels = aligned
    if problem == "columns":
        frame = frame.drop(columns="cnn")
    elif problem == "order":
        frame = frame.iloc[::-1]
    elif problem == "duplicate":
        frame.loc[2, "sample_id"] = 1
    elif problem == "missing":
        frame.loc[0, "cnn"] = np.nan
    elif problem == "label":
        frame.loc[0, "y_true"] = 1
    elif problem == "range":
        frame.loc[0, "knn"] = 10
    else:
        frame["knn"] = frame["knn"].astype(float)
    with pytest.raises(ValueError):
        ev.validate_predictions(frame, labels)


def test_csv_roundtrip_and_independent_report_verification(aligned, tmp_path):
    frame, labels = aligned
    out = tmp_path / "predictions"
    path = out / "test_predictions.csv"
    ev.write_frame(path, frame, lineterminator="\n")
    saved = pd.read_csv(path)
    assert tuple(saved.columns) == ev.PREDICTION_COLUMNS
    ev.validate_predictions(saved, labels)
    times = dict.fromkeys(ev.MODELS, 0.02)
    metrics = tmp_path / "metrics"
    ev.write_evaluation(frame, times, metrics, out)
    ev.verify_saved_metrics(saved, metrics, times)
    assert pd.read_csv(out / "knn_errors.csv").to_dict(orient="records") == [
        dict(sample_id=1, y_true=0, y_pred=1),
    ]
    table = pd.read_csv(metrics / "model_comparison.csv")
    table.loc[0, "test_errors"] = 0
    ev.write_frame(metrics / "model_comparison.csv", table)
    with pytest.raises(AssertionError):
        ev.verify_saved_metrics(saved, metrics, times)


def test_frozen_hash_and_metadata_fail_for_changed_bytes(tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text("sample_id\n0\n")
    metadata = tmp_path / "evaluation_metadata.json"
    metadata.write_text(json.dumps({"prediction_sha256": ev.sha256_file(path)}))
    checksum = ev.read_json(metadata)["prediction_sha256"]
    ev.verify_hash(path, checksum)
    path.write_text("sample_id\n1\n")
    with pytest.raises(ValueError, match="mismatched artifact"):
        ev.verify_hash(path, checksum)
    with pytest.raises(ValueError, match="Missing"):
        ev.verify_hash(tmp_path / "missing", checksum)
