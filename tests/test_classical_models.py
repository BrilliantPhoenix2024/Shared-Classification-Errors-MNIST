"""Classical estimator and checkpoint tests using synthetic, training-side data."""

import json
from itertools import product

import joblib
import numpy as np
import pytest
from sklearn.metrics import f1_score

from src import classical_models as classical
from src import data_loader
from src.preprocessing import load_split_indices, make_split_indices


@pytest.fixture
def config():
    return data_loader.load_config()


@pytest.fixture
def samples():
    labels = np.repeat(np.arange(10), 8)
    features = np.eye(10, dtype=np.float32)[labels]
    return features, labels


@pytest.mark.parametrize(("name", "parameters"), [
    ("knn", {"n_neighbors": 3, "metric": "manhattan", "weights": "uniform"}),
    ("decision_tree", {"criterion": "entropy", "max_depth": 10}),
    ("svm", {"kernel": "rbf", "C": 1, "gamma": "scale"}),
])
def test_fit_validate_and_roundtrip(name, parameters, config, samples, tmp_path):
    features, labels = samples
    fit = np.arange(len(labels)) % 2 == 0
    model = classical.build_model(name, parameters, config)
    seconds = classical.fit_model(model, features[fit], labels[fit])
    validation = classical.evaluate_validation(model, features[~fit], labels[~fit])
    predictions = model.predict(features[~fit])
    assert predictions.shape == labels[~fit].shape
    assert set(predictions) <= set(range(10))
    assert validation["validation_macro_f1"] == f1_score(labels[~fit], predictions, average="macro")
    assert validation["validation_accuracy"] == 1
    assert seconds >= 0 and validation["validation_prediction_seconds"] >= 0
    if name == "decision_tree":
        assert model.random_state == config["random_seed"]
    path = tmp_path / "model.joblib"
    classical.save_model(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(features[~fit]), predictions)


def test_select_best_uses_macro_f1_accuracy_and_stable_tie_break():
    metadata = [
        (0.8, 0.99, "a", "completed"),
        (0.9, 0.85, "b", "completed"),
        (0.9, 0.87, "d", "completed"),
        (0.9, 0.87, "c", "completed"),
        (1.0, 1.0, "e", "failed"),
    ]
    rows = [
        dict(validation_macro_f1=f1, validation_accuracy=acc, parameters=params, status=status)
        for f1, acc, params, status in metadata
    ]
    assert classical.select_best(reversed(rows))["parameters"] == "c"


def test_macro_f1_weights_classes_equally():
    class FixedPredictor:
        def predict(self, features):
            return np.zeros(len(features), dtype=int)

    labels = np.r_[np.zeros(91, dtype=int), np.arange(1, 10)]
    result = classical.evaluate_validation(FixedPredictor(), np.zeros((100, 1)), labels)
    assert result["validation_accuracy"] == 0.91
    assert result["validation_macro_f1"] == pytest.approx((2 * 91 / 191) / 10)


def test_full_grid_and_nonredundant_gamma(config):
    candidates = list(classical.candidate_parameters(config))
    knn = [params for name, params in candidates if name == "knn"]
    tree = [params for name, params in candidates if name == "decision_tree"]
    svm = [params for name, params in candidates if name == "svm"]
    assert {(p["n_neighbors"], p["metric"], p["weights"]) for p in knn} == set(
        product((3, 5, 7), ("euclidean", "manhattan"), ("uniform",))
    )
    assert {(p["max_depth"], p["criterion"]) for p in tree} == set(
        product((10, 20, 30, None), ("gini", "entropy"))
    )
    assert [p for p in svm if p["kernel"] == "linear"] == [
        {"kernel": "linear", "C": value} for value in (0.1, 1, 10)
    ]
    assert {(p["C"], p["gamma"]) for p in svm if p["kernel"] == "rbf"} == set(
        product((0.1, 1, 10), ("scale", "auto"))
    )
    assert len(candidates) == 23


def test_training_loader_never_reads_test_arrays(config, tmp_path, monkeypatch):
    labels = np.tile(np.arange(10, dtype=np.uint8), 3)
    images = np.zeros((30, 28, 28), dtype=np.uint8)
    path = tmp_path / "training_only.npz"
    np.savez(path, x_train=images, y_train=labels)
    config["dataset"]["official_train_size"] = len(labels)
    monkeypatch.setattr(data_loader, "mnist_archive", lambda _: path)
    loaded_images, loaded_labels = data_loader.load_mnist_training(config)
    np.testing.assert_array_equal(loaded_images, images)
    np.testing.assert_array_equal(loaded_labels, labels)


def test_exact_phase02_indices_reused_and_tampering_rejected(config, tmp_path):
    config["dataset"].update(official_train_size=100, validation_size=20, official_test_size=10)
    config["paths"]["processed_data"] = str(tmp_path)
    labels = np.repeat(np.arange(10), 10)
    expected_train, expected_validation = make_split_indices(labels, config)
    train, validation, path = load_split_indices(labels, config)
    original = path.read_bytes()
    np.testing.assert_array_equal(train, expected_train)
    np.testing.assert_array_equal(validation, expected_validation)
    assert load_split_indices(labels, config)[2].read_bytes() == original
    np.savez(path, train_indices=train[::-1], validation_indices=validation, test_indices=np.arange(10))
    with pytest.raises(ValueError, match="Phase 02 split"):
        load_split_indices(labels, config)


def test_checkpoint_resumes_without_refitting(config, samples, tmp_path, monkeypatch):
    config["classical"]["grid"] = {"knn": [{"n_neighbors": [1, 3]}]}
    path = tmp_path / "checkpoint.csv"
    features, labels = samples
    args = (config, "id", path, features[::2], labels[::2], features[1::2], labels[1::2])
    rows = classical.tune_models(*args)
    assert len(rows) == 2

    def unexpected_fit(*args):
        pytest.fail("A completed configuration was fitted twice")

    monkeypatch.setattr(classical, "fit_model", unexpected_fit)
    resumed = classical.tune_models(*args)
    assert [json.loads(row["parameters"]) for row in resumed] == [{"n_neighbors": 1}, {"n_neighbors": 3}]
    with pytest.raises(ValueError, match="different experiment"):
        classical.read_checkpoint(path, "other")
