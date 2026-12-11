"""Exercise the CNN training-side workflow on small synthetic data."""

import numpy as np
import pytest
import tensorflow as tf

from src import cnn_model as cnn
from src import data_loader
from src.preprocessing import load_split_indices, make_split_indices


def test_architecture_compilation_and_probabilities():
    model = cnn.build_cnn(0.001)
    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 10)
    assert model.count_params() == 44_426
    assert isinstance(model.optimizer, tf.keras.optimizers.Adam)
    assert model.loss == "sparse_categorical_crossentropy"
    assert model.optimizer.learning_rate.numpy() == pytest.approx(0.001)
    assert [row["shape"][1:] for row in cnn.describe_architecture(model)] == [
        [24, 24, 6], [12, 12, 6], [8, 8, 16], [4, 4, 16], [256], [120], [84], [10],
    ]
    for layer, filters in zip((model.layers[0], model.layers[2]), (6, 16)):
        assert layer.filters == filters and layer.kernel_size == (5, 5)
        assert layer.padding == "valid" and layer.activation.__name__ == "relu"
    for layer in (model.layers[1], model.layers[3]):
        assert isinstance(layer, tf.keras.layers.AveragePooling2D)
        assert layer.pool_size == (2, 2)
    assert [layer.activation.__name__ for layer in model.layers[-3:]] == ["relu", "relu", "softmax"]
    probabilities = model(np.zeros((2, 28, 28, 1), dtype=np.float32), training=False).numpy()
    assert probabilities.shape == (2, 10)
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_tuning_grid_and_selection():
    config = data_loader.load_config()["cnn"]
    assert set(cnn.candidates(config)) == {(0.0005, 64), (0.0005, 128), (0.001, 64), (0.001, 128)}
    assert len(cnn.candidates(config)) == 4
    assert config["max_epochs"] == 20 and config["patience"] == 3
    rows = [
        dict(epoch=epoch, validation_macro_f1=f1, validation_accuracy=acc, learning_rate=lr, batch_size=batch)
        for epoch, f1, acc, lr, batch in [
            (3, 0.8, 0.99, 0.0005, 64),
            (2, 0.9, 0.90, 0.001, 64),
            (4, 0.9, 0.89, 0.0005, 128),
            (5, 0.9, 0.90, 0.0005, 128),
            (6, 0.9, 0.90, 0.0005, 64),
        ]
    ]
    assert min(rows, key=cnn.epoch_rank) == rows[1]
    assert cnn.select_candidate(reversed(rows)) == rows[-1]


def test_macro_f1_equal_class_weight():
    labels = np.r_[np.zeros(91, dtype=int), np.arange(1, 10)]
    scores = cnn.validation_scores(labels, np.zeros(100, dtype=int))
    assert scores["validation_accuracy"] == 0.91
    assert scores["validation_macro_f1"] == pytest.approx(2 * 91 / 191 / 10)


def test_candidate_training_checkpoint_restore_and_resume(tmp_path, monkeypatch):
    settings = {**data_loader.load_config()["cnn"], "max_epochs": 1}
    rng = np.random.default_rng(42)
    x = rng.random((20, 28, 28, 1), dtype=np.float32)
    y = np.tile(np.arange(10, dtype=np.uint8), 2)
    data = x, y, x[:10], y[:10]
    result = cnn.run_candidate(settings, 42, 0.0005, 10, data, tmp_path)
    assert result["status"] == "completed" and result["best_epoch"] == result["epochs_completed"] == 1
    assert result["training_seconds"] > 0 and result["validation_prediction_seconds"] > 0
    assert np.isfinite(result["history"][0]["training_loss"])
    restored = cnn.verify_cnn(tmp_path / "best.keras")
    assert restored.optimizer.iterations.numpy() == 2

    def unexpected_fit(*args):
        pytest.fail("Completed candidate should not be retrained")

    monkeypatch.setattr(cnn, "fit_epoch", unexpected_fit)
    assert cnn.run_candidate(settings, 42, 0.0005, 10, None, tmp_path) == result


def test_training_only_loader_and_shared_split(tmp_path, monkeypatch):
    config = data_loader.load_config()
    config["dataset"].update(official_train_size=100, validation_size=20, official_test_size=10)
    config["paths"]["processed_data"] = str(tmp_path)
    labels = np.repeat(np.arange(10, dtype=np.uint8), 10)
    images = np.zeros((100, 28, 28), dtype=np.uint8)
    archive = tmp_path / "training_only.npz"
    np.savez(archive, x_train=images, y_train=labels)
    monkeypatch.setattr(data_loader, "mnist_archive", lambda _: archive)
    x, y = cnn.load_mnist_training(config)
    train, validation, split = load_split_indices(y, config)
    expected_train, expected_validation = make_split_indices(labels, config)
    np.testing.assert_array_equal(train, expected_train)
    np.testing.assert_array_equal(validation, expected_validation)
    before = split.read_bytes()
    assert load_split_indices(y, config)[2].read_bytes() == before
    assert cnn.cnn_features(x[validation]).shape == (20, 28, 28, 1)
