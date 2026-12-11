"""Offline unit tests for the MNIST data contract and shared split."""

import numpy as np
import pytest

from src.data_loader import MNIST, load_config, validate_split
from src.preprocessing import classical_features, cnn_features, make_split_indices, save_split_indices


@pytest.fixture
def toy_data():
    config = load_config()
    config["dataset"].update(official_train_size=100, official_test_size=20, validation_size=20)
    digits = np.arange(10, dtype=np.uint8)[::-1]
    train_labels = np.repeat(digits, 10)
    test_labels = np.tile(digits, 2)
    train_images = np.zeros((100, 28, 28), dtype=np.uint8)
    test_images = np.zeros((20, 28, 28), dtype=np.uint8)
    test_images[:, 0, 0] = np.arange(20, dtype=np.uint8)
    return MNIST(train_images, train_labels, test_images, test_labels), config


def test_validate_dimensions_and_sizes(toy_data):
    data, config = toy_data
    sizes = config["dataset"]
    validate_split(data.train_images, data.train_labels, sizes["official_train_size"], "training")
    validate_split(data.test_images, data.test_labels, sizes["official_test_size"], "test")
    with pytest.raises(ValueError, match="uint8 images"):
        validate_split(data.train_images[:, :27], data.train_labels, 100, "training")
    with pytest.raises(ValueError, match="uint8 images"):
        validate_split(data.test_images, data.test_labels, 21, "test")


def test_reject_invalid_labels(toy_data):
    data, _ = toy_data
    labels = data.test_labels.copy()
    labels[0] = 10
    with pytest.raises(ValueError, match="digits 0 through 9"):
        validate_split(data.test_images, labels, 20, "test")
    with pytest.raises(ValueError, match="integer labels"):
        validate_split(data.test_images, data.test_labels.astype(np.float32), 20, "test")


@pytest.mark.parametrize(("transform", "shape"), [
    (classical_features, (2, 784)),
    (cnn_features, (2, 28, 28, 1)),
])
def test_preprocessing(transform, shape):
    images = np.zeros((2, 28, 28), dtype=np.uint8)
    images[1, 0, :2] = [128, 255]
    features = transform(images)
    assert features.shape == shape
    assert features.dtype == np.float32
    assert features.min() == 0 and features.max() == 1
    np.testing.assert_array_equal(features.reshape(2, 28, 28), images / np.float32(255))
    assert images[1, 0, 1] == 255


def test_stratified_split_reproducibility_and_coverage(toy_data):
    data, config = toy_data
    train, validation = make_split_indices(data.train_labels, config)
    repeated_train, repeated_validation = make_split_indices(data.train_labels, config)
    np.testing.assert_array_equal(train, repeated_train)
    np.testing.assert_array_equal(validation, repeated_validation)
    assert np.intersect1d(train, validation).size == 0
    np.testing.assert_array_equal(np.sort(np.r_[train, validation]), np.arange(100))
    np.testing.assert_array_equal(np.bincount(data.train_labels[train]), np.full(10, 8))
    np.testing.assert_array_equal(np.bincount(data.train_labels[validation]), np.full(10, 2))


def test_save_indices_preserves_test_order_and_labels(toy_data, tmp_path):
    data, config = toy_data
    config["paths"]["processed_data"] = str(tmp_path)
    train, validation = make_split_indices(data.train_labels, config)
    original_test_labels = data.test_labels.copy()
    path = save_split_indices(data, config)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["train_indices"], train)
        np.testing.assert_array_equal(saved["validation_indices"], validation)
        np.testing.assert_array_equal(saved["test_indices"], np.arange(20))
        ordered_images = data.test_images[saved["test_indices"]]
        np.testing.assert_array_equal(ordered_images[:, 0, 0], np.arange(20))
    np.testing.assert_array_equal(data.test_labels, original_test_labels)
