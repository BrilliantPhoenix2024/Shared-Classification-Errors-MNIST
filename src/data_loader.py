"""Load and validate the official Keras MNIST archive in its original order."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SHAPE = (28, 28)
DIGITS = tuple(range(10))
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


@dataclass(frozen=True)
class MNIST:
    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray

    @property
    def test_indices(self) -> np.ndarray:
        """Indices into the unmodified official test split."""
        return np.arange(self.test_labels.size, dtype=np.int64)


def load_config() -> dict:
    """Read the repository's experiment configuration."""
    with (PROJECT_ROOT / "configs" / "config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def validate_split(images, labels, expected_size: int, name: str) -> None:
    """Check size, image storage type, and the complete digit label range."""
    if images.shape != (expected_size, *IMAGE_SHAPE) or images.dtype != np.uint8:
        raise ValueError(f"{name}: expected {expected_size} uint8 images of shape {IMAGE_SHAPE}")
    if labels.shape != (expected_size,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name}: expected {expected_size} integer labels")
    if not np.array_equal(np.unique(labels), DIGITS):
        raise ValueError(f"{name}: expected labels covering exactly digits 0 through 9")


def mnist_archive(config: dict) -> Path:
    """Verify the cached archive or fetch it with Keras."""
    settings = config["dataset"]
    if settings["name"] != "MNIST":
        raise ValueError("This loader requires the MNIST dataset")
    raw_dir = PROJECT_ROOT / config["paths"]["raw_data"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    cached = raw_dir / "mnist.npz"
    if cached.is_file():
        with cached.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == MNIST_SHA256:
                return cached

    from tensorflow.keras.utils import get_file

    return Path(get_file(
        fname="mnist.npz",
        origin=MNIST_URL,
        file_hash=MNIST_SHA256,
        hash_algorithm="sha256",
        cache_dir=str(raw_dir),
        cache_subdir="",
    ))


def load_mnist_training(config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Decode and validate only the official training arrays."""
    with np.load(mnist_archive(config), allow_pickle=False) as archive:
        images, labels = archive["x_train"], archive["y_train"]
    validate_split(images, labels, config["dataset"]["official_train_size"], "training")
    return images, labels


def load_mnist(config: dict) -> MNIST:
    """Load both official splits without changing their order."""
    settings = config["dataset"]
    with np.load(mnist_archive(config), allow_pickle=False) as archive:
        dataset = MNIST(archive["x_train"], archive["y_train"], archive["x_test"], archive["y_test"])
    validate_split(dataset.train_images, dataset.train_labels, settings["official_train_size"], "training")
    validate_split(dataset.test_images, dataset.test_labels, settings["official_test_size"], "test")
    return dataset
