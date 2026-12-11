"""Build shared split indices and input arrays for MNIST classifiers."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.model_selection import train_test_split

from src.data_loader import IMAGE_SHAPE, MNIST, PROJECT_ROOT


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Scale raw uint8 MNIST pixels to float32 in [0, 1]."""
    if images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE or images.dtype != np.uint8:
        raise ValueError(f"Expected a batch of uint8 images of shape {IMAGE_SHAPE}")
    return images.astype(np.float32) / np.float32(255)


def classical_features(images: np.ndarray) -> np.ndarray:
    """Return one row of 784 normalized features per raw image."""
    return normalize_images(images).reshape(len(images), IMAGE_SHAPE[0] * IMAGE_SHAPE[1])


def cnn_features(images: np.ndarray) -> np.ndarray:
    """Return normalized raw images in channels-last format."""
    return normalize_images(images)[..., np.newaxis]


def make_split_indices(train_labels: np.ndarray, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Partition official training positions, stratified by their labels."""
    settings = config["dataset"]
    n_train = settings["official_train_size"]
    n_validation = settings["validation_size"]
    if train_labels.shape != (n_train,) or not np.issubdtype(train_labels.dtype, np.integer):
        raise ValueError("Expected the complete official training label vector")

    indices = np.arange(n_train, dtype=np.int64)
    train, validation = train_test_split(
        indices,
        test_size=n_validation,
        random_state=config["random_seed"],
        stratify=train_labels,
    )
    if (
        train.size != n_train - n_validation
        or validation.size != n_validation
        or not np.array_equal(np.sort(np.concatenate((train, validation))), indices)
    ):
        raise RuntimeError("Training and validation indices must partition the official training split")
    return train, validation


def save_split_indices(dataset: MNIST, config: dict) -> Path:
    """Save original positions, including unshuffled official test positions."""
    train, validation = make_split_indices(dataset.train_labels, config)
    output = PROJECT_ROOT / config["paths"]["processed_data"] / "split_indices.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez_compressed(
            temporary, train_indices=train, validation_indices=validation, test_indices=dataset.test_indices
        )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
