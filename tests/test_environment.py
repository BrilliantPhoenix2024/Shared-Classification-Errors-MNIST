"""Smoke tests for project configuration and the installed research stack."""

from importlib import import_module
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_mnist_configuration():
    config = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    assert config["random_seed"] == 42
    dataset = config["dataset"]
    assert dataset["name"] == "MNIST"
    assert dataset["official_train_size"] == 60_000
    assert dataset["official_test_size"] == 10_000
    assert dataset["validation_size"] == 10_000


def test_project_directories():
    config = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    assert config["paths"] == {
        "raw_data": "data/raw",
        "processed_data": "data/processed",
        "models": "models",
        "metrics": "results/metrics",
        "predictions": "results/predictions",
        "figures": "results/figures",
        "annotations": "results/annotations",
        "reports": "reports",
    }
    for directory in (*config["paths"].values(), "notebooks", "src", "tests", "references"):
        assert (ROOT / directory).is_dir(), directory


@pytest.mark.parametrize(
    "module",
    [
        "src",
        "numpy",
        "pandas",
        "sklearn",
        "tensorflow.keras",
        "matplotlib",
        "seaborn",
        "joblib",
        "jupyter_core",
    ],
)
def test_required_import(module):
    assert import_module(module) is not None
