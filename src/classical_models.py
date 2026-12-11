"""Run resumable classical model tuning on the Phase 02 training-side split."""

import csv
import hashlib
import json
import platform
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.data_loader import DIGITS, MNIST_SHA256, PROJECT_ROOT, load_config, load_mnist_training
from src.preprocessing import classical_features, load_split_indices

FIELDS = (
    "run_id", "model", "parameters", "validation_accuracy", "validation_macro_f1",
    "training_seconds", "validation_prediction_seconds", "status", "error",
)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build_model(name, parameters, config):
    """Build the requested estimator with configured compute limits."""
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=config["random_seed"], **parameters)
    if name == "knn":
        return KNeighborsClassifier(algorithm="brute", n_jobs=config["classical"]["threads"], **parameters)
    if name == "svm":
        return SVC(cache_size=config["classical"]["svm_cache_mb"], **parameters)
    raise ValueError(f"Unknown classifier: {name}")


def candidate_parameters(config):
    for name, grid in config["classical"]["grid"].items():
        for parameters in ParameterGrid(grid):
            yield name, parameters


def fit_model(model, features, labels):
    start = perf_counter()
    model.fit(features, labels)
    return perf_counter() - start


def evaluate_validation(model, features, labels):
    start = perf_counter()
    predictions = model.predict(features)
    seconds = perf_counter() - start
    return {
        "validation_accuracy": float(accuracy_score(labels, predictions)),
        "validation_macro_f1": float(f1_score(labels, predictions, labels=DIGITS, average="macro", zero_division=0)),
        "validation_prediction_seconds": seconds,
    }


def select_best(rows):
    """Rank completed candidates by macro F1, accuracy, then canonical parameter JSON."""
    completed = [row for row in rows if row["status"] == "completed"]
    return min(completed, key=lambda row: (
        -float(row["validation_macro_f1"]), -float(row["validation_accuracy"]), row["parameters"],
    ))


@contextmanager
def atomic_target(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_target(path) as target:
        target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with atomic_target(path) as target:
        with target.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def save_model(model, path):
    with atomic_target(path) as target:
        joblib.dump(model, target, compress=3)


def read_checkpoint(path, run_id):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if any(row["run_id"] != run_id for row in rows):
        raise ValueError(f"{path} belongs to a different experiment; archive it before rerunning")
    return {(row["model"], row["parameters"]): row for row in rows}


def tune_models(config, run_id, checkpoint, train_x, train_y, validation_x, validation_y):
    rows = read_checkpoint(checkpoint, run_id)
    for name, parameters in candidate_parameters(config):
        encoded = canonical_json(parameters)
        key = (name, encoded)
        if key in rows and rows[key]["status"] == "completed":
            continue
        row = dict(run_id=run_id, model=name, parameters=encoded, status="failed", error="")
        print(f"Starting {name} {encoded}", flush=True)
        try:
            model = build_model(name, parameters, config)
            row["training_seconds"] = fit_model(model, train_x, train_y)
            row.update(evaluate_validation(model, validation_x, validation_y))
            row["status"] = "completed"
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            rows[key] = row
            write_csv(checkpoint, rows.values())
        print(
            f"Completed {name}: macro F1 {row['validation_macro_f1']:.6f}; "
            f"fit {row['training_seconds']:.2f}s, validation prediction {row['validation_prediction_seconds']:.2f}s",
            flush=True,
        )
        del model
    return list(rows.values())


def experiment_identity(config, split_hash):
    return {
        "stage": "Phase 03 validation and full training refit",
        "dataset": config["dataset"],
        "archive_sha256": MNIST_SHA256,
        "split_sha256": split_hash,
        "random_seed": config["random_seed"],
        "search": config["classical"],
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
    }


def refit_models(config, metadata, metadata_path, selected, images, labels):
    models_dir = PROJECT_ROOT / config["paths"]["models"]
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous["run_id"] == metadata["run_id"]:
            metadata["models"] = previous["models"]
    features = classical_features(images)
    for name, parameters in selected.items():
        path = models_dir / f"{name}.joblib"
        old = metadata["models"].get(name, {})
        if old.get("parameters") == parameters and path.is_file() and old.get("sha256") == sha256_file(path):
            continue
        print(f"Refitting {name} on all {len(labels):,} official training images", flush=True)
        model = build_model(name, parameters, config)
        seconds = fit_model(model, features, labels)
        save_model(model, path)
        metadata["models"][name] = {
            "parameters": parameters, "training_samples": int(len(labels)), "training_seconds": seconds,
            "feature_count": int(features.shape[1]), "classes": model.classes_.tolist(),
            "artifact": path.relative_to(PROJECT_ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "estimator": type(model).__name__,
        }
        write_json(metadata_path, metadata)
        print(f"Saved {name}: final fit {seconds:.2f}s", flush=True)
        del model


def run_experiment(config=None):
    """Use only the official training arrays for candidate evaluation and final fitting."""
    if config is None:
        config = load_config()
    images, labels = load_mnist_training(config)
    train, validation, split_path = load_split_indices(labels, config)
    identity = experiment_identity(config, sha256_file(split_path))
    run_id = hashlib.sha256(canonical_json(identity).encode()).hexdigest()
    metrics_dir = PROJECT_ROOT / config["paths"]["metrics"]
    checkpoint = metrics_dir / "hyperparameter_results.csv"
    with threadpool_limits(limits=config["classical"]["threads"]):
        expected_count = sum(1 for _ in candidate_parameters(config))
        cached = read_checkpoint(checkpoint, run_id)
        if sum(row["status"] == "completed" for row in cached.values()) == expected_count:
            rows = list(cached.values())
        else:
            rows = tune_models(
                config, run_id, checkpoint, classical_features(images[train]), labels[train],
                classical_features(images[validation]), labels[validation],
            )
        winners = [
            select_best(row for row in rows if row["model"] == name)
            for name in config["classical"]["grid"]
        ]
        selected = {row["model"]: json.loads(row["parameters"]) for row in winners}
        write_csv(metrics_dir / "classical_validation_results.csv", winners)
        write_json(metrics_dir / "best_classical_parameters.json", selected)
        refit_models(
            config, {**identity, "run_id": run_id, "models": {}},
            metrics_dir / "classical_model_metadata.json", selected, images, labels,
        )
    return metrics_dir


if __name__ == "__main__":
    run_experiment()
