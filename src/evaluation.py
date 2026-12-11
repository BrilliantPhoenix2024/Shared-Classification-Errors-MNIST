"""Evaluate and verify four frozen classifiers on the official held-out split."""

import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from src.classical_models import atomic_target, sha256_file, write_json
from src.data_loader import DIGITS, MNIST_SHA256, PROJECT_ROOT, load_config, load_mnist
from src.preprocessing import classical_features, cnn_features, load_split_indices

MODELS = {
    "knn": ("knn", "KNN", KNeighborsClassifier),
    "tree": ("decision_tree", "Decision Tree", DecisionTreeClassifier),
    "svm": ("svm", "SVM", SVC),
    "cnn": ("small_cnn", "CNN", None),
}
PREDICTION_COLUMNS = ("sample_id", "y_true", *MODELS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hash(path, expected):
    require(path.is_file() and sha256_file(path) == expected, f"Missing or mismatched artifact: {path}")


def verify_model_metadata(config, metrics_dir, models_dir, split_hash):
    """Check all declared artifacts and their training provenance before inference."""
    classical = read_json(metrics_dir / "classical_model_metadata.json")
    cnn = read_json(metrics_dir / "cnn_model_metadata.json")
    classical_best = read_json(metrics_dir / "best_classical_parameters.json")
    cnn_best = read_json(metrics_dir / "best_cnn_parameters.json")
    pinned = config["evaluation"]["model_sha256"]
    require(split_hash == config["evaluation"]["split_sha256"], "Phase 02 split hash changed")
    require(classical["archive_sha256"] == cnn["identity"]["dataset_sha256"] == MNIST_SHA256,
            "Dataset identity mismatch in trained model metadata")
    for identity in (classical, cnn["identity"]):
        require(identity["split_sha256"] == split_hash and identity["dataset"] == config["dataset"]
                and identity["random_seed"] == config["random_seed"], "Model training provenance mismatch")
    for versions in (classical["versions"], cnn["identity"]["dependencies"]):
        for package, recorded in versions.items():
            require(version(package) == recorded, f"Installed {package} differs from training metadata")
    require(classical["python"] == cnn["identity"]["python"] == platform.python_version(),
            "Python version differs from model training metadata")

    records = {}
    for key, (stem, name, estimator) in MODELS.items():
        record = cnn if key == "cnn" else classical["models"][stem]
        parameters = cnn_best if key == "cnn" else classical_best[stem]
        require(parameters == record["selected" if key == "cnn" else "parameters"],
                f"{name} selected hyperparameters mismatch")
        if key == "cnn":
            validation = record["selection_validation"]
            require(parameters == {"learning_rate": validation["learning_rate"],
                                   "batch_size": validation["batch_size"], "epochs": validation["best_epoch"]},
                    "CNN selected epoch or parameters disagree with validation metadata")
            require(record["class_labels"] == list(DIGITS), "CNN class ordering mismatch")
        else:
            require(record["estimator"] == estimator.__name__ and record["feature_count"] == 784
                    and record["classes"] == list(DIGITS), f"{name} classifier metadata mismatch")
        path = models_dir / f"{stem}{'.keras' if key == 'cnn' else '.joblib'}"
        require(PROJECT_ROOT / record["artifact"] == path and record["sha256"] == pinned[key],
                f"{name} artifact path or recorded hash mismatch")
        verify_hash(path, pinned[key])
        require(path.stat().st_size == record["bytes"]
                and record["training_samples"] == config["dataset"]["official_train_size"],
                f"{name} training size or artifact length mismatch")
        records[key] = {"artifact": record["artifact"], "sha256": pinned[key], "bytes": record["bytes"],
                        "training_samples": record["training_samples"], "parameters": parameters}
        if key == "cnn":
            records[key]["architecture"] = record["architecture"]
    return records


def load_verified_model(key, record):
    """Load a frozen model and verify its saved configuration and fit size."""
    path = PROJECT_ROOT / record["artifact"]
    verify_hash(path, record["sha256"])
    parameters = record["parameters"]
    if key == "cnn":
        from src.cnn_model import describe_architecture, verify_cnn

        model = verify_cnn(path)
        require(describe_architecture(model) == record["architecture"], "CNN architecture differs from metadata")
        steps = math.ceil(record["training_samples"] / parameters["batch_size"]) * parameters["epochs"]
        require(int(model.optimizer.iterations.numpy()) == steps
                and math.isclose(float(model.optimizer.learning_rate.numpy()), parameters["learning_rate"],
                                 rel_tol=1e-6), "CNN training duration or learning rate mismatch")
        return model

    model = joblib.load(path)
    require(isinstance(model, MODELS[key][2]) and model.n_features_in_ == 784
            and np.array_equal(model.classes_, DIGITS), f"Invalid saved {key} estimator")
    require(all(model.get_params()[p] == value for p, value in parameters.items()),
            f"{key} saved hyperparameters do not agree with metadata")
    fitted_samples = {
        "knn": lambda: model.n_samples_fit_,
        "tree": lambda: model.tree_.n_node_samples[0],
        "svm": lambda: model.shape_fit_[0],
    }[key]()
    require(fitted_samples == record["training_samples"], f"{key} fitted sample count mismatch")
    return model


def validate_labels(values, size, name):
    require(values.shape == (size,) and np.issubdtype(values.dtype, np.integer)
            and np.isin(values, DIGITS).all(), f"Invalid shape, dtype, or label in {name}")


def aligned_predictions(indices, labels, predictions):
    require(tuple(predictions) == tuple(MODELS), "Missing or unexpected model columns")
    frame = pd.DataFrame(dict(sample_id=indices, y_true=labels, **predictions))
    validate_predictions(frame, labels)
    return frame


def validate_predictions(frame, labels):
    size = len(labels)
    require(tuple(frame.columns) == PREDICTION_COLUMNS and len(frame) == size and not frame.isna().any().any(),
            "Prediction CSV schema, row count, or completeness check failed")
    ids = frame["sample_id"].to_numpy()
    require(np.issubdtype(ids.dtype, np.integer) and np.array_equal(ids, np.arange(size)),
            "Sample IDs must be unique integers in original official test order")
    for column in PREDICTION_COLUMNS[1:]:
        validate_labels(frame[column].to_numpy(), size, column)
    require(np.array_equal(frame["y_true"].to_numpy(), labels), "Original test labels or ordering changed")


def timed_predict(predict, features):
    start = perf_counter()
    labels = np.asarray(predict(features))
    elapsed = perf_counter() - start
    validate_labels(labels, len(features), "model predictions")
    return labels, elapsed


def run_inference(records, images, config):
    from src.cnn_model import configure_runtime, validation_predictor
    import tensorflow as tf

    settings = config["evaluation"]
    devices = configure_runtime(config["cnn"])
    with tf.device("/CPU:0"):
        cnn = load_verified_model("cnn", records["cnn"])
    predictions, timings = {}, {}
    flat = classical_features(images)
    with threadpool_limits(limits=settings["classical_threads"]):
        for key in ("knn", "tree", "svm"):
            model = load_verified_model(key, records[key])
            predictions[key], timings[key] = timed_predict(model.predict, flat)
            print(f"{key}: {timings[key]:.2f}s for {len(images):,} test images", flush=True)
            del model
    del flat
    with tf.device("/CPU:0"):
        predict = validation_predictor(cnn, settings["cnn_batch_size"])
        predictions["cnn"], timings["cnn"] = timed_predict(predict, cnn_features(images))
    print(f"cnn: {timings['cnn']:.2f}s for {len(images):,} test images", flush=True)
    return predictions, timings, devices


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def evaluation_metrics(labels, predictions, elapsed):
    raw = confusion_matrix(labels, predictions, labels=DIGITS)
    correct = int(np.trace(raw))
    size = len(labels)
    summary = {
        "test_samples": size, "test_accuracy": float(accuracy_score(labels, predictions)),
        "test_macro_f1": float(f1_score(labels, predictions, labels=DIGITS, average="macro", zero_division=0)),
        "test_error_rate": (size - correct) / size, "test_correct": correct, "test_errors": size - correct,
        "test_prediction_seconds": elapsed, "mean_prediction_seconds_per_image": elapsed / size,
    }
    per_class = classification_report(
        labels, predictions, labels=DIGITS, target_names=list(map(str, DIGITS)),
        output_dict=True, zero_division=0,
    )
    return summary, {str(digit): per_class[str(digit)] for digit in DIGITS}, raw, divide(raw, raw.sum(1, keepdims=True))


def write_frame(path, frame, **options):
    with atomic_target(path) as target:
        frame.to_csv(target, index=False, **options)


def csv_matrix(path):
    frame = pd.read_csv(path)
    require(tuple(frame.columns) == ("true_digit", *map(str, DIGITS))
            and np.array_equal(frame["true_digit"], DIGITS), f"Invalid class ordering in {path}")
    return frame.iloc[:, 1:].to_numpy()


def verify_saved_metrics(predictions, metrics_dir, timings):
    """Independently recalculate statistics from the reloaded prediction CSV using NumPy."""
    table = pd.read_csv(metrics_dir / "model_comparison.csv")
    require(tuple(table["model"]) == tuple(MODELS), "Unexpected comparison model order")
    reports = read_json(metrics_dir / "classification_reports.json")
    labels = predictions["y_true"].to_numpy()
    size = len(labels)
    for key, recorded in zip(MODELS, table.to_dict(orient="records")):
        guessed = predictions[key].to_numpy()
        raw = np.bincount(10 * labels.astype(np.int64) + guessed, minlength=100).reshape(10, 10)
        require(int(raw.sum()) == size, f"{key} confusion total mismatch")
        tp = np.diag(raw)
        support, assigned = raw.sum(axis=1), raw.sum(axis=0)
        precision, recall = divide(tp, assigned), divide(tp, support)
        f1 = divide(2 * tp, support + assigned)
        correct = int(np.count_nonzero(labels == guessed))
        expected = {
            "test_samples": size, "test_accuracy": correct / size, "test_macro_f1": f1.mean(),
            "test_error_rate": (size - correct) / size, "test_correct": correct, "test_errors": size - correct,
            "test_prediction_seconds": timings[key], "mean_prediction_seconds_per_image": timings[key] / size,
        }
        np.testing.assert_allclose([recorded[k] for k in expected], list(expected.values()), rtol=0, atol=1e-12)
        for digit, wanted in enumerate(zip(precision, recall, f1, support)):
            actual = reports[key][str(digit)]
            np.testing.assert_allclose([actual[k] for k in ("precision", "recall", "f1-score", "support")],
                                       wanted, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(csv_matrix(metrics_dir / f"{key}_confusion_raw.csv"), raw)
        np.testing.assert_allclose(csv_matrix(metrics_dir / f"{key}_confusion_normalized.csv"),
                                   divide(raw, support[:, None]), rtol=0, atol=1e-12)


def write_evaluation(frame, timings, metrics_dir, predictions_dir):
    labels = frame["y_true"].to_numpy()
    rows, reports, matrices = [], {}, {}
    for key in MODELS:
        predicted = frame[key].to_numpy()
        summary, reports[key], raw, matrices[key] = evaluation_metrics(labels, predicted, timings[key])
        rows.append({"model": key, **summary})
        for kind, matrix in (("raw", raw), ("normalized", matrices[key])):
            matrix_frame = pd.DataFrame(matrix, columns=map(str, DIGITS))
            matrix_frame.insert(0, "true_digit", DIGITS)
            write_frame(metrics_dir / f"{key}_confusion_{kind}.csv", matrix_frame)
        write_frame(predictions_dir / f"{key}_errors.csv",
                    frame.loc[labels != predicted, ["sample_id", "y_true", key]].rename(columns={key: "y_pred"}))
    table = pd.DataFrame(rows)
    write_frame(metrics_dir / "model_comparison.csv", table)
    write_json(metrics_dir / "classification_reports.json", reports)
    return table, matrices


def write_figures(table, matrices, frame, images, figures_dir, config):
    import matplotlib.pyplot as plt
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
    galleries = figures_dir / "evaluation_galleries"
    galleries.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    names = {key: value[1] for key, value in MODELS.items()}
    for column, filename, title in (
        ("test_accuracy", "accuracy_comparison.png", "Held-out MNIST accuracy"),
        ("test_macro_f1", "macro_f1_comparison.png", "Held-out MNIST macro F1"),
        ("test_errors", "error_count_comparison.png", "Misclassified test images"),
        ("test_prediction_seconds", "prediction_time_comparison.png", "Test prediction time (seconds)"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        ax.bar(table["model"].map(names), table[column], color="#245985")
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%d" if column == "test_errors" else "%.4g", padding=3)
        ax.set_ylim(0, max(1e-6, float(table[column].max())) * 1.16)
        ax.set_title(title)
        fig.savefig(figures_dir / filename, dpi=150)
        plt.close(fig)

    def heatmap(ax, key, *, colorbar):
        sns.heatmap(matrices[key], ax=ax, cmap="Blues", vmin=0, vmax=1, square=True,
                    annot=True, fmt=".2f", annot_kws={"fontsize": 7}, cbar=colorbar,
                    xticklabels=DIGITS, yticklabels=DIGITS)
        ax.set(title=names[key], xlabel="Predicted label", ylabel="Original label")

    combined, axes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    for index, (key, ax) in enumerate(zip(MODELS, axes.flat)):
        heatmap(ax, key, colorbar=False)
        fig, standalone = plt.subplots(figsize=(6, 5), layout="constrained")
        heatmap(standalone, key, colorbar=True)
        fig.savefig(figures_dir / f"{key}_confusion_normalized.png", dpi=150)
        plt.close(fig)
        errors = frame.loc[frame["y_true"] != frame[key]]
        rng = np.random.default_rng(np.random.SeedSequence([config["random_seed"], index]))
        count = min(len(errors), config["evaluation"]["gallery_size"])
        chosen = errors.loc[np.sort(rng.choice(errors.index, size=count, replace=False))]
        gallery, panels = plt.subplots(max(1, math.ceil(count / 4)), 4, figsize=(9, 6), layout="constrained")
        gallery.suptitle(f"{names[key]} misclassifications | Evaluation only")
        for panel in panels.flat:
            panel.axis("off")
        for panel, (_, row) in zip(panels.flat, chosen.iterrows()):
            sample = int(row["sample_id"])
            panel.imshow(images[sample], vmin=0, vmax=255, cmap="gray")
            panel.set_title(f"#{sample} | True {row['y_true']} | Pred {row[key]}", fontsize=9)
        gallery.savefig(galleries / f"{key}_misclassified_examples.png", dpi=150)
        plt.close(gallery)
    combined.suptitle("Row-normalized confusion matrices | All panels use 0–1")
    combined.savefig(figures_dir / "confusion_matrices_comparison.png", dpi=150)
    plt.close(combined)


def run_experiment(config=None):
    if config is None:
        config = load_config()
    paths = {key: PROJECT_ROOT / value for key, value in config["paths"].items()}
    metrics = paths["metrics"]
    prediction_path = paths["predictions"] / "test_predictions.csv"
    metadata_path = metrics / "evaluation_metadata.json"
    split = paths["processed_data"] / "split_indices.npz"
    verify_hash(split, config["evaluation"]["split_sha256"])
    split_hash = sha256_file(split)
    records = verify_model_metadata(config, metrics, paths["models"], split_hash)
    mnist = load_mnist(config)
    load_split_indices(mnist.train_labels, config)
    identity = {
        "dataset_sha256": MNIST_SHA256, "split_sha256": split_hash, "models": records,
        "test_samples": len(mnist.test_labels), "class_order": list(DIGITS),
        "inference": {"classical_threads": config["evaluation"]["classical_threads"],
                      "cnn_batch_size": config["evaluation"]["cnn_batch_size"],
                      "cnn_intra_op_threads": config["cnn"]["intra_op_threads"],
                      "cnn_inter_op_threads": config["cnn"]["inter_op_threads"],
                      "device": "/CPU:0", "cnn_reduction": "argmax",
                      "timing": "One predict call per classical model; ordered CNN batches including initial graph trace. Excludes artifact loading and preprocessing."},
    }
    if prediction_path.exists() or metadata_path.exists():
        require(prediction_path.is_file() and metadata_path.is_file(),
                "Frozen predictions and metadata must both be present")
        metadata = read_json(metadata_path)
        require(metadata["identity"] == identity, "Frozen evaluation provenance does not match the artifacts")
        verify_hash(prediction_path, metadata["prediction_sha256"])
        print("Reusing verified frozen test predictions", flush=True)
    else:
        # Preflight deserialization so incompatibility cannot start a partial evaluation.
        for key, record in records.items():
            if key != "cnn":
                load_verified_model(key, record)
        predictions, timings, devices = run_inference(records, mnist.test_images, config)
        frame = aligned_predictions(mnist.test_indices, mnist.test_labels, predictions)
        write_frame(prediction_path, frame, lineterminator="\n")
        metadata = {
            "identity": identity, "prediction_file": prediction_path.relative_to(PROJECT_ROOT).as_posix(),
            "prediction_sha256": sha256_file(prediction_path), "test_prediction_seconds": timings,
            "environment": {"platform": platform.platform(), "python": platform.python_version(),
                            "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                            "logical_cpus": os.cpu_count(), "tensorflow_devices": devices,
                            "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn",
                                                                 "tensorflow", "keras", "joblib", "threadpoolctl",
                                                                 "matplotlib", "seaborn")}},
        }
        write_json(metadata_path, metadata)

    frame = pd.read_csv(prediction_path)
    validate_predictions(frame, mnist.test_labels)
    timings = metadata["test_prediction_seconds"]
    require(set(timings) == set(MODELS) and all(math.isfinite(v) and v >= 0 for v in timings.values()),
            "Missing or invalid recorded timings")
    table, matrices = write_evaluation(frame, timings, metrics, paths["predictions"])
    verify_saved_metrics(frame, metrics, timings)
    write_figures(table, matrices, frame, mnist.test_images, paths["figures"], config)
    verify_hash(prediction_path, metadata["prediction_sha256"])
    verify_hash(split, split_hash)
    for record in records.values():
        verify_hash(PROJECT_ROOT / record["artifact"], record["sha256"])
    return paths


if __name__ == "__main__":
    run_experiment()
