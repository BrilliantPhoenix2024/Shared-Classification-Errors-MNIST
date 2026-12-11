"""Tune and refit the small LeNet-5-inspired CNN using only training-side data."""

import csv
import hashlib
import json
import math
import os
import platform
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from tensorflow import keras

from src.classical_models import atomic_target, canonical_json, sha256_file, write_json
from src.data_loader import DIGITS, IMAGE_SHAPE, MNIST_SHA256, PROJECT_ROOT, load_config, load_mnist_training
from src.preprocessing import cnn_features, load_split_indices

INPUT_SHAPE = (*IMAGE_SHAPE, 1)
PARAMETER_COUNT = 44_426
CANDIDATE_FIELDS = (
    "learning_rate", "batch_size", "epochs_completed", "best_epoch", "validation_accuracy",
    "validation_macro_f1", "training_seconds", "validation_prediction_seconds",
    "best_epoch_prediction_seconds", "status",
)


def configure_runtime(settings):
    """Apply thread controls before TensorFlow initializes its execution context."""
    tf.config.threading.set_intra_op_parallelism_threads(settings["intra_op_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(settings["inter_op_threads"])
    tf.config.experimental.enable_op_determinism()
    return [device.name for device in tf.config.list_logical_devices()]


def build_cnn(learning_rate):
    """Construct and compile the specified LeNet-5-inspired network."""
    model = keras.Sequential([
        keras.Input(shape=INPUT_SHAPE),
        keras.layers.Conv2D(6, 5, padding="valid", activation="relu"),
        keras.layers.AveragePooling2D(2),
        keras.layers.Conv2D(16, 5, padding="valid", activation="relu"),
        keras.layers.AveragePooling2D(2),
        keras.layers.Flatten(),
        keras.layers.Dense(120, activation="relu"),
        keras.layers.Dense(84, activation="relu"),
        keras.layers.Dense(len(DIGITS), activation="softmax"),
    ], name="small_lenet")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        jit_compile=False,
    )
    return model


def describe_architecture(model):
    return [
        {"type": type(layer).__name__, "shape": list(layer.output.shape),
         "parameters": layer.count_params()}
        for layer in model.layers
    ]


def candidates(settings):
    return list(product(settings["learning_rates"], settings["batch_sizes"]))


def validation_scores(labels, predictions):
    return {
        "validation_accuracy": float(accuracy_score(labels, predictions)),
        "validation_macro_f1": float(f1_score(labels, predictions, labels=DIGITS, average="macro", zero_division=0)),
    }


def epoch_rank(row):
    return (-row["validation_macro_f1"], -row["validation_accuracy"], row["epoch"])


def select_candidate(rows):
    return min(rows, key=lambda row: (
        -row["validation_macro_f1"], -row["validation_accuracy"], row["learning_rate"], row["batch_size"],
    ))


def fit_epoch(model, features, labels, batch_size, seed, epoch):
    """Fit one seeded epoch using bounded batches from the original arrays."""
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(labels))

    def batches():
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            yield features[indices], labels[indices]

    dataset = tf.data.Dataset.from_generator(
        batches, output_signature=(
            tf.TensorSpec((None, *INPUT_SHAPE), tf.float32),
            tf.TensorSpec((None,), tf.as_dtype(labels.dtype)),
        ),
    )
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(labels) / batch_size)))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    dataset = dataset.with_options(options).prefetch(1)
    start = perf_counter()
    history = model.fit(dataset, epochs=epoch, initial_epoch=epoch - 1, shuffle=False, verbose=0).history
    return {
        "epoch": epoch, "training_loss": float(history["loss"][0]),
        "training_accuracy": float(history["accuracy"][0]), "training_seconds": perf_counter() - start,
    }


def validation_predictor(model, batch_size):
    @tf.function(input_signature=[tf.TensorSpec((None, *INPUT_SHAPE), tf.float32)])
    def classify(batch):
        return tf.argmax(model(batch, training=False), axis=1)

    def predict(features):
        return np.concatenate([
            classify(features[start:start + batch_size]).numpy()
            for start in range(0, len(features), batch_size)
        ])

    return predict


def save_cnn(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        model.save(temporary)
        temporary.replace(path)


def verify_cnn(path, reference=None):
    """Reload a trusted run artifact and check its architecture and inference."""
    restored = keras.models.load_model(path)
    expected_layers = ["Conv2D", "AveragePooling2D", "Conv2D", "AveragePooling2D", "Flatten",
                       "Dense", "Dense", "Dense"]
    if (
        restored.input_shape != (None, *INPUT_SHAPE)
        or restored.output_shape != (None, len(DIGITS))
        or restored.count_params() != PARAMETER_COUNT
        or [type(layer).__name__ for layer in restored.layers] != expected_layers
    ):
        raise ValueError(f"Unexpected CNN architecture in {path}")
    if reference is not None:
        if [layer.get_config() for layer in restored.layers] != [layer.get_config() for layer in reference.layers]:
            raise ValueError("Saved layer configurations differ from the trained model")
        for actual, expected in zip(restored.get_weights(), reference.get_weights(), strict=True):
            np.testing.assert_array_equal(actual, expected)
    probe = np.linspace(0, 1, num=math.prod(INPUT_SHAPE), dtype=np.float32).reshape(1, *INPUT_SHAPE)
    probabilities = restored(probe, training=False).numpy()
    if probabilities.shape != (1, len(DIGITS)) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid CNN predictions on the synthetic serialization probe")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    return restored


def write_rows(path, rows):
    with atomic_target(path) as target:
        with target.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_candidate(settings, seed, lr, batch_size, data, directory):
    manifest = directory / "candidate.json"
    checkpoint = directory / "best.keras"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            saved["status"] == "completed" and checkpoint.is_file()
            and sha256_file(checkpoint) == saved["checkpoint_sha256"]
        ):
            print(f"Reusing completed CNN lr={lr}, batch={batch_size}", flush=True)
            return saved

    train_x, train_y, validation_x, validation_y = data
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_cnn(lr)
    predict = validation_predictor(model, settings["validation_batch_size"])
    history = []
    best = None
    print(f"Starting CNN lr={lr}, batch={batch_size}", flush=True)
    for epoch in range(1, settings["max_epochs"] + 1):
        row = fit_epoch(model, train_x, train_y, batch_size, seed, epoch)
        start = perf_counter()
        predictions = predict(validation_x)
        row["validation_prediction_seconds"] = perf_counter() - start
        row.update(validation_scores(validation_y, predictions))
        history.append(row)
        if best is None or epoch_rank(row) < epoch_rank(best):
            save_cnn(model, checkpoint)
            best = row
        write_json(manifest, {"status": "running", "history": history, "best_epoch": best["epoch"]})
        print(
            f"Epoch {epoch:2d}: F1 {row['validation_macro_f1']:.6f}, acc {row['validation_accuracy']:.4f}, "
            f"fit {row['training_seconds']:.1f}s, validation prediction {row['validation_prediction_seconds']:.1f}s",
            flush=True,
        )
        if epoch - best["epoch"] >= settings["patience"]:
            break

    restored = verify_cnn(checkpoint)
    scores = validation_scores(validation_y, validation_predictor(restored, settings["validation_batch_size"])(validation_x))
    for metric, score in scores.items():
        np.testing.assert_allclose(score, best[metric], atol=0, rtol=0)
    result = {
        "learning_rate": lr, "batch_size": batch_size, "epochs_completed": len(history), "best_epoch": best["epoch"],
        **scores, "training_seconds": sum(row["training_seconds"] for row in history),
        "validation_prediction_seconds": sum(row["validation_prediction_seconds"] for row in history),
        "best_epoch_prediction_seconds": best["validation_prediction_seconds"], "status": "completed",
        "checkpoint_sha256": sha256_file(checkpoint), "history": history,
    }
    write_json(manifest, result)
    return result


def summarize_candidates(metrics_dir, results):
    summary = [{key: result[key] for key in CANDIDATE_FIELDS} for result in results]
    history = [
        {"learning_rate": result["learning_rate"], "batch_size": result["batch_size"], **epoch}
        for result in results for epoch in result["history"]
    ]
    write_rows(metrics_dir / "cnn_hyperparameter_results.csv", summary)
    write_rows(metrics_dir / "cnn_training_history.csv", history)
    return summary


def final_refit(model_path, metrics_dir, identity, winner, images, labels):
    metadata_path = metrics_dir / "cnn_model_metadata.json"
    history_path = metrics_dir / "cnn_final_training_history.csv"
    summary_path = metrics_dir / "cnn_architecture.txt"
    selected = {
        "learning_rate": winner["learning_rate"], "batch_size": winner["batch_size"], "epochs": winner["best_epoch"],
    }
    if metadata_path.exists() and model_path.exists() and history_path.exists() and summary_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            previous["identity"] == identity and previous["selected"] == selected
            and previous["sha256"] == sha256_file(model_path)
            and previous["history_sha256"] == sha256_file(history_path)
            and previous["architecture_sha256"] == sha256_file(summary_path)
        ):
            print("Reusing verified final CNN artifact", flush=True)
            return

    keras.backend.clear_session()
    keras.utils.set_random_seed(identity["random_seed"])
    model = build_cnn(selected["learning_rate"])
    features = cnn_features(images)
    history = []
    print(f"Refitting CNN on all {len(labels):,} training images for {selected['epochs']} epochs", flush=True)
    for epoch in range(1, selected["epochs"] + 1):
        row = fit_epoch(model, features, labels, selected["batch_size"], identity["random_seed"], epoch)
        history.append(row)
        print(f"Final epoch {epoch:2d}: loss {row['training_loss']:.6f}, fit {row['training_seconds']:.1f}s", flush=True)
    save_cnn(model, model_path)
    verify_cnn(model_path, reference=model)
    write_rows(history_path, history)
    lines = []
    model.summary(print_fn=lines.append, show_trainable=True)
    with atomic_target(summary_path) as target:
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(metadata_path, {
        "identity": identity, "selected": selected, "selection_validation": winner,
        "parameter_count": model.count_params(), "architecture": describe_architecture(model),
        "input_shape": list(model.input_shape), "class_labels": list(DIGITS), "training_samples": len(labels),
        "training_seconds": sum(row["training_seconds"] for row in history), "bytes": model_path.stat().st_size,
        "artifact": model_path.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(model_path),
        "history_sha256": sha256_file(history_path), "architecture_sha256": sha256_file(summary_path),
    })


def run_experiment(config=None):
    if config is None:
        config = load_config()
    settings = config["cnn"]
    devices = configure_runtime(settings)
    images, labels = load_mnist_training(config)
    train, validation, split_path = load_split_indices(labels, config)
    identity = {
        "protocol": 1, "dataset": config["dataset"], "dataset_sha256": MNIST_SHA256,
        "split_sha256": sha256_file(split_path), "random_seed": config["random_seed"], "settings": settings,
        "device": "/CPU:0", "visible_devices": devices, "platform": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "onednn_setting": os.environ.get("TF_ENABLE_ONEDNN_OPTS", "TensorFlow default"),
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("tensorflow", "keras", "numpy", "scikit-learn")},
    }
    run_id = hashlib.sha256(canonical_json(identity).encode()).hexdigest()
    metrics_dir = PROJECT_ROOT / config["paths"]["metrics"]
    models_dir = PROJECT_ROOT / config["paths"]["models"]
    with tf.device(identity["device"]):
        data = (cnn_features(images[train]), labels[train], cnn_features(images[validation]), labels[validation])
        results = []
        for lr, batch_size in candidates(settings):
            directory = models_dir / "cnn_candidates" / run_id / f"lr_{lr}_batch_{batch_size}"
            results.append(run_candidate(settings, config["random_seed"], lr, batch_size, data, directory))
            summary = summarize_candidates(metrics_dir, results)
        del data
        winner = select_candidate(summary)
        write_rows(metrics_dir / "cnn_validation_results.csv", [winner])
        write_json(metrics_dir / "best_cnn_parameters.json", {
            "learning_rate": winner["learning_rate"], "batch_size": winner["batch_size"], "epochs": winner["best_epoch"],
        })
        final_refit(models_dir / "small_cnn.keras", metrics_dir, identity, winner, images, labels)
    return metrics_dir


if __name__ == "__main__":
    run_experiment()
