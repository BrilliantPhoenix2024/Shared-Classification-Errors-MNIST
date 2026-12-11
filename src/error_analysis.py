"""Analyze the frozen Phase 05 predictions without loading images or models."""

import platform
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.classical_models import sha256_file, write_json
from src.data_loader import PROJECT_ROOT, load_config
from src.evaluation import MODELS, require, validate_predictions, verify_hash, write_frame

KEYS = tuple(MODELS)
NAMES = {key: MODELS[key][1] for key in KEYS}


def load_frozen_predictions(path, expected_hash, size, expected_errors):
    verify_hash(path, expected_hash)
    predictions = pd.read_csv(path)
    require(len(predictions) == size and "y_true" in predictions, "Unexpected test prediction shape")
    # The pinned byte hash also authenticates the original labels verified in Phase 05.
    validate_predictions(predictions, predictions["y_true"].to_numpy())
    masks = error_masks(predictions)
    require({k: int(masks[k].sum()) for k in KEYS} == expected_errors, "Phase 05 error counts changed")
    return predictions


def error_masks(predictions):
    failures = predictions[list(KEYS)].ne(predictions["y_true"], axis=0)
    return failures.assign(sample_id=predictions["sample_id"],
                           models_wrong=failures.sum(axis=1))[["sample_id", *KEYS, "models_wrong"]]


def error_sets(masks):
    return {key: set(masks.loc[masks[key], "sample_id"]) for key in KEYS}


def intersection_union(left, right):
    return left & right, left | right


def jaccard(left, right):
    """Two empty sets have similarity one by convention."""
    both, either = intersection_union(left, right)
    return len(both) / len(either) if either else 1.0


def fraction(part, total):
    """Use NaN when a directional or per-model denominator is empty."""
    return part / total if total else np.nan


def pairwise_overlaps(sets):
    rows = []
    matrix = pd.DataFrame(np.eye(len(KEYS)), index=KEYS, columns=KEYS)
    for a, b in combinations(KEYS, 2):
        left, right = sets[a], sets[b]
        both, either = intersection_union(left, right)
        similarity = jaccard(left, right)
        matrix.loc[a, b] = matrix.loc[b, a] = similarity
        rows.append(dict(
            model_a=a, model_b=b, errors_a=len(left), errors_b=len(right),
            intersection=len(both), union=len(either), a_only=len(left - right),
            b_only=len(right - left), jaccard=similarity,
            fraction_a_also_b=fraction(len(both), len(left)),
            fraction_b_also_a=fraction(len(both), len(right)),
        ))
    return pd.DataFrame(rows), matrix


def frequency_table(masks):
    counts = np.bincount(masks["models_wrong"].to_numpy(), minlength=len(KEYS) + 1)
    return pd.DataFrame(dict(models_wrong=np.arange(len(KEYS) + 1), images=counts,
                             percent_of_test=100 * counts / len(masks)))


def exact_patterns(masks):
    codes = masks[list(KEYS)].to_numpy(dtype=np.int64) @ (1 << np.arange(len(KEYS)))
    counts = np.bincount(codes, minlength=1 << len(KEYS))
    rows = []
    for code, count in enumerate(counts):
        failures = [key for bit, key in enumerate(KEYS) if code & (1 << bit)]
        successes = [key for key in KEYS if key not in failures]
        rows.append(dict(
            pattern_id=code, failed="+".join(failures) or "none", succeeded="+".join(successes) or "none",
            models_wrong=len(failures), images=int(count), percent_of_test=100 * count / len(masks),
        ))
    return pd.DataFrame(rows)


def unique_shared(sets):
    rows = []
    for key, errors in sets.items():
        others = set.union(*(sets[k] for k in KEYS if k != key))
        unique = len(errors - others)
        shared = len(errors & others)
        rows.append(dict(model=key, total_errors=len(errors), unique_errors=unique, shared_errors=shared,
                         percent_unique=100 * fraction(unique, len(errors)),
                         percent_shared=100 * fraction(shared, len(errors))))
    return pd.DataFrame(rows)


def check_consistency(masks, sets, pairs, matrix, frequencies, patterns, uniqueness):
    size = len(masks)
    counts = frequencies["images"].to_numpy()
    errors = sum(map(len, sets.values()))
    union = len(set.union(*sets.values()))
    intersection = len(set.intersection(*sets.values()))
    checks = {
        "five_frequency_groups_partition_test_set": int(counts.sum()) == size,
        "weighted_frequency_equals_total_errors": int(counts @ np.arange(len(counts))) == errors,
        "at_least_one_equals_union": int(counts[1:].sum()) == union,
        "all_four_equals_intersection": int(counts[-1]) == intersection,
        "six_pairs_and_symmetric_jaccard": len(pairs) == 6 and np.array_equal(matrix, matrix.T)
        and np.all(np.diag(matrix) == 1) and matrix.ge(0).all().all() and matrix.le(1).all().all(),
        "sixteen_patterns_partition_test_set": len(patterns) == 16 and patterns["pattern_id"].is_unique
        and np.array_equal(patterns.groupby("models_wrong")["images"].sum(), counts),
        "pattern_totals_match_model_errors": all(
            int(patterns.loc[patterns["pattern_id"] & (1 << bit) != 0, "images"].sum()) == len(sets[key])
            for bit, key in enumerate(KEYS)
        ),
        "unique_and_shared_partition_model_errors": bool(
            (uniqueness["unique_errors"] + uniqueness["shared_errors"]).equals(uniqueness["total_errors"])
            and uniqueness["unique_errors"].sum() == counts[1]
        ),
    }
    require(all(checks.values()), f"Error-overlap consistency failure: {checks}")
    return {key: bool(value) for key, value in checks.items()}


def build_tables(predictions):
    masks = error_masks(predictions)
    sets = error_sets(masks)
    pairs, matrix = pairwise_overlaps(sets)
    frequency = frequency_table(masks)
    patterns = exact_patterns(masks)
    uniqueness = unique_shared(sets)
    checks = check_consistency(masks, sets, pairs, matrix, frequency, patterns, uniqueness)
    return {
        "jaccard_similarity": matrix.rename_axis("model").reset_index(),
        "pairwise_error_overlap": pairs,
        "error_frequency": frequency,
        "exact_error_patterns": patterns,
        "unique_shared_errors": uniqueness,
        "test_error_masks": masks,
    }, checks


def save_tables(paths, tables):
    outputs = {}
    for name, table in tables.items():
        root = paths["predictions"] if name == "test_error_masks" else paths["metrics"]
        path = root / f"{name}.csv"
        write_frame(path, table, lineterminator="\n", na_rep="NA")
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False, atol=1e-12, rtol=0)
        outputs[path.name] = path
    return outputs


def save_figures(figures, tables):
    import matplotlib.pyplot as plt
    import seaborn as sns

    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    outputs = {}

    def save(fig, name):
        path = figures / f"{name}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs[path.name] = path

    matrix = tables["jaccard_similarity"].set_index("model").rename(index=NAMES, columns=NAMES)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    sns.heatmap(matrix, ax=ax, annot=True, fmt=".3f", vmin=0, vmax=1, cmap="Blues", square=True)
    ax.set(title="Jaccard similarity of held-out error sets", ylabel=None, xlabel=None)
    save(fig, "jaccard_heatmap")

    frequency = tables["error_frequency"]
    for data, name, title in (
        (frequency, "shared_errors_distribution", "Test images by number of classifiers wrong"),
        (frequency.iloc[1:], "error_only_frequency", "Misclassified test images by number of classifiers wrong"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        bars = ax.bar(data["models_wrong"], data["images"], color="#245985")
        ax.bar_label(bars, labels=[f"{n:,}" for n in data["images"]], padding=3)
        ax.set(title=title, xlabel="Classifiers wrong", ylabel="Test images",
               xticks=data["models_wrong"], ylim=(0, data["images"].max() * 1.12 + 1))
        save(fig, name)

    unique = tables["unique_shared_errors"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    x = unique["model"].map(NAMES)
    ax.bar(x, unique["unique_errors"], label="Unique among four", color="#245985")
    ax.bar(x, unique["shared_errors"], bottom=unique["unique_errors"],
           label="Shared with at least one other", color="#d98048")
    ax.set(title="Unique and shared errors by classifier", ylabel="Test errors")
    ax.legend(loc="upper left")
    save(fig, "unique_shared_errors")

    patterns = tables["exact_error_patterns"]
    failing = patterns.loc[patterns["pattern_id"] != 0].sort_values(
        ["images", "pattern_id"], ascending=[False, True],
    )
    fig, (bars_ax, dots_ax) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                           height_ratios=(3, 1), layout="constrained")
    positions = np.arange(len(failing))
    bars = bars_ax.bar(positions, failing["images"], color="#245985")
    bars_ax.bar_label(bars, padding=3, fontsize=8)
    bars_ax.set(ylabel="Test images", ylim=(0, failing["images"].max() * 1.15 + 1),
                title=f"Exact failure patterns | {patterns.iloc[0]['images']:,} all-correct images omitted")
    for x, code in enumerate(failing["pattern_id"]):
        active = [bit for bit in range(len(KEYS)) if code & (1 << bit)]
        dots_ax.plot([x, x], [min(active), max(active)], color="#245985", linewidth=1.5)
        dots_ax.scatter([x] * len(KEYS), range(len(KEYS)), color="#dce4ec", s=32)
        dots_ax.scatter([x] * len(active), active, color="#245985", s=40)
    dots_ax.set(yticks=range(len(KEYS)), yticklabels=list(NAMES.values()), xticks=[],
                xlabel="Filled dots indicate classifiers that failed")
    dots_ax.invert_yaxis()
    save(fig, "error_intersections")
    return outputs


def run_analysis(config=None):
    if config is None:
        config = load_config()
    settings = config["error_overlap"]
    paths = {key: PROJECT_ROOT / value for key, value in config["paths"].items()}
    frozen = paths["predictions"] / "test_predictions.csv"
    predictions = load_frozen_predictions(frozen, settings["prediction_sha256"],
                                          config["dataset"]["official_test_size"], settings["expected_errors"])
    tables, checks = build_tables(predictions)
    outputs = save_tables(paths, tables)
    outputs.update(save_figures(paths["figures"], tables))
    frequency = tables["error_frequency"]["images"]
    verify_hash(frozen, settings["prediction_sha256"])
    metadata = {
        "prediction_file": frozen.relative_to(PROJECT_ROOT).as_posix(),
        "prediction_sha256": settings["prediction_sha256"], "test_samples": len(predictions),
        "model_error_counts": settings["expected_errors"], "total_incorrect_predictions": int(sum(settings["expected_errors"].values())),
        "images_with_errors": int(frequency.iloc[1:].sum()),
        "h4_count": int(frequency.iloc[4]), "h3_plus_count": int(frequency.iloc[3:].sum()),
        "definitions": {
            "error_set": "Original sample IDs where predicted and original labels differ.",
            "jaccard": "Intersection divided by union; two empty sets have similarity 1.",
            "directional_overlap": "Intersection divided by the named model's error count; NA for an empty denominator.",
            "unique": "An error made by just this classifier among all four; pairwise only counts compare two models.",
            "pattern_encoding": "Bits from least to most significant: knn, tree, svm, cnn.",
            "percentages": "Percent of all official test images unless labeled as a percent of a model's errors.",
        },
        "python": platform.python_version(),
        "dependency_versions": {p: version(p) for p in ("numpy", "pandas", "matplotlib", "seaborn")},
        "consistency_checks": {**checks, "verified_frozen_input_unchanged": True, "saved_csv_roundtrips": True},
        "outputs": {key: {"path": path.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(path)}
                    for key, path in outputs.items()},
    }
    write_json(paths["metrics"] / "error_overlap_metadata.json", metadata)
    return paths


if __name__ == "__main__":
    run_analysis()
