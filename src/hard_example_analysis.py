"""Analyze the finalized Phase 07 human review without changing the source evidence."""

from collections import Counter
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.classical_models import sha256_file, write_json
from src.data_loader import DIGITS, PROJECT_ROOT, load_config
from src.error_analysis import KEYS, error_masks, load_frozen_predictions
from src.evaluation import read_json, require, verify_hash, verify_model_metadata, write_frame
from src.hard_examples import (
    CATEGORIES, STAGE_A_FIELDS, STAGE_B_FIELDS, import_annotations, review_mapping,
)

GROUPS = {"H4": 4, "Exactly three": 3, "H3+": None}
CONFIDENCES = ("high", "medium", "low")
EXPECTED_CATEGORIES = dict(zip(CATEGORIES, (23, 46, 9, 36)))
EXPECTED_CONFIDENCES = dict(zip(CONFIDENCES, (45, 30, 39)))


def verify_expected_responses(state, size):
    a, b = state["stage_a"], state["stage_b"]
    require(len(a) == len(b) == size and set(a) == set(b) and state["finalized"],
            "Expected finalized Stage A and B responses for the same 114 IDs")
    require(Counter(r["category"] for r in b.values()) == EXPECTED_CATEGORIES,
            "Category totals differ from the independently inspected export")
    require(Counter(r["confidence"] for r in a.values()) == EXPECTED_CONFIDENCES,
            "Confidence totals differ from the independently inspected export")
    probable = Counter(a[key]["confidence"] for key, r in b.items() if r["category"] == "probably_mislabeled")
    require(probable == {"medium": 6, "low": 3}, "Probable mislabel confidence totals differ")


def load_evidence(config, export_path, paths):
    review, metrics, predictions = (paths[k] for k in ("annotations", "metrics", "predictions"))
    settings = config["hard_examples"]
    manifest_path = review / "hard_example_metadata.json"
    manifest = read_json(manifest_path)
    mapping_path, progress = review / "review_id_mapping.csv", review / "review_progress.json"
    verify_hash(export_path, settings["completed_annotations_sha256"])
    verify_hash(mapping_path, manifest["mapping_sha256"])
    state = import_annotations(export_path, mapping_path, progress)
    require(state == read_json(progress), "Finalized export differs from the original local progress record")
    verify_expected_responses(state, manifest["h3_plus_count"])

    overlap_path = metrics / "error_overlap_metadata.json"
    verify_hash(overlap_path, settings["overlap_metadata_sha256"])
    overlap = read_json(overlap_path)
    frozen_hash = config["error_overlap"]["prediction_sha256"]
    require(manifest["prediction_sha256"] == overlap["prediction_sha256"] == frozen_hash
            and manifest["error_overlap_metadata_sha256"] == settings["overlap_metadata_sha256"],
            "Phase 05 or Phase 06 provenance differs")
    for record in overlap["outputs"].values():
        verify_hash(PROJECT_ROOT / record["path"], record["sha256"])
    split_path = paths["processed_data"] / "split_indices.npz"
    split_hash = config["evaluation"]["split_sha256"]
    verify_hash(split_path, split_hash)
    models = verify_model_metadata(config, metrics, paths["models"], split_hash)
    require({k: r["sha256"] for k, r in models.items()} == manifest["model_sha256"], "Model hashes differ")

    prediction_path = predictions / "test_predictions.csv"
    frame = load_frozen_predictions(prediction_path, frozen_hash, config["dataset"]["official_test_size"],
                                    config["error_overlap"]["expected_errors"])
    mask_path = predictions / "test_error_masks.csv"
    masks = pd.read_csv(mask_path)
    pd.testing.assert_frame_equal(masks, error_masks(frame))
    archive = paths["raw_data"] / "mnist.npz"
    verify_hash(archive, settings["archive_sha256"])
    require(manifest["archive_sha256"] == settings["archive_sha256"]
            and manifest["split_sha256"] == split_hash and manifest["seed"] == config["random_seed"],
            "Phase 07A archive, split, or seed identity differs")
    with np.load(archive, allow_pickle=False) as data:
        images, labels = data["x_test"], data["y_test"]
    size = config["dataset"]["official_test_size"]
    require(images.shape == (size, 28, 28) and images.dtype == np.uint8, "Unexpected test images")
    np.testing.assert_array_equal(frame["y_true"], labels)
    with np.load(split_path, allow_pickle=False) as data:
        np.testing.assert_array_equal(frame["sample_id"], data["test_indices"])
    ids = masks.loc[masks["models_wrong"] >= 3, "sample_id"].to_numpy()
    mapping = pd.read_csv(mapping_path)
    pd.testing.assert_frame_equal(mapping, review_mapping(ids, labels, masks, config["random_seed"]))
    observed = masks["models_wrong"].value_counts()
    require(observed[4] == manifest["h4_count"] == settings["expected_all_four"]
            and observed[3] == manifest["exactly_three_count"] == settings["expected_exactly_three"]
            and len(ids) == manifest["h3_plus_count"] == 114, "Hard-example groups differ")
    inputs = {
        "export": export_path, "progress": progress, "mapping": mapping_path, "phase07a": manifest_path,
        "predictions": prediction_path, "error_masks": mask_path, "overlap_metadata": overlap_path,
        "archive": archive, "split": split_path,
    }
    inputs.update({f"{key}_model": PROJECT_ROOT / record["artifact"] for key, record in models.items()})
    return state, mapping, frame, masks, images, inputs


def join_annotations(state, mapping, predictions, masks):
    """Use one-to-one joins and retain reviewer text and original experimental values."""
    ids = set(mapping["review_id"])
    require(ids == set(state["stage_a"]) == set(state["stage_b"]), "Review IDs differ")
    responses = pd.DataFrame([
        {"review_id": key, **{f"stage_a_{field}": state["stage_a"][key][field] for field in STAGE_A_FIELDS},
         **{f"stage_b_{field}": state["stage_b"][key][field] for field in STAGE_B_FIELDS}}
        for key in mapping["review_id"]
    ])
    merged = mapping.merge(responses, on="review_id", validate="one_to_one")
    merged = merged.merge(predictions, on="sample_id", validate="one_to_one")
    merged = merged.merge(masks.rename(columns={key: f"{key}_error" for key in KEYS}),
                          on="sample_id", suffixes=("", "_mask"), validate="one_to_one")
    require(len(merged) == len(mapping) and merged["review_id"].equals(mapping["review_id"]),
            "Sample IDs missing or review order changed")
    np.testing.assert_array_equal(merged["original_label"], merged.pop("y_true"))
    np.testing.assert_array_equal(merged["models_wrong"], merged.pop("models_wrong_mask"))
    for key in KEYS:
        np.testing.assert_array_equal(merged[f"{key}_error"], merged[key].ne(merged["original_label"]))
    return merged


def describe_review(joined):
    category, confidence = "stage_b_category", "stage_a_confidence"
    interpretation = joined["stage_a_interpretation"]
    label = joined["original_label"].astype(str)
    groups = {name: joined if failures is None else joined.loc[joined["models_wrong"] == failures]
              for name, failures in GROUPS.items()}
    require(sum(len(groups[name]) for name in ("H4", "Exactly three")) == len(joined),
            "Rows must form the two disjoint hard-example groups")
    category_rows, agreement_rows = [], []
    for group, data in groups.items():
        total = len(data)
        counts = data[category].value_counts()
        for key in CATEGORIES:
            count = int(counts.get(key, 0))
            category_rows.append(dict(group=group, category=key, count=count, group_total=total,
                                      percent=100 * count / total if total else None))
        indices = data.index
        undecidable = int(interpretation.loc[indices].eq("undecidable").sum())
        agree = int(interpretation.loc[indices].eq(label.loc[indices]).sum())
        decidable = total - undecidable
        agreement_rows.append(dict(group=group, total=total, decidable=decidable, undecidable=undecidable,
                                   agree=agree, disagree=decidable-agree,
                                   percent_agree_all=100*agree/total if total else None,
                                   percent_agree_decidable=100*agree/decidable if decidable else None))
    counts = pd.DataFrame(category_rows)
    wide = counts.pivot(index="category", columns="group", values=["count", "percent"]).reindex(CATEGORIES)
    require((wide["count"]["H4"] + wide["count"]["Exactly three"]).equals(wide["count"]["H3+"]),
            "Disjoint category totals do not reconstruct H3+")
    require(int(counts.loc[counts.group == "H3+", "count"].sum()) == len(joined),
            "Invalid or incomplete final categories")
    comparison = pd.DataFrame({
        "category": CATEGORIES, "h4_count": wide["count"]["H4"].astype(int).to_numpy(),
        "h4_percent": wide["percent"]["H4"].to_numpy(),
        "exactly_three_count": wide["count"]["Exactly three"].astype(int).to_numpy(),
        "exactly_three_percent": wide["percent"]["Exactly three"].to_numpy(),
    })
    comparison["h4_minus_exactly_three_percentage_points"] = comparison["h4_percent"] - comparison["exactly_three_percent"]
    conf = pd.crosstab(joined[category], joined[confidence]).reindex(index=CATEGORIES, columns=CONFIDENCES, fill_value=0)
    conf = conf.rename_axis("category").reset_index()
    by_digit = pd.crosstab(joined["original_label"], joined[category]).reindex(index=DIGITS, columns=CATEGORIES, fill_value=0)
    by_digit = by_digit.rename_axis("original_label").reset_index()
    by_digit["total"] = by_digit[list(CATEGORIES)].sum(axis=1)
    summary = {
        "responses": len(joined),
        "alternative_digit_responses": int(joined["stage_a_alternative"].ne("").sum()),
        "unusual_handwriting": {key: int(joined["stage_a_unusual"].eq(key).sum()) for key in ("yes", "no", "unsure")},
        "notes": {stage: {"nonblank": int(joined[f"stage_{stage}_notes"].str.strip().ne("").sum()),
                          "maximum_characters": int(joined[f"stage_{stage}_notes"].str.len().max())} for stage in ("a", "b")},
        "confidence_totals": {key: int(conf[key].sum()) for key in CONFIDENCES},
        "agreement": agreement_rows[-1],
        "agreement_by_category": {},
    }
    for key in CATEGORIES:
        selected = joined[category].eq(key)
        undecidable = int((selected & interpretation.eq("undecidable")).sum())
        agree = int((selected & interpretation.eq(label)).sum())
        summary["agreement_by_category"][key] = {
            "agree": agree, "undecidable": undecidable, "disagree": int(selected.sum()) - agree - undecidable,
        }
    return {
        "hard_example_category_counts": counts,
        "hard_example_category_comparison": comparison,
        "annotation_confidence_distribution": conf,
        "human_label_agreement": pd.DataFrame(agreement_rows),
        "annotation_category_by_digit": by_digit,
    }, summary


def make_figures(joined, tables, images, output, seed):
    import matplotlib.pyplot as plt
    import seaborn as sns

    output.mkdir(parents=True, exist_ok=True)
    galleries = output / "annotated_hard_examples"
    galleries.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    names = {key: key.replace("_", " ").capitalize() for key in CATEGORIES}
    outputs = []

    def save(fig, path):
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(path)

    counts = tables["hard_example_category_counts"]
    total = counts[counts.group == "H3+"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.barh(total.category.map(names), total["count"], color="#245985")
    ax.bar_label(bars, padding=4)
    ax.set(title="Final human categories in H3+", xlabel="Images", xlim=(0, total["count"].max()*1.14))
    ax.invert_yaxis()
    save(fig, output / "annotation_distribution.png")

    compare = counts[counts.group != "H3+"].assign(Category=lambda d: d.category.map(names))
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    sns.barplot(data=compare, y="Category", x="percent", hue="group", palette=["#245985", "#d98048"], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set(title="Category shares within the two disjoint groups", ylabel=None,
           xlabel="Percent of group", xlim=(0, max(60, compare["percent"].max() * 1.16)))
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1), title=None)
    save(fig, output / "hard_example_category_comparison.png")

    confidence = tables["annotation_confidence_distribution"].set_index("category").rename(index=names)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    confidence.plot.barh(stacked=True, color=["#245985", "#589d91", "#d98048"], ax=ax)
    ax.set(title="Initial confidence by final category", ylabel=None, xlabel="Images")
    ax.invert_yaxis()
    save(fig, output / "annotation_confidence_distribution.png")

    digit = tables["annotation_category_by_digit"].set_index("original_label")[list(CATEGORIES)].rename(columns=names)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    sns.heatmap(digit, annot=True, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label":"Images"})
    ax.tick_params(axis="x", rotation=18)
    ax.set(title="Final category by recorded MNIST digit", xlabel=None, ylabel="Recorded digit")
    save(fig, output / "annotation_category_by_digit.png")

    for index, key in enumerate(CATEGORIES):
        chosen = []
        for failures in (4, 3):
            eligible = joined.loc[(joined["models_wrong"] == failures) & (joined["stage_b_category"] == key)]
            n = min(len(eligible), 2)
            rng = np.random.default_rng(np.random.SeedSequence([seed, index, failures]))
            chosen.extend(eligible.iloc[np.sort(rng.choice(len(eligible), n, replace=False))].itertuples(index=False))
        fig, axes = plt.subplots(1, max(1, len(chosen)), figsize=(3.1*max(1, len(chosen)), 4.1), layout="constrained")
        for ax, row in zip(np.atleast_1d(axes), chosen):
            ax.imshow(images[row.sample_id], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(f"{row.review_id}\nRecorded: {row.original_label} | Human: {row.stage_a_interpretation}\n"
                         f"KNN {row.knn}  Tree {row.tree}  SVM {row.svm}  CNN {row.cnn}\n{row.models_wrong} models wrong", fontsize=9)
            ax.axis("off")
        fig.suptitle(names[key] + " | Seeded selections from both groups", fontsize=15)
        save(fig, galleries / f"{key}.png")
    return outputs


def run_analysis(export_path=None, config=None):
    config = load_config() if config is None else config
    export_path = PROJECT_ROOT / "completed_annotations.json" if export_path is None else Path(export_path)
    paths = {key: PROJECT_ROOT / value for key, value in config["paths"].items()}
    state, mapping, frame, masks, images, inputs = load_evidence(config, export_path, paths)
    frozen = {key: sha256_file(path) for key, path in inputs.items()}
    joined = join_annotations(state, mapping, frame, masks)
    tables, summary = describe_review(joined)
    summary["prior_exposure"] = state["prior_exposure"]
    joined_path = paths["annotations"] / "reviewed_annotations.csv"
    write_frame(joined_path, joined, lineterminator="\n")
    text_columns = {name: str for name in joined if name.startswith(("stage_a_", "stage_b_"))}
    pd.testing.assert_frame_equal(pd.read_csv(joined_path, keep_default_na=False, dtype=text_columns), joined)
    outputs = [joined_path]
    for name, table in tables.items():
        csv_path = paths["metrics"] / f"{name}.csv"
        write_frame(csv_path, table, lineterminator="\n")
        outputs.append(csv_path)
    summary_path = paths["metrics"] / "human_review_summary.json"
    write_json(summary_path, summary)
    outputs.append(summary_path)
    outputs.extend(make_figures(joined, tables, images, paths["figures"], config["random_seed"]))
    for key, path in inputs.items():
        verify_hash(path, frozen[key])
    write_json(paths["metrics"] / "hard_example_analysis_metadata.json", {
        "input_sha256": frozen, "stage_a_sha256": state["stage_a_sha256"],
        "stage_b_sha256": state["stage_b_sha256"], "group_sizes": {k: int(v) for k,v in
            joined["models_wrong"].value_counts().items()},
        "gallery_selection": "Seeded sample of up to two images per category from each disjoint group.",
        "outputs": {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in outputs},
    })
    return paths


if __name__ == "__main__":
    run_analysis()
