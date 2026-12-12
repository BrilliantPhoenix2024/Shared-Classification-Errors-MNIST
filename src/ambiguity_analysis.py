"""Estimate descriptive associations between observed classifier errors and human categories."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.classical_models import sha256_file, write_json
from src.data_loader import PROJECT_ROOT, load_config
from src.error_analysis import KEYS, NAMES, error_sets, fraction
from src.evaluation import read_json, require, verify_hash, write_frame
from src.hard_examples import CATEGORIES
from src.literature_comparison import validate_comparison, verify_project

SCENARIOS = {
    "ambiguity": "Genuinely ambiguous",
    "probable_label_error": "Probably mislabeled",
    "combined": "Combined",
}
MEASURES = ("shared", *SCENARIOS)


def construct_cohorts(masks, annotations):
    """Build nested cohorts and disjoint annotation category sets from original IDs."""
    sets = error_sets(masks)
    h4 = set.intersection(*sets.values())
    h3 = set(masks.loc[masks["models_wrong"] >= 3, "sample_id"])
    require(h4 <= h3 and masks["sample_id"].is_unique, "Invalid error mask IDs or cohorts")
    require((masks[list(KEYS)].sum(axis=1) == masks["models_wrong"]).all(), "Invalid mask frequency")
    require(annotations["sample_id"].is_unique and set(annotations["sample_id"]) == h3
            and annotations["stage_b_category"].isin(CATEGORIES).all(), "Invalid or incomplete annotations")
    categories = {
        category: set(annotations.loc[annotations["stage_b_category"] == category, "sample_id"])
        for category in CATEGORIES
    }
    return sets, {
        name: {
            "shared": cohort,
            "ambiguity": cohort & categories["genuinely_ambiguous"],
            "probable_label_error": cohort & categories["probably_mislabeled"],
            "combined": cohort & (categories["genuinely_ambiguous"] | categories["probably_mislabeled"]),
        } for name, cohort in (("H4", h4), ("H3+", h3))
    }


def model_ratios(sets, cohort):
    rows = []
    for model, errors in sets.items():
        row = dict(model=model, test_errors=len(errors))
        for measure in MEASURES:
            count = len(errors & cohort[measure])
            row[f"{measure}_count"] = count
            row[f"{measure}_percent"] = 100 * fraction(count, len(errors))
        require(row["combined_count"] == row["ambiguity_count"] + row["probable_label_error_count"]
                <= row["shared_count"] <= row["test_errors"], "Inconsistent model intersections")
        rows.append(row)
    return pd.DataFrame(rows)


def build_tables(masks, annotations):
    sets, cohorts = construct_cohorts(masks, annotations)
    primary, sensitivity = (model_ratios(sets, cohort) for cohort in cohorts.values())
    scenarios = []
    for cohort, table in zip(cohorts, (primary, sensitivity), strict=True):
        for row in table.to_dict(orient="records"):
            for letter, key in zip(("A", "B", "C"), SCENARIOS, strict=True):
                scenarios.append(dict(cohort=cohort, model=row["model"], scenario=letter, category=SCENARIOS[key],
                                      count=row[f"{key}_count"], test_errors=row["test_errors"],
                                      percent_of_model_errors=row[f"{key}_percent"]))
    frequencies = [
        dict(cohort=name, measure=key, count=len(values), test_images=len(masks),
             percent_of_test=100*fraction(len(values), len(masks)))
        for name, measures in cohorts.items() for key, values in measures.items()
    ]
    for name, measures in cohorts.items():
        pool = annotations.loc[annotations["sample_id"].isin(measures["shared"])]
        for category in ("unusual_but_readable", "uncertain"):
            count = int(pool["stage_b_category"].eq(category).sum())
            frequencies.append(dict(cohort=name, measure=category, count=count, test_images=len(masks),
                                    percent_of_test=100*fraction(count, len(masks))))
    return primary, sensitivity, pd.DataFrame(scenarios), pd.DataFrame(frequencies)


def load_verified_inputs(config):
    project = verify_project(config)
    paths = {k: PROJECT_ROOT / p for k, p in config["paths"].items()}
    m, p, a = (paths[k] for k in ("metrics", "predictions", "annotations"))
    literature = read_json(m / "literature_comparison_metadata.json")
    require(literature["verified_project_inputs_sha256"] == project["input_sha256"],
            "Phase 08 project input hashes differ")
    for field in ("literature_comparison.csv", "literature_evidence_table.csv", "literature_overlap_assessment.json"):
        verify_hash(m / field, literature["outputs"][field])
    assessment = read_json(m / "literature_overlap_assessment.json")
    validate_comparison(pd.read_csv(m / "literature_comparison.csv"),
                        pd.read_csv(m / "literature_evidence_table.csv"), assessment)
    annotations = pd.read_csv(a / "reviewed_annotations.csv")
    masks = pd.read_csv(p / "test_error_masks.csv")
    overlap = read_json(m / "error_overlap_metadata.json")
    review = read_json(m / "hard_example_analysis_metadata.json")
    inputs = dict(project["input_sha256"])
    inputs.update({v["path"]: v["sha256"] for v in overlap["outputs"].values()})
    inputs.update(review["outputs"])
    evaluation = read_json(m / "evaluation_metadata.json")
    inputs.update({v["artifact"]: v["sha256"] for v in evaluation["identity"]["models"].values()})
    archive = paths["raw_data"] / "mnist.npz"
    archive_sha = config["hard_examples"]["archive_sha256"]
    verify_hash(archive, archive_sha)
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(pd.read_csv(p / "test_predictions.csv", usecols=["y_true"])["y_true"],
                                      data["y_test"])
    inputs[archive.relative_to(PROJECT_ROOT).as_posix()] = archive_sha
    for filename in (
        "results/metrics/literature_comparison_metadata.json", "reports/literature_comparison.md",
        "results/metrics/literature_overlap_assessment.json", "results/metrics/literature_comparison.csv",
        "results/metrics/literature_evidence_table.csv",
    ):
        inputs[filename] = sha256_file(PROJECT_ROOT / filename)
    return paths, masks, annotations, inputs, assessment, project["human_summary"]


def plot_results(primary, sensitivity, path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    outputs = []

    def plot(data, columns, labels, title, filename):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        data.set_index(data["model"].map(NAMES))[columns].set_axis(labels, axis=1).plot.bar(
            ax=ax, color=["#245985", "#d98048", "#589d91"][:len(columns)],
            legend=len(columns) > 1, rot=0,
        )
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.margins(y=0.2)
        ax.set(title=title, ylabel="Percent of that classifier’s test errors", xlabel=None)
        if len(columns) > 1:
            sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
        file = path / filename
        fig.savefig(file, dpi=150)
        plt.close(fig)
        outputs.append(file)

    plot(primary, ["shared_percent"], ["H4"], "Errors on images missed by all four models", "shared_failure_ratio.png")
    plot(primary, ["combined_percent"], ["Combined"], "H4 errors in either selected human category",
         "plausible_data_related_error_ratio.png")
    plot(primary, ["ambiguity_percent", "probable_label_error_percent"], list(SCENARIOS.values())[:2],
         "H4 errors by selected human category", "ambiguity_and_probable_label_noise.png")
    comparison = primary.assign(h3plus=sensitivity["combined_percent"])
    plot(comparison, ["combined_percent", "h3plus"], ["H4", "H3+"],
         "Combined category share under two cohort definitions", "h4_vs_h3plus_sensitivity.png")
    breakdown = primary.assign(
        other_h4=primary["shared_percent"] - primary["combined_percent"],
        outside_h4=100 - primary["shared_percent"],
    )
    plot(breakdown, ["combined_percent", "other_h4", "outside_h4"],
         ["Selected H4 categories", "Other H4 categories", "Outside H4"],
         "How observed test errors are distributed across H4 groups", "error_attribution_breakdown.png")
    return outputs


def run_analysis(config=None):
    config = load_config() if config is None else config
    paths, masks, annotations, inputs, literature, human = load_verified_inputs(config)
    primary, sensitivity, scenarios, frequencies = build_tables(masks, annotations)
    require(primary["test_errors"].tolist() == [295, 1131, 163, 144]
            and primary[[f"{name}_count" for name in MEASURES]].to_numpy().tolist() == [[45, 8, 2, 10]] * 4,
            "Primary denominators or intersections differ")
    require(frequencies.iloc[:8]["count"].tolist() == [45, 8, 2, 10, 114, 23, 9, 32]
            and int(sensitivity["shared_count"].sum()) == 45 * 4 + 69 * 3,
            "H3+ membership or category frequencies differ")
    m = paths["metrics"]
    names = ("ambiguity_ceiling_primary", "ambiguity_ceiling_sensitivity",
             "ambiguity_scenario_comparison", "dataset_hard_example_frequencies")
    outputs = []
    for name, table in zip(names, (primary, sensitivity, scenarios, frequencies), strict=True):
        path = m / f"{name}.csv"
        write_frame(path, table, lineterminator="\n", na_rep="NA")
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
        outputs.append(path)
    outputs.extend(plot_results(primary, sensitivity, paths["figures"]))
    summary = m / "ambiguity_analysis_summary.json"
    sizes = frequencies.loc[frequencies["measure"].eq("shared")].set_index("cohort")["count"]
    write_json(summary, {
        "test_images": len(masks), "h4": int(sizes["H4"]),
        "exactly_three": int(sizes["H3+"] - sizes["H4"]), "h3plus": int(sizes["H3+"]),
        "primary": primary.to_dict(orient="records"), "sensitivity": sensitivity.to_dict(orient="records"),
        "probable_mislabel_initial_agreement": human["agreement_by_category"]["probably_mislabeled"],
        "literature_exact_overlap": {"h4": literature["exact_overlap_h4"], "h3plus": literature["exact_overlap_h3plus"]},
        "interpretation": "Descriptive associations in a failure-selected, single-reviewer cohort. Causes and an irreducible accuracy limit are not established.",
    })
    outputs.append(summary)
    for name, digest in inputs.items():
        verify_hash(PROJECT_ROOT / name, digest)
    write_json(m / "ambiguity_analysis_metadata.json", {
        "input_sha256": inputs,
        "outputs": {f.relative_to(PROJECT_ROOT).as_posix(): sha256_file(f) for f in outputs},
        "formulas": {"model_percent": "100 * |E_m intersect category set| / |E_m|",
                     "dataset_percent": "100 * observed category count / number of official test images"},
        "definitions": {"E_m": "Official test sample IDs misclassified by model m",
                        "H4": "Intersection of all four model error sets",
                        "H3+": "Test sample IDs misclassified by at least three models",
                        "scenarios": {k: v for k, v in zip(("A", "B", "C"), SCENARIOS.values())}},
        "zero_denominator": "Undefined percentages are explicitly NA in CSVs",
        "assumptions": ["Original labels and all human judgments remain fixed.",
                        "Probable label errors are not confirmed.", "Other H4 categories carry no causal attribution."],
        "checks": ["verified frozen inputs", "all four H4 numerators identical", "H3+ intersections are model-specific",
                   "H3+ weighted membership total verified", "CSV round trips"],
    })
    return paths


if __name__ == "__main__":
    run_analysis()
