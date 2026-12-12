"""Export the manually audited literature evidence and verified project aggregates."""

from pathlib import Path

import pandas as pd

from src.classical_models import sha256_file, write_json
from src.data_loader import PROJECT_ROOT, load_config
from src.error_analysis import build_tables, load_frozen_predictions
from src.evaluation import read_json, require, verify_hash, verify_model_metadata, verify_saved_metrics, write_frame
from src.hard_example_analysis import describe_review, join_annotations, verify_expected_responses
from src.hard_examples import import_annotations

DOI = "10.33039/ami.2021.03.015"
PUBLISHER = "https://ami.uni-eszterhazy.hu/index.php?vol=53"
PAPER = "https://ami.uni-eszterhazy.hu/uploads/papers/finalpdf/AMI_53_from125to137.pdf"
PDF_SHA256 = "2fffa6524ba7d00903e3d7aa07ad15cf311e6cbacd7c5e841a684b5e93efc533"
AUDIT_DATE = "2026-12-12"

EVIDENCE_FIELDS = ("claim_id", "claim", "evidence_source", "page_or_section", "figure_or_table",
                   "evidence_status", "interpretation_limitation")
EVIDENCE = (
    ("P01", "The study investigates model performance after treating suspected training-label noise.",
     PAPER, "pp. 125–126, Abstract and §1", "—", "verified", "The suspect cohort is training-side."),
    ("P02", "The 60,000 original training images were used alone and in training pools of 84,000 and 120,000 after augmentation. No synthetic label noise was added.",
     PAPER, "pp. 126, 131–134, §§1, 3–3.2", "Tables 1, 4, 6", "verified",
     "Image augmentation changes the training pool. The separate test set contains 10,000 images."),
    ("P03", "Tanaka alternates weight and label updates; PENCIL learns soft label distributions with backpropagation.",
     PAPER, "pp. 127–131, §§2.1–3", "Eqs. 2.1–2.2", "verified", "Algorithmic relabels are proposed labels."),
    ("P04", "The ensemble experiments average label estimates from three detectors of each type and use three CNNs for classification. The backbone has 327,242 parameters.",
     PAPER, "pp. 131, 133, 137, §§3, 3.2 and Appendix", "Table 8", "verified",
     "The detection ensemble and classification ensemble have different roles."),
    ("P05", "In the 120,000-image experiment, Tanaka and PENCIL proposed the same new label for 54 images, 24 from the original training pool.",
     PAPER, "pp. 131–132, §3.1", "Tables 1–2", "verified",
     "Agreement on a proposed class differs from Jaccard overlap between test error sets."),
    ("P06", "Figure 2 shows four training images found by both methods, with proposals 3→5, 5→3, 9→4 and 5→6.",
     PAPER, "pp. 131–132, §3.1", "Figure 2", "verified",
     "No canonical indices or per-panel original/augmented provenance are supplied; scores are model outputs."),
    ("P07", "Figures 1 and 2 reuse the same four embedded RGB panel rasters in the same order.",
     "Supplied PDF, embedded raster audit", "pp. 126, 132, §§1, 3.1", "Figures 1–2", "verified",
     "Matching PDF raster bytes establishes panel reuse, not an original MNIST index or a held-out match."),
    ("P08", "The 30-repeat single-CNN deletion experiment raised the observed minimum and narrowed the range, without improving the mean or maximum.",
     PAPER, "pp. 132–133, §3.1", "Table 3", "verified",
     "Extrema are descriptive and depend on the repetitions."),
    ("P09", "Ensemble mean accuracies before treatment, after relabeling, and after deletion were 99.663%, 99.675%, 99.673% for 84,000 training items and 99.647%, 99.654%, 99.658% for 60,000.",
     PAPER, "p. 134, §3.2", "Tables 5 and 7", "verified",
     "These are paper-internal test accuracy means; the table order does not support universal superiority of deletion."),
    ("P10", "The all-six detector ensemble flagged 21 examples with the original 60,000-image training pool.",
     PAPER, "p. 134, §3.2", "Table 6", "verified",
     "A detector flag is neither adjudicated label error nor an estimate of test prevalence."),
    ("P11", "The authors caution that relabeling can mislead training and that deleting examples loses information.",
     PAPER, "p. 135, §4", "—", "verified", "Small performance changes do not authenticate individual labels."),
    ("P12", "No usable canonical per-image identifiers, suspect list or linked supplement were located in the paper or targeted public search.",
     "Full PDF; publisher volume; title/DOI repository search", "pp. 125–137; especially §§1, 3.1–3.2",
     "Figures 1–2; Tables 1–2, 4, 6", "unavailable",
     "Search scope is bounded; this does not establish that no unpublished list exists."),
    ("O01", "Frozen held-out model metrics and the all-four, exactly-three and at-least-one counts were checked.",
     "Phase 05 predictions and metrics; Phase 06 frequency CSV", "Held-out test cohort", "—", "verified",
     "Four classifiers used independently; the overlap is descriptive."),
    ("O02", "The 114 finalized human reviews retain the original one-reviewer judgments and locked interpretations.",
     "Phase 07B finalized export, joined table and analysis metadata", "H4, exactly three, H3+", "—", "verified",
     "Probable mislabels are unconfirmed and the sample is selected on failures."),
)

COMPARISON_FIELDS = ("dimension", "reference_study", "our_project", "claim_ids", "comparability")
COMPARISON = (
    ("Objective", "Assess training-label treatment and downstream CNN generalization.", "Describe held-out shared errors and human judgments.", "P01,O01,O02", "Different questions."),
    ("Dataset partition", "60,000 original training samples; augmented pools of 84,000 and 120,000; separate 10,000 test samples.", "Stratified 50,000/10,000 development split inside official training; 60,000 final fit; separate official test set.", "P02,O01", "The suspicious and reviewed cohorts come from different partitions."),
    ("Suspicion rule", "Flag changed label proposals; compare detector agreement on the replacement class.", "Select test images missed by four or at least three frozen models.", "P03,P05,O01", "Training relabel proposal and test misclassification are distinct events."),
    ("Models", "CNN backbone for detection and downstream classification.", "KNN, Decision Tree, SVM and a small LeNet-inspired CNN.", "P04,O01", "Architectures, compute and objectives differ."),
    ("Ensembles", "Separate detector and CNN classifier ensembles.", "Separate model outputs, with no ensemble prediction.", "P04,O01", "Agreement is an analysis outcome here."),
    ("Error identification", "Compare training relabel proposals and after-treatment test accuracy.", "Compare official test labels to saved model predictions; use Jaccard and exact failure patterns.", "P05,P08,O01", "No shared denominator or intervention."),
    ("Label-noise premise", "Suspects motivate training relabeling or deletion; no synthetic label flips.", "Labels remain untouched; category judgments are descriptive.", "P02,P11,O02", "Neither flags nor judgments independently confirm labels."),
    ("Human assessment", "Figures illustrate detector proposals; no blinded human adjudication protocol is described.", "One reviewer locks an interpretation before seeing the original label.", "P06,P12,O02", "Scores and subjective confidence use different scales."),
    ("Metrics", "Detector counts, same-proposal intersections and repeated test accuracy.", "Test accuracy, macro F1, errors, Jaccard and category counts.", "P05,P08,P09,O01,O02", "Compare each endpoint within its own design."),
    ("Outcomes", "Single-CNN mean/max did not improve in §3.1; ensemble means changed slightly in §3.2.", "45 all-four failures and 114 reviewed H3+ images.", "P08,P09,O01,O02", "Performance changes and sample descriptions answer different questions."),
    ("Reproducibility", "Paper reports methods, settings and aggregate tables; no usable sample IDs were located.", "Frozen predictions and review mapping verify project identities internally.", "P04,P12,O01,O02", "Exact cross-study sample overlap is unavailable."),
    ("Limitations", "Relabeling or deletion can remove or distort useful signal.", "One reviewer, sparse notes, unconfirmed probable mislabels and failure-selected test cases.", "P11,O02", "Neither evidence establishes dataset-wide noise prevalence or irreducibility."),
)

OVERLAP = {
    "status": "unverifiable",
    "statement": "Exact sample-level overlap: Not verifiable from the available evidence.",
    "exact_overlap_h4": None,
    "exact_overlap_h3plus": None,
    "verified_exact_matches": [],
    "reference_partition": "training",
    "project_partition": "test",
    "partition_incompatible_for_same_sample_id": True,
    "missing_identifiers": ["canonical MNIST index", "per-panel original/augmented provenance", "indexed suspect list"],
    "qualitative_similarity": "Both studies present digits whose appearance can support questioning the recorded label; resemblance does not establish identity.",
    "within_paper_verification": "All four embedded RGB panel raster hashes match in Figures 1 and 2, in order; this is not a dataset identity match.",
    "locations": ["p. 126 §1 Figure 1", "pp. 131–132 §3.1 Figure 2 and Tables 1–2"],
}


def validate_comparison(comparison, evidence, overlap):
    require(tuple(comparison.columns) == COMPARISON_FIELDS and tuple(evidence.columns) == EVIDENCE_FIELDS,
            "Incomplete comparison or evidence fields")
    ids = set(evidence["claim_id"])
    require(len(ids) == len(evidence) and not evidence.isna().any().any()
            and all(isinstance(value, str) and value.strip() for value in evidence.to_numpy().flat),
            "Evidence references must be complete and unique")
    require(all(set(row.split(",")) <= ids for row in comparison["claim_ids"]), "Unreferenced comparison claim")
    require(overlap["reference_partition"] == "training" and overlap["project_partition"] == "test",
            "Incorrect reference or project cohort")
    require(overlap["status"] == "unverifiable" and overlap["exact_overlap_h4"] is None
            and overlap["exact_overlap_h3plus"] is None and overlap["verified_exact_matches"] == [],
            "Unsupported exact-match claim; cross-study overlap is unknown")


def verify_project(config):
    paths = {k: PROJECT_ROOT / p for k, p in config["paths"].items()}
    m, p, a = (paths[k] for k in ("metrics", "predictions", "annotations"))
    pred = p / "test_predictions.csv"
    expected = config["error_overlap"]
    frame = load_frozen_predictions(pred, expected["prediction_sha256"], config["dataset"]["official_test_size"],
                                    expected["expected_errors"])
    evaluation = read_json(m / "evaluation_metadata.json")
    require(evaluation["prediction_sha256"] == expected["prediction_sha256"], "Phase 05 provenance mismatch")
    verify_saved_metrics(frame, m, evaluation["test_prediction_seconds"])
    split = paths["processed_data"] / "split_indices.npz"
    verify_hash(split, config["evaluation"]["split_sha256"])
    models = verify_model_metadata(config, m, paths["models"], config["evaluation"]["split_sha256"])
    require(models == evaluation["identity"]["models"], "Phase 05 model provenance mismatch")
    overlap_path = m / "error_overlap_metadata.json"
    verify_hash(overlap_path, config["hard_examples"]["overlap_metadata_sha256"])
    overlap_meta = read_json(overlap_path)
    for record in overlap_meta["outputs"].values():
        verify_hash(PROJECT_ROOT / record["path"], record["sha256"])
    tables, _ = build_tables(frame)
    frequency = pd.read_csv(m / "error_frequency.csv")
    pd.testing.assert_frame_equal(frequency, tables["error_frequency"], check_dtype=False)
    require(frequency["images"].tolist() == [8713, 1000, 173, 69, 45], "Incorrect overlap counts")
    masks = tables["test_error_masks"]

    review_meta = read_json(m / "hard_example_analysis_metadata.json")
    export, mapping_path, progress = PROJECT_ROOT / "completed_annotations.json", a / "review_id_mapping.csv", a / "review_progress.json"
    for name, path in (("export", export), ("mapping", mapping_path), ("progress", progress)):
        verify_hash(path, review_meta["input_sha256"][name])
    verify_hash(export, config["hard_examples"]["completed_annotations_sha256"])
    state = import_annotations(export, mapping_path, progress)
    require(state == read_json(progress), "Finalized human evidence differs")
    verify_expected_responses(state, 114)
    joined = join_annotations(state, pd.read_csv(mapping_path), frame, masks)
    for path, digest in review_meta["outputs"].items():
        verify_hash(PROJECT_ROOT / path, digest)
    text = {column: str for column in joined if column.startswith(("stage_a_", "stage_b_"))}
    pd.testing.assert_frame_equal(pd.read_csv(a / "reviewed_annotations.csv", dtype=text, keep_default_na=False), joined)
    review_tables, summary = describe_review(joined)
    categories = pd.read_csv(m / "hard_example_category_counts.csv")
    pd.testing.assert_frame_equal(categories, review_tables["hard_example_category_counts"], check_dtype=False)
    require(categories["count"].tolist() == [8, 15, 2, 20, 15, 31, 7, 16, 23, 46, 9, 36],
            "Incorrect human category counts")
    return {
        "test_metrics": pd.read_csv(m / "model_comparison.csv"),
        "frequency": frequency, "categories": categories, "human_summary": summary,
        "input_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in
                         (pred, split, overlap_path, m / "evaluation_metadata.json",
                          m / "hard_example_analysis_metadata.json", m / "hard_example_category_counts.csv",
                          m / "model_comparison.csv", m / "error_frequency.csv", export, mapping_path, progress)},
    }


def write_comparison(output, project):
    comparison = pd.DataFrame(COMPARISON, columns=COMPARISON_FIELDS)
    evidence = pd.DataFrame(EVIDENCE, columns=EVIDENCE_FIELDS)
    validate_comparison(comparison, evidence, OVERLAP)
    files = [output / f"literature_{suffix}" for suffix in
             ("comparison.csv", "evidence_table.csv", "overlap_assessment.json")]
    write_frame(files[0], comparison, lineterminator="\n")
    write_frame(files[1], evidence, lineterminator="\n")
    write_json(files[2], OVERLAP)
    write_json(output / "literature_comparison_metadata.json", {
        "source": {"doi": DOI, "publisher_index": PUBLISHER, "publisher_pdf": PAPER, "audited_on": AUDIT_DATE,
                   "local_pdf_sha256": PDF_SHA256, "pages_inspected": "125–137",
                   "visual_audit": ["Figure 1 p. 126", "Figure 2 p. 132"],
                   "embedded_panel_payloads_identical_in_figure_order": 4,
                   "pdf_attachments": 0},
        "verified_project_inputs_sha256": project["input_sha256"],
        "outputs": {p.name: sha256_file(p) for p in files},
        "manual_source_audit_required": True,
    })
    return comparison, evidence, OVERLAP


def run_comparison(pdf_path=None):
    if pdf_path is not None:
        verify_hash(Path(pdf_path), PDF_SHA256)
    config = load_config()
    project = verify_project(config)
    return project, write_comparison(PROJECT_ROOT / config["paths"]["metrics"], project)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="Verify the exact local PDF used for the manual audit")
    _, (_, _, overlap) = run_comparison(parser.parse_args().pdf)
    print(overlap["statement"])
