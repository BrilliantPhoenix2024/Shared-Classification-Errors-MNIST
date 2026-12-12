"""Synthetic set arithmetic and output checks for the Phase 09 analysis."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import ambiguity_analysis as aa
from src.error_analysis import error_masks


@pytest.fixture
def reviewed():
    # Synthetic cohorts include an H3+ row that each model gets right.
    codes = [15, 15, 7, 11, 13, 14, 1, 0]
    labels = np.arange(len(codes))
    predictions = pd.DataFrame({"sample_id": labels, "y_true": labels})
    for i, key in enumerate(aa.KEYS):
        predictions[key] = (labels + [bool(code & (1 << i)) for code in codes]) % 10
    annotations = pd.DataFrame({
        "sample_id": [0, 1, 2, 3, 4, 5],
        "stage_b_category": ["genuinely_ambiguous", "probably_mislabeled", "genuinely_ambiguous",
                             "probably_mislabeled", "uncertain", "unusual_but_readable"],
    })
    return predictions, annotations


def test_primary_and_model_specific_secondary_intersections(reviewed):
    predictions, annotations = reviewed
    original = predictions.copy(deep=True)
    original_annotations = annotations.copy(deep=True)
    masks = error_masks(predictions)
    sets, cohorts = aa.construct_cohorts(masks, annotations)
    assert cohorts["H4"] == {"shared": {0, 1}, "ambiguity": {0}, "probable_label_error": {1}, "combined": {0, 1}}
    assert sets["cnn"] & cohorts["H3+"]["ambiguity"] == {0}
    assert sets["svm"] & cohorts["H3+"]["probable_label_error"] == {1}
    primary, sensitivity, scenarios, frequency = aa.build_tables(masks, annotations)
    assert primary["test_errors"].tolist() == [6, 5, 5, 5]
    assert primary[["shared_count", "ambiguity_count", "probable_label_error_count", "combined_count"]].values.tolist() == [[2, 1, 1, 2]] * 4
    np.testing.assert_allclose(primary["combined_percent"], [100*2/6, 40, 40, 40])
    assert sensitivity["shared_count"].tolist() == [5, 5, 5, 5]
    assert sensitivity["combined_count"].tolist() == [4, 4, 3, 3]
    assert len(scenarios) == 24 and set(scenarios["scenario"]) == {"A", "B", "C"}
    assert frequency.query("cohort == 'H3+' and measure == 'combined'")["percent_of_test"].item() == 50
    pd.testing.assert_frame_equal(predictions, original)
    pd.testing.assert_frame_equal(annotations, original_annotations)


def test_empty_denominator_and_input_validation(reviewed):
    empty = aa.model_ratios({"cnn": set()}, dict.fromkeys(aa.MEASURES, set())).iloc[0]
    assert empty["test_errors"] == empty["shared_count"] == 0
    assert np.isnan(empty["combined_percent"])
    predictions, annotations = reviewed
    masks = error_masks(predictions)
    with pytest.raises(ValueError, match="incomplete"):
        aa.construct_cohorts(masks, annotations.iloc[:-1])
    with pytest.raises(ValueError, match="annotations"):
        aa.construct_cohorts(masks, annotations.assign(stage_b_category="invented"))
    with pytest.raises(ValueError, match="frequency"):
        aa.construct_cohorts(masks.assign(models_wrong=4), annotations)


def test_plot_outputs_and_numerical_reproducibility(reviewed, tmp_path):
    predictions, annotations = reviewed
    primary, sensitivity, _, _ = aa.build_tables(error_masks(predictions), annotations)
    path = tmp_path / "synthetic.csv"
    aa.write_frame(path, primary)
    pd.testing.assert_frame_equal(pd.read_csv(path), primary, check_dtype=False)
    figures = aa.plot_results(primary, sensitivity, tmp_path)
    assert len(set(figures)) == 5
    for path in figures:
        checksum = aa.sha256_file(path)
        aa.verify_hash(path, checksum)
        with Image.open(path) as figure:
            figure.verify()
