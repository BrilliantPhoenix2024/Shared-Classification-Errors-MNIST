"""Structural tests supporting, but not replacing, the manual literature audit."""

import json

import pandas as pd
import pytest

from src import literature_comparison as lc


def audited_tables():
    return (pd.DataFrame(lc.COMPARISON, columns=lc.COMPARISON_FIELDS),
            pd.DataFrame(lc.EVIDENCE, columns=lc.EVIDENCE_FIELDS))


@pytest.mark.parametrize("patch", [
    {"exact_overlap_h4": 0},
    {"exact_overlap_h3plus": 1},
    {"verified_exact_matches": [{"sample_id": 14}]},
    {"reference_partition": "test"},
    {"project_partition": "validation"},
])
def test_reject_unsupported_overlap_or_split(patch):
    with pytest.raises(ValueError):
        lc.validate_comparison(*audited_tables(), {**lc.OVERLAP, **patch})


def test_reject_missing_evidence_and_unreferenced_claim():
    comparison, evidence = audited_tables()
    lc.validate_comparison(comparison, evidence, lc.OVERLAP)
    with pytest.raises(ValueError, match="complete"):
        lc.validate_comparison(comparison, evidence.assign(page_or_section=""), lc.OVERLAP)
    with pytest.raises(ValueError, match="Unreferenced"):
        lc.validate_comparison(comparison.assign(claim_ids="X01"), evidence, lc.OVERLAP)


def test_exports_are_consistent_and_leave_inputs_unchanged(tmp_path):
    upstream = tmp_path / "synthetic_prior_metrics.csv"
    original = b"model,test_accuracy,test_errors\nknn,0.9,1\n"
    upstream.write_bytes(original)
    digest = lc.sha256_file(upstream)
    lc.write_comparison(tmp_path / "phase08", {"input_sha256": {upstream.name: digest}})
    out = tmp_path / "phase08"
    metadata = json.loads((out / "literature_comparison_metadata.json").read_text())
    assert metadata["verified_project_inputs_sha256"] == {upstream.name: digest}
    assert upstream.read_bytes() == original
    assert len(metadata["outputs"]) == 3
    for name, checksum in metadata["outputs"].items():
        assert lc.sha256_file(out / name) == checksum
    actual = json.loads((out / "literature_overlap_assessment.json").read_text())
    assert actual["status"] == "unverifiable" and actual["exact_overlap_h4"] is None
    comparison, evidence = audited_tables()
    pd.testing.assert_frame_equal(pd.read_csv(out / "literature_comparison.csv"), comparison)
    pd.testing.assert_frame_equal(pd.read_csv(out / "literature_evidence_table.csv"), evidence)
