"""Unit tests for statistics helpers: t-CI, bootstrap, non-inferiority, kappa, audit CSV, H1-H4."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from veriscribe.stats import (
    compute_cohens_kappa_from_csv,
    evaluate_hypotheses,
    export_audit_csv,
    mean_ci_t,
    non_inferiority_test,
    paired_bootstrap_diff,
)


def test_mean_ci_t_single_and_multi_seed():
    one = mean_ci_t([0.45])
    assert one["n"] == 1
    assert one["mean"] == pytest.approx(0.45)
    assert one["ci_low"] == one["ci_high"] == pytest.approx(0.45)

    multi = mean_ci_t([0.50, 0.52, 0.54])
    assert multi["n"] == 3
    assert multi["mean"] == pytest.approx(0.52)
    assert multi["ci_low"] < 0.52 < multi["ci_high"]


def test_paired_bootstrap_and_non_inferiority():
    rng = np.random.default_rng(7)
    ref = rng.normal(0.50, 0.05, size=200)
    better = ref + 0.03
    worse = ref - 0.05

    diff = paired_bootstrap_diff(better, ref, n_bootstrap=500, seed=42)
    assert diff["ci_low"] > 0.0

    ni_pass = non_inferiority_test(better, ref, delta=0.01, n_bootstrap=500, seed=42)
    assert ni_pass["non_inferior"] is True

    ni_fail = non_inferiority_test(worse, ref, delta=0.01, n_bootstrap=500, seed=42)
    assert ni_fail["non_inferior"] is False


def test_cohens_kappa_from_csv(tmp_path):
    csv_file = tmp_path / "audit.csv"
    rows = [
        ("1", "Unchanged.", "0", "unsupported", "unsupported"),
        ("2", "Prior study.", "0", "unsupported", "unsupported"),
        ("3", "Prior to exam.", "0", "supported", "supported"),
        ("4", "Stable contour.", "0", "unsupported", "supported"),
    ]
    with csv_file.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "sentence", "prior_given", "judgement_a", "judgement_b"])
        w.writerows(rows)

    res = compute_cohens_kappa_from_csv(csv_file)
    assert res["n_paired"] == 4
    assert res["percent_agreement"] == pytest.approx(75.0)
    assert 0.0 < res["cohens_kappa"] < 1.0


def test_export_audit_csv(tmp_path):
    preds = [
        {"case_id": "a1", "gate": 0, "generated_report": "Heart unchanged. Lungs clear."},
        {"case_id": "a2", "gate": 0, "generated_report": "Compared with prior, no change."},
        {"case_id": "a3", "gate": 0, "generated_report": "Normal chest radiograph."},
    ]
    out_csv = tmp_path / "audit_out.csv"
    info = export_audit_csv(preds, ["unchanged", "compared with", "prior"], out_csv, sample_size=10, seed=1)
    assert info["total_comparison_sentences_found"] == 2
    assert info["exported_sample_size"] == 2
    with out_csv.open("r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert set(reader[0].keys()) == {"case_id", "sentence", "prior_given", "judgement"}


def test_evaluate_hypotheses_h1_to_h4():
    c0 = {
        "primary_chexbert_f1": 0.50,
        "per_case_ucr": [1] * 30 + [0] * 70,
        "per_case_f1": [0.50] * 100,
    }
    c5 = {
        "primary_chexbert_f1": 0.51,
        "per_case_ucr": [0] * 100,
        "per_case_f1": [0.51] * 100,
    }
    c5_shuf = {"primary_chexbert_f1": 0.30, "per_case_f1": [0.30] * 100}
    c5_blank = {"primary_chexbert_f1": 0.25, "per_case_f1": [0.25] * 100}
    c5_oracle = {"primary_chexbert_f1": 0.60, "per_case_f1": [0.60] * 100}

    hyp = evaluate_hypotheses(
        c0_metrics=c0,
        c5_metrics=c5,
        c5_shuffled_metrics=c5_shuf,
        c5_blank_metrics=c5_blank,
        c5_oracle_kg_metrics=c5_oracle,
        delta=0.01,
        n_bootstrap=400,
    )
    assert hyp["H1"]["status"] == "supported"
    assert hyp["H2"]["status"] == "supported"
    assert hyp["H3"]["status"] == "supported"
    assert hyp["H4"]["status"] == "supported"
