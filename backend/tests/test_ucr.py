"""Unit tests for UCR and exact prior/unchanged report rates."""

from __future__ import annotations

import pytest

from veriscribe.metrics import compute_ucr, compute_word_rates_percent


def test_ucr_only_counts_g0_cases():
    words = ["unchanged", "prior", "improved"]
    reports = [
        "Cardiac silhouette is unchanged.",      # g=0 -> unsupported (1)
        "No acute cardiopulmonary disease.",     # g=0 -> supported/clean (0)
        "Improved compared with prior study.",   # g=1 -> excluded from D0
        "Lungs remain clear without effusion.",  # g=0 -> clean (0)
    ]
    gates = [0, 0, 1, 0]
    res = compute_ucr(reports, comparison_words=words, gates=gates)
    assert res["n_d0"] == 3
    assert res["unsupported_count"] == 1
    assert res["ucr"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert res["per_case_flags"] == [1, 0, 0]


def test_ucr_all_g1_returns_zero():
    res = compute_ucr(["Unchanged from prior."], ["unchanged", "prior"], gates=[1])
    assert res["n_d0"] == 0
    assert res["ucr"] == 0.0


def test_ucr_gate_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_ucr(["Normal."], ["prior"], gates=[0, 1])


def test_prior_and_unchanged_word_rates_percent():
    reports = [
        "Heart size is unchanged from prior.",
        "No prior films available.",
        "Clear lungs, no effusion.",
        "Stable appearance.",
    ]
    rates = compute_word_rates_percent(reports)
    assert rates["prior"] == pytest.approx(50.0)
    assert rates["unchanged"] == pytest.approx(25.0)
