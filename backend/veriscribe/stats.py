"""Statistical analysis: t-CI across seeds, paired bootstrap, non-inferiority, Cohen's kappa, audit export, H1-H4."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import cohen_kappa_score

from .gating import contains_comparison_word


def mean_ci_t(values: Sequence[float], confidence: float = 0.95) -> Dict[str, Any]:
    """Compute mean and Student-t confidence interval across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": None, "std": None, "ci_low": None, "ci_high": None, "n": 0}
    mean = float(np.mean(arr))
    if n == 1:
        return {
            "mean": round(mean, 5),
            "std": 0.0,
            "ci_low": round(mean, 5),
            "ci_high": round(mean, 5),
            "n": 1,
            "note": "Single seed — CI undefined (width 0).",
        }
    std = float(np.std(arr, ddof=1))
    se = std / np.sqrt(n)
    t_crit = float(scipy_stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
    margin = t_crit * se
    return {
        "mean": round(mean, 5),
        "std": round(std, 5),
        "ci_low": round(mean - margin, 5),
        "ci_high": round(mean + margin, 5),
        "n": int(n),
    }


def paired_bootstrap_diff(
    a_values: Sequence[float],
    b_values: Sequence[float],
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap CI for mean(A - B) across test cases."""
    a = np.asarray(a_values, dtype=np.float64)
    b = np.asarray(b_values, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have equal length, got {len(a)} vs {len(b)}.")
    if len(a) == 0:
        return {"diff_mean": None, "ci_low": None, "ci_high": None, "p_value_two_sided": None, "n": 0}

    diffs = a - b
    obs_mean = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        boot_means[i] = np.mean(diffs[sample_idx])

    alpha = 1.0 - confidence
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "diff_mean": round(obs_mean, 5),
        "ci_low": round(ci_low, 5),
        "ci_high": round(ci_high, 5),
        "p_value_two_sided": round(p_two, 5),
        "n": int(n),
        "n_bootstrap": int(n_bootstrap),
    }


def non_inferiority_test(
    candidate_values: Sequence[float],
    reference_values: Sequence[float],
    delta: float = 0.01,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap non-inferiority test: H0: mean(candidate - reference) < -delta."""
    if delta < 0:
        raise ValueError("Non-inferiority margin delta must be non-negative.")
    res = paired_bootstrap_diff(
        candidate_values,
        reference_values,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )
    passed = bool(res["ci_low"] is not None and res["ci_low"] >= -float(delta))
    res["delta"] = float(delta)
    res["non_inferior"] = passed
    return res


def compute_cohens_kappa_from_csv(
    csv_path: str | Path,
    rater_a_col: str = "judgement_a",
    rater_b_col: str = "judgement_b",
) -> Dict[str, Any]:
    """Compute Cohen's kappa between two radiologist audit columns in a CSV file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audit CSV not found: {path}")
    labels_a: List[str] = []
    labels_b: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            a = str(row.get(rater_a_col, "")).strip()
            b = str(row.get(rater_b_col, "")).strip()
            if a and b:
                labels_a.append(a)
                labels_b.append(b)
    if not labels_a:
        raise ValueError(f"No paired non-empty judgements found in {path} ({rater_a_col}, {rater_b_col}).")
    kappa = float(cohen_kappa_score(labels_a, labels_b))
    agreement = float(np.mean([a == b for a, b in zip(labels_a, labels_b)]))
    return {
        "n_paired": len(labels_a),
        "cohens_kappa": round(kappa, 4),
        "percent_agreement": round(100.0 * agreement, 2),
    }


def export_audit_csv(
    predictions: Sequence[Dict[str, Any]],
    comparison_words: Sequence[str],
    output_path: str | Path,
    sample_size: int = 385,
    seed: int = 42,
) -> Dict[str, Any]:
    """Export a random sample of comparison sentences for human radiologist auditing.

    Output columns: case_id, sentence, prior_given, judgement
    """
    candidates: List[Dict[str, Any]] = []
    for pred in predictions:
        text = str(pred.get("generated_report", "") or "")
        sents = re.split(r"(?<=[.!?])\s+|\n+", text)
        for s in sents:
            st = s.strip()
            if st and contains_comparison_word(st, comparison_words):
                candidates.append(
                    {
                        "case_id": pred.get("case_id", ""),
                        "sentence": st,
                        "prior_given": int(pred.get("gate", 0)),
                        "judgement": "",  # left blank for human annotator
                    }
                )

    rng = np.random.default_rng(seed)
    if len(candidates) > sample_size:
        chosen_idx = rng.choice(len(candidates), size=sample_size, replace=False)
        selected = [candidates[int(i)] for i in sorted(chosen_idx)]
    else:
        selected = candidates

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "sentence", "prior_given", "judgement"])
        writer.writeheader()
        writer.writerows(selected)

    return {
        "output_path": str(out.resolve()),
        "total_comparison_sentences_found": len(candidates),
        "exported_sample_size": len(selected),
    }


def evaluate_hypotheses(
    c0_metrics: Dict[str, Any],
    c5_metrics: Dict[str, Any],
    c5_shuffled_metrics: Optional[Dict[str, Any]] = None,
    c5_blank_metrics: Optional[Dict[str, Any]] = None,
    c5_oracle_kg_metrics: Optional[Dict[str, Any]] = None,
    delta: float = 0.01,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Automatically evaluate pre-registered hypotheses H1-H4 strictly from measured outputs.

    H1: CI of UCR(C0) - UCR(C5) > 0
    H2: Lower bound of F1(C5) - F1(C0) >= -delta
    H3: CI of IDG > 0 (shuffled and/or blank image control)
    H4: F1 with G_gt exceeds F1 with G_pred (diagnostic teacher leakage gap)
    """
    h1_res = paired_bootstrap_diff(
        c0_metrics["per_case_ucr"],
        c5_metrics["per_case_ucr"],
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )
    h1_supported = bool(h1_res["ci_low"] is not None and h1_res["ci_low"] > 0.0)

    h2_res = non_inferiority_test(
        c5_metrics["per_case_f1"],
        c0_metrics["per_case_f1"],
        delta=delta,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )
    h2_supported = bool(h2_res["non_inferior"])

    # H3: Image-Dependence Gap
    h3_details: Dict[str, Any] = {}
    h3_supported: Optional[bool] = None
    if c5_shuffled_metrics is not None:
        idg_shuf = paired_bootstrap_diff(
            c5_metrics["per_case_f1"],
            c5_shuffled_metrics["per_case_f1"],
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=seed,
        )
        idg_shuf["macro_or_micro_gap"] = round(
            float(c5_metrics["primary_chexbert_f1"]) - float(c5_shuffled_metrics["primary_chexbert_f1"]), 5
        )
        h3_details["shuffled_image"] = idg_shuf
        h3_supported = bool(idg_shuf["ci_low"] is not None and idg_shuf["ci_low"] > 0.0)
    if c5_blank_metrics is not None:
        idg_blank = paired_bootstrap_diff(
            c5_metrics["per_case_f1"],
            c5_blank_metrics["per_case_f1"],
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=seed,
        )
        idg_blank["macro_or_micro_gap"] = round(
            float(c5_metrics["primary_chexbert_f1"]) - float(c5_blank_metrics["primary_chexbert_f1"]), 5
        )
        h3_details["blank_image"] = idg_blank
        blank_ok = bool(idg_blank["ci_low"] is not None and idg_blank["ci_low"] > 0.0)
        h3_supported = (h3_supported and blank_ok) if h3_supported is not None else blank_ok

    # H4: Diagnostic teacher leakage gap (G_gt - G_pred)
    h4_details: Optional[Dict[str, Any]] = None
    h4_supported: Optional[bool] = None
    if c5_oracle_kg_metrics is not None:
        gap = paired_bootstrap_diff(
            c5_oracle_kg_metrics["per_case_f1"],
            c5_metrics["per_case_f1"],
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=seed,
        )
        gap["primary_f1_gap"] = round(
            float(c5_oracle_kg_metrics["primary_chexbert_f1"]) - float(c5_metrics["primary_chexbert_f1"]), 5
        )
        gap["note"] = "Diagnostic leakage audit ONLY; G_gt is never used in any reported VERISCRIBE score."
        h4_details = gap
        h4_supported = bool(gap["ci_low"] is not None and gap["ci_low"] > 0.0)

    def _status(flag: Optional[bool]) -> str:
        if flag is None:
            return "not_evaluated"
        return "supported" if flag else "not_supported"

    return {
        "alpha": round(1.0 - confidence, 4),
        "confidence_level": confidence,
        "non_inferiority_delta": delta,
        "note": "Computed strictly from measured test-set evaluation outputs. Per-case F1 uses sample F1 over 14 observations.",
        "H1": {
            "statement": "CI of UCR(C0) - UCR(C5) > 0",
            "status": _status(h1_supported),
            "result": h1_res,
        },
        "H2": {
            "statement": f"Lower bound of F1(C5) - F1(C0) >= -{delta}",
            "status": _status(h2_supported),
            "result": h2_res,
        },
        "H3": {
            "statement": "CI of IDG (F1(x) - F1(control)) > 0",
            "status": _status(h3_supported),
            "result": h3_details,
        },
        "H4": {
            "statement": "F1 with G_gt exceeds F1 with G_pred (teacher leakage gap)",
            "status": _status(h4_supported),
            "result": h4_details,
        },
    }
