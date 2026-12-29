"""Aggregate evaluations, compare VERISCRIBE vs baselines & published ConDistill, emit honest verdict."""

from __future__ import annotations

import argparse
import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .gating import load_comparison_words
from .metrics import compute_idg, evaluate_prediction_payload
from .stats import evaluate_hypotheses, export_audit_csv, mean_ci_t
from .utils import (
    ensure_dir,
    load_config,
    load_json,
    resolve_path,
    save_json,
    setup_logging,
)

logger = logging.getLogger("veriscribe")


def _verdict_vs_ref(
    measured: float,
    ci_low: Optional[float],
    ci_high: Optional[float],
    published: float,
    lower_is_better: bool,
    comparable: bool,
) -> str:
    if not comparable:
        return "not comparable"
    lo = measured if ci_low is None else ci_low
    hi = measured if ci_high is None else ci_high
    if lower_is_better:
        if hi < published:
            return "better"
        if lo > published:
            return "worse"
        return "similar (within CI)"
    if lo > published:
        return "better"
    if hi < published:
        return "worse"
    return "similar (within CI)"


def _build_honest_verdict_text(
    validity: Dict[str, Any],
    summary_by_cond: Dict[str, Any],
    hypotheses: Optional[Dict[str, Any]],
    condistill_rows: List[Dict[str, Any]],
) -> str:
    lines: List[str] = []
    if validity["same_dataset_same_split_same_metric"]:
        lines.append(
            "Direct comparison with published ConDistill numbers is VALID (official MIMIC-CXR split, CXR-PRO, official CheXbert)."
        )
    else:
        lines.append(
            "Direct comparison with published ConDistill numbers is REFERENCE ONLY (NOT comparable): "
            + "; ".join(validity["incomparability_reasons"])
            + "."
        )

    c0 = summary_by_cond.get("C0")
    c5 = summary_by_cond.get("C5")
    if c0 and c5:
        ucr_diff = c0["ucr"]["mean"] - c5["ucr"]["mean"]
        f1_diff = c5["primary_chexbert_f1"]["mean"] - c0["primary_chexbert_f1"]["mean"]
        ucr_dir = "reduced" if ucr_diff > 0 else ("increased" if ucr_diff < 0 else "did not change")
        f1_dir = "higher" if f1_diff > 0 else ("lower" if f1_diff < 0 else "equal")
        lines.append(
            f"Against our own measured baseline C0, VERISCRIBE C5 {ucr_dir} UCR by {abs(ucr_diff):.4f} "
            f"(C0={c0['ucr']['mean']:.4f}, C5={c5['ucr']['mean']:.4f}) and achieved {f1_dir} CheXbert F1 "
            f"by {abs(f1_diff):.4f} (C0={c0['primary_chexbert_f1']['mean']:.4f}, C5={c5['primary_chexbert_f1']['mean']:.4f})."
        )
    if hypotheses:
        lines.append(
            "Pre-registered hypotheses: "
            + ", ".join(f"{h}={hypotheses[h]['status']}" for h in ("H1", "H2", "H3", "H4"))
            + "."
        )
    for row in condistill_rows:
        if row["metric"] == "CheXbert F1" and row["verdict_vs_condistill"] != "not comparable":
            lines.append(
                f"On the same benchmark, C5 CheXbert F1 ({row['veriscribe_c5']}) vs published ConDistill "
                f"({row['condistill_published']}) is verdict='{row['verdict_vs_condistill']}'."
            )
    lines.append("Reminder: Research prototype only — NOT for clinical use.")
    return " ".join(lines)


def run_comparison_pipeline(cfg: Dict[str, Any], split: str = "test") -> Dict[str, Any]:
    """Evaluate all generated prediction files, compute stats/H1-H4, and compare with ConDistill."""
    results_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["results_dir"]))
    pred_dir = results_dir / "predictions"
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"No predictions directory found at {pred_dir}. Run generation first.")

    comp_words = load_comparison_words(resolve_path(cfg, cfg["paths"]["comparison_words"]))
    published = load_json(resolve_path(cfg, cfg["paths"]["published_condistill"]))
    eval_cfg = cfg["evaluation"]
    ckpt_path = resolve_path(cfg, cfg["paths"]["chexbert_checkpoint"])
    primary_key = eval_cfg.get("primary_chexbert_f1", "macro")
    conf_level = float(eval_cfg.get("confidence_level", 0.95))
    n_boot = int(eval_cfg.get("bootstrap_samples", 2000))
    delta = float(eval_cfg.get("non_inferiority_delta", 0.01))

    # Load preprocessing metadata to assess exact validity vs ConDistill
    proc_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    dataset_name = cfg["data"]["dataset"]
    prep_summary_path = proc_dir / f"{dataset_name}_preprocess_summary.json"
    prep_summary = load_json(prep_summary_path) if prep_summary_path.is_file() else {}

    all_files = sorted(pred_dir.glob(f"*_{split}_g0*.json"))
    if not all_files:
        raise FileNotFoundError(f"No prediction files matching '*_{split}_g0*.json' in {pred_dir}.")

    cached_labeler = None
    per_run_metrics: List[Dict[str, Any]] = []
    controls_by_key: Dict[str, Dict[str, Any]] = {}
    oracle_by_key: Dict[str, Dict[str, Any]] = {}
    first_c5_preds: Optional[List[Dict[str, Any]]] = None

    for fpath in all_files:
        payload = load_json(fpath)
        metrics, cached_labeler = evaluate_prediction_payload(
            payload=payload,
            comparison_words=comp_words,
            chexbert_checkpoint=ckpt_path,
            use_official_chexbert=bool(eval_cfg.get("use_official_chexbert", True)),
            allow_chexbert_fallback=bool(eval_cfg.get("allow_chexbert_fallback", False)),
            chexbert_batch_size=int(eval_cfg.get("chexbert_batch_size", 16)),
            primary_f1_key=primary_key,
            cached_labeler=cached_labeler,
        )
        key = f"{metrics['condition_id']}_seed{metrics['seed']}"
        if metrics["oracle_kg_leakage_audit"]:
            oracle_by_key[key] = metrics
        elif metrics["control_mode"] != "normal":
            controls_by_key[f"{key}_{metrics['control_mode']}"] = metrics
        else:
            per_run_metrics.append(metrics)
            if metrics["condition_id"] == "C5" and first_c5_preds is None:
                first_c5_preds = payload["predictions"]

    # Attach training cost metadata when available
    ckpt_root = resolve_path(cfg, cfg["paths"]["checkpoints_dir"])
    for m in per_run_metrics:
        ts_path = ckpt_root / f"{m['canonical_condition_id']}_seed{m['seed']}" / "training_summary.json"
        if ts_path.is_file():
            ts = load_json(ts_path)
            m["trainable_params"] = ts.get("params", {}).get("trainable_params")
            m["total_params"] = ts.get("params", {}).get("total_params")
            m["peak_gpu_memory_gb"] = ts.get("peak_gpu_memory_gb")
            m["retrieval_storage_mb"] = ts.get("retrieval_storage_mb")
            m["train_wall_seconds"] = ts.get("train_wall_seconds")

    # Aggregate across seeds per condition
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for m in per_run_metrics:
        grouped.setdefault(m["condition_id"], []).append(m)

    summary_by_cond: Dict[str, Any] = {}
    for cond_id, runs in sorted(grouped.items()):
        idg_shuf_vals = []
        idg_blank_vals = []
        idg_mem_vals = []
        for r in runs:
            rk = f"{cond_id}_seed{r['seed']}"
            if f"{rk}_shuffled_image" in controls_by_key:
                idg_shuf_vals.append(compute_idg(r["primary_chexbert_f1"], controls_by_key[f"{rk}_shuffled_image"]["primary_chexbert_f1"]))
            if f"{rk}_blank_image" in controls_by_key:
                idg_blank_vals.append(compute_idg(r["primary_chexbert_f1"], controls_by_key[f"{rk}_blank_image"]["primary_chexbert_f1"]))
            if f"{rk}_memory_only" in controls_by_key:
                idg_mem_vals.append(compute_idg(r["primary_chexbert_f1"], controls_by_key[f"{rk}_memory_only"]["primary_chexbert_f1"]))

        summary_by_cond[cond_id] = {
            "condition_id": cond_id,
            "canonical_condition_id": runs[0]["canonical_condition_id"],
            "n_seeds": len(runs),
            "decoder_model_id": runs[0]["decoder_model_id"],
            "decoder_fallback_active": runs[0]["decoder_fallback_active"],
            "chexbert_backend": runs[0]["chexbert_backend"],
            "chexbert_is_fallback": runs[0]["chexbert_is_fallback"],
            "primary_chexbert_f1": mean_ci_t([r["primary_chexbert_f1"] for r in runs], conf_level),
            "chexbert_f1_micro": mean_ci_t([r["chexbert_f1_micro"] for r in runs], conf_level),
            "chexbert_f1_macro": mean_ci_t([r["chexbert_f1_macro"] for r in runs], conf_level),
            "bleu4": mean_ci_t([r["bleu4"] for r in runs], conf_level),
            "rouge_l": mean_ci_t([r["rouge_l"] for r in runs], conf_level),
            "meteor": mean_ci_t([r["meteor"] for r in runs], conf_level),
            "ucr": mean_ci_t([r["ucr"] for r in runs], conf_level),
            "prior_rate_percent": mean_ci_t([r["prior_rate_percent"] for r in runs], conf_level),
            "unchanged_rate_percent": mean_ci_t([r["unchanged_rate_percent"] for r in runs], conf_level),
            "idg_shuffled": mean_ci_t(idg_shuf_vals, conf_level) if idg_shuf_vals else None,
            "idg_blank": mean_ci_t(idg_blank_vals, conf_level) if idg_blank_vals else None,
            "idg_memory_only": mean_ci_t(idg_mem_vals, conf_level) if idg_mem_vals else None,
            "ms_per_report": mean_ci_t([r["ms_per_report"] for r in runs], conf_level),
            "peak_gpu_memory_gb": runs[0].get("peak_gpu_memory_gb"),
            "retrieval_storage_mb": runs[0].get("retrieval_storage_mb"),
            "trainable_params": runs[0].get("trainable_params"),
            "total_params": runs[0].get("total_params"),
        }

    # Pre-registered hypotheses H1-H4 (using first aligned seed with C0 and C5)
    hypotheses: Optional[Dict[str, Any]] = None
    c0_runs = {r["seed"]: r for r in grouped.get("C0", [])}
    c5_runs = {r["seed"]: r for r in grouped.get("C5", [])}
    shared_seeds = sorted(set(c0_runs.keys()) & set(c5_runs.keys()))
    if shared_seeds:
        s0 = shared_seeds[0]
        hypotheses = evaluate_hypotheses(
            c0_metrics=c0_runs[s0],
            c5_metrics=c5_runs[s0],
            c5_shuffled_metrics=controls_by_key.get(f"C5_seed{s0}_shuffled_image"),
            c5_blank_metrics=controls_by_key.get(f"C5_seed{s0}_blank_image"),
            c5_oracle_kg_metrics=oracle_by_key.get(f"C5_seed{s0}"),
            delta=delta,
            n_bootstrap=n_boot,
            confidence=conf_level,
            seed=s0,
        )
        save_json(hypotheses, results_dir / "hypotheses.json")

    # Validity check for direct ConDistill comparison
    reasons: List[str] = []
    if dataset_name != "mimic_cxr":
        reasons.append(f"dataset is '{dataset_name}' (ConDistill used MIMIC-CXR)")
    if cfg["compute_mode"] != "full":
        reasons.append(f"compute_mode is '{cfg['compute_mode']}' (subset, not full 3,269-study MIMIC-CXR test split)")
    if prep_summary.get("prior_free_is_approximate", True):
        reasons.append("prior-free targets used approximate regex removal (not official CXR-PRO)")
    if any(m.get("chexbert_is_fallback", False) for m in per_run_metrics):
        reasons.append("CheXbert fallback keyword labeler used instead of official chexbert.pth")
    if prep_summary.get("radgraph_is_fallback", False):
        reasons.append("RadGraph fallback keyword extractor used instead of official RadGraph")
    if any(m.get("decoder_fallback_active", False) for m in per_run_metrics):
        reasons.append("decoder fallback active (Phi-3 used in place of gated MedGemma-4B)")

    comparable = len(reasons) == 0
    validity = {
        "same_dataset_same_split_same_metric": comparable,
        "incomparability_reasons": reasons,
        "label": "direct comparison" if comparable else "reference only",
    }

    c5_sum = summary_by_cond.get("C5")
    c0_sum = summary_by_cond.get("C0")
    p0_sum = summary_by_cond.get("P0")

    def _row(metric: str, key: str, pub_val: Optional[float], lower_is_better: bool) -> Dict[str, Any]:
        c5_val = c5_sum[key]["mean"] if c5_sum else None
        c5_lo = c5_sum[key]["ci_low"] if c5_sum else None
        c5_hi = c5_sum[key]["ci_high"] if c5_sum else None
        verdict = (
            _verdict_vs_ref(c5_val, c5_lo, c5_hi, pub_val, lower_is_better, comparable)
            if (c5_val is not None and pub_val is not None)
            else "not comparable"
        )
        return {
            "metric": metric,
            "lower_is_better": lower_is_better,
            "veriscribe_c5": c5_val,
            "veriscribe_c5_ci_low": c5_lo,
            "veriscribe_c5_ci_high": c5_hi,
            "measured_c0_baseline": c0_sum[key]["mean"] if c0_sum else None,
            "measured_p0_baseline": p0_sum[key]["mean"] if p0_sum else None,
            "condistill_published": pub_val,
            "condistill_label": "published in the ConDistill paper (not measured by us)",
            "verdict_vs_condistill": verdict,
        }

    condistill_rows = [
        _row("CheXbert F1", "primary_chexbert_f1", published["mimic_cxr_chexbert_f1"]["ConDistill"], lower_is_better=False),
        _row("BLEU-4", "bleu4", published["main_table_bleu4"], lower_is_better=False),
        _row("prior rate (%)", "prior_rate_percent", published["comparison_word_rates_percent"]["prior"]["ConDistill"], lower_is_better=True),
        _row("unchanged rate (%)", "unchanged_rate_percent", published["comparison_word_rates_percent"]["unchanged"]["ConDistill"], lower_is_better=True),
        _row("UCR (g=0)", "ucr", None, lower_is_better=True),
    ]

    honest_verdict = _build_honest_verdict_text(validity, summary_by_cond, hypotheses, condistill_rows)

    comparison_out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "dataset": dataset_name,
        "compute_mode": cfg["compute_mode"],
        "primary_chexbert_f1_type": primary_key,
        "validity": validity,
        "published_source": published["source"],
        "published_label": published["label"],
        "rows": condistill_rows,
        "honest_verdict": honest_verdict,
    }
    save_json(comparison_out, results_dir / "comparison_condistill.json")

    # Save downloadable CSV summary
    csv_path = results_dir / "ablation_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "condition_id", "n_seeds", "decoder_model_id", "decoder_fallback_active",
            "primary_chexbert_f1", "chexbert_f1_micro", "chexbert_f1_macro",
            "bleu4", "rouge_l", "meteor", "ucr", "prior_rate_percent", "unchanged_rate_percent",
            "ms_per_report",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cid, row in summary_by_cond.items():
            writer.writerow({
                "condition_id": cid,
                "n_seeds": row["n_seeds"],
                "decoder_model_id": row["decoder_model_id"],
                "decoder_fallback_active": row["decoder_fallback_active"],
                "primary_chexbert_f1": row["primary_chexbert_f1"]["mean"],
                "chexbert_f1_micro": row["chexbert_f1_micro"]["mean"],
                "chexbert_f1_macro": row["chexbert_f1_macro"]["mean"],
                "bleu4": row["bleu4"]["mean"],
                "rouge_l": row["rouge_l"]["mean"],
                "meteor": row["meteor"]["mean"],
                "ucr": row["ucr"]["mean"],
                "prior_rate_percent": row["prior_rate_percent"]["mean"],
                "unchanged_rate_percent": row["unchanged_rate_percent"]["mean"],
                "ms_per_report": row["ms_per_report"]["mean"],
            })

    # Export audit CSV sample for human radiologist review
    audit_info = None
    if first_c5_preds:
        audit_info = export_audit_csv(
            first_c5_preds,
            comparison_words=comp_words,
            output_path=results_dir / "radiologist_audit_sample.csv",
            sample_size=int(eval_cfg.get("audit_sample_size", 385)),
        )

    # Strip bulky per-case vectors before writing public summary.json
    clean_runs = [
        {k: v for k, v in r.items() if k not in ("per_case_ucr", "per_case_f1")}
        for r in per_run_metrics
    ]
    summary_out = {
        "project": cfg["project"]["name"],
        "disclaimer": cfg["project"]["disclaimer"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "dataset": dataset_name,
        "compute_mode": cfg["compute_mode"],
        "primary_chexbert_f1_type": primary_key,
        "preprocess_summary": prep_summary,
        "validity": validity,
        "conditions": summary_by_cond,
        "per_run_metrics": clean_runs,
        "audit_export": audit_info,
        "honest_verdict": honest_verdict,
    }
    save_json(summary_out, results_dir / "summary.json")
    logger.info("Saved evaluation summary & ConDistill comparison to %s", results_dir)
    return summary_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VERISCRIBE predictions and compare with ConDistill.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    run_comparison_pipeline(cfg, split=args.split)


if __name__ == "__main__":
    main()
