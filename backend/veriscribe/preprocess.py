"""Preprocessing pipeline: frontal filtering, prior-free targets, RadGraph G_gt & vocab."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from .data import load_iu_xray, load_mimic_cxr
from .gating import contains_comparison_word, load_comparison_words, remove_comparison_sentences
from .radgraph_utils import (
    RadGraphExtractor,
    build_entity_vocab,
    entities_to_multihot,
    save_entity_vocab,
)
from .utils import ensure_dir, load_config, resolve_path, save_json, setup_logging

logger = logging.getLogger("veriscribe")


def run_preprocessing(cfg: Dict[str, Any], seed: int = 42) -> Dict[str, Any]:
    """Load dataset, generate prior-free targets, extract G_gt graphs, and save splits."""
    data_cfg = cfg["data"]
    dataset_name = data_cfg["dataset"]
    words_path = resolve_path(cfg, cfg["paths"]["comparison_words"])
    comp_words = load_comparison_words(words_path)
    proc_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["processed_dir"]))

    if dataset_name == "iu_xray":
        df = load_iu_xray(
            root_dir=resolve_path(cfg, cfg["paths"]["iu_xray_dir"]),
            frontal_only=data_cfg.get("frontal_only", True),
            lowercase=data_cfg.get("lowercase", True),
            split_ratios=data_cfg.get("iu_split_ratios"),
            seed=seed,
        )
        prior_free_source = "regex_remove"
        prior_free_is_approx = True
        comparable_to_condistill = False
    elif dataset_name == "mimic_cxr":
        use_cxr_pro = data_cfg.get("prior_free_source", "cxr_pro") == "cxr_pro"
        pro_dir = resolve_path(cfg, cfg["paths"]["cxr_pro_dir"]) if use_cxr_pro else None
        df = load_mimic_cxr(
            mimic_dir=resolve_path(cfg, cfg["paths"]["mimic_cxr_dir"]),
            cxr_pro_dir=pro_dir,
            frontal_only=data_cfg.get("frontal_only", True),
            lowercase=data_cfg.get("lowercase", True),
        )
        matched_pro = int((df["report_prior_free"].astype(str).str.len() > 0).sum())
        if use_cxr_pro and matched_pro == len(df):
            prior_free_source = "cxr_pro"
            prior_free_is_approx = False
        else:
            prior_free_source = "cxr_pro+regex_fallback" if matched_pro > 0 else "regex_remove"
            prior_free_is_approx = True
        comparable_to_condistill = True
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose 'iu_xray' or 'mimic_cxr'.")

    # Populate missing prior-free reports via documented regex removal
    def _ensure_prior_free(row: pd.Series) -> str:
        existing = str(row.get("report_prior_free", "") or "").strip()
        if existing:
            return existing
        cleaned = remove_comparison_sentences(str(row["report_original"]), comp_words)
        return cleaned if cleaned else str(row["report_original"])

    df["report_prior_free"] = df.apply(_ensure_prior_free, axis=1)
    df["orig_has_comparison"] = df["report_original"].apply(lambda t: int(contains_comparison_word(str(t), comp_words)))
    df["pf_has_comparison"] = df["report_prior_free"].apply(lambda t: int(contains_comparison_word(str(t), comp_words)))
    df["gate"] = int(data_cfg.get("default_gate_eval", 0))

    # Extract RadGraph entities from ORIGINAL ground-truth reports (target only, never model input)
    extractor = RadGraphExtractor(
        model_type=data_cfg.get("radgraph_model_type", "radgraph"),
        use_official=data_cfg.get("use_official_radgraph", True),
        allow_fallback=data_cfg.get("allow_radgraph_fallback", False),
    )

    split_entities: Dict[str, list] = {}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        logger.info("Extracting RadGraph entities for split=%s (%d reports)...", split_name, len(sub))
        ents = extractor.extract_batch(sub["report_original"].tolist())
        split_entities[split_name] = ents
        sub.to_csv(proc_dir / f"{dataset_name}_{split_name}.csv", index=False)

    # Vocabulary strictly built on training split only
    vocab = build_entity_vocab(
        train_entities=split_entities["train"],
        top_n=int(data_cfg.get("entity_vocab_size", 200)),
        min_freq=int(data_cfg.get("entity_min_freq", 2)),
        backend_used=extractor.backend_used,
    )
    vocab_path = proc_dir / f"{dataset_name}_entity_vocab.json"
    save_entity_vocab(vocab, vocab_path)

    for split_name in ("train", "val", "test"):
        mat = entities_to_multihot(split_entities[split_name], vocab["entity_to_idx"])
        np.save(proc_dir / f"{dataset_name}_{split_name}_gt_kg.npy", mat)

    summary = {
        "dataset": dataset_name,
        "total_records": int(len(df)),
        "unique_patients": int(df["patient_id"].nunique()),
        "splits": {
            s: int((df["split"] == s).sum()) for s in ("train", "val", "test")
        },
        "orig_comparison_rate": float(df["orig_has_comparison"].mean()),
        "prior_free_comparison_rate": float(df["pf_has_comparison"].mean()),
        "prior_free_source": prior_free_source,
        "prior_free_is_approximate": prior_free_is_approx,
        "radgraph_backend": extractor.backend_used,
        "radgraph_is_fallback": vocab["is_fallback"],
        "entity_vocab_size": vocab["vocab_size"],
        "dataset_matches_condistill": comparable_to_condistill,
        "comparison_words_count": len(comp_words),
    }
    save_json(summary, proc_dir / f"{dataset_name}_preprocess_summary.json")
    logger.info("Preprocessing complete. Summary saved to %s", proc_dir / f"{dataset_name}_preprocess_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess chest X-ray dataset for VERISCRIBE.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=42, help="Split seed for IU X-Ray.")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    run_preprocessing(cfg, seed=args.seed)


if __name__ == "__main__":
    main()
