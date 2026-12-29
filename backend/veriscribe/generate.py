"""Gated generation on val/test splits, IDG controls, and diagnostic H4 oracle-KG audit."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import CXRReportDataset, load_processed_split
from .gating import (
    build_comparison_token_structures,
    contains_comparison_word,
    find_comparison_words,
    load_comparison_words,
)
from .model import VeriScribeModel
from .radgraph_utils import load_entity_vocab, pretty_entity_name
from .retrieval import CaseRetrievalStore
from .train import extract_image_embeddings
from .utils import (
    ensure_dir,
    get_canonical_condition_id,
    get_compute_preset,
    load_config,
    load_json,
    resolve_path,
    save_json,
    set_seed,
    setup_logging,
)

logger = logging.getLogger("veriscribe")


def generate_for_split(
    cfg: Dict[str, Any],
    condition_id: str,
    split: str = "test",
    seed: int = 42,
    gate: int = 0,
    control_mode: str = "normal",
    oracle_kg_audit: bool = False,
) -> Dict[str, Any]:
    """Generate reports for a trained (condition_id, seed) checkpoint on val or test.

    Args:
      control_mode:
        - "normal": true X-ray image
        - "shuffled_image": deterministically shuffled/permuted image pairing
        - "blank_image": all-zero blank image
        - "memory_only": zeroed visual & KG prefix, retrieval memory kept active
      oracle_kg_audit:
        STRICTLY for computing diagnostic H4 leakage gap (G_gt vs G_pred).
        Outputs are saved under a separate `*_oracle_kg_leakage_audit.json` file
        and NEVER mixed into main VERISCRIBE condition scores.
    """
    valid_controls = ("normal", "shuffled_image", "blank_image", "memory_only")
    if control_mode not in valid_controls:
        raise ValueError(f"Unknown control_mode '{control_mode}'. Valid: {valid_controls}")

    set_seed(seed)
    preset = get_compute_preset(cfg)
    canonical_id = get_canonical_condition_id(cfg, condition_id)
    ckpt_root = resolve_path(cfg, cfg["paths"]["checkpoints_dir"])
    run_dir = ckpt_root / f"{canonical_id}_seed{seed}"
    best_dir = run_dir / "best"
    if not (best_dir / "heads.pt").is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {best_dir}. Run training first.")

    summary = load_json(run_dir / "training_summary.json")
    proc_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    dataset_name = cfg["data"]["dataset"]
    vocab = load_entity_vocab(proc_dir / f"{dataset_name}_entity_vocab.json")
    entities_vocab = vocab["entities"]

    max_n = preset["max_val_samples"] if split == "val" else preset["max_test_samples"]
    df = load_processed_split(cfg, split, max_samples=max_n, seed=seed)
    full_split_df = load_processed_split(cfg, split)
    gt_kg_full = np.load(proc_dir / f"{dataset_name}_{split}_gt_kg.npy")
    idx_map = {cid: i for i, cid in enumerate(full_split_df["case_id"].tolist())}
    gt_kg = gt_kg_full[[idx_map[c] for c in df["case_id"].tolist()]]

    # Shuffled image control deterministically permutes image paths across test cases
    if control_mode == "shuffled_image":
        rng = np.random.default_rng(seed + 1000)
        perm = rng.permutation(len(df))
        # Ensure derangement (no item keeps its own image) when len > 1
        if len(df) > 1:
            for i in range(len(df)):
                if perm[i] == i:
                    j = (i + 1) % len(df)
                    perm[i], perm[j] = perm[j], perm[i]
        img_paths_for_eval = df["image_path"].iloc[perm].tolist()
        eval_df = df.copy()
        eval_df["image_path"] = img_paths_for_eval
    else:
        eval_df = df

    retrieval_store: Optional[CaseRetrievalStore] = None
    query_img_embs: Optional[np.ndarray] = None
    report_emb_dim = 384
    if summary.get("retrieval_store_dir") and Path(summary["retrieval_store_dir"]).is_dir():
        retrieval_store = CaseRetrievalStore.load(summary["retrieval_store_dir"])
        report_emb_dim = retrieval_store.report_dim

    model = VeriScribeModel(
        cfg=cfg,
        condition_id=canonical_id,
        vocab_size=int(vocab["vocab_size"]),
        report_emb_dim=report_emb_dim,
        load_in_4bit=bool(preset["load_in_4bit"]),
        gradient_checkpointing=False,
        adapter_dir=best_dir,
    )
    model.eval()

    if model.use_retrieval and retrieval_store is not None:
        query_img_embs = extract_image_embeddings(
            eval_df,
            vision_encoder_id=cfg["models"]["image_encoder"],
            batch_size=int(cfg["retrieval"].get("batch_size", 32)),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

    comp_words = load_comparison_words(resolve_path(cfg, cfg["paths"]["comparison_words"]))
    banned_single_ids, phrase_prefix_bans = build_comparison_token_structures(model.tokenizer, comp_words)

    ds = CXRReportDataset(
        eval_df,
        report_column="report_original",
        gt_kg_matrix=gt_kg,
        gate_value=gate,
        image_processor=model.image_processor,
    )

    gen_cfg = dict(cfg["generation"])
    gen_cfg["max_new_tokens"] = int(preset.get("max_new_tokens", 128))
    batch_size = max(1, int(preset.get("eval_batch_size", 4)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    k_val = int(summary["hyperparameters"]["k"])
    tau_val = float(summary["hyperparameters"]["tau"])
    exclude_pat = bool(cfg["retrieval"].get("exclude_same_patient_in_eval", True))
    kg_thresh = float(cfg["kg_head"].get("pred_threshold", 0.5))

    predictions: List[Dict[str, Any]] = []
    t0 = time.time()
    seen_idx = 0

    for batch in loader:
        pixel_values = batch["pixel_values"]
        if control_mode == "blank_image":
            pixel_values = torch.zeros_like(pixel_values)

        bsz = pixel_values.shape[0]
        idxs = list(range(seen_idx, seen_idx + bsz))
        seen_idx += bsz

        mem_tensor = None
        retrieved_meta: List[List[Dict[str, Any]]] = [[] for _ in range(bsz)]
        if model.use_retrieval and retrieval_store is not None and query_img_embs is not None:
            ex_pats = list(batch["patient_id"]) if exclude_pat else None
            mem_np, retrieved_meta = retrieval_store.retrieve(
                query_img_embs[idxs],
                k=k_val,
                tau=tau_val,
                exclude_case_ids=None,
                exclude_patient_ids=ex_pats,
            )
            mem_tensor = torch.from_numpy(mem_np)

        oracle_tensor = batch["gt_kg"] if (oracle_kg_audit and model.use_kg) else None
        reports_out, kg_probs = model.generate_reports(
            pixel_values=pixel_values,
            gate=gate,
            memory_vectors=mem_tensor,
            banned_single_ids=banned_single_ids,
            phrase_prefix_bans=phrase_prefix_bans,
            generation_cfg=gen_cfg,
            zero_visual=(control_mode == "memory_only"),
            oracle_kg_override=oracle_tensor,
        )

        for i in range(bsz):
            rep_text = reports_out[i]
            found_cmp = find_comparison_words(rep_text, comp_words)
            pred_ents: List[str] = []
            if kg_probs is not None:
                top_indices = np.where(kg_probs[i] >= kg_thresh)[0].tolist()
                if not top_indices:
                    top_indices = np.argsort(kg_probs[i])[::-1][:5].tolist()
                pred_ents = [pretty_entity_name(entities_vocab[j]) for j in top_indices[:15]]

            predictions.append(
                {
                    "case_id": batch["case_id"][i],
                    "patient_id": batch["patient_id"][i],
                    "gate": int(gate),
                    "reference_original": batch["report_original"][i],
                    "reference_prior_free": eval_df.iloc[idxs[i]]["report_prior_free"],
                    "generated_report": rep_text,
                    "comparison_words_found": found_cmp,
                    "has_comparison_word": bool(contains_comparison_word(rep_text, comp_words)),
                    "predicted_entities": pred_ents,
                    "retrieved_cases": retrieved_meta[i],
                }
            )

    elapsed_ms = (time.time() - t0) * 1000.0
    ms_per_report = round(elapsed_ms / max(len(predictions), 1), 2)

    results_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["results_dir"]) / "predictions")
    suffix = "_oracle_kg_leakage_audit" if oracle_kg_audit else ("" if control_mode == "normal" else f"_{control_mode}")
    out_path = results_dir / f"{condition_id}_seed{seed}_{split}_g{gate}{suffix}.json"

    payload = {
        "condition_id": condition_id,
        "canonical_condition_id": canonical_id,
        "seed": seed,
        "split": split,
        "gate": int(gate),
        "control_mode": control_mode,
        "oracle_kg_leakage_audit": bool(oracle_kg_audit),
        "dataset": dataset_name,
        "decoder_model_id": model.decoder_model_id,
        "decoder_fallback_active": model.decoder_fallback_active,
        "num_cases": len(predictions),
        "ms_per_report": ms_per_report,
        "predictions": predictions,
    }
    save_json(payload, out_path)
    logger.info(
        "Generated %d reports (%s | seed=%d | %s | g=%d | %s) in %.1f ms/report -> %s",
        len(predictions),
        condition_id,
        seed,
        split,
        gate,
        control_mode,
        ms_per_report,
        out_path,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reports for a trained VERISCRIBE checkpoint.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gate", type=int, default=0, choices=[0, 1])
    parser.add_argument("--control", default="normal", choices=["normal", "shuffled_image", "blank_image", "memory_only"])
    parser.add_argument("--oracle-kg-audit", action="store_true")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    generate_for_split(
        cfg,
        condition_id=args.condition,
        split=args.split,
        seed=args.seed,
        gate=args.gate,
        control_mode=args.control,
        oracle_kg_audit=args.oracle_kg_audit,
    )


if __name__ == "__main__":
    main()
