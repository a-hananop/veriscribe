"""Resumable single-stage training loop for all VERISCRIBE conditions (C0-C5, P0, P5)."""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModel, get_cosine_schedule_with_warmup

from .data import CXRReportDataset, build_collate_fn, load_processed_split
from .gating import build_comparison_token_structures, load_comparison_words
from .model import VeriScribeModel
from .radgraph_utils import load_entity_vocab
from .retrieval import CaseRetrievalStore, encode_prior_free_reports
from .utils import (
    ensure_dir,
    get_canonical_condition_id,
    get_compute_preset,
    get_condition_spec,
    load_config,
    load_json,
    resolve_path,
    save_json,
    set_seed,
    setup_logging,
)

logger = logging.getLogger("veriscribe")


@torch.no_grad()
def extract_image_embeddings(
    df: pd.DataFrame,
    vision_encoder_id: str,
    batch_size: int = 32,
    device: str = "cuda",
) -> np.ndarray:
    """Extract L2-normalized pooled RAD-DINO embeddings h(x) for retrieval."""
    processor = AutoImageProcessor.from_pretrained(vision_encoder_id)
    encoder = AutoModel.from_pretrained(vision_encoder_id)
    encoder.eval()
    dtype = torch.float16 if device == "cuda" else torch.float32
    encoder.to(device, dtype=dtype)

    vecs: List[np.ndarray] = []
    paths = df["image_path"].tolist()
    for start in range(0, len(paths), batch_size):
        chunk = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
        inputs = processor(images=chunk, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
        out = encoder(pixel_values=inputs)
        pooled = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0, :]
        arr = pooled.float().cpu().numpy()
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        vecs.append(arr / norms)
    return np.concatenate(vecs, axis=0).astype(np.float32)


def prepare_retrieval_store(
    cfg: Dict[str, Any],
    train_df: pd.DataFrame,
    store_dir: Path,
    fallback_tokenizer: Any = None,
    fallback_embedding_layer: Any = None,
) -> Tuple[CaseRetrievalStore, np.ndarray]:
    """Build or load cached FAISS retrieval store strictly from the training split."""
    if (store_dir / "metadata.json").is_file() and (store_dir / "image_embeddings.npy").is_file():
        store = CaseRetrievalStore.load(store_dir)
        if len(store) == len(train_df):
            logger.info("Loaded cached retrieval store (%d cases, %.2f MB).", len(store), store.storage_size_mb())
            return store, store.image_embeddings

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Building retrieval store from %d training cases...", len(train_df))
    img_embs = extract_image_embeddings(
        train_df,
        vision_encoder_id=cfg["models"]["image_encoder"],
        batch_size=int(cfg["retrieval"].get("batch_size", 32)),
        device=device,
    )
    rep_embs = encode_prior_free_reports(
        train_df["report_prior_free"].fillna(train_df["report_original"]).tolist(),
        model_name=cfg["retrieval"].get("report_embed_model", "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=64,
        fallback_tokenizer=fallback_tokenizer,
        fallback_embedding_layer=fallback_embedding_layer,
    )
    store = CaseRetrievalStore(
        image_embeddings=img_embs,
        report_embeddings=rep_embs,
        case_ids=train_df["case_id"].tolist(),
        patient_ids=train_df["patient_id"].tolist(),
        report_snippets=train_df["report_prior_free"].fillna(train_df["report_original"]).tolist(),
    )
    store.save(store_dir)
    logger.info("Saved retrieval store (%d cases, %.2f MB) to %s", len(store), store.storage_size_mb(), store_dir)
    return store, img_embs


def _get_optimizer(model: VeriScribeModel, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    train_cfg = cfg["training"]
    lora_params = [p for n, p in model.decoder.named_parameters() if p.requires_grad]
    head_params = list(model.visual_projector.parameters())
    if model.kg_head is not None:
        head_params.extend(model.kg_head.parameters())
    if model.memory_projector is not None:
        head_params.extend(model.memory_projector.parameters())

    param_groups = [
        {"params": lora_params, "lr": float(train_cfg["lr_lora"]), "weight_decay": float(train_cfg["weight_decay"])},
        {"params": head_params, "lr": float(train_cfg["lr_projector_kg"]), "weight_decay": float(train_cfg["weight_decay"])},
    ]
    return torch.optim.AdamW(param_groups)


def train_condition(
    cfg: Dict[str, Any],
    condition_id: str,
    seed: int = 42,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train a single (condition_id, seed) run with checkpoint resume support."""
    set_seed(seed)
    preset = get_compute_preset(cfg)
    cond_spec = get_condition_spec(cfg, condition_id)
    canonical_id = get_canonical_condition_id(cfg, condition_id)

    ckpt_root = ensure_dir(resolve_path(cfg, cfg["paths"]["checkpoints_dir"]))
    run_dir = ckpt_root / f"{condition_id}_seed{seed}"
    canonical_dir = ckpt_root / f"{canonical_id}_seed{seed}"

    if canonical_id != condition_id and (canonical_dir / "training_summary.json").is_file():
        logger.info(
            "Reusing identical Phi-3 fallback run %s -> %s (seed=%d) to avoid duplicate compute.",
            condition_id,
            canonical_id,
            seed,
        )
        summary = load_json(canonical_dir / "training_summary.json")
        summary["requested_condition_id"] = condition_id
        summary["reused_from_condition"] = canonical_id
        save_json(summary, run_dir / "training_summary.json")
        return summary

    if (run_dir / "training_summary.json").is_file() and cfg["training"].get("resume_from_checkpoint", True):
        existing = load_json(run_dir / "training_summary.json")
        if existing.get("completed"):
            logger.info("Skipping completed run %s (seed=%d).", condition_id, seed)
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    dataset_name = cfg["data"]["dataset"]

    vocab = load_entity_vocab(proc_dir / f"{dataset_name}_entity_vocab.json")
    vocab_size = int(vocab["vocab_size"])

    train_df = load_processed_split(cfg, "train", max_samples=preset["max_train_samples"], seed=seed)
    val_df = load_processed_split(cfg, "val", max_samples=preset["max_val_samples"], seed=seed)

    train_kg = np.load(proc_dir / f"{dataset_name}_train_gt_kg.npy")
    val_kg = np.load(proc_dir / f"{dataset_name}_val_gt_kg.npy")
    if len(train_kg) != len(train_df):
        # Match sampled indices safely when tiny/standard subsetting is active
        full_train = load_processed_split(cfg, "train")
        idx_map = {cid: i for i, cid in enumerate(full_train["case_id"].tolist())}
        train_kg = train_kg[[idx_map[c] for c in train_df["case_id"].tolist()]]
    if len(val_kg) != len(val_df):
        full_val = load_processed_split(cfg, "val")
        idx_map = {cid: i for i, cid in enumerate(full_val["case_id"].tolist())}
        val_kg = val_kg[[idx_map[c] for c in val_df["case_id"].tolist()]]

    report_col = "report_original" if cond_spec["reports"] == "original" else "report_prior_free"

    hp = {
        "k": int((overrides or {}).get("k", cfg["retrieval"]["k"])),
        "tau": float((overrides or {}).get("tau", cfg["retrieval"]["tau"])),
        "lambda_c": float((overrides or {}).get("lambda_c", cfg["training"]["lambda_c"])) if cond_spec["use_gate"] else 0.0,
        "lambda_k": float((overrides or {}).get("lambda_k", cfg["training"]["lambda_k"])) if cond_spec["use_kg"] else 0.0,
        "epochs": int((overrides or {}).get("epochs", preset["epochs"])),
    }

    resume_adapter = run_dir / "latest" if (run_dir / "latest" / "heads.pt").is_file() and cfg["training"].get("resume_from_checkpoint", True) else None

    model = VeriScribeModel(
        cfg=cfg,
        condition_id=condition_id,
        vocab_size=vocab_size,
        report_emb_dim=384,  # updated after retrieval store init if needed
        load_in_4bit=bool(preset["load_in_4bit"]),
        gradient_checkpointing=bool(preset["gradient_checkpointing"]),
        adapter_dir=resume_adapter,
    )

    # Retrieval store (built strictly from training split)
    retrieval_store: Optional[CaseRetrievalStore] = None
    train_img_embs: Optional[np.ndarray] = None
    val_img_embs: Optional[np.ndarray] = None
    if model.use_retrieval:
        store_dir = ckpt_root / f"retrieval_store_{dataset_name}_{len(train_df)}"
        retrieval_store, train_img_embs = prepare_retrieval_store(
            cfg=cfg,
            train_df=train_df,
            store_dir=store_dir,
            fallback_tokenizer=model.tokenizer if cfg["retrieval"].get("fallback_to_decoder_embed", True) else None,
            fallback_embedding_layer=model.decoder.get_input_embeddings() if cfg["retrieval"].get("fallback_to_decoder_embed", True) else None,
        )
        if retrieval_store.report_dim != model.report_emb_dim:
            model.report_emb_dim = retrieval_store.report_dim
            from .model import RetrievalMemoryProjector

            model.memory_projector = RetrievalMemoryProjector(
                report_emb_dim=retrieval_store.report_dim,
                decoder_dim=model.decoder_dim,
                num_prefix_tokens=int(cfg["retrieval"].get("num_prefix_tokens", 4)),
            ).to(model.head_device)
        val_img_embs = extract_image_embeddings(
            val_df,
            vision_encoder_id=cfg["models"]["image_encoder"],
            batch_size=int(cfg["retrieval"].get("batch_size", 32)),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

    comp_words = load_comparison_words(resolve_path(cfg, cfg["paths"]["comparison_words"]))
    banned_single_ids, _ = build_comparison_token_structures(model.tokenizer, comp_words)

    collate_fn = build_collate_fn(model.tokenizer, max_length=int(cfg["data"]["max_report_length"]))
    train_ds = CXRReportDataset(
        train_df, report_column=report_col, gt_kg_matrix=train_kg, gate_value=int(cfg["data"].get("default_gate_train", 0)), image_processor=model.image_processor
    )
    val_ds = CXRReportDataset(
        val_df, report_column=report_col, gt_kg_matrix=val_kg, gate_value=int(cfg["data"].get("default_gate_eval", 0)), image_processor=model.image_processor
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(preset["per_device_batch_size"]),
        shuffle=True,
        num_workers=int(preset["num_workers"]),
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(preset["eval_batch_size"]),
        shuffle=False,
        num_workers=int(preset["num_workers"]),
        collate_fn=collate_fn,
    )

    optimizer = _get_optimizer(model, cfg)
    grad_accum = int(preset["gradient_accumulation_steps"])
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = steps_per_epoch * hp["epochs"]
    warmup_steps = int(round(total_steps * float(cfg["training"]["warmup_ratio"])))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history: List[Dict[str, Any]] = []
    start_epoch = 0
    best_val_loss = float("inf")
    state_path = run_dir / "trainer_state.json"
    if resume_adapter is not None and state_path.is_file():
        st = load_json(state_path)
        start_epoch = int(st.get("completed_epochs", 0))
        best_val_loss = float(st.get("best_val_loss", float("inf")))
        history = list(st.get("history", []))
        logger.info("Resuming %s (seed=%d) from epoch %d/%d", condition_id, seed, start_epoch, hp["epochs"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    exclude_pat_train = bool(cfg["retrieval"].get("exclude_same_patient_in_train", False))
    exclude_pat_eval = bool(cfg["retrieval"].get("exclude_same_patient_in_eval", True))

    for epoch in range(start_epoch, hp["epochs"]):
        model.decoder.train()
        model.visual_projector.train()
        if model.kg_head is not None:
            model.kg_head.train()
        if model.memory_projector is not None:
            model.memory_projector.train()
        optimizer.zero_grad(set_to_none=True)

        tr_losses = {"loss": 0.0, "loss_ce": 0.0, "loss_cmp": 0.0, "loss_kg": 0.0}
        n_batches = 0

        for step, batch in enumerate(train_loader):
            mem_tensor = None
            if retrieval_store is not None and train_img_embs is not None:
                q_embs = train_img_embs[batch["indices"]]
                ex_cases = batch["case_ids"]  # leave-one-out self exclusion during training
                ex_pats = batch["patient_ids"] if exclude_pat_train else None
                mem_np, _ = retrieval_store.retrieve(
                    q_embs,
                    k=hp["k"],
                    tau=hp["tau"],
                    exclude_case_ids=ex_cases,
                    exclude_patient_ids=ex_pats,
                )
                mem_tensor = torch.from_numpy(mem_np)

            out = model.forward_train(
                pixel_values=batch["pixel_values"],
                report_input_ids=batch["input_ids"],
                report_attention_mask=batch["attention_mask"],
                gates=batch["gates"],
                gt_kg=batch.get("gt_kg"),
                memory_vectors=mem_tensor,
                banned_token_ids=banned_single_ids,
                lambda_c=hp["lambda_c"],
                lambda_k=hp["lambda_k"],
            )
            (out["loss"] / grad_accum).backward()

            for k_name in tr_losses:
                tr_losses[k_name] += float(out[k_name].detach().item())
            n_batches += 1

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=float(cfg["training"]["max_grad_norm"]),
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        tr_avg = {k_name: val / max(n_batches, 1) for k_name, val in tr_losses.items()}

        # Validation loss check
        model.decoder.eval()
        model.visual_projector.eval()
        if model.kg_head is not None:
            model.kg_head.eval()
        if model.memory_projector is not None:
            model.memory_projector.eval()

        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                mem_tensor = None
                if retrieval_store is not None and val_img_embs is not None:
                    q_embs = val_img_embs[batch["indices"]]
                    ex_pats = batch["patient_ids"] if exclude_pat_eval else None
                    mem_np, _ = retrieval_store.retrieve(
                        q_embs,
                        k=hp["k"],
                        tau=hp["tau"],
                        exclude_case_ids=None,
                        exclude_patient_ids=ex_pats,
                    )
                    mem_tensor = torch.from_numpy(mem_np)
                out = model.forward_train(
                    pixel_values=batch["pixel_values"],
                    report_input_ids=batch["input_ids"],
                    report_attention_mask=batch["attention_mask"],
                    gates=batch["gates"],
                    gt_kg=batch.get("gt_kg"),
                    memory_vectors=mem_tensor,
                    banned_token_ids=banned_single_ids,
                    lambda_c=hp["lambda_c"],
                    lambda_k=hp["lambda_k"],
                )
                val_loss_sum += float(out["loss"].item())
                val_batches += 1
        val_loss = val_loss_sum / max(val_batches, 1)

        rec = {
            "epoch": epoch + 1,
            "train_loss": round(tr_avg["loss"], 5),
            "train_ce": round(tr_avg["loss_ce"], 5),
            "train_cmp": round(tr_avg["loss_cmp"], 5),
            "train_kg": round(tr_avg["loss_kg"], 5),
            "val_loss": round(val_loss, 5),
            "lr_lora": round(scheduler.get_last_lr()[0], 8),
        }
        history.append(rec)
        logger.info("[%s | seed=%d | ep %d/%d] %s", condition_id, seed, epoch + 1, hp["epochs"], rec)

        extra_meta = {"seed": seed, "hyperparameters": hp, "epoch": epoch + 1, "val_loss": val_loss}
        model.save_trainable(run_dir / "latest", extra_meta=extra_meta)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_trainable(run_dir / "best", extra_meta=extra_meta)

        save_json(
            {"completed_epochs": epoch + 1, "best_val_loss": best_val_loss, "history": history},
            state_path,
        )

    elapsed_sec = round(time.time() - t_start, 2)
    peak_mem_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
    )

    summary = {
        "completed": True,
        "condition_id": condition_id,
        "seed": seed,
        "compute_mode": cfg["compute_mode"],
        "dataset": dataset_name,
        "decoder_model_id": model.decoder_model_id,
        "decoder_fallback_active": model.decoder_fallback_active,
        "precision": model.precision_name,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "hyperparameters": hp,
        "params": model.count_parameters(),
        "train_wall_seconds": elapsed_sec,
        "peak_gpu_memory_gb": peak_mem_gb,
        "retrieval_storage_mb": retrieval_store.storage_size_mb() if retrieval_store is not None else 0.0,
        "best_val_loss": round(best_val_loss, 5),
        "history": history,
        "best_checkpoint_dir": str((run_dir / "best").resolve()),
        "retrieval_store_dir": str((ckpt_root / f"retrieval_store_{dataset_name}_{len(train_df)}").resolve())
        if retrieval_store is not None
        else None,
    }
    save_json(summary, run_dir / "training_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a VERISCRIBE condition.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--condition", required=True, help="Condition ID: C0..C5, P0, P5")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    train_condition(cfg, condition_id=args.condition, seed=args.seed)


if __name__ == "__main__":
    main()
