"""FastAPI service for VERISCRIBE.

Honesty rules:
  - NO fake/simulated data or demo outputs are served.
  - `/results` reads ONLY real JSON files stored in `results/`.
  - `/generate` and `/compare` require real trained checkpoints loaded at startup;
    if missing, they return an explicit HTTP 503 JSON error explaining how to train/export.
  - Uploaded images are processed in-memory only and NEVER written to disk.
"""

from __future__ import annotations

import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError

from veriscribe.gating import (
    build_comparison_token_structures,
    contains_comparison_word,
    find_comparison_spans,
    find_comparison_words,
    load_comparison_words,
)
from veriscribe.radgraph_utils import load_entity_vocab, pretty_entity_name
from veriscribe.retrieval import CaseRetrievalStore
from veriscribe.utils import (
    get_canonical_condition_id,
    get_compute_preset,
    load_config,
    load_json,
    resolve_decoder_info,
    resolve_path,
    setup_logging,
)

logger = setup_logging()

CONFIG_PATH = os.getenv("VERISCRIBE_CONFIG", "config/default.yaml")


class _RuntimeState:
    def __init__(self) -> None:
        self.cfg: Dict[str, Any] = {}
        self.comparison_words: List[str] = []
        self.models: Dict[str, Dict[str, Any]] = {}  # canonical_id -> bundle
        self.load_errors: Dict[str, str] = {}
        self.startup_checked: bool = False


state = _RuntimeState()


def _try_load_condition_bundle(cfg: Dict[str, Any], condition_id: str) -> Optional[Dict[str, Any]]:
    """Attempt to load a real trained checkpoint once at startup (GPU/Colab or local checkpoint)."""
    canonical = get_canonical_condition_id(cfg, condition_id)
    if canonical in state.models:
        return state.models[canonical]

    ckpt_root = resolve_path(cfg, cfg["paths"]["checkpoints_dir"])
    if not ckpt_root.is_dir():
        state.load_errors[condition_id] = f"Checkpoints directory not found: {ckpt_root}"
        return None

    # Find most recent completed seed run for this canonical condition
    candidates = sorted(ckpt_root.glob(f"{canonical}_seed*/best/heads.pt"))
    if not candidates:
        state.load_errors[condition_id] = (
            f"No trained checkpoint found for condition '{condition_id}' "
            f"(expected {ckpt_root}/{canonical}_seed*/best/heads.pt)."
        )
        return None

    best_dir = candidates[0].parent
    run_dir = best_dir.parent
    summary_path = run_dir / "training_summary.json"
    summary = load_json(summary_path) if summary_path.is_file() else {}

    proc_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    dataset_name = cfg["data"]["dataset"]
    vocab_path = proc_dir / f"{dataset_name}_entity_vocab.json"
    entities_vocab: List[str] = []
    vocab_size = int(cfg["data"].get("entity_vocab_size", 200))
    if vocab_path.is_file():
        vocab_data = load_entity_vocab(vocab_path)
        entities_vocab = vocab_data["entities"]
        vocab_size = int(vocab_data["vocab_size"])

    retrieval_store: Optional[CaseRetrievalStore] = None
    report_emb_dim = 384
    if summary.get("retrieval_store_dir") and Path(summary["retrieval_store_dir"]).is_dir():
        retrieval_store = CaseRetrievalStore.load(summary["retrieval_store_dir"])
        report_emb_dim = retrieval_store.report_dim

    try:
        from veriscribe.model import VeriScribeModel

        preset = get_compute_preset(cfg)
        model = VeriScribeModel(
            cfg=cfg,
            condition_id=canonical,
            vocab_size=vocab_size,
            report_emb_dim=report_emb_dim,
            load_in_4bit=bool(preset["load_in_4bit"]),
            gradient_checkpointing=False,
            adapter_dir=best_dir,
        )
        model.eval()
        banned_single, phrase_bans = build_comparison_token_structures(
            model.tokenizer, state.comparison_words
        )
        bundle = {
            "model": model,
            "summary": summary,
            "retrieval_store": retrieval_store,
            "entities_vocab": entities_vocab,
            "banned_single_ids": banned_single,
            "phrase_prefix_bans": phrase_bans,
            "canonical_id": canonical,
            "checkpoint_dir": str(best_dir),
        }
        state.models[canonical] = bundle
        state.load_errors.pop(condition_id, None)
        logger.info("Loaded real checkpoint for %s (canonical=%s) from %s", condition_id, canonical, best_dir)
        return bundle
    except Exception as exc:
        msg = f"Failed to load checkpoint for '{condition_id}': {exc}"
        logger.warning(msg)
        state.load_errors[condition_id] = msg
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg_file = Path(CONFIG_PATH)
    if not cfg_file.is_file():
        cfg_file = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
    state.cfg = load_config(cfg_file)
    state.comparison_words = load_comparison_words(resolve_path(state.cfg, state.cfg["paths"]["comparison_words"]))

    # Pre-load configured default + C0 + C5 + P5 if real checkpoints exist locally
    if os.getenv("VERISCRIBE_SKIP_MODEL_LOAD", "0") != "1":
        for cid in ("C0", "C5", "P5"):
            _try_load_condition_bundle(state.cfg, cid)
    state.startup_checked = True
    yield
    state.models.clear()


app = FastAPI(
    title="VERISCRIBE API",
    description=(
        "Research prototype API for evidence-gated chest X-ray radiology report generation. "
        "NOT for clinical use. Serves real evaluation files and real checkpoints only."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _json_error(status_code: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": error, "detail": detail})


@app.exception_handler(HTTPException)
async def _http_exception_handler(_, exc: HTTPException):
    return _json_error(exc.status_code, "http_error", str(exc.detail))


@app.get("/health")
def health() -> Dict[str, Any]:
    results_dir = resolve_path(state.cfg, state.cfg["paths"]["results_dir"])
    has_summary = (results_dir / "summary.json").is_file()
    return {
        "status": "ok",
        "project": state.cfg["project"]["name"],
        "disclaimer": state.cfg["project"]["disclaimer"],
        "demo_mode": False,
        "dataset": state.cfg["data"]["dataset"],
        "compute_mode": state.cfg["compute_mode"],
        "decoder_mode": state.cfg["models"]["decoder_mode"],
        "loaded_checkpoints": sorted(state.models.keys()),
        "checkpoint_load_notes": state.load_errors,
        "results_available": has_summary,
    }


@app.get("/conditions")
def list_conditions() -> Dict[str, Any]:
    out = []
    for cond in state.cfg["conditions"]:
        cid = cond["id"]
        canonical = get_canonical_condition_id(state.cfg, cid)
        dec_info = resolve_decoder_info(state.cfg, cid)
        out.append(
            {
                **cond,
                "canonical_id": canonical,
                "decoder_model_id": dec_info["model_id"],
                "decoder_fallback_active": dec_info["decoder_fallback_active"],
                "checkpoint_loaded": canonical in state.models,
            }
        )
    return {"conditions": out, "disclaimer": state.cfg["project"]["disclaimer"]}


@app.get("/results")
def get_results() -> Dict[str, Any]:
    results_dir = resolve_path(state.cfg, state.cfg["paths"]["results_dir"])
    payload: Dict[str, Any] = {
        "disclaimer": state.cfg["project"]["disclaimer"],
        "demo_mode": False,
        "results_dir": str(results_dir),
        "available_files": [],
    }
    if not results_dir.is_dir():
        return payload

    json_files = sorted(results_dir.glob("*.json"))
    payload["available_files"] = [f.name for f in json_files]
    for f in json_files:
        try:
            payload[f.stem] = load_json(f)
        except Exception as exc:
            payload[f.stem] = {"error": f"Failed to read {f.name}: {exc}"}

    payload["has_measured_results"] = (results_dir / "summary.json").is_file()
    payload["has_audit_csv"] = (results_dir / "radiologist_audit_sample.csv").is_file()
    payload["has_ablation_csv"] = (results_dir / "ablation_summary.csv").is_file()
    allowed_figs = (
        "fig_f1_ucr_ci.png",
        "fig_ucr_vs_f1.png",
        "fig_training_curves.png",
        "fig_vs_condistill.png",
    )
    payload["available_figures"] = [name for name in allowed_figs if (results_dir / name).is_file()]
    return payload


@app.get("/results/fig/{filename}")
def get_results_figure(filename: str):
    allowed = {
        "fig_f1_ucr_ci.png",
        "fig_ucr_vs_f1.png",
        "fig_training_curves.png",
        "fig_vs_condistill.png",
    }
    if filename not in allowed:
        raise HTTPException(status_code=404, detail=f"Figure '{filename}' is not allowed or available.")
    target = resolve_path(state.cfg, state.cfg["paths"]["results_dir"]) / filename
    if not target.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Real evaluation figure '{filename}' has not been generated yet.",
        )
    return FileResponse(path=str(target), media_type="image/png", filename=filename)


@app.get("/results/csv/{filename}")
def download_results_csv(filename: str):
    allowed = {"ablation_summary.csv", "radiologist_audit_sample.csv"}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail=f"CSV '{filename}' is not allowed or available.")
    target = resolve_path(state.cfg, state.cfg["paths"]["results_dir"]) / filename
    if not target.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Real evaluation file '{filename}' has not been generated yet.",
        )
    return FileResponse(path=str(target), media_type="text/csv", filename=filename)


def _read_and_validate_image(upload: UploadFile, raw_bytes: bytes) -> Image.Image:
    max_mb = float(state.cfg["api"].get("max_upload_mb", 15))
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image exceeds max upload size ({max_mb} MB).")

    allowed_mimes = set(state.cfg["api"].get("allowed_mime_types", ["image/png", "image/jpeg", "image/jpg", "image/webp"]))
    if upload.content_type and upload.content_type.lower() not in allowed_mimes:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported MIME type '{upload.content_type}'. Allowed: {sorted(allowed_mimes)}.",
        )
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def _run_inference(
    bundle: Dict[str, Any],
    condition_id: str,
    image: Image.Image,
    gate: int,
    prior_report: Optional[str],
) -> Dict[str, Any]:
    import torch

    model = bundle["model"]
    retrieval_store: Optional[CaseRetrievalStore] = bundle["retrieval_store"]
    summary = bundle["summary"]
    entities_vocab: List[str] = bundle["entities_vocab"]

    t0 = time.perf_counter()
    pixel_values = model.image_processor(images=image, return_tensors="pt")["pixel_values"]

    mem_tensor = None
    retrieved_cases: List[Dict[str, Any]] = []
    if model.use_retrieval and retrieval_store is not None:
        _, pooled = model.encode_images(pixel_values)
        q_np = pooled.float().cpu().numpy()
        hp = summary.get("hyperparameters", {})
        k_val = int(hp.get("k", state.cfg["retrieval"]["k"]))
        tau_val = float(hp.get("tau", state.cfg["retrieval"]["tau"]))
        mem_np, meta_list = retrieval_store.retrieve(q_np, k=k_val, tau=tau_val)
        mem_tensor = torch.from_numpy(mem_np)
        retrieved_cases = meta_list[0] if meta_list else []

    gen_cfg = dict(state.cfg["generation"])
    gen_cfg["max_new_tokens"] = int(get_compute_preset(state.cfg).get("max_new_tokens", 128))
    reports, kg_probs = model.generate_reports(
        pixel_values=pixel_values,
        gate=gate,
        memory_vectors=mem_tensor,
        prior_texts=[prior_report] if gate == 1 else None,
        banned_single_ids=bundle["banned_single_ids"],
        phrase_prefix_bans=bundle["phrase_prefix_bans"],
        generation_cfg=gen_cfg,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report_text = reports[0]
    found_words = find_comparison_words(report_text, state.comparison_words)
    spans = find_comparison_spans(report_text, state.comparison_words)
    has_cmp = contains_comparison_word(report_text, state.comparison_words)
    ucr_for_report = (1 if has_cmp else 0) if gate == 0 else None

    pred_entities: List[Dict[str, Any]] = []
    if kg_probs is not None and entities_vocab:
        thresh = float(state.cfg["kg_head"].get("pred_threshold", 0.5))
        probs_row = kg_probs[0]
        idxs = np.where(probs_row >= thresh)[0].tolist()
        if not idxs:
            idxs = np.argsort(probs_row)[::-1][:5].tolist()
        idxs = sorted(idxs, key=lambda i: float(probs_row[i]), reverse=True)[:12]
        pred_entities = [
            {"entity": pretty_entity_name(entities_vocab[i]), "score": round(float(probs_row[i]), 3)}
            for i in idxs
        ]

    return {
        "condition": condition_id,
        "canonical_condition": bundle["canonical_id"],
        "decoder_model_id": model.decoder_model_id,
        "decoder_fallback_active": model.decoder_fallback_active,
        "gate": gate,
        "report": report_text,
        "comparison_words_found": found_words,
        "comparison_spans": spans,
        "ucr_for_report": ucr_for_report,
        "predicted_entities": pred_entities,
        "retrieved_cases": retrieved_cases,
        "latency_ms": latency_ms,
        "disclaimer": state.cfg["project"]["disclaimer"],
    }


def _require_bundle(condition: str) -> Dict[str, Any]:
    valid_ids = {c["id"] for c in state.cfg["conditions"]}
    if condition not in valid_ids:
        raise HTTPException(status_code=400, detail=f"Invalid condition '{condition}'. Allowed: {sorted(valid_ids)}")
    canonical = get_canonical_condition_id(state.cfg, condition)
    bundle = state.models.get(canonical)
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Real checkpoint for condition '{condition}' is not loaded on this server. "
                "Train and export checkpoints from VERISCRIBE_Backend.ipynb (Colab T4) and "
                "place them in veriscribe/checkpoints/, then restart the API. No fake outputs are returned."
            ),
        )
    return bundle


@app.post("/generate")
async def generate(
    image: UploadFile = File(...),
    g: int = Form(0),
    prior_report: Optional[str] = Form(None),
    condition: str = Form("C5"),
) -> Dict[str, Any]:
    if g not in (0, 1):
        raise HTTPException(status_code=400, detail="Gate parameter `g` must be 0 (no prior) or 1 (prior given).")
    raw_bytes = await image.read()
    pil_img = _read_and_validate_image(image, raw_bytes)
    bundle = _require_bundle(condition)
    return _run_inference(bundle, condition_id=condition, image=pil_img, gate=g, prior_report=prior_report)


@app.post("/compare")
async def compare_c0_c5(
    image: UploadFile = File(...),
    g: int = Form(0),
    prior_report: Optional[str] = Form(None),
) -> Dict[str, Any]:
    if g not in (0, 1):
        raise HTTPException(status_code=400, detail="Gate parameter `g` must be 0 or 1.")
    raw_bytes = await image.read()
    pil_img = _read_and_validate_image(image, raw_bytes)
    bundle_c0 = _require_bundle("C0")
    bundle_c5 = _require_bundle("C5")

    res_c0 = _run_inference(bundle_c0, condition_id="C0", image=pil_img, gate=g, prior_report=prior_report)
    res_c5 = _run_inference(bundle_c5, condition_id="C5", image=pil_img, gate=g, prior_report=prior_report)
    return {
        "gate": g,
        "baseline_C0": res_c0,
        "veriscribe_C5": res_c5,
        "disclaimer": state.cfg["project"]["disclaimer"],
    }
