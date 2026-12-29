"""Shared utilities: config loading, seeding, logging, device/precision helpers."""

from __future__ import annotations

import json
import logging
import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

try:
    import torch
except ImportError:  # pragma: no cover - allows CPU-only pure stats/gating tests
    torch = None  # type: ignore[assignment]


LOGGER_NAME = "veriscribe"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the package logger."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def get_repo_root(config_path: Optional[str | Path] = None) -> Path:
    """Resolve the veriscribe repository root directory."""
    if config_path is not None:
        cfg_p = Path(config_path).resolve()
        if cfg_p.parent.name == "config":
            return cfg_p.parent.parent
        return cfg_p.parent
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path = "config/default.yaml") -> Dict[str, Any]:
    """Load YAML configuration and apply environment variable overrides.

    Environment overrides supported:
      - VERISCRIBE_COMPUTE_MODE
      - VERISCRIBE_DATASET
      - VERISCRIBE_DECODER_MODE
      - VERISCRIBE_IU_DIR
      - VERISCRIBE_MIMIC_DIR
      - VERISCRIBE_CXR_PRO_DIR
      - CHEXBERT_CHECKPOINT
      - VERISCRIBE_RESULTS_DIR
      - VERISCRIBE_CHECKPOINTS_DIR
    """
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    repo_root = get_repo_root(cfg_path)
    cfg["_repo_root"] = str(repo_root)
    cfg["_config_path"] = str(cfg_path.resolve())

    env_overrides: List[Tuple[str, Tuple[str, ...]]] = [
        ("VERISCRIBE_COMPUTE_MODE", ("compute_mode",)),
        ("VERISCRIBE_DATASET", ("data", "dataset")),
        ("VERISCRIBE_DECODER_MODE", ("models", "decoder_mode")),
        ("VERISCRIBE_IU_DIR", ("paths", "iu_xray_dir")),
        ("VERISCRIBE_MIMIC_DIR", ("paths", "mimic_cxr_dir")),
        ("VERISCRIBE_CXR_PRO_DIR", ("paths", "cxr_pro_dir")),
        ("CHEXBERT_CHECKPOINT", ("paths", "chexbert_checkpoint")),
        ("VERISCRIBE_RESULTS_DIR", ("paths", "results_dir")),
        ("VERISCRIBE_CHECKPOINTS_DIR", ("paths", "checkpoints_dir")),
    ]
    for env_key, nested_keys in env_overrides:
        val = os.getenv(env_key)
        if val:
            cursor = cfg
            for key in nested_keys[:-1]:
                cursor = cursor.setdefault(key, {})
            cursor[nested_keys[-1]] = val

    return cfg


def resolve_path(cfg: Dict[str, Any], path_value: str | Path) -> Path:
    """Resolve a possibly relative path against the repository root."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    return Path(cfg.get("_repo_root", ".")).resolve() / p


def get_compute_preset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return the active compute preset dictionary."""
    mode = cfg["compute_mode"]
    presets = cfg["compute_presets"]
    if mode not in presets:
        raise ValueError(f"Unknown compute_mode '{mode}'. Choose from {list(presets.keys())}.")
    return deepcopy(presets[mode])


def get_condition_spec(cfg: Dict[str, Any], condition_id: str) -> Dict[str, Any]:
    """Look up a condition definition (e.g., C0..C5, P0, P5) from config."""
    for cond in cfg["conditions"]:
        if cond["id"] == condition_id:
            return deepcopy(cond)
    valid = [c["id"] for c in cfg["conditions"]]
    raise ValueError(f"Unknown condition '{condition_id}'. Valid conditions: {valid}")


def resolve_decoder_info(cfg: Dict[str, Any], condition_id: str) -> Dict[str, Any]:
    """Determine the active decoder Hugging Face ID and fallback status."""
    cond = get_condition_spec(cfg, condition_id)
    models_cfg = cfg["models"]
    role = cond["decoder_role"]
    decoder_mode = models_cfg.get("decoder_mode", "phi3_fallback")
    primary_id = models_cfg["primary_decoder"]
    baseline_id = models_cfg["baseline_decoder"]

    if role == "baseline":
        return {
            "model_id": baseline_id,
            "role": role,
            "decoder_fallback_active": False,
            "primary_decoder_requested": baseline_id,
        }

    if decoder_mode == "medgemma":
        return {
            "model_id": primary_id,
            "role": role,
            "decoder_fallback_active": False,
            "primary_decoder_requested": primary_id,
        }

    return {
        "model_id": baseline_id,
        "role": role,
        "decoder_fallback_active": True,
        "primary_decoder_requested": primary_id,
    }


def get_canonical_condition_id(cfg: Dict[str, Any], condition_id: str) -> str:
    """When Phi-3 fallback is active and reuse is enabled, map P0->C0 and P5->C5."""
    if not cfg["models"].get("reuse_identical_fallback_runs", True):
        return condition_id
    if cfg["models"].get("decoder_mode", "phi3_fallback") != "phi3_fallback":
        return condition_id

    cond = get_condition_spec(cfg, condition_id)
    if cond["decoder_role"] != "baseline":
        return condition_id

    for other in cfg["conditions"]:
        if (
            other["decoder_role"] == "primary"
            and other["reports"] == cond["reports"]
            and other["use_gate"] == cond["use_gate"]
            and other["use_kg"] == cond["use_kg"]
            and other["use_retrieval"] == cond["use_retrieval"]
        ):
            return other["id"]
    return condition_id


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def detect_mixed_precision(cfg: Dict[str, Any]) -> Tuple[str, Any]:
    """Return (precision_name, torch_dtype) safe for T4 (fp16) and A100/A40 (bf16)."""
    if torch is None:
        return ("fp32", None)
    if not torch.cuda.is_available():
        return ("fp32", torch.float32)

    pref = cfg.get("training", {}).get("mixed_precision", "auto")
    if pref == "bf16":
        if torch.cuda.is_bf16_supported():
            return ("bf16", torch.bfloat16)
        return ("fp16", torch.float16)
    if pref == "fp16":
        return ("fp16", torch.float16)
    if pref == "fp32":
        return ("fp32", torch.float32)

    # auto: T4 (SM75) reports False for native bf16 tensor cores on older setups
    # or suboptimal bf16; check capability >= 8.0 for Ampere+ bf16.
    major, _ = torch.cuda.get_device_capability()
    if major >= 8 and torch.cuda.is_bf16_supported():
        return ("bf16", torch.bfloat16)
    return ("fp16", torch.float16)


def get_device() -> str:
    """Return 'cuda' if available else 'cpu'."""
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def save_json(data: Any, path: str | Path) -> Path:
    """Write JSON atomically with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(target)
    return target


def load_json(path: str | Path) -> Any:
    """Load JSON file from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str | Path) -> Path:
    """Create directory tree if it does not exist and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
