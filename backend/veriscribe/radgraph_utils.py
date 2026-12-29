"""RadGraph entity extraction and top-N ground-truth graph vocabulary (G_gt).

Official RadGraph is the default required extractor. Fallback keyword extraction
is disabled unless explicitly enabled with `allow_radgraph_fallback: true` and
is always flagged in metadata/results.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .utils import load_json, save_json

logger = logging.getLogger("veriscribe")

# Only used if user explicitly sets data.allow_radgraph_fallback = true
FALLBACK_RADIOLOGY_ENTITIES: List[str] = [
    "cardiomegaly", "effusion", "pleural effusion", "pneumothorax", "edema",
    "pulmonary edema", "consolidation", "atelectasis", "opacity", "opacities",
    "infiltrate", "infiltrates", "pneumonia", "emphysema", "nodule", "nodules",
    "mass", "masses", "hernia", "hiatal hernia", "fracture", "rib fracture",
    "scoliosis", "calcification", "granuloma", "fibrosis", "scarring",
    "blunting", "costophrenic angle", "hyperinflation", "tortuous aorta",
    "aortic calcification", "mediastinum", "hila", "hilum", "trachea",
    "diaphragm", "hemidiaphragm", "lung", "lungs", "lobe", "upper lobe",
    "lower lobe", "middle lobe", "base", "bases", "apex", "apices",
    "bilateral", "right", "left", "focal", "diffuse", "mild", "moderate",
    "severe", "acute", "chronic", "normal", "clear", "unremarkable",
    "pneumomediastinum", "pleural thickening", "interstitial", "vascular",
    "congestion", "engorgement", "silhouette", "cardiac silhouette",
    "degenerative", "osteophyte", "spine", "thoracic spine", "ribs", "clavicle",
    "sternotomy", "pacemaker", "catheter", "tube", "endotracheal", "picc",
    "support device", "airspace disease", "reticular", "ground glass",
    "lymphadenopathy", "widened mediastinum", "pericardial", "free air",
    "subcutaneous emphysema", "bullae", "bronchiectasis", "collapse",
]


def _normalize_entity(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s\-/]", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class RadGraphExtractor:
    """Extract normalized entities from radiology reports via official RadGraph."""

    def __init__(
        self,
        model_type: str = "radgraph",
        use_official: bool = True,
        allow_fallback: bool = False,
    ) -> None:
        self.model_type = model_type
        self.use_official = use_official
        self.allow_fallback = allow_fallback
        self.backend_used = "uninitialized"
        self._model: Any = None
        self._initialize()

    def _initialize(self) -> None:
        if self.use_official:
            try:
                from radgraph import RadGraph  # type: ignore[import-not-found]

                logger.info("Loading official RadGraph extractor (model_type=%s)...", self.model_type)
                self._model = RadGraph(model_type=self.model_type)
                self.backend_used = f"official_radgraph:{self.model_type}"
                return
            except Exception as exc:
                if not self.allow_fallback:
                    raise RuntimeError(
                        "Official RadGraph is enabled (data.use_official_radgraph=true) "
                        "but failed to load. Install it with `pip install radgraph` and ensure "
                        "network/HF cache access for model weights, or explicitly set "
                        "`data.allow_radgraph_fallback: true` to acknowledge using a fallback.\n"
                        f"Original error: {exc}"
                    ) from exc
                logger.warning(
                    "Official RadGraph unavailable (%s). Falling back to explicit keyword extraction "
                    "(allow_radgraph_fallback=true).",
                    exc,
                )

        if not self.allow_fallback:
            raise RuntimeError(
                "RadGraph extractor disabled and fallback not permitted "
                "(set data.use_official_radgraph=true or data.allow_radgraph_fallback=true)."
            )
        self.backend_used = "fallback_keyword_entities"

    def extract_batch(self, reports: Sequence[str], batch_size: int = 32) -> List[List[str]]:
        """Extract list of unique normalized entity tokens per report."""
        if not reports:
            return []

        if self.backend_used.startswith("official_radgraph"):
            results: List[List[str]] = []
            for start in range(0, len(reports), batch_size):
                chunk = [r if r and r.strip() else "normal" for r in reports[start : start + batch_size]]
                raw_out = self._model(chunk)
                # radgraph returns dict keyed by str(index) -> {"entities": {...}}
                for i in range(len(chunk)):
                    entry = raw_out.get(str(i), {}) if isinstance(raw_out, dict) else {}
                    ents_dict = entry.get("entities", {})
                    ents: List[str] = []
                    seen = set()
                    for ent_info in ents_dict.values():
                        label = str(ent_info.get("label", "")).upper()
                        # Keep clinically grounded observations & anatomy, skipping uncertain-only noise
                        if label.startswith("OBS-") or label.startswith("ANAT-"):
                            tok = _normalize_entity(str(ent_info.get("tokens", "")))
                            tag = f"{label}:{tok}" if tok else ""
                            if tok and tag not in seen:
                                seen.add(tag)
                                ents.append(tag)
                    results.append(ents)
            return results

        # Documented explicit fallback only
        results = []
        for report in reports:
            low = (report or "").lower()
            ents = []
            for kw in FALLBACK_RADIOLOGY_ENTITIES:
                if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", low):
                    ents.append(f"FALLBACK:{kw}")
            results.append(sorted(set(ents)))
        return results


def build_entity_vocab(
    train_entities: Sequence[Sequence[str]],
    top_n: int = 200,
    min_freq: int = 2,
    backend_used: str = "official_radgraph",
) -> Dict[str, Any]:
    """Build top-N entity vocabulary strictly from the training split."""
    counter: Counter[str] = Counter()
    for ents in train_entities:
        for e in set(ents):
            counter[e] += 1

    filtered = [(ent, freq) for ent, freq in counter.most_common() if freq >= min_freq]
    selected = filtered[:top_n]
    vocab_list = [ent for ent, _ in selected]
    freq_map = {ent: int(freq) for ent, freq in selected}

    return {
        "backend_used": backend_used,
        "is_fallback": not backend_used.startswith("official_radgraph"),
        "vocab_size": len(vocab_list),
        "requested_top_n": int(top_n),
        "min_freq": int(min_freq),
        "entities": vocab_list,
        "entity_to_idx": {ent: idx for idx, ent in enumerate(vocab_list)},
        "frequencies": freq_map,
    }


def entities_to_multihot(
    entities_list: Sequence[Sequence[str]],
    entity_to_idx: Dict[str, int],
) -> np.ndarray:
    """Convert extracted entity lists into binary multi-hot matrix [N, V]."""
    mat = np.zeros((len(entities_list), len(entity_to_idx)), dtype=np.float32)
    for row_idx, ents in enumerate(entities_list):
        for ent in ents:
            col_idx = entity_to_idx.get(ent)
            if col_idx is not None:
                mat[row_idx, col_idx] = 1.0
    return mat


def pretty_entity_name(raw_entity: str) -> str:
    """Strip label prefix (e.g., 'OBS-DP:cardiomegaly' -> 'cardiomegaly')."""
    if ":" in raw_entity:
        _, term = raw_entity.split(":", 1)
        return term.strip()
    return raw_entity.strip()


def save_entity_vocab(vocab: Dict[str, Any], path: str | Path) -> Path:
    return save_json(vocab, path)


def load_entity_vocab(path: str | Path) -> Dict[str, Any]:
    return load_json(path)
