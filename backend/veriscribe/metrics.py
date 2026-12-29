"""Evaluation metrics: official CheXbert F1 (micro/macro), BLEU-4, ROUGE-L, METEOR, UCR, IDG.

Official CheXbert (`chexbert.pth`) is the default required labeler.
Silent fallbacks are refused; fallback is allowed only when `allow_chexbert_fallback: true`
and is explicitly flagged in every output dictionary.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score

from .gating import contains_comparison_word

logger = logging.getLogger("veriscribe")

CHEXBERT_CONDITIONS: List[str] = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]

# Explicit fallback keyword patterns — used ONLY when allow_chexbert_fallback=true
_FALLBACK_PATTERNS: Dict[str, str] = {
    "Enlarged Cardiomediastinum": r"enlarged cardiomediastin|widened mediastin",
    "Cardiomegaly": r"cardiomegal|enlarged heart|enlarged cardiac",
    "Lung Opacity": r"opacit|infiltrat|airspace disease",
    "Lung Lesion": r"nodule|mass|lesion",
    "Edema": r"edema|vascular congestion|interstitial fluid",
    "Consolidation": r"consolidat",
    "Pneumonia": r"pneumonia",
    "Atelectasis": r"atelecta|collapse",
    "Pneumothorax": r"pneumothor",
    "Pleural Effusion": r"effusion|pleural fluid",
    "Pleural Other": r"pleural thicken|pleural plaque",
    "Fracture": r"fracture",
    "Support Devices": r"pacemaker|catheter|tube|picc|line|wire|stent|clip|port",
    "No Finding": r"no acute|unremarkable|normal chest|clear lungs",
}


class OfficialCheXbertLabeler:
    """Official CheXbert 14-observation BERTLabeler loading Stanford AIMI `chexbert.pth`.

    Class encoding per condition:
      0: Blank/Not mentioned, 1: Positive, 2: Negative, 3: Uncertain
      (Condition 13 'No Finding' has 2 classes: 0=blank, 1=positive.)
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        batch_size: int = 16,
        device: Optional[str] = None,
    ) -> None:
        import torch
        import torch.nn as nn
        from transformers import BertModel, BertTokenizer

        ckpt_p = Path(checkpoint_path)
        if not ckpt_p.is_file():
            raise FileNotFoundError(
                f"Official CheXbert checkpoint not found at: {ckpt_p}\n"
                "Download the official Stanford AIMI `chexbert.pth` weights (see README.md) "
                "and place it at `veriscribe/weights/chexbert.pth` (or set CHEXBERT_CHECKPOINT)."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

        class _BERTLabeler(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bert = BertModel.from_pretrained("bert-base-uncased")
                self.dropout = nn.Dropout(0.1)
                h = self.bert.config.hidden_size
                self.linear_heads = nn.ModuleList([nn.Linear(h, 4) for _ in range(13)])
                self.linear_heads.append(nn.Linear(h, 2))

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
                out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
                cls_out = self.dropout(out.last_hidden_state[:, 0, :])
                return [head(cls_out) for head in self.linear_heads]

        model = _BERTLabeler()
        raw_state = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        state_dict = raw_state.get("model_state_dict", raw_state)
        # Strip DataParallel 'module.' prefix if present
        cleaned_state = {
            (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
        }
        model.load_state_dict(cleaned_state, strict=True)
        model.to(self.device)
        model.eval()
        self.model = model
        self._torch = torch
        logger.info("Loaded official CheXbert labeler from %s (device=%s).", ckpt_p, self.device)

    def label_reports(self, reports: Sequence[str]) -> np.ndarray:
        """Return binary positive matrix [N, 14] (1 where predicted class == Positive)."""
        if not reports:
            return np.zeros((0, 14), dtype=np.int32)
        torch = self._torch
        preds_all: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(reports), self.batch_size):
                chunk = [r if (r and r.strip()) else " " for r in reports[start : start + self.batch_size]]
                enc = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attn_mask = enc["attention_mask"].to(self.device)
                heads_out = self.model(input_ids=input_ids, attention_mask=attn_mask)
                batch_mat = np.zeros((len(chunk), 14), dtype=np.int32)
                for col, logits in enumerate(heads_out):
                    cls_idx = torch.argmax(logits, dim=-1).cpu().numpy()
                    # Positive is class 1 across all 14 observations
                    batch_mat[:, col] = (cls_idx == 1).astype(np.int32)
                preds_all.append(batch_mat)
        return np.concatenate(preds_all, axis=0)


def _fallback_chexbert_labels(reports: Sequence[str]) -> np.ndarray:
    """Explicit documented regex fallback ONLY if allow_chexbert_fallback=true."""
    mat = np.zeros((len(reports), 14), dtype=np.int32)
    neg_rx = re.compile(r"\b(no|without|negative for|free of|absent|resolved)\b", re.IGNORECASE)
    for r_idx, rep in enumerate(reports):
        text = (rep or "").lower()
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        for c_idx, cond in enumerate(CHEXBERT_CONDITIONS):
            pat = _FALLBACK_PATTERNS[cond]
            if cond == "No Finding":
                if re.search(pat, text):
                    mat[r_idx, c_idx] = 1
                continue
            for sent in sentences:
                if re.search(pat, sent) and not neg_rx.search(sent):
                    mat[r_idx, c_idx] = 1
                    break
    return mat


def compute_chexbert_f1(
    references: Sequence[str],
    hypotheses: Sequence[str],
    checkpoint_path: str | Path,
    use_official: bool = True,
    allow_fallback: bool = False,
    batch_size: int = 16,
    cached_labeler: Optional[OfficialCheXbertLabeler] = None,
) -> Tuple[Dict[str, Any], Optional[OfficialCheXbertLabeler]]:
    """Compute CheXbert micro and macro F1 over the 14 observations."""
    labeler = cached_labeler
    backend = "official_chexbert"
    is_fallback = False

    if use_official:
        if labeler is None:
            try:
                labeler = OfficialCheXbertLabeler(checkpoint_path=checkpoint_path, batch_size=batch_size)
            except Exception as exc:
                if not allow_fallback:
                    raise RuntimeError(
                        "Official CheXbert failed to load and allow_chexbert_fallback=false. "
                        f"Place `chexbert.pth` at `{checkpoint_path}`.\nOriginal error: {exc}"
                    ) from exc
                logger.warning("Official CheXbert unavailable (%s). Using EXPLICIT FALLBACK keyword labeler.", exc)
                backend = "fallback_keyword_chexpert"
                is_fallback = True
    else:
        if not allow_fallback:
            raise RuntimeError("use_official_chexbert=false requires allow_chexbert_fallback=true.")
        backend = "fallback_keyword_chexpert"
        is_fallback = True

    if is_fallback or labeler is None:
        y_true = _fallback_chexbert_labels(references)
        y_pred = _fallback_chexbert_labels(hypotheses)
    else:
        y_true = labeler.label_reports(references)
        y_pred = labeler.label_reports(hypotheses)

    micro = float(f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0))
    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_obs = {
        name: round(float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0)), 4)
        for i, name in enumerate(CHEXBERT_CONDITIONS)
    }
    return (
        {
            "backend": backend,
            "is_fallback": is_fallback,
            "chexbert_f1_micro": round(micro, 5),
            "chexbert_f1_macro": round(macro, 5),
            "per_observation_f1": per_obs,
            "y_true": y_true,
            "y_pred": y_pred,
        },
        labeler,
    )


def compute_ucr(
    reports: Sequence[str],
    comparison_words: Sequence[str],
    gates: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute Unsupported Comparison Rate over D0 (cases where g=0):

      UCR = (1 / N0) * sum_{n in D0} I(y_n ∩ W != empty)
    """
    if gates is not None and len(gates) != len(reports):
        raise ValueError("gates length must match reports length.")

    flags: List[int] = []
    for i, rep in enumerate(reports):
        g = int(gates[i]) if gates is not None else 0
        if g == 0:
            flags.append(int(contains_comparison_word(str(rep or ""), comparison_words)))

    n0 = len(flags)
    ucr = float(np.mean(flags)) if n0 > 0 else 0.0
    return {
        "ucr": round(ucr, 5),
        "n_d0": n0,
        "unsupported_count": int(sum(flags)),
        "per_case_flags": flags,
    }


def compute_word_rates_percent(reports: Sequence[str]) -> Dict[str, float]:
    """Compute exact percentage of reports containing 'prior' and 'unchanged'
    (matching the published ConDistill table definition)."""
    if not reports:
        return {"prior": 0.0, "unchanged": 0.0}
    n = len(reports)
    prior_hits = sum(1 for r in reports if re.search(r"(?<!\w)prior(?!\w)", str(r or ""), re.IGNORECASE))
    unch_hits = sum(1 for r in reports if re.search(r"(?<!\w)unchanged(?!\w)", str(r or ""), re.IGNORECASE))
    return {
        "prior": round(100.0 * prior_hits / n, 3),
        "unchanged": round(100.0 * unch_hits / n, 3),
    }


def compute_nlg_metrics(references: Sequence[str], hypotheses: Sequence[str]) -> Dict[str, float]:
    """Compute BLEU-4, ROUGE-L (F-measure), and METEOR."""
    if not references or not hypotheses:
        return {"bleu4": 0.0, "rouge_l": 0.0, "meteor": 0.0}

    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer

    ref_toks = [[(r or "").lower().split()] for r in references]
    hyp_toks = [(h or "").lower().split() for h in hypotheses]
    smooth = SmoothingFunction().method1
    bleu4 = float(corpus_bleu(ref_toks, hyp_toks, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_vals = [
        scorer.score((r or "").lower(), (h or "").lower())["rougeL"].fmeasure
        for r, h in zip(references, hypotheses)
    ]

    meteor_vals: List[float] = []
    for r_tok, h_tok in zip(ref_toks, hyp_toks):
        try:
            meteor_vals.append(float(meteor_score(r_tok, h_tok)))
        except LookupError:
            # Ensure wordnet downloaded in notebook cell 0; return 0.0 only if missing on bare CPU
            meteor_vals.append(0.0)

    return {
        "bleu4": round(bleu4, 5),
        "rouge_l": round(float(np.mean(rouge_vals)), 5),
        "meteor": round(float(np.mean(meteor_vals)), 5),
    }


def compute_idg(f1_real: float, f1_control: float) -> float:
    """Image-Dependence Gap: IDG = F1(x) - F1(x_shuffled_or_blank_image)."""
    return round(float(f1_real) - float(f1_control), 5)


def evaluate_prediction_payload(
    payload: Dict[str, Any],
    comparison_words: Sequence[str],
    chexbert_checkpoint: str | Path,
    use_official_chexbert: bool = True,
    allow_chexbert_fallback: bool = False,
    chexbert_batch_size: int = 16,
    primary_f1_key: str = "macro",
    reference_field: str = "reference_original",
    cached_labeler: Optional[OfficialCheXbertLabeler] = None,
) -> Tuple[Dict[str, Any], Optional[OfficialCheXbertLabeler]]:
    """Evaluate a saved generation JSON payload with all clinical, NLG, and UCR metrics."""
    preds = payload["predictions"]
    references = [p.get(reference_field, p["reference_original"]) for p in preds]
    hypotheses = [p["generated_report"] for p in preds]
    gates = [int(p.get("gate", payload.get("gate", 0))) for p in preds]

    chex, labeler = compute_chexbert_f1(
        references=references,
        hypotheses=hypotheses,
        checkpoint_path=chexbert_checkpoint,
        use_official=use_official_chexbert,
        allow_fallback=allow_chexbert_fallback,
        batch_size=chexbert_batch_size,
        cached_labeler=cached_labeler,
    )
    nlg = compute_nlg_metrics(references, hypotheses)
    ucr_res = compute_ucr(hypotheses, comparison_words=comparison_words, gates=gates)
    word_rates = compute_word_rates_percent(hypotheses)
    gt_word_rates = compute_word_rates_percent(references)

    primary_val = chex["chexbert_f1_macro"] if primary_f1_key == "macro" else chex["chexbert_f1_micro"]

    # Per-case F1 proxy (sample F1 over 14 observations) for paired bootstrap over test cases
    y_true = chex["y_true"]
    y_pred = chex["y_pred"]
    per_case_f1: List[float] = []
    for i in range(len(preds)):
        per_case_f1.append(float(f1_score(y_true[i], y_pred[i], zero_division=0)))

    metrics = {
        "condition_id": payload["condition_id"],
        "canonical_condition_id": payload.get("canonical_condition_id", payload["condition_id"]),
        "seed": int(payload["seed"]),
        "split": payload["split"],
        "gate": int(payload["gate"]),
        "control_mode": payload.get("control_mode", "normal"),
        "oracle_kg_leakage_audit": bool(payload.get("oracle_kg_leakage_audit", False)),
        "dataset": payload["dataset"],
        "decoder_model_id": payload.get("decoder_model_id"),
        "decoder_fallback_active": bool(payload.get("decoder_fallback_active", False)),
        "num_cases": len(preds),
        "ms_per_report": payload.get("ms_per_report", 0.0),
        "chexbert_backend": chex["backend"],
        "chexbert_is_fallback": chex["is_fallback"],
        "primary_chexbert_f1_type": primary_f1_key,
        "primary_chexbert_f1": round(float(primary_val), 5),
        "chexbert_f1_micro": chex["chexbert_f1_micro"],
        "chexbert_f1_macro": chex["chexbert_f1_macro"],
        "per_observation_f1": chex["per_observation_f1"],
        "bleu4": nlg["bleu4"],
        "rouge_l": nlg["rouge_l"],
        "meteor": nlg["meteor"],
        "ucr": ucr_res["ucr"],
        "ucr_n_d0": ucr_res["n_d0"],
        "ucr_unsupported_count": ucr_res["unsupported_count"],
        "prior_rate_percent": word_rates["prior"],
        "unchanged_rate_percent": word_rates["unchanged"],
        "gt_prior_rate_percent": gt_word_rates["prior"],
        "gt_unchanged_rate_percent": gt_word_rates["unchanged"],
        # Per-case vectors kept internally for paired bootstrap; stripped from summary tables if desired
        "per_case_ucr": ucr_res["per_case_flags"],
        "per_case_f1": [round(v, 5) for v in per_case_f1],
    }
    return metrics, labeler
