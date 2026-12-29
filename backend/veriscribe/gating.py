"""Evidence-gated decoding mask, phrase matcher, and comparison-word penalty L_cmp."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import torch
    import torch.nn.functional as F
    from transformers import LogitsProcessor
except ImportError:  # pragma: no cover - pure-Python gating helpers remain usable without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    LogitsProcessor = object  # type: ignore[assignment,misc]


def load_comparison_words(path: str | Path) -> List[str]:
    """Load comparison words and multi-word phrases from a UTF-8 text file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Comparison word list not found: {p}")
    words: List[str] = []
    seen: Set[str] = set()
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip().lower()
        if not line or line.startswith("#"):
            continue
        if line not in seen:
            seen.add(line)
            words.append(line)
    if not words:
        raise ValueError(f"Comparison word list is empty: {p}")
    return words


def compile_comparison_regex(words: Sequence[str]) -> re.Pattern[str]:
    """Compile a word-boundary regex matching any comparison word or phrase."""
    # Sort longest first so multi-word phrases match before substrings
    ordered = sorted(set(w.strip().lower() for w in words if w.strip()), key=len, reverse=True)
    escaped = [r"\s+".join(re.escape(part) for part in w.split()) for w in ordered]
    pattern = r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)"
    return re.compile(pattern, flags=re.IGNORECASE)


def find_comparison_words(text: str, words: Sequence[str]) -> List[str]:
    """Return sorted unique comparison words/phrases matched in text (lowercased)."""
    if not text:
        return []
    rx = compile_comparison_regex(words)
    found: Set[str] = set()
    for match in rx.finditer(text):
        normalized = re.sub(r"\s+", " ", match.group(0).strip().lower())
        found.add(normalized)
    return sorted(found)


def find_comparison_spans(text: str, words: Sequence[str]) -> List[Dict[str, object]]:
    """Return character spans for matched comparison words/phrases in text."""
    if not text:
        return []
    rx = compile_comparison_regex(words)
    return [
        {
            "term": re.sub(r"\s+", " ", m.group(0).strip().lower()),
            "text": m.group(0),
            "start": m.start(),
            "end": m.end(),
        }
        for m in rx.finditer(text)
    ]


def contains_comparison_word(text: str, words: Sequence[str]) -> bool:
    """Return True if text contains at least one comparison word or phrase."""
    if not text:
        return False
    return compile_comparison_regex(words).search(text) is not None


def remove_comparison_sentences(text: str, words: Sequence[str]) -> str:
    """Approximate prior-free report creation by dropping sentences containing W."""
    if not text:
        return ""
    rx = compile_comparison_regex(words)
    # Split on sentence-ending punctuation while keeping structure clean
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    kept = [s.strip() for s in sentences if s.strip() and not rx.search(s)]
    return " ".join(kept).strip()


def build_comparison_token_structures(
    tokenizer: object,
    words: Sequence[str],
    include_leading_space: bool = True,
    include_capitalized: bool = True,
) -> Tuple[List[int], Dict[Tuple[int, ...], Set[int]]]:
    """Map comparison words/phrases to banned single token IDs and phrase prefix bans.

    Returns:
      - banned_single_ids: sorted unique token IDs representing standalone single-token
        comparison words (used directly in L_cmp and single-step logit masking).
      - phrase_prefix_bans: mapping prefix_tuple -> set of next token IDs that would
        complete a banned multi-token word or phrase.
    """
    single_ids: Set[int] = set()
    prefix_bans: Dict[Tuple[int, ...], Set[int]] = {}
    vocab_size = getattr(tokenizer, "vocab_size", None)

    variants_per_word: List[str] = []
    for word in words:
        base = word.strip().lower()
        if not base:
            continue
        forms = {base}
        if include_capitalized:
            forms.add(base.capitalize())
            forms.add(base.upper())
        for form in list(forms):
            variants_per_word.append(form)
            if include_leading_space:
                variants_per_word.append(" " + form)

    for variant in sorted(set(variants_per_word)):
        token_ids: List[int] = tokenizer.encode(variant, add_special_tokens=False)  # type: ignore[attr-defined]
        if not token_ids:
            continue
        # Validate word-level tokenization strictly matches intended piece
        if vocab_size is not None and any(tid < 0 or tid >= vocab_size for tid in token_ids):
            continue
        if len(token_ids) == 1:
            single_ids.add(int(token_ids[0]))
        else:
            prefix = tuple(int(t) for t in token_ids[:-1])
            last_tok = int(token_ids[-1])
            prefix_bans.setdefault(prefix, set()).add(last_tok)

    return sorted(single_ids), prefix_bans


def build_banned_token_ids(tokenizer: object, words: Sequence[str]) -> List[int]:
    """Convenience helper returning standalone banned token IDs for W."""
    single_ids, _ = build_comparison_token_structures(tokenizer, words)
    return single_ids


class ComparisonGateLogitsProcessor(LogitsProcessor):  # type: ignore[misc]
    """Mask logits of comparison words/phrases W to -inf when gate g=0.

    Supports both single-token comparison words and multi-token phrases
    (e.g., 'compared with', 'compared to') via prefix-state matching over
    the generated suffix only (after prompt_length).
    """

    def __init__(
        self,
        banned_single_ids: Sequence[int],
        phrase_prefix_bans: Optional[Dict[Tuple[int, ...], Set[int]]] = None,
        gate: int = 0,
        prompt_length: int = 0,
        block_phrases: bool = True,
    ) -> None:
        if gate not in (0, 1):
            raise ValueError(f"Gate must be 0 or 1, got {gate}.")
        self.banned_single_ids: List[int] = sorted(set(int(i) for i in banned_single_ids))
        self.phrase_prefix_bans: Dict[Tuple[int, ...], Set[int]] = phrase_prefix_bans or {}
        self.gate = gate
        self.prompt_length = prompt_length
        self.block_phrases = block_phrases
        self._max_prefix_len = max((len(k) for k in self.phrase_prefix_bans), default=0)

    def __call__(self, input_ids: "torch.Tensor", scores: "torch.Tensor") -> "torch.Tensor":
        if self.gate == 1:
            return scores

        vocab_dim = scores.shape[-1]
        if self.banned_single_ids:
            valid_ids = [idx for idx in self.banned_single_ids if 0 <= idx < vocab_dim]
            if valid_ids:
                scores[:, valid_ids] = float("-inf")

        if self.block_phrases and self.phrase_prefix_bans:
            batch_size = input_ids.shape[0]
            for b in range(batch_size):
                gen_seq = input_ids[b, self.prompt_length :].tolist()
                if not gen_seq:
                    continue
                max_k = min(len(gen_seq), self._max_prefix_len)
                for k in range(1, max_k + 1):
                    suffix = tuple(int(t) for t in gen_seq[-k:])
                    next_banned = self.phrase_prefix_bans.get(suffix)
                    if next_banned:
                        for tid in next_banned:
                            if 0 <= tid < vocab_dim:
                                scores[b, tid] = float("-inf")
        return scores


def apply_gate_mask_to_logits(
    logits: "torch.Tensor",
    banned_token_ids: Sequence[int],
    gate: int,
) -> "torch.Tensor":
    """Pure tensor helper applying -inf mask to banned_token_ids when gate == 0."""
    if torch is None:
        raise RuntimeError("PyTorch is required for apply_gate_mask_to_logits.")
    if gate not in (0, 1):
        raise ValueError(f"Gate must be 0 or 1, got {gate}.")
    masked = logits.clone()
    if gate == 0 and banned_token_ids:
        vocab_dim = masked.shape[-1]
        valid = [int(i) for i in banned_token_ids if 0 <= int(i) < vocab_dim]
        if valid:
            masked[..., valid] = float("-inf")
    return masked


def compute_l_cmp(
    logits: "torch.Tensor",
    target_mask: "torch.Tensor",
    banned_token_ids: Sequence[int],
    gate_values: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Compute differentiable comparison-word penalty:

      L_cmp = (1 / T) * sum_t sum_{w in W} p_t(w)

    weighted per sample by (1 - g).

    Args:
      logits: [B, S, V] decoder logits aligned with target tokens.
      target_mask: [B, S] binary/float mask (1 for report tokens, 0 for ignored/prompt/pad).
      banned_token_ids: token IDs in W.
      gate_values: optional [B] tensor with 0 (no prior) or 1 (prior given). Defaults to all 0.
    """
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for compute_l_cmp.")
    if not banned_token_ids:
        return logits.new_tensor(0.0)

    vocab_dim = logits.shape[-1]
    valid_ids = [int(i) for i in banned_token_ids if 0 <= int(i) < vocab_dim]
    if not valid_ids:
        return logits.new_tensor(0.0)

    probs = F.softmax(logits.float(), dim=-1)  # [B, S, V]
    cmp_prob_per_tok = probs[..., valid_ids].sum(dim=-1)  # [B, S]
    mask = target_mask.float()
    tok_counts = mask.sum(dim=-1).clamp(min=1.0)  # [B]
    per_sample_l_cmp = (cmp_prob_per_tok * mask).sum(dim=-1) / tok_counts  # [B]

    if gate_values is not None:
        weights = (1.0 - gate_values.float()).clamp(min=0.0, max=1.0)
        denom = weights.sum().clamp(min=1.0)
        return (per_sample_l_cmp * weights).sum() / denom
    return per_sample_l_cmp.mean()


def collect_exact_banned_substrings(words: Iterable[str]) -> List[str]:
    """Return normalized comparison word/phrase strings for metadata logging."""
    return sorted({w.strip().lower() for w in words if w.strip()})
