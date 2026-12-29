"""Unit tests for VERISCRIBE evidence-gating mask, phrase matcher, and L_cmp loss."""

from __future__ import annotations

import pytest
import torch

from veriscribe.gating import (
    ComparisonGateLogitsProcessor,
    apply_gate_mask_to_logits,
    build_comparison_token_structures,
    compute_l_cmp,
    contains_comparison_word,
    find_comparison_spans,
    find_comparison_words,
    load_comparison_words,
    remove_comparison_sentences,
)


class _DummyTokenizer:
    """Minimal deterministic tokenizer for unit testing token/phrase gating."""

    def __init__(self) -> None:
        self.vocab = {
            "unchanged": 1,
            " unchanged": 2,
            "Unchanged": 3,
            " Unchanged": 4,
            "UNCHANGED": 5,
            " UNCHANGED": 6,
            "compared": 10,
            "with": 11,
            "to": 12,
            "normal": 20,
            "clear": 21,
        }
        self.vocab_size = 50

    def encode(self, text: str, add_special_tokens: bool = False):
        if text in self.vocab:
            return [self.vocab[text]]
        parts = text.strip().split()
        ids = []
        for p in parts:
            pl = p.lower()
            if pl in self.vocab:
                ids.append(self.vocab[pl])
        return ids


def test_load_comparison_words_repo_file():
    words = load_comparison_words("data/comparison_words.txt")
    assert "unchanged" in words
    assert "prior" in words
    assert "compared with" in words
    assert "compared to" in words
    assert len(words) >= 13


def test_find_and_remove_comparison_words():
    words = ["unchanged", "prior", "compared with", "stable"]
    text = "The heart size is unchanged compared with prior study. Lungs are clear."
    assert contains_comparison_word(text, words) is True
    found = find_comparison_words(text, words)
    assert set(found) == {"unchanged", "compared with", "prior"}
    spans = find_comparison_spans(text, words)
    assert len(spans) == 3
    cleaned = remove_comparison_sentences(text, words)
    assert cleaned == "Lungs are clear."


def test_word_boundary_no_false_positive():
    words = ["prior", "again"]
    assert contains_comparison_word("No a priori abnormality.", words) is False
    assert contains_comparison_word("Seen against the rib.", words) is False


def test_apply_gate_mask_to_logits():
    logits = torch.zeros((2, 10), dtype=torch.float32)
    banned = [1, 4, 7]
    masked_g0 = apply_gate_mask_to_logits(logits, banned, gate=0)
    for b_id in banned:
        assert torch.isneginf(masked_g0[:, b_id]).all()
    assert torch.isfinite(masked_g0[:, 0]).all()

    masked_g1 = apply_gate_mask_to_logits(logits, banned, gate=1)
    assert torch.equal(masked_g1, logits)


def test_logits_processor_blocks_single_and_phrase_prefix():
    tok = _DummyTokenizer()
    single_ids, prefix_bans = build_comparison_token_structures(tok, ["unchanged", "compared with"])
    assert 1 in single_ids
    assert (10,) in prefix_bans and 11 in prefix_bans[(10,)]

    proc_g0 = ComparisonGateLogitsProcessor(
        banned_single_ids=single_ids,
        phrase_prefix_bans=prefix_bans,
        gate=0,
        prompt_length=1,
        block_phrases=True,
    )
    # Prompt has token 20, generated suffix ends with token 10 ("compared")
    input_ids = torch.tensor([[20, 10]], dtype=torch.long)
    scores = torch.zeros((1, 50), dtype=torch.float32)
    out = proc_g0(input_ids, scores.clone())
    assert torch.isneginf(out[0, 1])   # standalone "unchanged" blocked
    assert torch.isneginf(out[0, 11])  # "with" blocked right after "compared"
    assert torch.isfinite(out[0, 21])  # unrelated token "clear" allowed

    # When gate=1, nothing is masked
    proc_g1 = ComparisonGateLogitsProcessor(single_ids, prefix_bans, gate=1, prompt_length=1)
    out_g1 = proc_g1(input_ids, scores.clone())
    assert torch.isfinite(out_g1).all()


def test_compute_l_cmp_respects_gate_and_grad():
    logits = torch.randn((2, 4, 10), requires_grad=True)
    target_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.float32)
    # Sample 0 has g=0 (penalized), sample 1 has g=1 (exempt)
    gates = torch.tensor([0.0, 1.0], dtype=torch.float32)
    loss = compute_l_cmp(logits, target_mask, banned_token_ids=[2, 5], gate_values=gates)
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None
    # Sample 1 had g=1 so gradient must be zero
    assert torch.allclose(logits.grad[1], torch.zeros_like(logits.grad[1]))
    # Sample 0 masked token index 3 must have zero gradient
    assert torch.allclose(logits.grad[0, 3], torch.zeros_like(logits.grad[0, 3]))
    # All-g=1 batch gives zero penalty
    loss_zero = compute_l_cmp(logits.detach(), target_mask, banned_token_ids=[2, 5], gate_values=torch.ones(2))
    assert loss_zero.item() == pytest.approx(0.0)
