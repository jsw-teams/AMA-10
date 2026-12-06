"""Unit tests for the Literature-Grounded Positive-Gain RSI Engine."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.rsi.positive_rsi_engine import (
    MonotonicGateConfig,
    MonotonicNoRegressionGate,
    VerifiedExperienceBuffer,
    contrastive_dpo_sft_step,
    extract_trainable_state,
    precompute_reference_logprobs,
)


class _TinyToyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab)

    def forward(self, input_ids, **kwargs):
        return {"logits": self.proj(self.emb(input_ids))}


class _DummyTrainer:
    def __init__(self, model: nn.Module, lr: float = 5e-2) -> None:
        self.model = model
        self.device = torch.device("cpu")
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda _: 1.0)
        self.config = type("Cfg", (), {"training": type("T", (), {"grad_clip": 1.0})()})()
        self.global_step = 0


def test_dapo_frontier_and_restem_easy_cutoff() -> None:
    buf = VerifiedExperienceBuffer(max_per_prompt=2, max_easy_per_domain=2, max_total_per_domain=20)

    # 0/K failed prompt -> rejected completely
    s0 = buf.ingest_grouped_rollouts(
        prompt_key="hard_fail",
        domain="math",
        modality="text",
        passed_examples=[],
        failed_examples=[{"_response_text": "wrong"}],
    )
    assert s0["added_verified"] == 0
    assert s0["added_frontier_pairs"] == 0

    # K/K easy prompts -> capped by ReST^EM max_easy_per_domain=2
    for i in range(4):
        buf.ingest_grouped_rollouts(
            prompt_key=f"easy_{i}",
            domain="math",
            modality="text",
            passed_examples=[{"_response_text": f"ans_{i}", "modality": "text"}],
            failed_examples=[],
        )
    assert buf.summary()["easy_counts"]["math"] == 2
    assert buf.summary()["total_verified"] == 2

    # 0 < pass < K frontier prompt -> ALWAYS accepted beyond easy cap + creates DPO pair!
    s_front = buf.ingest_grouped_rollouts(
        prompt_key="frontier_1",
        domain="math",
        modality="text",
        passed_examples=[{"_response_text": "correct_42", "modality": "text"}],
        failed_examples=[{"_response_text": "wrong_41", "modality": "text"}],
    )
    assert s_front["added_verified"] == 1
    assert s_front["added_frontier_pairs"] == 1
    assert len(buf.frontier_pairs) == 1
    # Frontier examples are upweighted 2x vs easy examples
    ex = buf.get_examples(modality="text", frontier_boost=2)
    assert len(ex) == 2 + 2  # 2 easy + 1 frontier*2


def test_memory_free_kl_anchored_dpo_sft_increases_margin() -> None:
    torch.manual_seed(42)
    model = _TinyToyLM(vocab=32, dim=16)
    anchor = extract_trainable_state(model)
    trainer = _DummyTrainer(model, lr=8e-2)

    pos_ex = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
        "labels": torch.tensor([[1, 2, 3, 4, 5, 6]]),
        "loss_mask": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]),
    }
    neg_ex = {
        "input_ids": torch.tensor([[1, 2, 3, 9, 10, 11]]),
        "labels": torch.tensor([[1, 2, 3, 9, 10, 11]]),
        "loss_mask": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]),
    }

    buf = VerifiedExperienceBuffer()
    buf.ingest_grouped_rollouts("p1", "math", "text", [pos_ex], [neg_ex])
    n_ref = precompute_reference_logprobs(model, buf.frontier_pairs, lambda xs: xs[0], torch.device("cpu"))
    assert n_ref == 1

    pair = buf.frontier_pairs[0]
    first_m = contrastive_dpo_sft_step(
        trainer, pos_ex, neg_ex, pair.ref_logp_pos, pair.ref_logp_neg,
        beta=0.5, dpo_weight=0.5, anchor_state=anchor, l2_anchor_weight=0.05,
    )
    last_m = first_m
    for _ in range(8):
        last_m = contrastive_dpo_sft_step(
            trainer, pos_ex, neg_ex, pair.ref_logp_pos, pair.ref_logp_neg,
            beta=0.5, dpo_weight=0.5, anchor_state=anchor, l2_anchor_weight=0.05,
        )
    assert last_m["margin"] > first_m["margin"] + 0.2
    assert last_m["sft_loss"] < first_m["sft_loss"]
    assert last_m["l2_anchor"] > 0.0


def test_trust_region_line_search_recovers_positive_gain_and_prevents_regression() -> None:
    torch.manual_seed(7)
    model = _TinyToyLM(vocab=16, dim=8)
    anchor = extract_trainable_state(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    cand = extract_trainable_state(model)

    gate = MonotonicNoRegressionGate(
        MonotonicGateConfig(
            min_composite_gain=0.002,
            max_ppl_rel_increase=0.02,
            max_single_domain_drop=0.02,
            line_search_alphas=(1.0, 0.55, 0.30),
        )
    )
    base = {
        "composite_index": 0.600,
        "real_wikitext_ppl": 250.0,
        "real_oasst1_multilingual_ppl": 260.0,
        "real_mnist_vision_acc": 0.800,
        "procedural_ocr_chart_em": 0.400,
        "procedural_verifiable_math_em": 0.850,
        "procedural_verifiable_code_pass_at_1": 0.900,
        "procedural_speech_lang_follow_acc": 1.000,
    }

    # Case 1: alpha=1.0 overshoots (PPL regresses +5%), alpha=0.55 passes with +0.012 gain!
    def eval_overshoot(alpha: float):
        if alpha >= 0.99:
            return {**base, "composite_index": 0.618, "real_wikitext_ppl": 265.0}  # > +2% PPL limit -> REJECT
        if alpha >= 0.50:
            return {**base, "composite_index": 0.612, "real_wikitext_ppl": 252.0, "real_mnist_vision_acc": 0.840}
        return {**base, "composite_index": 0.605, "real_wikitext_ppl": 250.5}

    best, trials = gate.trust_region_line_search(
        model, anchor, cand, base, eval_overshoot, verified_count=80, peak_vram_gb=3.4
    )
    assert best is not None
    assert best.promoted is True
    assert abs(best.alpha - 0.55) < 1e-6
    assert len(trials) == 3
    # Verify model weights are exact alpha=0.55 interpolant
    for name, p in model.named_parameters():
        expected = anchor[name] + 0.55 * (cand[name] - anchor[name])
        assert torch.allclose(p.detach(), expected, atol=1e-5)

    # Case 2: All alphas regress a single domain -> strict rollback to exact anchor_state!
    def eval_all_regress(alpha: float):
        return {**base, "composite_index": 0.615, "procedural_verifiable_math_em": 0.800}  # -0.050 drop -> REJECT

    best2, _ = gate.trust_region_line_search(
        model, anchor, cand, base, eval_all_regress, verified_count=80, peak_vram_gb=3.4
    )
    assert best2 is None
    for name, p in model.named_parameters():
        assert torch.allclose(p.detach(), anchor[name], atol=1e-6)
