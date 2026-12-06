"""Unit tests for root-cause GPU/Host resource lifecycle management & OOM continuation."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.runtime.resource_manager import (
    AdaptiveMemoryStepGuard,
    eval_memory_scope,
    release_host_objects,
    release_trainer_resources,
)


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(16, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class _FlakyOOMTrainer:
    """Simulates a single OOM on full batch (B=4), succeeding on split micro-batches (B=2)."""

    def __init__(self) -> None:
        self.model = _DummyModel()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        self.config = type("Cfg", (), {"training": type("T", (), {"grad_accum_steps": 1})()})()
        self._accumulated_micro_steps = 0
        self._accumulated_loss = 0.0
        self.micro_batch_sizes: list[int] = []
        self.flushed = False

    def train_step(self, batch):
        if batch["input_ids"].shape[0] > 2:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM on B=4")
        return {"ok": True, "bsz": batch["input_ids"].shape[0]}

    def train_micro_step(self, batch):
        self.micro_batch_sizes.append(int(batch["input_ids"].shape[0]))
        self._accumulated_micro_steps += 1
        return {"micro_ok": True}

    def flush_gradients(self):
        self.flushed = True
        self._accumulated_micro_steps = 0
        return {"recovered_effective_bsz": sum(self.micro_batch_sizes)}


def test_release_trainer_resources_clears_optimizer_state_and_grads() -> None:
    model = _DummyModel()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(4, 16)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
    assert len(opt.state) > 0
    assert any(p.grad is not None for p in model.parameters())

    trainer_stub = type("Tr", (), {"model": model, "optimizer": opt, "scheduler": object(), "history": [1, 2]})()
    stats = release_trainer_resources(trainer_stub, model)
    assert "reclaimed_allocated_mb" in stats
    assert trainer_stub.optimizer is None
    assert trainer_stub.scheduler is None
    assert len(trainer_stub.history) == 0
    assert all(p.grad is None for p in model.parameters())


def test_adaptive_oom_guard_recovers_by_splitting_batch() -> None:
    tr = _FlakyOOMTrainer()
    guard = AdaptiveMemoryStepGuard(soft_reserved_limit_mb=4600.0, min_micro_batch=1)
    batch = {
        "input_ids": torch.randint(0, 10, (4, 8)),
        "labels": torch.randint(0, 10, (4, 8)),
    }
    res = guard.run_step(tr, batch)
    assert guard.oom_recoveries == 1
    assert tr.flushed is True
    assert tr.micro_batch_sizes == [2, 2]
    assert res["recovered_effective_bsz"] == 4
    assert tr.config.training.grad_accum_steps == 1  # restored cleanly


def test_eval_memory_scope_and_host_release() -> None:
    model = _DummyModel()
    model.train()
    loss = model(torch.randn(2, 16)).sum()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())

    with eval_memory_scope(model):
        assert not model.training
        assert all(p.grad is None for p in model.parameters())
    assert model.training

    buf = [1, 2, 3]
    release_host_objects(buf)
    assert len(buf) == 0


def test_chunked_lm_head_ce_exact_math_equivalence() -> None:
    from src.modeling.ama10 import _chunked_lm_head_cross_entropy

    torch.manual_seed(123)
    h1 = torch.randn(4, 24, 32, requires_grad=True)
    w1 = torch.randn(128, 32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 128, (4, 24))
    mask = (torch.rand(4, 24) > 0.3).float()

    # Dense reference
    logits = torch.nn.functional.linear(h1[:, :-1, :], w1)
    per_tok = torch.nn.functional.cross_entropy(logits.reshape(-1, 128), labels[:, 1:].reshape(-1), reduction="none").view(4, 23)
    loss_dense = (per_tok * mask[:, 1:]).sum() / mask[:, 1:].sum().clamp(min=1.0)
    loss_dense.backward()

    # Chunked exact implementation (Apple 2024 Cut Cross-Entropy style)
    loss_chunk = _chunked_lm_head_cross_entropy(h2, w2, labels, mask, chunk_tokens=16)
    loss_chunk.backward()

    assert torch.allclose(loss_dense, loss_chunk, atol=1e-5)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)


def test_blockwise_adamw_8bit_convergence_and_4x_memory_saving() -> None:
    from src.train.blockwise_adamw8bit import BlockwiseAdamW8Bit

    torch.manual_seed(99)
    lin_fp32 = nn.Linear(128, 64, bias=False)
    lin_8bit = nn.Linear(128, 64, bias=False)
    lin_8bit.weight.data.copy_(lin_fp32.weight.data)

    opt_fp32 = torch.optim.AdamW(lin_fp32.parameters(), lr=1e-2)
    opt_8bit = BlockwiseAdamW8Bit(lin_8bit.parameters(), lr=1e-2, block_size=256, min_quant_numel=1024)

    x = torch.randn(16, 128)
    target = torch.randn(16, 64)
    for _ in range(15):
        opt_fp32.zero_grad()
        loss_a = (lin_fp32(x) - target).pow(2).mean()
        loss_a.backward()
        opt_fp32.step()

        opt_8bit.zero_grad()
        loss_b = (lin_8bit(x) - target).pow(2).mean()
        loss_b.backward()
        opt_8bit.step()

    assert abs(loss_a.item() - loss_b.item()) < 0.05
    # Verify actual state byte reduction (~3.9x smaller!)
    fp32_bytes = sum(t.numel() * t.element_size() for st in opt_fp32.state.values() for t in st.values() if isinstance(t, torch.Tensor))
    q8_bytes = sum(t.numel() * t.element_size() for st in opt_8bit.state.values() for t in st.values() if isinstance(t, torch.Tensor))
    assert q8_bytes < fp32_bytes * 0.30

