"""Tests for Pure C11 CUDA Stream-Ordered / VMM Allocator & Static Graph Arena."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import torch

from src.runtime.c_backend import LIB_PATH, ensure_c_kernel_library
from src.runtime.c_vram_allocator import (
    c_arena_plan_graph,
    c_ple_int8_gather,
    c_vmm_alloc_stitched,
    c_vmm_free_stitched,
    get_c_vram_stats,
)


def test_c11_dll_single_shared_lib_and_zero_exe() -> None:
    lib, meta = ensure_c_kernel_library()
    assert lib is not None
    assert LIB_PATH.exists()
    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    assert len(list(csrc_dir.rglob("*.exe"))) == 0


def test_c11_ggml_gallocr_static_graph_arena_aliasing() -> None:
    # 18 sequential decoder layers, each 16 MB, each alive only during [i, i+1]
    sizes = [16 * 1024 * 1024] * 18
    first_op = list(range(18))
    last_op = [i + 1 for i in range(18)]
    peak, offsets = c_arena_plan_graph(sizes, first_op, last_op, align_bytes=256)
    assert peak == 32 * 1024 * 1024  # 288 MB collapsed to 32 MB (9x deterministic aliasing)
    for i in range(17):
        # Overlapping neighbors must not share the same offset
        assert offsets[i] != offsets[i + 1]


def test_c11_ple_int8_gather_exact_match() -> None:
    torch.manual_seed(7)
    tbl = torch.randint(-127, 127, (256, 32), dtype=torch.int8)
    ids = torch.randint(0, 256, (3, 12), dtype=torch.long)
    out_c = c_ple_int8_gather(tbl, ids, scale=0.0125)
    assert out_c is not None
    out_ref = tbl[ids].float() * 0.0125
    assert torch.allclose(out_c, out_ref, atol=1e-6)


def test_c11_blockwise_adamw_8bit_kernel_converges() -> None:
    lib, _ = ensure_c_kernel_library()
    assert lib is not None

    n = 512
    bsz = 256
    n_blk = (n + bsz - 1) // bsz
    param = np.ones(n, dtype=np.float32) * 2.0
    target = np.zeros(n, dtype=np.float32)
    q_m = np.zeros(n, dtype=np.int8)
    s_m = np.ones(n_blk, dtype=np.float32)
    q_v = np.zeros(n, dtype=np.uint8)
    s_v = np.ones(n_blk, dtype=np.float32)

    for step in range(1, 50):
        grad = (2.0 * (param - target) / n).astype(np.float32)
        lib.ama10_adamw_8bit_step_c(
            param.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            q_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            s_m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            q_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n, bsz, 0.1, 0.9, 0.999, 1e-8, 0.01, step,
        )
    assert float(np.mean(param ** 2)) < 0.05


def test_c11_vmm_stitched_mapping_if_cuda() -> None:
    if not torch.cuda.is_available():
        return
    # Initialize CUDA context first
    _ = torch.zeros(1, device="cuda")
    va, aligned, handle = c_vmm_alloc_stitched(8 * 1024 * 1024, device=0)
    assert va != 0 and aligned >= 8 * 1024 * 1024
    st = get_c_vram_stats(0)
    assert st["vmm_mapped_mb"] >= 8.0
    assert c_vmm_free_stitched(va, aligned, handle) == 0
    st2 = get_c_vram_stats(0)
    assert st2["vmm_mapped_mb"] < st["vmm_mapped_mb"]
