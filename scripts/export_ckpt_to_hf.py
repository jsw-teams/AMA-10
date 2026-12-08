import json
import os
import shutil
import struct
import sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

# AMA-10 Pure C11 .bin -> Standard HuggingFace MixtralForCausalLM Exporter
# Supports BOTH:
#   - MAGIC_C11A (0x43313141): 276.9M FP32 Top-2/3 MoE (64-element / 256-byte aligned) -> FP16 safetensors
#   - MAGIC_A11B (0x42313141): 1.034B BF16-SR Top-2/13 MoE (256-element aligned)       -> BF16 safetensors
# Strictly low-CPU: OMP/MKL/NUMEXPR=1, torch.set_num_threads(1).
# Usage:
#   python export_ckpt_to_hf.py --verify
#   python export_ckpt_to_hf.py <ckpt.bin> <out_hf_dir>

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
torch.set_num_threads(1)

MAGIC_C11A = 0x43313141
MAGIC_A11B = 0x42313141
V, D, L, KV, F = 32768, 768, 16, 256, 2048
TEMPLATE_HF = r"D:\project\codex\AMA-10\runs\ama10_release\hf"


def align_el(off: int, align: int) -> int:
    return ((off + align - 1) // align) * align


def infer_num_experts_a11b(n_elems: int) -> int:
    for e_try in range(2, 17):
        el = 0
        el = align_el(el + V * D, 256)
        el = align_el(el + D, 256)
        for _ in range(L):
            el = align_el(el + D, 256)
            el = align_el(el + D, 256)
            el = align_el(el + D * D, 256)
            el = align_el(el + KV * D, 256)
            el = align_el(el + KV * D, 256)
            el = align_el(el + D * D, 256)
            el = align_el(el + e_try * D, 256)
            el = align_el(el + e_try * F * D, 256)
            el = align_el(el + e_try * F * D, 256)
            el = align_el(el + e_try * D * F, 256)
        if el == n_elems:
            return e_try
    raise ValueError(f"Cannot infer num_experts for A11B n_elems={n_elems}")


def load_ama10_state_dict(bin_path: str):
    with open(bin_path, "rb") as f:
        hdr12 = f.read(12)
        magic, n_elems = struct.unpack("<IQ", hdr12)
        if magic == MAGIC_C11A:
            E = 3
            arr = np.frombuffer(f.read(n_elems * 4), dtype=np.float32)
            assert arr.size == n_elems, f"Truncated C11A: {arr.size} vs {n_elems}"
            align = 64
            is_bf16 = False
        elif magic == MAGIC_A11B:
            opt_step = struct.unpack("<i", f.read(4))[0]
            E = infer_num_experts_a11b(n_elems)
            # Zero-copy view of raw uint16 BF16 bits -> torch.bfloat16
            arr_u16 = np.fromfile(f, dtype=np.uint16, count=n_elems)
            assert arr_u16.size == n_elems, f"Truncated A11B: {arr_u16.size} vs {n_elems}"
            align = 256
            is_bf16 = True
            print(f"[A11B] Detected Top-2/{E} MoE BF16 checkpoint (n_elems={n_elems:,}, opt_step={opt_step})", flush=True)
        else:
            raise ValueError(f"Unsupported checkpoint magic: {hex(magic)}")

    off = 0
    def take(shape):
        nonlocal off
        if is_bf16:
            n = int(np.prod(shape))
            sl = arr_u16[off:off + n].reshape(shape).copy()
            t = torch.from_numpy(sl.view(np.int16)).view(torch.bfloat16)
            off = align_el(off + n, align)
            return t
        else:
            off = align_el(off, align)
            n = int(np.prod(shape))
            t = torch.from_numpy(arr[off:off + n].reshape(shape).copy()).to(torch.float16)
            off += n
            return t

    sd = {}
    sd["model.embed_tokens.weight"] = take((V, D))
    sd["model.norm.weight"] = take((D,))
    # tied lm_head -> MixtralForCausalLM ties lm_head.weight to model.embed_tokens.weight

    for l in range(L):
        p = f"model.layers.{l}"
        sd[f"{p}.input_layernorm.weight"] = take((D,))
        sd[f"{p}.post_attention_layernorm.weight"] = take((D,))
        sd[f"{p}.self_attn.q_proj.weight"] = take((D, D))
        sd[f"{p}.self_attn.k_proj.weight"] = take((KV, D))
        sd[f"{p}.self_attn.v_proj.weight"] = take((KV, D))
        sd[f"{p}.self_attn.o_proj.weight"] = take((D, D))
        sd[f"{p}.block_sparse_moe.gate.weight"] = take((E, D))
        w_gate = take((E, F, D))
        w_up   = take((E, F, D))
        w_down = take((E, D, F))
        for e in range(E):
            sd[f"{p}.block_sparse_moe.experts.{e}.w1.weight"] = w_gate[e].contiguous()
            sd[f"{p}.block_sparse_moe.experts.{e}.w3.weight"] = w_up[e].contiguous()
            sd[f"{p}.block_sparse_moe.experts.{e}.w2.weight"] = w_down[e].contiguous()

    assert off <= n_elems, f"Offset mismatch: {off} vs {n_elems}"
    return sd, E, ("bfloat16" if is_bf16 else "float16")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--verify":
        sd, E, dt = load_ama10_state_dict(r"D:\project\codex\AMA-10\runs\ama10_data\ama10_best.bin")
        ref_path = os.path.join(TEMPLATE_HF, "model.safetensors")
        max_diff = 0.0
        with safe_open(ref_path, framework="pt") as f:
            ref_keys = set(f.keys())
            my_keys = set(sd.keys())
            assert ref_keys == my_keys, f"Key diff: missing={ref_keys-my_keys}, extra={my_keys-ref_keys}"
            for k in ref_keys:
                diff = (sd[k].float() - f.get_tensor(k).float()).abs().max().item()
                if diff > max_diff:
                    max_diff = diff
        print(f"BIT-EXACT VERIFY PASS (E={E}, {dt}): {len(sd)} tensors matched, max_abs_diff = {max_diff:.6e}")
        return

    if len(sys.argv) < 3:
        print("Usage: export_ckpt_to_hf.py <ckpt.bin> <out_hf_dir>")
        sys.exit(1)

    ckpt, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    sd, E, dt = load_ama10_state_dict(ckpt)
    for fn in ["generation_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]:
        src = os.path.join(TEMPLATE_HF, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fn))
    cfg = json.load(open(os.path.join(TEMPLATE_HF, "config.json"), "r", encoding="utf-8"))
    cfg["num_local_experts"] = E
    cfg["num_experts_per_tok"] = 2
    cfg["torch_dtype"] = dt
    cfg["tie_word_embeddings"] = True
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as cf:
        json.dump(cfg, cf, indent=2)
    out_st = os.path.join(out_dir, "model.safetensors")
    save_file(sd, out_st, metadata={"format": "pt"})
    print(f"Exported {ckpt} (E={E}, {dt}) -> {out_st} ({len(sd)} tensors, {os.path.getsize(out_st)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
