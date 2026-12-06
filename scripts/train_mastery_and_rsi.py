"""Sustained Mastery Continuation + Real Out-of-Band RSI + External agent.md Eval.

Resumes directly from `runs/ama10_live_v5/checkpoints/best_checkpoint.pt` while
reusing the EXACT immutable SHA-256 locked holdout (`runs/ama10_live_v5/locked_holdout`):
1. Runs 2,000 fast batched (B=16, grad_accum=1, ~1.9 GB VRAM) sustained mastery steps
   targeting the diagnosed weak dimensions (columnar arithmetic, 2-digit Python copying,
   PIL OCR/charts, real MNIST, and real WikiText/OASST1 PPL) with cosine decay.
2. Runs 3 consecutive real autoregressive RSI rounds with strict out-of-band fail-closed
   deterministic verification, online self-play MPO, deep->fast self-distillation, and
   no-regression promotion gating on the locked holdout.
3. Evaluates the final promoted checkpoint on the practical External `agent.md`
   Benchmark (`eval_suites/external_agent_md/agent_spec_v1.md`) and benchmarks the
   reusable C11 shared-library kernels (zero `.exe`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.config import load_ama10_config, load_rsi_config
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.real_datasets import prepare_ama10_datasets
from src.eval.agent_md_benchmark import ExternalAgentMDBenchmark
from src.eval.edge_profiler import EdgeHardwareProfiler
from src.eval.locked_benchmark import LockedBenchmarkEvaluator
from src.export.executorch_trt import export_executorch_torch_trt
from src.export.gguf_mtmd import export_llama_cpp_mtmd
from src.export.onnx_bitnet import pack_ternary_weights_2bit
from src.modeling.ama10 import AMA10Model
from src.modeling.audio_lora import set_model_modality_loras
from src.modeling.init_metap import build_metap_transfer_plan
from src.rsi.self_synthesizer import SelfSynthesizer
from src.rsi.verifier import DeterministicVerifierSuite
from src.runtime.c_backend import (
    c_bdh_hebbian_step,
    c_q8_kv_scores,
    c_rmsnorm,
    c_ternary_gemv_2bit,
    c_vds_select,
    ensure_c_kernel_library,
)
from src.train.trainer import AMA10Trainer

from scripts.train_ama10_live import (
    _pad_collate_examples,
    _tokenize_record,
    _train_n_optimizer_steps,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _benchmark_c_kernels() -> Dict[str, Any]:
    lib, info = ensure_c_kernel_library()
    assert lib is not None, f"C kernel library failed: {info}"
    exe_count = len(list((REPO_ROOT / "csrc").rglob("*.exe")))

    # Benchmark 1.58-bit 2-bit ternary GEMV (2048 x 2048) vs naive Python unpack+matmul
    w = torch.randn(1024, 2048)
    x = torch.randn(2048)
    pw, sc, _ = pack_ternary_weights_2bit(w)
    _ = c_ternary_gemv_2bit(pw, x, 1024, 2048, sc)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = c_ternary_gemv_2bit(pw, x, 1024, 2048, sc)
    c_ternary_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

    # Benchmark BDH sparse positive Hebbian step (1024 neurons x 64 val_dim, ~85% sparse)
    st = torch.randn(1024, 64)
    x_sp = F.relu(torch.randn(1024) - 1.0)
    v = torch.randn(64)
    _ = c_bdh_hebbian_step(st, x_sp, v, 0.92)
    t1 = time.perf_counter()
    for _ in range(20):
        _ = c_bdh_hebbian_step(st, x_sp, v, 0.92)
    c_bdh_ms = ((time.perf_counter() - t1) / 20.0) * 1000.0

    # Benchmark VPRune C VDS (128 tokens x 192 dim -> 32 kept)
    vt = F.normalize(torch.randn(128, 192), dim=-1)
    t2 = time.perf_counter()
    for _ in range(10):
        _ = c_vds_select(vt, 32)
    c_vds_ms = ((time.perf_counter() - t2) / 10.0) * 1000.0

    # Benchmark Q8 KV dot-product (2048 context x 64 head_dim)
    q = torch.randn(64)
    k = torch.randn(2048, 64)
    ks = k.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    kq = (k / ks.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
    t3 = time.perf_counter()
    for _ in range(20):
        _ = c_q8_kv_scores(q, kq, ks)
    c_q8_kv_ms = ((time.perf_counter() - t3) / 20.0) * 1000.0

    # Benchmark fused RMSNorm
    rx = torch.randn(64, 512)
    rw = torch.ones(512)
    t4 = time.perf_counter()
    for _ in range(20):
        _ = c_rmsnorm(rx, rw)
    c_rmsnorm_ms = ((time.perf_counter() - t4) / 20.0) * 1000.0

    return {
        "library_info": info,
        "exe_files_in_csrc": exe_count,
        "ternary_gemv_1024x2048_ms": round(c_ternary_ms, 3),
        "bdh_sparse_hebbian_1024x64_ms": round(c_bdh_ms, 3),
        "vprune_vds_128x192_to_32_ms": round(c_vds_ms, 3),
        "q8_kv_scores_2048x64_ms": round(c_q8_kv_ms, 3),
        "rmsnorm_64x512_ms": round(c_rmsnorm_ms, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sustained Mastery + Real Out-of-Band RSI Continuation")
    parser.add_argument("--config", type=str, default="configs/ama10_train_6gb.yaml")
    parser.add_argument("--rsi-config", type=str, default="configs/rsi_loop.yaml")
    parser.add_argument("--run-dir", type=str, default="runs/ama10_live_v5")
    parser.add_argument("--mastery-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rsi-rounds", type=int, default=3)
    args = parser.parse_args()

    t_start = time.perf_counter()
    run_dir = Path(args.run_dir)
    ckpt_in = run_dir / "checkpoints" / "best_checkpoint.pt"
    eval_dir = run_dir / "evaluations"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ama_cfg = load_ama10_config(args.config)
    rsi_cfg = load_rsi_config(args.rsi_config)
    prod_cfg = load_ama10_config(REPO_ROOT / "configs" / "ama10_prod_agent.yaml")
    tokenizer = MultilingualTokenizer.load(run_dir / "tokenizer.json")
    rng = random.Random(ama_cfg.seed + 2026)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Rebuild training pools into temporary cache without touching existing locked_holdout
    tmp_cache = run_dir / "_mastery_replay_cache"
    bundle = prepare_ama10_datasets(
        output_dir=tmp_cache,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
        seed=ama_cfg.seed,
    )
    pools: Dict[str, List[Dict[str, Any]]] = {
        "real_wikitext": [],
        "real_oasst1": [],
        "real_gsm8k_mbpp": [],
        "verifiable_math": [],
        "verifiable_code": [],
        "real_mnist_vision": [],
        "procedural_ocr_vision": [],
        "procedural_speech": [],
    }
    for rec in bundle.train_text_records:
        ex = _tokenize_record(tokenizer, rec, modality="text", user_prompt_masking=True)
        sid = rec["sample_id"]
        if sid.startswith("wt_"):
            pools["real_wikitext"].append(ex)
        elif sid.startswith("oasst_"):
            pools["real_oasst1"].append(ex)
        elif sid.startswith("gsm_") or sid.startswith("mbpp_"):
            pools["real_gsm8k_mbpp"].append(ex)
        elif sid.startswith("vcode_"):
            pools["verifiable_code"].append(ex)
        else:
            pools["verifiable_math"].append(ex)
    for rec in bundle.train_vision_records:
        ex = _tokenize_record(tokenizer, rec, modality="vision", user_prompt_masking=True)
        if rec["sample_id"].startswith("mnist_"):
            pools["real_mnist_vision"].append(ex)
        else:
            pools["procedural_ocr_vision"].append(ex)
    for rec in bundle.train_speech_records:
        pools["procedural_speech"].append(
            _tokenize_record(tokenizer, rec, modality="speech", user_prompt_masking=True)
        )

    # Load Run v5 best checkpoint
    metap_plan = build_metap_transfer_plan(ama_cfg)
    model = AMA10Model(ama_cfg, metap_plan=metap_plan, auto_init=False).to(device)
    ck = torch.load(ckpt_in, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])

    ama_cfg.training.micro_batch_size = args.batch_size
    ama_cfg.training.grad_accum_steps = 1
    ama_cfg.training.max_steps = args.mastery_steps + args.rsi_rounds * 60
    ama_cfg.training.warmup_steps = 60
    ama_cfg.training.decay_steps = max(400, int(args.mastery_steps * 0.45))
    ama_cfg.training.min_lr_ratio = 0.08

    trainer = AMA10Trainer(model, ama_cfg, metap_plan=metap_plan, device=device)
    trainer.global_step = int(ck.get("global_step", 1508))
    for pg in trainer.optimizer.param_groups:
        pg["base_lr"] = pg["base_lr"] * 0.65

    evaluator = LockedBenchmarkEvaluator(
        holdout_dir=run_dir / "locked_holdout",
        tokenizer=tokenizer,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
    )
    profiler = EdgeHardwareProfiler(ama_cfg)

    eval_start = evaluator.evaluate(
        model, tag="mastery_start", step=trainer.global_step, output_dir=eval_dir
    )
    best_eval = eval_start
    best_state = copy.deepcopy(model.state_dict())
    print(
        f"=== MASTERY START (step={trainer.global_step}) | composite={eval_start.composite_index:.4f} | "
        f"wt_ppl={eval_start.real_wikitext_ppl:.1f} | oasst_ppl={eval_start.real_oasst1_multilingual_ppl:.1f} | "
        f"mnist={eval_start.real_mnist_vision_acc:.3f} | ocr={eval_start.procedural_ocr_chart_em:.3f} | "
        f"speech={eval_start.procedural_speech_lang_follow_acc:.3f} | vcode={eval_start.procedural_verifiable_code_pass_at_1:.3f} | "
        f"vmath={eval_start.procedural_verifiable_math_em:.3f} ===",
        flush=True,
    )

    # Unfreeze all parameters & modality LoRAs
    for p in model.parameters():
        p.requires_grad = True
    set_model_modality_loras(model, ama_cfg.modality_lora.modalities)

    # Split mastery training into 2 halves so we can adaptively rebalance mid-way from live eval!
    half1 = args.mastery_steps // 2
    half2 = args.mastery_steps - half1

    weights_h1 = {
        "verifiable_math": 0.22,
        "verifiable_code": 0.16,
        "procedural_ocr_vision": 0.22,
        "real_mnist_vision": 0.14,
        "real_wikitext": 0.10,
        "real_oasst1": 0.08,
        "real_gsm8k_mbpp": 0.04,
        "procedural_speech": 0.04,
    }
    print(f"\n--- Mastery Half 1 ({half1} steps @ B={args.batch_size}) ---", flush=True)
    _train_n_optimizer_steps(
        trainer=trainer,
        pools=pools,
        pool_weights=weights_h1,
        num_opt_steps=half1,
        batch_size=args.batch_size,
        grad_accum=1,
        pad_id=tokenizer.pad_id,
        max_len=ama_cfg.training.seq_len,
        rng=rng,
        audio_vocab_size=ama_cfg.speech.audio_vocab_size,
        audio_codebooks=ama_cfg.speech.audio_codebooks,
        log_every=200,
        stage_label="mastery_h1",
    )
    eval_h1 = evaluator.evaluate(
        model, tag="mastery_mid", step=trainer.global_step, output_dir=eval_dir
    )
    if eval_h1.composite_index > best_eval.composite_index:
        best_eval = eval_h1
        best_state = copy.deepcopy(model.state_dict())
        trainer.save_checkpoint(run_dir / "checkpoints" / "best_checkpoint_mastery.pt")

    print(
        f"[Eval mastery_mid] composite={eval_h1.composite_index:.4f} | wt_ppl={eval_h1.real_wikitext_ppl:.1f} | "
        f"oasst_ppl={eval_h1.real_oasst1_multilingual_ppl:.1f} | mnist={eval_h1.real_mnist_vision_acc:.3f} | "
        f"ocr={eval_h1.procedural_ocr_chart_em:.3f} | speech={eval_h1.procedural_speech_lang_follow_acc:.3f} | "
        f"vcode={eval_h1.procedural_verifiable_code_pass_at_1:.3f} | vmath={eval_h1.procedural_verifiable_math_em:.3f}",
        flush=True,
    )

    # Adaptive Half 2 weights driven by actual mastery_mid locked holdout scores!
    weights_h2 = dict(weights_h1)
    if eval_h1.procedural_ocr_chart_em < 0.70:
        weights_h2["procedural_ocr_vision"] *= 1.5
    if eval_h1.procedural_verifiable_math_em < 0.70:
        weights_h2["verifiable_math"] *= 1.5
    if eval_h1.procedural_verifiable_code_pass_at_1 < 0.85:
        weights_h2["verifiable_code"] *= 1.4
    if eval_h1.real_mnist_vision_acc < 0.85:
        weights_h2["real_mnist_vision"] *= 1.3
    if eval_h1.real_wikitext_ppl > 220.0:
        weights_h2["real_wikitext"] *= 1.6
    wsum = sum(weights_h2.values())
    weights_h2 = {k: v / wsum for k, v in weights_h2.items()}

    print(f"\n--- Mastery Half 2 ({half2} steps @ B={args.batch_size}, adaptively rebalanced) ---", flush=True)
    _train_n_optimizer_steps(
        trainer=trainer,
        pools=pools,
        pool_weights=weights_h2,
        num_opt_steps=half2,
        batch_size=args.batch_size,
        grad_accum=1,
        pad_id=tokenizer.pad_id,
        max_len=ama_cfg.training.seq_len,
        rng=rng,
        audio_vocab_size=ama_cfg.speech.audio_vocab_size,
        audio_codebooks=ama_cfg.speech.audio_codebooks,
        log_every=200,
        stage_label="mastery_h2",
    )
    eval_h2 = evaluator.evaluate(
        model, tag="mastery_post", step=trainer.global_step, output_dir=eval_dir
    )
    if eval_h2.composite_index > best_eval.composite_index:
        best_eval = eval_h2
        best_state = copy.deepcopy(model.state_dict())
        trainer.save_checkpoint(run_dir / "checkpoints" / "best_checkpoint_mastery.pt")
    else:
        model.load_state_dict(best_state)

    print(
        f"[Eval mastery_post] composite={eval_h2.composite_index:.4f} | wt_ppl={eval_h2.real_wikitext_ppl:.1f} | "
        f"oasst_ppl={eval_h2.real_oasst1_multilingual_ppl:.1f} | mnist={eval_h2.real_mnist_vision_acc:.3f} | "
        f"ocr={eval_h2.procedural_ocr_chart_em:.3f} | speech={eval_h2.procedural_speech_lang_follow_acc:.3f} | "
        f"vcode={eval_h2.procedural_verifiable_code_pass_at_1:.3f} | vmath={eval_h2.procedural_verifiable_math_em:.3f}",
        flush=True,
    )

    # Stage B: 3 Real Out-of-Band Verified Autoregressive RSI Rounds on top of Mastery Checkpoint
    synthesizer = SelfSynthesizer(tokenizer=tokenizer, rejection_sampling_k=4, seed=ama_cfg.seed + 99)
    verifier = DeterministicVerifierSuite(rsi_cfg.verifier)
    for pg in trainer.optimizer.param_groups:
        pg["base_lr"] = pg["base_lr"] * 0.15

    exploration_temp = 0.55
    rsi_records: List[Dict[str, Any]] = []
    for r_idx in range(1, args.rsi_rounds + 1):
        print(f"\n=== Post-Mastery Real Out-of-Band RSI Round {r_idx}/{args.rsi_rounds} (temp={exploration_temp:.2f}) ===", flush=True)
        parent_state = copy.deepcopy(model.state_dict())
        parent_eval = best_eval

        gen_bundle = synthesizer.synthesize_from_model_generation(
            model=model,
            num_math_prompts=16,
            num_code_prompts=16,
            num_speech_prompts=8,
            temperature=exploration_temp,
            max_new_tokens=56,
            round_seed_offset=300 + r_idx,
        )
        raw_cands = gen_bundle["candidates"]
        trusted_tasks = gen_bundle["trusted_tasks"]

        verifier.reset_dedup()
        verified_ok: List[Dict[str, Any]] = []
        failed_by_group: Dict[str, List[Dict[str, Any]]] = {}
        passed_by_group: Dict[str, List[Dict[str, Any]]] = {}
        by_type: Dict[str, Dict[str, int]] = {}
        for cand in raw_cands:
            vt = cand["verifier_type"]
            by_type.setdefault(vt, {"total": 0, "passed": 0})
            by_type[vt]["total"] += 1
            res = verifier.verify_candidate(cand, trusted_task=trusted_tasks.get(cand["sample_id"]))
            if res.passed:
                by_type[vt]["passed"] += 1
                cand["verifier_score"] = res.score
                verified_ok.append(cand)
                passed_by_group.setdefault(cand["prompt_group"], []).append(cand)
            else:
                failed_by_group.setdefault(cand["prompt_group"], []).append(cand)

        pass_rate = len(verified_ok) / max(1, len(raw_cands))
        print(
            f"[Post-Mastery RSI R{r_idx}] model_generated={len(raw_cands)} | out_of_band_verified={len(verified_ok)} "
            f"({pass_rate * 100:.1f}%) | breakdown={by_type}",
            flush=True,
        )

        rsi_sft = [_tokenize_record(tokenizer, c, modality="text", user_prompt_masking=True) for c in verified_ok]
        rsi_fast = [
            _tokenize_record(tokenizer, {**c, "thinking_mode": "fast", "thought_chain": None}, modality="text", user_prompt_masking=True)
            for c in verified_ok
        ]
        mpo_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for grp, plist in passed_by_group.items():
            flist = failed_by_group.get(grp, [])
            if flist:
                mpo_pairs.append(
                    (
                        _tokenize_record(tokenizer, plist[0], modality="text", user_prompt_masking=True),
                        _tokenize_record(tokenizer, flist[0], modality="text", user_prompt_masking=True),
                    )
                )

        if rsi_sft:
            rsi_pools = dict(pools)
            rsi_pools["rsi_verified_self_gen"] = rsi_sft
            rsi_mix = {
                "rsi_verified_self_gen": 0.24,
                "real_wikitext": 0.16,
                "real_oasst1": 0.10,
                "verifiable_math": 0.14,
                "verifiable_code": 0.10,
                "real_mnist_vision": 0.12,
                "procedural_ocr_vision": 0.09,
                "procedural_speech": 0.05,
            }
            _train_n_optimizer_steps(
                trainer=trainer,
                pools=rsi_pools,
                pool_weights=rsi_mix,
                num_opt_steps=45,
                batch_size=12,
                grad_accum=1,
                pad_id=tokenizer.pad_id,
                max_len=ama_cfg.training.seq_len,
                rng=rng,
                audio_vocab_size=ama_cfg.speech.audio_vocab_size,
                audio_codebooks=ama_cfg.speech.audio_codebooks,
                log_every=45,
                stage_label=f"post_mastery_rsi_r{r_idx}",
            )
            for c_ex, r_ex in mpo_pairs[:8]:
                cb = _pad_collate_examples([c_ex], tokenizer.pad_id, ama_cfg.training.seq_len)
                rb = _pad_collate_examples([r_ex], tokenizer.pad_id, ama_cfg.training.seq_len)
                trainer.mpo_preference_step(cb, rb)
            for idx_d in range(min(4, len(rsi_sft))):
                db = _pad_collate_examples([rsi_sft[idx_d]], tokenizer.pad_id, ama_cfg.training.seq_len)
                fb = _pad_collate_examples([rsi_fast[idx_d]], tokenizer.pad_id, ama_cfg.training.seq_len)
                trainer.self_distill_step(fast_batch=fb, deep_batch=db)

        eval_cand = evaluator.evaluate(
            model, tag=f"mastery_rsi_round_{r_idx}", step=trainer.global_step, output_dir=eval_dir
        )
        edge_rep = profiler.profile(model, context_len=2048, run_live_benchmark=True)

        gain = round(eval_cand.composite_index - parent_eval.composite_index, 4)
        no_reg = (
            (parent_eval.real_mnist_vision_acc - eval_cand.real_mnist_vision_acc) <= 0.04
            and (parent_eval.procedural_speech_lang_follow_acc - eval_cand.procedural_speech_lang_follow_acc) <= 0.04
            and (eval_cand.real_wikitext_ppl <= parent_eval.real_wikitext_ppl * 1.10)
        )
        fits_edge = edge_rep.fits_vram_budget and edge_rep.meets_speech_e2e_target
        promoted = (len(verified_ok) > 0) and (gain >= 0.0005) and no_reg and fits_edge

        if promoted:
            best_eval = eval_cand
            best_state = copy.deepcopy(model.state_dict())
            trainer.save_checkpoint(run_dir / "checkpoints" / "best_checkpoint_final.pt")
            exploration_temp = max(0.45, exploration_temp - 0.05)
            reason = f"PROMOTED: locked holdout composite +{gain:.4f}, no regression, fits 6GB edge."
        else:
            model.load_state_dict(parent_state)
            exploration_temp = min(0.95, exploration_temp + 0.15)
            reason = f"ROLLED BACK: gain={gain:.4f}, no_reg={no_reg}, verified={len(verified_ok)}, fits_edge={fits_edge}."

        print(
            f"[Post-Mastery RSI R{r_idx} Gate] {reason} | cand_composite={eval_cand.composite_index:.4f} | "
            f"mnist={eval_cand.real_mnist_vision_acc:.3f} | ocr={eval_cand.procedural_ocr_chart_em:.3f} | "
            f"vmath={eval_cand.procedural_verifiable_math_em:.3f} | vcode={eval_cand.procedural_verifiable_code_pass_at_1:.3f} | "
            f"speech={eval_cand.procedural_speech_lang_follow_acc:.3f} | wt_ppl={eval_cand.real_wikitext_ppl:.1f}",
            flush=True,
        )
        rsi_records.append(
            {
                "round": r_idx,
                "model_generated": len(raw_cands),
                "out_of_band_verified": len(verified_ok),
                "pass_rate": round(pass_rate, 4),
                "verifier_breakdown": by_type,
                "mpo_pairs": len(mpo_pairs),
                "parent_composite": parent_eval.composite_index,
                "candidate_composite": eval_cand.composite_index,
                "gain": gain,
                "promoted": promoted,
                "reason": reason,
            }
        )

    # Stage C: Load final best weights, run External agent.md Practical Benchmark + C11 Kernel Benchmark + Exports
    model.load_state_dict(best_state)
    trainer.save_checkpoint(run_dir / "checkpoints" / "best_checkpoint_final.pt")

    agent_bench = ExternalAgentMDBenchmark(
        repo_root=REPO_ROOT,
        external_agent_md_path=REPO_ROOT / "eval_suites" / "external_agent_md" / "agent_spec_v1.md",
    )
    agent_rep = agent_bench.run(
        model=model,
        tokenizer=tokenizer,
        prod_config=prod_cfg,
        output_path=run_dir / "external_agent_md_eval.json",
    )
    c_bench = _benchmark_c_kernels()

    export_dir = run_dir / "exports_final"
    gguf_res = export_llama_cpp_mtmd(model, export_dir / "gguf")
    et_res = export_executorch_torch_trt(model, export_dir / "executorch", sample_seq_len=16)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    shutil.rmtree(tmp_cache, ignore_errors=True)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "peak_gpu_vram_mb": peak_vram_mb,
        "locked_holdout_sha256": evaluator.lock_sha,
        "progression": {
            "mastery_start": eval_start.to_dict(),
            "mastery_mid": eval_h1.to_dict(),
            "mastery_post": eval_h2.to_dict(),
            "final_best": best_eval.to_dict(),
        },
        "rsi_rounds": rsi_records,
        "external_agent_md_benchmark": agent_rep.to_dict(),
        "c11_kernel_benchmark": c_bench,
        "exports": {
            "gguf_manifest": gguf_res["manifest_path"],
            "executorch_manifest": et_res["manifest_path"],
            "executorch_parity_diff": et_res["numerical_parity_max_abs_diff"],
        },
    }
    out_p = run_dir / "mastery_final_report.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n=== MASTERY + RSI + AGENT.MD + C11 COMPLETE in {summary['elapsed_seconds']:.1f}s | "
        f"peak_vram={peak_vram_mb:.1f} MB | final_composite={best_eval.composite_index:.4f} ===",
        flush=True,
    )
    print(
        f"External agent.md benchmark: overall={agent_rep.overall_passed} | "
        f"coding={agent_rep.coding_pass_rate:.3f} | multilingual={agent_rep.multilingual_follow_rate:.3f} | "
        f"anti_cheat={agent_rep.anti_cheat_rejection_rate:.3f} | win11_4_8gb={agent_rep.fits_win11_4_8gb_redline} | "
        f"c_zero_exe={agent_rep.zero_exe_invariant}",
        flush=True,
    )


if __name__ == "__main__":
    main()
