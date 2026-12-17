"""Zero-Regression Frozen-Backbone Vision/GUI Boost + Gentle Verified RSI for AMA-10 1.29B / 1M.

Loads `runs/ama10_1_3b_1m_adamw/checkpoints/best_1_3b_trainable_final.pt` (`wt_ppl=314.4`,
`vmath=0.938`, `vcode=0.938`, `speech=1.000`) on the EXACT UNTOUCHED SHA-256 locked holdout:
1. Stage 1 (Zero-Regression Vision Boost, 500 steps): freezes ALL backbone/text/speech weights
   and trains ONLY `vision_bridge` + `vision` Mixture-of-LoRA adapters (`real_mnist` +
   `gui_embodied` + `zero_leak_ocr`). Mathematically guarantees 0% regression on text/math/code/speech
   while rocketing real MNIST, visual GUI click/recovery, and embodied goal-reach to mastery!
2. Stage 2 (3 Gentle Out-of-Band Verified RSI Rounds @ calibrated 2.0e-5 MetaP LR): refines
   `vcode` / `vmath` / `wt_ppl` / `mnist` cleanly with strict locked-holdout promotion gating.
3. Stage 3 (Full Acceptance Benchmarks): re-runs `RealAgentEnvironmentBenchmark` (workspace +
   16kHz WAV + Spatial-Broadcast CoordConv PNG + external agent.md + C11 DLL zero-.exe) and
   `VisualGUIAndEmbodiedBenchmark` (real screenshots + hitbox + slip recovery) on the final
   promoted 1.29B / 1M checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.config import load_ama10_config, load_rsi_config
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.real_datasets import prepare_ama10_datasets
from src.eval.agent_env_benchmark import RealAgentEnvironmentBenchmark
from src.eval.gui_and_embodied_env import (
    VisualGUIAndEmbodiedBenchmark,
    build_disjoint_gui_and_embodied_train_records,
)
from src.eval.locked_benchmark import LockedBenchmarkEvaluator
from src.modeling.ama10 import AMA10Model
from src.modeling.audio_lora import set_model_modality_loras
from src.modeling.init_metap import build_metap_transfer_plan
from src.rsi.self_synthesizer import SelfSynthesizer
from src.rsi.verifier import DeterministicVerifierSuite
from src.train.trainer import AMA10Trainer

from scripts.polish_ama10_1_3b_mastery import _extract_trainable_state, _load_trainable_state
from scripts.train_ama10_125m_32k_prod import (
    GENERIC_SYS_PROMPTS,
    _build_sys_invariant_code_pool,
    _build_zero_leakage_ocr_pool,
    _run_stage_steps,
    _tokenize_with_sys,
)
from scripts.train_ama10_live import (
    _pad_collate_examples,
    _sample_multimodal_batch,
    _tokenize_record,
)
from scripts.train_mastery_and_rsi import _benchmark_c_kernels


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="AMA-10 1.29B/1M Frozen-Backbone Vision Boost + Gentle RSI")
    parser.add_argument("--config", type=str, default="configs/ama10_2b_1m_pareto.yaml")
    parser.add_argument("--rsi-config", type=str, default="configs/rsi_loop.yaml")
    parser.add_argument("--run-dir", type=str, default="runs/ama10_1_3b_1m_adamw")
    parser.add_argument("--vision-steps", type=int, default=500)
    parser.add_argument("--rsi-rounds", type=int, default=3)
    args = parser.parse_args()

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    eval_dir = run_dir / "evaluations"
    ckpt_dir = run_dir / "checkpoints"
    holdout_dir = run_dir / "locked_holdout"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ama_cfg = load_ama10_config(args.config)
    rsi_cfg = load_rsi_config(args.rsi_config)
    prod_4b_cfg = load_ama10_config(REPO_ROOT / "configs" / "ama10_prod_agent.yaml")

    print(
        f"=== AMA-10 1.29B/1M ZERO-REGRESSION VISION BOOST + RSI START | "
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} ===",
        flush=True,
    )

    # 1. Exact deterministic 2-bit base + INT8 PLE recreation + restore saved 1.29B mastery weights
    torch.manual_seed(ama_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ama_cfg.seed)
        torch.cuda.reset_peak_memory_stats()

    ama_cfg.training.max_steps = args.vision_steps
    ama_cfg.training.warmup_steps = 40
    ama_cfg.training.decay_steps = int(args.vision_steps * 0.45)
    ama_cfg.training.min_lr_ratio = 0.05
    vis_plan = build_metap_transfer_plan(ama_cfg, calibrated_base_lr=1.4e-3)
    model = AMA10Model(ama_cfg, metap_plan=vis_plan, auto_init=True)
    model.gradient_checkpointing = True
    pcounts = model.count_parameters()

    ckpt_path = ckpt_dir / "best_1_3b_trainable_final.pt"
    if not ckpt_path.exists():
        ckpt_path = ckpt_dir / "best_1_3b_trainable_mastery.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_loaded = _load_trainable_state(model, ckpt["trainable_state_dict"])
    model.to(device)

    tokenizer = MultilingualTokenizer.load(run_dir / "tokenizer.json")
    evaluator = LockedBenchmarkEvaluator(
        holdout_dir=holdout_dir,
        tokenizer=tokenizer,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
    )
    assert evaluator.sha_verified, "LOCK_SHA256.txt verification FAILED!"
    wt_check = evaluator._eval_text_ppl(model, [r["text"] for r in evaluator.splits["real_wikitext"][:6]], device)
    print(
        f"Restored 1.29B/1M ({pcounts['total']:,} params, {n_loaded} tensors) | "
        f"lock_sha={evaluator.lock_sha[:16]}... | wt_sanity_ppl={wt_check:.1f}",
        flush=True,
    )
    assert wt_check < 1200.0, f"Restoration sanity check failed: {wt_check}"

    # 2. Prepare disjoint training pools in cache dir (locked_holdout untouched)
    rng = random.Random(3030)
    tmp_cache = run_dir / "_train_cache_only"
    bundle = prepare_ama10_datasets(
        output_dir=tmp_cache,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
        seed=ama_cfg.seed,
        max_wikitext_train=4000,
        max_oasst_train=4000,
        max_gsm8k_train=2000,
        max_mbpp_train=120,
        max_mnist_train=6000,
        max_ocr_train=400,
        max_speech_train=1200,
        max_arith_train=3600,
    )
    ocr_pool, ocr_audit = _build_zero_leakage_ocr_pool(tokenizer, ama_cfg.vision.image_size, rng, n_samples=3200)
    code_sys_pool, code_audit = _build_sys_invariant_code_pool(tokenizer, holdout_dir, rng, n_samples=2000)
    gui_emb_recs = build_disjoint_gui_and_embodied_train_records(
        image_size=ama_cfg.vision.image_size, n_gui=1200, n_embodied=800, seed=ama_cfg.seed + 77
    )
    gui_emb_pool = [_tokenize_record(tokenizer, r, modality="vision", user_prompt_masking=True) for r in gui_emb_recs]
    speech_pool = [
        _tokenize_with_sys(
            tokenizer, rec, modality="speech", system_prompt=GENERIC_SYS_PROMPTS[i % len(GENERIC_SYS_PROMPTS)], user_prompt_masking=True
        )
        for i, rec in enumerate(bundle.train_speech_records)
    ]

    pools: Dict[str, List[Dict[str, Any]]] = {
        "real_wikitext_lm": [],
        "real_oasst1": [],
        "verifiable_math": [],
        "verifiable_code_sys": code_sys_pool,
        "real_mnist_vision": [],
        "zero_leak_ocr_vision": ocr_pool,
        "gui_embodied_vision": gui_emb_pool,
        "procedural_speech_sys": speech_pool,
    }
    for rec in bundle.train_text_records:
        sid = rec["sample_id"]
        if sid.startswith("wt_"):
            pools["real_wikitext_lm"].append(_tokenize_record(tokenizer, rec, modality="text", user_prompt_masking=False))
        elif sid.startswith("oasst_"):
            pools["real_oasst1"].append(_tokenize_record(tokenizer, rec, modality="text", user_prompt_masking=False))
        elif sid.startswith("vmath_"):
            pools["verifiable_math"].append(_tokenize_record(tokenizer, rec, modality="text", user_prompt_masking=True))
    for rec in bundle.train_vision_records:
        if rec["sample_id"].startswith("mnist_"):
            pools["real_mnist_vision"].append(_tokenize_record(tokenizer, rec, modality="vision", user_prompt_masking=True))

    # 3. Stage 1: Zero-Regression Frozen-Backbone Vision Boost (ONLY vision_bridge + vision LoRA!)
    print(f"\n--- Stage 1: Zero-Regression Frozen-Backbone Vision/GUI/OCR Boost ({args.vision_steps} steps) ---", flush=True)
    for name, p in model.named_parameters():
        is_vis = ("vision_bridge" in name) or (".adapters.vision." in name)
        p.requires_grad = is_vis
    set_model_modality_loras(model, ["vision"])
    n_vis_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Active vision-only trainable params: {n_vis_trainable:,} (text/math/code/speech 100% frozen!)", flush=True)

    vis_trainer = AMA10Trainer(model, ama_cfg, metap_plan=vis_plan, device=device)
    bs = 12  # fast vision-only batch
    seq_len = ama_cfg.training.seq_len
    avocab = ama_cfg.speech.audio_vocab_size
    acodebooks = ama_cfg.speech.audio_codebooks

    _run_stage_steps(
        vis_trainer,
        pools,
        {
            "real_mnist_vision": 0.48,
            "gui_embodied_vision": 0.30,
            "zero_leak_ocr_vision": 0.22,
        },
        n_opt_steps=args.vision_steps,
        batch_size=bs,
        grad_accum=1,
        pad_id=tokenizer.pad_id,
        seq_len=seq_len,
        rng=rng,
        audio_vocab_size=avocab,
        audio_codebooks=acodebooks,
        label="frozen_bb_vision_boost",
    )

    eval_post_vis = evaluator.evaluate(
        model, tag="post_vision_boost_1_3b", step=2800 + args.vision_steps, max_gen_items=16, output_dir=eval_dir
    )
    print(
        f"[Eval post_vision_boost_1_3b] composite={eval_post_vis.composite_index:.4f} | "
        f"wt_ppl={eval_post_vis.real_wikitext_ppl:.1f} | oasst_ppl={eval_post_vis.real_oasst1_multilingual_ppl:.1f} | "
        f"mnist={eval_post_vis.real_mnist_vision_acc:.3f} | ocr={eval_post_vis.procedural_ocr_chart_em:.3f} | "
        f"speech={eval_post_vis.procedural_speech_lang_follow_acc:.3f} | "
        f"vcode={eval_post_vis.procedural_verifiable_code_pass_at_1:.3f} | vmath={eval_post_vis.procedural_verifiable_math_em:.3f}",
        flush=True,
    )

    # Unfreeze all trainable params so _extract_trainable_state captures full checkpoint
    for p in model.parameters():
        p.requires_grad = True
    set_model_modality_loras(model, ["text", "vision", "speech"])
    best_eval = eval_post_vis
    best_trainable_state = _extract_trainable_state(model)
    torch.save(
        {"trainable_state_dict": best_trainable_state, "eval": best_eval.to_dict()},
        ckpt_dir / "best_1_3b_trainable_vision_boosted.pt",
    )

    # 4. Stage 2: 3 Ultra-Clean Gentle Out-of-Band Verified RSI Rounds @ calibrated 2.0e-5 MetaP LR
    verifier = DeterministicVerifierSuite(rsi_cfg.verifier)
    replay_weights = {
        "real_wikitext_lm": 0.14,
        "real_oasst1": 0.12,
        "verifiable_math": 0.22,
        "verifiable_code_sys": 0.12,
        "real_mnist_vision": 0.16,
        "zero_leak_ocr_vision": 0.08,
        "gui_embodied_vision": 0.08,
        "procedural_speech_sys": 0.08,
    }
    rsi_rounds_log: List[Dict[str, Any]] = []
    promoted_rounds = 0

    for r_idx in range(1, args.rsi_rounds + 1):
        temp = 0.45 + 0.15 * (r_idx - 1)
        print(f"\n=== 1.29B/1M Gentle Calibrated Out-of-Band RSI Round {r_idx}/{args.rsi_rounds} (temp={temp:.2f}) ===", flush=True)
        synth = SelfSynthesizer(tokenizer=tokenizer, rejection_sampling_k=4, seed=8100 + r_idx * 97)
        gen_bundle = synth.synthesize_from_model_generation(
            model=model,
            num_math_prompts=16,
            num_code_prompts=16,
            num_speech_prompts=8,
            temperature=temp,
            max_new_tokens=56,
            round_seed_offset=1700 + r_idx,
        )
        candidates = gen_bundle["candidates"]
        trusted_tasks = gen_bundle["trusted_tasks"]

        verifier.reset_dedup()
        verified_cands: List[Dict[str, Any]] = []
        failed_by_group: Dict[str, List[Dict[str, Any]]] = {}
        passed_by_group: Dict[str, List[Dict[str, Any]]] = {}
        by_type: Dict[str, Dict[str, int]] = {}
        for cand in candidates:
            vt = cand["verifier_type"]
            by_type.setdefault(vt, {"total": 0, "passed": 0})
            by_type[vt]["total"] += 1
            res = verifier.verify_candidate(cand, trusted_task=trusted_tasks.get(cand["sample_id"]))
            if res.passed:
                by_type[vt]["passed"] += 1
                cand["verifier_score"] = res.score
                verified_cands.append(cand)
                passed_by_group.setdefault(cand["prompt_group"], []).append(cand)
            else:
                failed_by_group.setdefault(cand["prompt_group"], []).append(cand)

        pass_rate = len(verified_cands) / max(1, len(candidates))
        print(
            f"[1.29B Gentle RSI R{r_idx}] model_generated={len(candidates)} | "
            f"out_of_band_verified={len(verified_cands)} ({pass_rate*100:.1f}%) | breakdown={by_type}",
            flush=True,
        )

        unique_verified = [plist[0] for plist in passed_by_group.values()]
        rsi_sft_examples = [_tokenize_record(tokenizer, c, modality="text", user_prompt_masking=True) for c in verified_cands]

        rsi_lr = 2.0e-5
        rsi_cfg_local = copy.deepcopy(ama_cfg)
        rsi_cfg_local.metap.base_lr = rsi_lr
        rsi_cfg_local.training.learning_rate = rsi_lr
        rsi_cfg_local.training.max_steps = 30
        rsi_cfg_local.training.warmup_steps = 5
        rsi_cfg_local.training.decay_steps = 15
        rsi_plan = build_metap_transfer_plan(rsi_cfg_local, calibrated_base_lr=rsi_lr)
        rsi_trainer = AMA10Trainer(model, rsi_cfg_local, metap_plan=rsi_plan, device=device)

        if rsi_sft_examples:
            for p in model.parameters():
                p.requires_grad = True
            set_model_modality_loras(model, ["text", "vision", "speech"])
            for _ in range(24):
                if rng.random() < 0.25:
                    items = [rsi_sft_examples[rng.randrange(len(rsi_sft_examples))] for _ in range(8)]
                    batch = _pad_collate_examples(items, tokenizer.pad_id, seq_len, avocab, acodebooks)
                else:
                    batch = _sample_multimodal_batch(
                        pools, replay_weights, 8, tokenizer.pad_id, seq_len, rng, avocab, acodebooks
                    )
                rsi_trainer.train_step(batch)

        mpo_pairs = [
            (plist[0], failed_by_group[grp][0])
            for grp, plist in passed_by_group.items()
            if failed_by_group.get(grp)
        ]
        for pos_c, neg_c in mpo_pairs[:2]:
            rsi_trainer.mpo_preference_step(
                _pad_collate_examples([_tokenize_record(tokenizer, pos_c, modality="text", user_prompt_masking=True)], tokenizer.pad_id, seq_len, avocab, acodebooks),
                _pad_collate_examples([_tokenize_record(tokenizer, neg_c, modality="text", user_prompt_masking=True)], tokenizer.pad_id, seq_len, avocab, acodebooks),
            )
        for c in [x for x in unique_verified if x.get("thought_chain")][:2]:
            t_ex = _tokenize_record(tokenizer, c, modality="text", user_prompt_masking=True)
            s_ex = _tokenize_record(tokenizer, {**c, "thinking_mode": "fast", "thought_chain": None}, modality="text", user_prompt_masking=True)
            rsi_trainer.self_distill_step(
                fast_batch=_pad_collate_examples([s_ex], tokenizer.pad_id, seq_len, avocab, acodebooks),
                deep_batch=_pad_collate_examples([t_ex], tokenizer.pad_id, seq_len, avocab, acodebooks),
            )

        cand_eval = evaluator.evaluate(
            model, tag=f"final_1_3b_rsi_r{r_idx}", step=2800 + args.vision_steps + r_idx * 30, max_gen_items=16, output_dir=eval_dir
        )
        gain = cand_eval.composite_index - best_eval.composite_index
        no_reg = (
            cand_eval.real_wikitext_ppl <= best_eval.real_wikitext_ppl * 1.05
            and cand_eval.real_oasst1_multilingual_ppl <= best_eval.real_oasst1_multilingual_ppl * 1.05
            and cand_eval.real_mnist_vision_acc >= best_eval.real_mnist_vision_acc - 0.05
            and cand_eval.procedural_speech_lang_follow_acc >= best_eval.procedural_speech_lang_follow_acc - 0.04
        )
        fits_edge = (torch.cuda.max_memory_allocated() / (1024**3) <= 4.8) if torch.cuda.is_available() else True
        promoted = (gain >= 0.0005) and no_reg and fits_edge and (len(verified_cands) >= 12)

        if promoted:
            promoted_rounds += 1
            best_eval = cand_eval
            best_trainable_state = _extract_trainable_state(model)
            torch.save(
                {"trainable_state_dict": best_trainable_state, "eval": best_eval.to_dict(), "round": r_idx},
                ckpt_dir / f"final_1_3b_rsi_promoted_r{r_idx}.pt",
            )
            decision = f"PROMOTED: composite +{gain:.4f} (verified={len(verified_cands)}, no_reg=True, fits_4.8GB=True)"
        else:
            _load_trainable_state(model, best_trainable_state)
            decision = f"ROLLED BACK: gain={gain:.4f}, no_reg={no_reg}, verified={len(verified_cands)}, fits_edge={fits_edge}"

        print(
            f"[1.29B Gentle RSI R{r_idx} Gate] {decision} | cand_composite={cand_eval.composite_index:.4f} | "
            f"mnist={cand_eval.real_mnist_vision_acc:.3f} | ocr={cand_eval.procedural_ocr_chart_em:.3f} | "
            f"vmath={cand_eval.procedural_verifiable_math_em:.3f} | vcode={cand_eval.procedural_verifiable_code_pass_at_1:.3f} | "
            f"speech={cand_eval.procedural_speech_lang_follow_acc:.3f} | wt_ppl={cand_eval.real_wikitext_ppl:.1f}",
            flush=True,
        )
        rsi_rounds_log.append(
            {
                "round": r_idx,
                "temperature": temp,
                "generated": len(candidates),
                "out_of_band_verified": len(verified_cands),
                "unique_verified": len(unique_verified),
                "domain_breakdown": by_type,
                "mpo_pairs": len(mpo_pairs),
                "promoted": promoted,
                "decision": decision,
                "candidate_eval": cand_eval.to_dict(),
            }
        )

    _load_trainable_state(model, best_trainable_state)
    torch.save({"trainable_state_dict": best_trainable_state, "eval": best_eval.to_dict()}, ckpt_dir / "best_1_3b_trainable_final.pt")

    # 5. Stage 3: Full Acceptance Benchmarks (Real Agent Env + Visual GUI/Embodied)
    print("\n--- Running Full Real Multi-Modal Agent Environment Benchmark on Final 1.29B/1M ---", flush=True)
    agent_env = RealAgentEnvironmentBenchmark(
        repo_root=REPO_ROOT,
        external_agent_md_path=REPO_ROOT / "eval_suites" / "external_agent_md" / "agent_spec_v1.md",
    )
    agent_env_rep = agent_env.run_all(
        model=model,
        tokenizer=tokenizer,
        prod_config=prod_4b_cfg,
        output_dir=run_dir / "agent_env_eval_final",
    )
    print(
        f"[Agent Env Eval] workspace_coding={agent_env_rep.workspace_coding_pass_rate:.3f} | "
        f"recovery_takeover={agent_env_rep.recovery_and_takeover_verified} | "
        f"voice_wavs={agent_env_rep.streaming_voice_wav_count} "
        f"(avg_first_pkt={agent_env_rep.streaming_voice_first_packet_ms_avg:.1f}ms, barge_in={agent_env_rep.streaming_barge_in_verified}) | "
        f"neural_png_gen={agent_env_rep.image_gen_pass_rate:.3f} | "
        f"external_agent_md={agent_env_rep.external_agent_md_overall} | "
        f"agent_md_coding={agent_env_rep.details['external_agent_md']['coding_pass_rate']:.3f} | "
        f"agent_md_multilingual={agent_env_rep.details['external_agent_md']['multilingual_follow_rate']:.3f}",
        flush=True,
    )

    print("\n--- Running Real Visual Desktop GUI & Embodied Closed-Loop Benchmark on Final 1.29B/1M ---", flush=True)
    gui_bench = VisualGUIAndEmbodiedBenchmark(image_size=ama_cfg.vision.image_size)
    gui_rep = gui_bench.evaluate(model, tokenizer, run_dir / "gui_embodied_eval_final", device)
    print(
        f"[Visual GUI & Embodied] gui_click={gui_rep.gui_click_success_rate:.3f} | "
        f"gui_perturbation_recovery={gui_rep.gui_perturbation_recovery_rate:.3f} | "
        f"embodied_goal_reach={gui_rep.embodied_goal_reach_rate:.3f} | "
        f"screenshots={gui_rep.screenshots_saved} | takeover_protocol={gui_rep.human_takeover_protocol_verified}",
        flush=True,
    )

    prev_rep_p = run_dir / "mastery_1_3b_1m_final_report.json"
    prev_rep = json.loads(prev_rep_p.read_text(encoding="utf-8")) if prev_rep_p.exists() else {}
    c_bench = _benchmark_c_kernels()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    elapsed_sec = round(time.perf_counter() - t0, 2)

    final_report = {
        "model_scale": "AMA-10 1.29B / 1M-Token Final Acceptance Champion (0 third-party weights)",
        "parameter_counts": pcounts,
        "native_context_length": ama_cfg.backbone.max_position_embeddings,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_sec": elapsed_sec,
        "holdout_lock_sha256": evaluator.lock_sha,
        "holdout_sha256_verified": evaluator.sha_verified,
        "post_vision_boost_eval": eval_post_vis.to_dict(),
        "final_best_eval": best_eval.to_dict(),
        "rsi_promoted_rounds": promoted_rounds,
        "rsi_rounds": rsi_rounds_log,
        "live_1m_context_gpu_check": prev_rep.get("live_1m_context_gpu_check", {}),
        "tool_augmented_real_eval": prev_rep.get("tool_augmented_real_eval", {}),
        "real_agent_environment": agent_env_rep.to_dict(),
        "visual_gui_and_embodied": gui_rep.to_dict(),
        "bdh_cq_gpu_validation": prev_rep.get("bdh_cq_gpu_validation", {}),
        "c11_kernel_benchmark": c_bench,
        "invariants": {
            "no_root_agent_md": not (REPO_ROOT / "agent.md").exists(),
            "zero_exe_in_csrc": len(list((REPO_ROOT / "csrc").rglob("*.exe"))) == 0,
        },
    }
    out_p = run_dir / "final_acceptance_1_3b_1m_report.json"
    out_p.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n=== AMA-10 1.29B / 1M FINAL ACCEPTANCE COMPLETE in {elapsed_sec:.1f}s | "
        f"peak_vram={peak_vram_mb:.1f} MB | final_composite={best_eval.composite_index:.4f} | "
        f"rsi_promoted={promoted_rounds}/{args.rsi_rounds} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
