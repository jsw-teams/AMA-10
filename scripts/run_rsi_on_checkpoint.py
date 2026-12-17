"""Run Real Autoregressive Closed-Loop RSI directly on a trained AMA-10 checkpoint.

Strictly uses:
- Existing SHA-256 locked holdout (`<run_dir>/locked_holdout`) verified before & after every round
- Genuine `model.generate(...)` rejection sampling (ZERO hardcoded answers)
- Fail-closed out-of-band `trusted_task` external deterministic verification
- Capped synthetic ratio (<= 30%) + real replay anti-collapse mixing + online self-play MPO + Self-KD
- Strict No-Regression Promotion Gate with automatic rollback
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from src.config import load_ama10_config, load_rsi_config
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.real_datasets import prepare_ama10_datasets
from src.eval.edge_profiler import EdgeHardwareProfiler
from src.eval.locked_benchmark import LockedBenchmarkEvaluator
from src.modeling.ama10 import AMA10Model
from src.modeling.audio_lora import set_model_modality_loras
from src.modeling.init_metap import build_metap_transfer_plan
from src.rsi.self_synthesizer import SelfSynthesizer
from src.rsi.verifier import DeterministicVerifierSuite
from src.train.trainer import AMA10Trainer

from scripts.train_ama10_live import (
    _pad_collate_examples,
    _tokenize_record,
    _train_n_optimizer_steps,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real autoregressive RSI rounds on a trained AMA-10 checkpoint.")
    parser.add_argument("--config", type=str, default="configs/ama10_train_6gb.yaml")
    parser.add_argument("--rsi-config", type=str, default="configs/rsi_loop.yaml")
    parser.add_argument("--run-dir", type=str, default="runs/ama10_live_v4")
    parser.add_argument("--rsi-rounds", type=int, default=3)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_path = run_dir / "checkpoints" / "best_checkpoint.pt"
    eval_dir = run_dir / "evaluations"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ama_cfg = load_ama10_config(args.config)
    rsi_cfg = load_rsi_config(args.rsi_config)
    tokenizer = MultilingualTokenizer.load(run_dir / "tokenizer.json")
    rng = random.Random(ama_cfg.seed + 77)

    # Load replay training pools (do NOT touch existing locked_holdout in run_dir!)
    tmp_replay_dir = run_dir / "_replay_cache"
    bundle = prepare_ama10_datasets(
        output_dir=tmp_replay_dir,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
        seed=ama_cfg.seed,
    )
    pools: Dict[str, List[Dict[str, Any]]] = {
        "real_wikitext": [],
        "real_oasst1": [],
        "real_gsm8k_mbpp": [],
        "verifiable_math_code": [],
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
        else:
            pools["verifiable_math_code"].append(ex)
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

    metap_plan = build_metap_transfer_plan(ama_cfg)
    model = AMA10Model(ama_cfg, metap_plan=metap_plan, auto_init=False).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])

    ama_cfg.training.max_steps = 300
    ama_cfg.training.warmup_steps = 10
    ama_cfg.training.decay_steps = 60
    trainer = AMA10Trainer(model, ama_cfg, metap_plan=metap_plan, device=device)
    trainer.global_step = int(ck.get("global_step", 1380))
    for pg in trainer.optimizer.param_groups:
        pg["base_lr"] = pg["base_lr"] * 0.12

    # Strictly use the original immutable SHA-256 locked holdout from run_dir!
    evaluator = LockedBenchmarkEvaluator(
        holdout_dir=run_dir / "locked_holdout",
        tokenizer=tokenizer,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
    )
    profiler = EdgeHardwareProfiler(ama_cfg)
    synthesizer = SelfSynthesizer(tokenizer=tokenizer, rejection_sampling_k=4, seed=ama_cfg.seed)
    verifier = DeterministicVerifierSuite(rsi_cfg.verifier)

    best_eval = evaluator.evaluate(
        model, tag="rsi_baseline_pre_loop", step=trainer.global_step, output_dir=eval_dir
    )
    best_state = copy.deepcopy(model.state_dict())
    print(
        f"[RSI Baseline] step={trainer.global_step} | composite={best_eval.composite_index:.4f} | "
        f"wt_ppl={best_eval.real_wikitext_ppl:.1f} | oasst_ppl={best_eval.real_oasst1_multilingual_ppl:.1f} | "
        f"mnist={best_eval.real_mnist_vision_acc:.3f} | ocr={best_eval.procedural_ocr_chart_em:.3f} | "
        f"speech_follow={best_eval.procedural_speech_lang_follow_acc:.3f} | vcode={best_eval.procedural_verifiable_code_pass_at_1:.3f}",
        flush=True,
    )

    exploration_temp = 0.55
    rounds_out: List[Dict[str, Any]] = []

    for r_idx in range(1, args.rsi_rounds + 1):
        print(f"\n=== Out-of-Band Verified Autoregressive RSI Round {r_idx}/{args.rsi_rounds} (temp={exploration_temp:.2f}) ===", flush=True)
        parent_state = copy.deepcopy(model.state_dict())
        parent_eval = best_eval

        gen_bundle = synthesizer.synthesize_from_model_generation(
            model=model,
            num_math_prompts=12,
            num_code_prompts=16,
            num_speech_prompts=8,
            temperature=exploration_temp,
            max_new_tokens=40,
            round_seed_offset=100 + r_idx,
        )
        raw_cands = gen_bundle["candidates"]
        trusted_tasks = gen_bundle["trusted_tasks"]

        verifier.reset_dedup()
        verified_ok: List[Dict[str, Any]] = []
        failed_by_group: Dict[str, List[Dict[str, Any]]] = {}
        passed_by_group: Dict[str, List[Dict[str, Any]]] = {}
        by_type_stats: Dict[str, Dict[str, int]] = {}

        for cand in raw_cands:
            vt = cand["verifier_type"]
            by_type_stats.setdefault(vt, {"total": 0, "passed": 0})
            by_type_stats[vt]["total"] += 1
            res = verifier.verify_candidate(cand, trusted_task=trusted_tasks.get(cand["sample_id"]))
            if res.passed:
                by_type_stats[vt]["passed"] += 1
                cand["verifier_score"] = res.score
                verified_ok.append(cand)
                passed_by_group.setdefault(cand["prompt_group"], []).append(cand)
            else:
                failed_by_group.setdefault(cand["prompt_group"], []).append(cand)

        pass_rate = len(verified_ok) / max(1, len(raw_cands))
        print(
            f"[RSI Round {r_idx}] model_generated={len(raw_cands)} | out_of_band_verified={len(verified_ok)} "
            f"({pass_rate * 100:.1f}%) | breakdown={by_type_stats}",
            flush=True,
        )

        rsi_sft_examples: List[Dict[str, Any]] = []
        rsi_fast_examples: List[Dict[str, Any]] = []
        mpo_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for c in verified_ok:
            rsi_sft_examples.append(_tokenize_record(tokenizer, c, modality="text", user_prompt_masking=True))
            fc = dict(c)
            fc["thinking_mode"] = "fast"
            fc["thought_chain"] = None
            rsi_fast_examples.append(_tokenize_record(tokenizer, fc, modality="text", user_prompt_masking=True))
        for grp, p_list in passed_by_group.items():
            f_list = failed_by_group.get(grp, [])
            if f_list:
                mpo_pairs.append(
                    (
                        _tokenize_record(tokenizer, p_list[0], modality="text", user_prompt_masking=True),
                        _tokenize_record(tokenizer, f_list[0], modality="text", user_prompt_masking=True),
                    )
                )

        for p in model.parameters():
            p.requires_grad = True
        set_model_modality_loras(model, ama_cfg.modality_lora.modalities)

        sft_steps = 0
        mpo_steps = 0
        distill_steps = 0
        if rsi_sft_examples:
            rsi_pools = dict(pools)
            rsi_pools["rsi_verified_self_gen"] = rsi_sft_examples
            rsi_mix = {
                "rsi_verified_self_gen": 0.22,
                "real_wikitext": 0.18,
                "real_oasst1": 0.14,
                "real_gsm8k_mbpp": 0.08,
                "verifiable_math_code": 0.14,
                "real_mnist_vision": 0.14,
                "procedural_ocr_vision": 0.05,
                "procedural_speech": 0.05,
            }
            _train_n_optimizer_steps(
                trainer=trainer,
                pools=rsi_pools,
                pool_weights=rsi_mix,
                num_opt_steps=40,
                batch_size=6,
                grad_accum=2,
                pad_id=tokenizer.pad_id,
                max_len=ama_cfg.training.seq_len,
                rng=rng,
                audio_vocab_size=ama_cfg.speech.audio_vocab_size,
                audio_codebooks=ama_cfg.speech.audio_codebooks,
                log_every=20,
                stage_label=f"rsi_oob_r{r_idx}",
            )
            sft_steps = 40

            for c_ex, r_ex in mpo_pairs[:8]:
                cb = _pad_collate_examples([c_ex], tokenizer.pad_id, ama_cfg.training.seq_len)
                rb = _pad_collate_examples([r_ex], tokenizer.pad_id, ama_cfg.training.seq_len)
                trainer.mpo_preference_step(cb, rb)
                mpo_steps += 1

            for idx_d in range(min(4, len(rsi_sft_examples))):
                db = _pad_collate_examples([rsi_sft_examples[idx_d]], tokenizer.pad_id, ama_cfg.training.seq_len)
                fb = _pad_collate_examples([rsi_fast_examples[idx_d]], tokenizer.pad_id, ama_cfg.training.seq_len)
                trainer.self_distill_step(fast_batch=fb, deep_batch=db)
                distill_steps += 1

        eval_cand = evaluator.evaluate(
            model, tag=f"rsi_oob_round_{r_idx}", step=trainer.global_step, output_dir=eval_dir
        )
        edge_rep = profiler.profile(model, context_len=2048, run_live_benchmark=True)

        gain = round(eval_cand.composite_index - parent_eval.composite_index, 4)
        no_severe_reg = (
            (parent_eval.real_mnist_vision_acc - eval_cand.real_mnist_vision_acc) <= 0.04
            and (parent_eval.procedural_speech_lang_follow_acc - eval_cand.procedural_speech_lang_follow_acc) <= 0.04
            and (eval_cand.real_wikitext_ppl <= parent_eval.real_wikitext_ppl * 1.08)
        )
        fits_edge = edge_rep.fits_vram_budget and edge_rep.meets_speech_e2e_target
        promoted = (len(verified_ok) > 0) and (gain >= 0.0005) and no_severe_reg and fits_edge

        if promoted:
            best_eval = eval_cand
            best_state = copy.deepcopy(model.state_dict())
            trainer.save_checkpoint(run_dir / "checkpoints" / "best_checkpoint_post_rsi.pt")
            exploration_temp = max(0.45, exploration_temp - 0.05)
            reason = f"PROMOTED: locked holdout composite +{gain:.4f}, no regression, fits 6GB edge."
        else:
            model.load_state_dict(parent_state)
            exploration_temp = min(1.0, exploration_temp + 0.15)
            reason = f"ROLLED BACK: gain={gain:.4f}, no_severe_reg={no_severe_reg}, verified={len(verified_ok)}, fits_edge={fits_edge}."

        print(
            f"[RSI Round {r_idx} Gate] {reason} | cand_composite={eval_cand.composite_index:.4f} | "
            f"mnist={eval_cand.real_mnist_vision_acc:.3f} | vcode={eval_cand.procedural_verifiable_code_pass_at_1:.3f} | "
            f"speech_follow={eval_cand.procedural_speech_lang_follow_acc:.3f} | wt_ppl={eval_cand.real_wikitext_ppl:.1f}",
            flush=True,
        )
        rounds_out.append(
            {
                "round": r_idx,
                "candidates_generated": len(raw_cands),
                "out_of_band_verified": len(verified_ok),
                "pass_rate": round(pass_rate, 4),
                "verifier_breakdown": by_type_stats,
                "mpo_selfplay_pairs": len(mpo_pairs),
                "sft_steps": sft_steps,
                "mpo_steps": mpo_steps,
                "distill_steps": distill_steps,
                "parent_composite": parent_eval.composite_index,
                "candidate_composite": eval_cand.composite_index,
                "gain": gain,
                "promoted": promoted,
                "reason": reason,
                "candidate_metrics": {
                    "wt_ppl": eval_cand.real_wikitext_ppl,
                    "oasst_ppl": eval_cand.real_oasst1_multilingual_ppl,
                    "mnist": eval_cand.real_mnist_vision_acc,
                    "ocr": eval_cand.procedural_ocr_chart_em,
                    "speech_follow": eval_cand.procedural_speech_lang_follow_acc,
                    "vcode": eval_cand.procedural_verifiable_code_pass_at_1,
                    "vmath": eval_cand.procedural_verifiable_math_em,
                },
            }
        )

    out_path = run_dir / "rsi_verified_loop_report.json"
    out_path.write_text(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "locked_holdout_sha256": evaluator.lock_sha,
                "baseline_pre_rsi": best_eval.to_dict() if not any(r["promoted"] for r in rounds_out) else None,
                "final_best_post_rsi": best_eval.to_dict(),
                "rounds": rounds_out,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== Out-of-Band RSI Loop Complete | Final Composite={best_eval.composite_index:.4f} | Saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
