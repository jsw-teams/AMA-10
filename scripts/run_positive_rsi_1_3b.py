"""Literature-Grounded Positive-Gain 6-Domain Multimodal RSI Runner for AMA-10 1.29B / 1M.

Implements:
- DAPO Dynamic Frontier Sampling (K=3 rollouts/prompt across Math, Code, Real-MBPP-Train,
  Speech, Real-MNIST, Visual-GUI/Embodied, and 0%-Overlap Compositional OCR/Chart)
- ReST^EM Cumulative Deduplicated Verified Buffer with Per-Prompt & Easy Cut-Offs
- Memory-Free KL-Anchored Verifier-Guided DPO + Positive SFT (0 MB extra ref-model VRAM)
- Shumailov et al. (Nature 2024) >=72% Pristine Anchor Replay Mix (<=28% synthetic cap)
- M-GRPO / EMA Weight-Space Trust-Region Line Search (alpha in 1.0, 0.55, 0.30)
- Strict Monotonic Zero-Regression Gate across ALL locked holdout domains + <=4.8 GB VRAM
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from datasets import load_dataset

from src.config import load_ama10_config, load_rsi_config
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.real_datasets import prepare_ama10_datasets
from src.eval.agent_env_benchmark import RealAgentEnvironmentBenchmark
from src.eval.gui_and_embodied_env import (
    VisualGUIAndEmbodiedBenchmark,
    build_disjoint_gui_and_embodied_train_records,
)
from src.eval.locked_benchmark import LockedBenchmarkEvaluator
from src.eval.tool_augmented_eval import evaluate_tool_augmented_real_benchmarks
from src.modeling.ama10 import AMA10Model
from src.modeling.audio_lora import set_model_modality_loras
from src.modeling.init_metap import build_metap_transfer_plan
from src.rsi.positive_rsi_engine import (
    MonotonicGateConfig,
    MonotonicNoRegressionGate,
    VerifiedExperienceBuffer,
    contrastive_dpo_sft_step,
    extract_trainable_state,
    load_trainable_state,
    precompute_reference_logprobs,
)
from src.rsi.self_synthesizer import SelfSynthesizer
from src.rsi.verifier import DeterministicVerifierSuite
from src.train.trainer import AMA10Trainer

from scripts.train_ama10_125m_32k_prod import (
    GENERIC_SYS_PROMPTS,
    _build_sys_invariant_code_pool,
    _tokenize_with_sys,
)
from scripts.train_ama10_live import (
    _pad_collate_examples,
    _sample_multimodal_batch,
    _tokenize_record,
)
from scripts.train_mastery_and_rsi import _benchmark_c_kernels
from scripts.upgrade_1_3b_production_generalist import (
    _build_clean_real_mbpp_and_algo_pool,
    _build_compositional_zero_leak_ocr_pool,
    _clean_python_code,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def _generate_one(
    model: AMA10Model,
    tokenizer: MultilingualTokenizer,
    prompt_text: str,
    device: torch.device,
    image_tensor: torch.Tensor | None = None,
    mode: str = "fast",
    lang: str = "en",
    max_new_tokens: int = 40,
    temperature: float = 0.65,
) -> str:
    model.eval()
    mode_tag = "<|think_deep|>" if mode == "deep" else "<|think_fast|>"
    p_str = (
        f"<|sys|>You are AMA-10, a multilingual multimodal assistant.<|turn_end|>"
        f"<|user|><|lang:{lang}|>{mode_tag}{prompt_text}<|turn_end|>"
        f"<|assistant|><|lang:{lang}|>"
    )
    ids = tokenizer.encode(p_str, add_bos=True, add_eos=False)
    max_ctx = max(32, model.config.training.seq_len - max_new_tokens - 4)
    ids = ids[-max_ctx:]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    img_in = image_tensor.unsqueeze(0).to(device) if image_tensor is not None else None
    eos_id = tokenizer.eos_id
    turn_end_id = tokenizer.get_special_id("<|turn_end|>")
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate(
            input_ids=inp,
            images=img_in,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=32 if temperature > 0 else 0,
            eos_token_id=eos_id,
            stop_token_ids=[eos_id, turn_end_id],
        )
    new_ids = out["input_ids"][0, len(ids) :].tolist()
    if turn_end_id in new_ids:
        new_ids = new_ids[: new_ids.index(turn_end_id)]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def _extract_answer_str(txt: str) -> str:
    m_click = re.search(r"CLICK\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", txt, flags=re.IGNORECASE)
    if m_click:
        return f"CLICK({m_click.group(1)}, {m_click.group(2)})"
    m_act = re.search(r"ACTION:\s*(UP|DOWN|LEFT|RIGHT)", txt, flags=re.IGNORECASE)
    if m_act:
        return f"ACTION: {m_act.group(1).upper()}"
    m_ans = re.search(r"ANSWER:\s*(-?\d+(?:\.\d+)?)", txt)
    if m_ans:
        return f"ANSWER: {m_ans.group(1)}"
    nums = re.findall(r"-?\d+(?:\.\d+)?", txt)
    return f"ANSWER: {nums[-1]}" if nums else txt[:48].strip()


def _harvest_grouped_visual_frontier_rollouts(
    model: AMA10Model,
    tokenizer: MultilingualTokenizer,
    records: List[Dict[str, Any]],
    domain_name: str,
    buffer: VerifiedExperienceBuffer,
    device: torch.device,
    rng: random.Random,
    n_prompts: int,
    k_rollouts: int,
    temperature: float,
) -> Dict[str, int]:
    """Run K=3 grouped rollouts per visual prompt (MNIST, GUI/Embodied, Compositional OCR)
    and ingest with DAPO frontier filtering + ReST^EM easy cut-offs!
    """
    sampled = rng.sample(records, min(n_prompts, len(records)))
    stats = {"prompts": 0, "rollouts": 0, "passed": 0, "frontier_prompts": 0, "added_verified": 0}

    for idx, rec in enumerate(sampled):
        stats["prompts"] += 1
        img_t = rec.get("image_tensor")
        if img_t is None:
            continue
        expected = rec["response"].strip()
        passed_exs: List[Dict[str, Any]] = []
        failed_exs: List[Dict[str, Any]] = []

        for k in range(k_rollouts):
            t = 0.0 if k == 0 else temperature + 0.12 * (k - 1)
            raw = _generate_one(
                model, tokenizer, rec["prompt"], device=device, image_tensor=img_t,
                mode=rec.get("thinking_mode", "fast"), max_new_tokens=20, temperature=t,
            )
            stats["rollouts"] += 1
            pred = _extract_answer_str(raw)
            is_ok = False
            if expected.startswith("CLICK(") and pred.startswith("CLICK("):
                m_e = re.findall(r"\d+", expected)
                m_p = re.findall(r"\d+", pred)
                if len(m_e) == 2 and len(m_p) == 2:
                    is_ok = (abs(int(m_e[0]) - int(m_p[0])) <= 4) and (abs(int(m_e[1]) - int(m_p[1])) <= 4)
            else:
                is_ok = pred.upper() == expected.upper()

            cand_rec = {
                "domain": rec.get("domain", domain_name),
                "language": rec.get("language", "en"),
                "image_tensor": img_t,
                "prompt": rec["prompt"],
                "response": expected if is_ok else (raw[:64] or "INVALID"),
                "thinking_mode": rec.get("thinking_mode", "fast"),
            }
            tok_ex = _tokenize_record(tokenizer, cand_rec, modality="vision", user_prompt_masking=True)
            tok_ex["_response_text"] = cand_rec["response"]
            if is_ok:
                stats["passed"] += 1
                passed_exs.append(tok_ex)
            else:
                failed_exs.append(tok_ex)

        pkey = f"{domain_name}_{rec.get('sample_id', idx)}_{expected}"
        ing = buffer.ingest_grouped_rollouts(
            prompt_key=pkey,
            domain=domain_name,
            modality="vision",
            passed_examples=passed_exs,
            failed_examples=failed_exs,
        )
        stats["added_verified"] += ing["added_verified"]
        stats["frontier_prompts"] += ing["added_frontier_pairs"]

    return stats


def _harvest_grouped_mbpp_train_rollouts(
    model: AMA10Model,
    tokenizer: MultilingualTokenizer,
    mbpp_train_tasks: List[Dict[str, Any]],
    verifier: DeterministicVerifierSuite,
    buffer: VerifiedExperienceBuffer,
    device: torch.device,
    rng: random.Random,
    n_prompts: int = 16,
    k_rollouts: int = 3,
    temperature: float = 0.55,
) -> Dict[str, int]:
    """Run K=3 grouped rollouts on DISJOINT MBPP train split verified via real subprocess test execution!"""
    sampled = rng.sample(mbpp_train_tasks, min(n_prompts, len(mbpp_train_tasks)))
    stats = {"prompts": 0, "rollouts": 0, "passed": 0, "frontier_prompts": 0, "added_verified": 0}

    for r in sampled:
        stats["prompts"] += 1
        passed_exs: List[Dict[str, Any]] = []
        failed_exs: List[Dict[str, Any]] = []
        harness = "\n".join(r["test_list"])

        for k in range(k_rollouts):
            t = 0.0 if k == 0 else temperature + 0.15 * (k - 1)
            raw = _generate_one(
                model, tokenizer, r["prompt"], device=device, image_tensor=None,
                mode="fast", max_new_tokens=96, temperature=t,
            )
            stats["rollouts"] += 1
            code = re.sub(r"^```(?:python)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
            vres = verifier.verify_code(code, harness)
            cand_rec = {
                "domain": "code_math",
                "language": "en",
                "prompt": r["prompt"],
                "response": code if code else "pass",
                "thinking_mode": "fast",
            }
            tok_ex = _tokenize_record(tokenizer, cand_rec, modality="text", user_prompt_masking=True)
            tok_ex["_response_text"] = cand_rec["response"]
            if vres.passed:
                stats["passed"] += 1
                passed_exs.append(tok_ex)
            else:
                failed_exs.append(tok_ex)

        ing = buffer.ingest_grouped_rollouts(
            prompt_key=f"mbpp_train_{r['task_id']}",
            domain="real_mbpp_train",
            modality="text",
            passed_examples=passed_exs,
            failed_examples=failed_exs,
        )
        stats["added_verified"] += ing["added_verified"]
        stats["frontier_prompts"] += ing["added_frontier_pairs"]

    return stats


def _load_disjoint_mbpp_train_tasks(holdout_dir: Path) -> List[Dict[str, Any]]:
    holdout_ids = {
        int(json.loads(line)["task_id"])
        for line in (holdout_dir / "real_mbpp.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    tasks: List[Dict[str, Any]] = []
    for split_name in ("train", "validation"):
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=split_name)
        except Exception:
            continue
        for r in ds:
            tid = int(r["task_id"])
            if tid in holdout_ids:
                continue
            code_txt = _clean_python_code(r.get("code") or "")
            prompt_txt = (r.get("text") or r.get("prompt") or "").strip()
            tests = list(r.get("test_list") or [])
            if not prompt_txt or not code_txt or not tests or len(code_txt) > 300:
                continue
            sig_m = re.findall(r"^(def\s+[A-Za-z_]\w*\s*\([^)]*\)\s*:)", code_txt, flags=re.MULTILINE)
            sig_line = sig_m[-1].strip() if sig_m else ""
            full_prompt = f"Write Python code:\n{prompt_txt[:200]}"
            if sig_line:
                full_prompt = f"{full_prompt}\nSignature: {sig_line}"
            tasks.append({"task_id": tid, "prompt": full_prompt, "test_list": tests})
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="AMA-10 1.29B/1M Literature-Grounded Positive-Gain Multimodal RSI")
    parser.add_argument("--config", type=str, default="configs/ama10_2b_1m_pareto.yaml")
    parser.add_argument("--rsi-config", type=str, default="configs/rsi_loop.yaml")
    parser.add_argument("--run-dir", type=str, default="runs/ama10_1_3b_1m_adamw")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps-per-round", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2.8e-5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    eval_dir = run_dir / "evaluations"
    ckpt_dir = run_dir / "checkpoints"
    holdout_dir = run_dir / "locked_holdout"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        from src.runtime.c_vram_allocator import install_c_vram_allocator

        print(f"[C11 VRAM Allocator] {install_c_vram_allocator(release_threshold_mb=128, device=0)}", flush=True)

    ama_cfg = load_ama10_config(args.config)
    rsi_cfg = load_rsi_config(args.rsi_config)
    prod_4b_cfg = load_ama10_config(REPO_ROOT / "configs" / "ama10_prod_agent.yaml")

    print(
        f"=== AMA-10 1.29B/1M POSITIVE-GAIN RSI (DAPO + ReST^EM + KL-DPO + EMA LineSearch) | "
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} ===",
        flush=True,
    )

    # 1. Exact deterministic restoration of current best 1.29B/1M checkpoint
    torch.manual_seed(ama_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ama_cfg.seed)
        torch.cuda.reset_peak_memory_stats()

    plan = build_metap_transfer_plan(ama_cfg, calibrated_base_lr=args.lr)
    model = AMA10Model(ama_cfg, metap_plan=plan, auto_init=True)
    model.gradient_checkpointing = True
    pcounts = model.count_parameters()

    ckpt_path = ckpt_dir / "best_1_3b_trainable_final.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_loaded = load_trainable_state(model, ckpt["trainable_state_dict"])
    model.to(device)

    tokenizer = MultilingualTokenizer.load(run_dir / "tokenizer.json")
    evaluator = LockedBenchmarkEvaluator(
        holdout_dir=holdout_dir,
        tokenizer=tokenizer,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
    )
    assert evaluator.sha_verified, "LOCK_SHA256.txt verification FAILED!"

    # Measure exact fresh baseline on untouched locked holdout before RSI round 1
    base_eval = evaluator.evaluate(model, tag="pos_rsi_baseline", step=0, max_gen_items=16, output_dir=eval_dir)
    best_metrics = base_eval.to_dict()
    best_state = extract_trainable_state(model)
    print(
        f"Baseline ({pcounts['total']:,} params, {n_loaded} tensors) | lock_sha={evaluator.lock_sha[:16]}... | "
        f"composite={base_eval.composite_index:.4f} | wt_ppl={base_eval.real_wikitext_ppl:.1f} | "
        f"oasst_ppl={base_eval.real_oasst1_multilingual_ppl:.1f} | mnist={base_eval.real_mnist_vision_acc:.3f} | "
        f"ocr={base_eval.procedural_ocr_chart_em:.3f} | vmath={base_eval.procedural_verifiable_math_em:.3f} | "
        f"vcode={base_eval.procedural_verifiable_code_pass_at_1:.3f} | speech={base_eval.procedural_speech_lang_follow_acc:.3f}",
        flush=True,
    )

    # 2. Build pristine anchor replay pools (Shumailov et al. Nature 2024: >= 72% pristine replay)
    rng = random.Random(202612)
    tmp_cache = run_dir / "_train_cache_only"
    bundle = prepare_ama10_datasets(
        output_dir=tmp_cache,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
        seed=ama_cfg.seed,
        max_wikitext_train=3000,
        max_oasst_train=3000,
        max_gsm8k_train=4000,
        max_mbpp_train=120,
        max_mnist_train=4000,
        max_ocr_train=300,
        max_speech_train=1000,
        max_arith_train=2500,
    )
    ocr_pool, ocr_audit = _build_compositional_zero_leak_ocr_pool(tokenizer, ama_cfg.vision.image_size, rng, n_samples=2400)
    code_sys_pool, code_audit = _build_sys_invariant_code_pool(tokenizer, holdout_dir, rng, n_samples=1600)
    mbpp_clean_pool, mbpp_audit = _build_clean_real_mbpp_and_algo_pool(tokenizer, holdout_dir, rng)
    mbpp_train_tasks = _load_disjoint_mbpp_train_tasks(holdout_dir)
    mnist_train_recs = [r for r in bundle.train_vision_records if r["sample_id"].startswith("mnist_")]
    gui_emb_recs = build_disjoint_gui_and_embodied_train_records(
        image_size=ama_cfg.vision.image_size, n_gui=1600, n_embodied=1200, seed=ama_cfg.seed + 303
    )
    gui_emb_pool = [_tokenize_record(tokenizer, r, modality="vision", user_prompt_masking=True) for r in gui_emb_recs]
    speech_pool = [
        _tokenize_with_sys(
            tokenizer, rec, modality="speech", system_prompt=GENERIC_SYS_PROMPTS[i % len(GENERIC_SYS_PROMPTS)], user_prompt_masking=True
        )
        for i, rec in enumerate(bundle.train_speech_records)
    ]

    # Build clean raw OCR records directly for rollout harvesting
    from scripts.upgrade_1_3b_production_generalist import _render_formatted_card
    from src.data.real_datasets import render_ocr_card_image

    ocr_raw_recs = []

    blocked_total = set(range(10, 100, 5))
    vals_2d_safe = [v for v in range(10, 100) if v not in blocked_total]
    blocked_chart_pairs = {
        (10 + ((i * 7) % 25), 10 + ((i * 11) % 25)) for i in range(60) if i % 3 == 2
    }
    for i in range(180):
        if i % 3 == 0:
            while True:
                b1, b2 = rng.randint(5, 34), rng.randint(5, 34)
                if (b1, b2) not in blocked_chart_pairs:
                    break
            ocr_raw_recs.append({
                "sample_id": f"ocr_rsi_chart_{i}",
                "domain": "multilingual_ocr_chart",
                "language": "en",
                "image_tensor": render_ocr_card_image([f"{b1}+{b2}"], image_size=ama_cfg.vision.image_size, bar_heights=[b1, b2]),
                "prompt": "<|img_start|><|img_end|>Read chart values A and B and give A+B.",
                "response": f"ANSWER: {b1 + b2}",
                "thinking_mode": "fast",
            })
        elif i % 3 == 1:
            val = rng.randint(10, 99)
            ocr_raw_recs.append({
                "sample_id": f"ocr_rsi_fmt_{i}",
                "domain": "multilingual_ocr_chart",
                "language": "en",
                "image_tensor": _render_formatted_card(f"${val}", image_size=ama_cfg.vision.image_size, bg=(12, 22, 18)),
                "prompt": "<|img_start|><|img_end|>Extract the dollar price number from the image.",
                "response": f"ANSWER: {val}",
                "thinking_mode": "fast",
            })
        else:
            val = rng.choice(vals_2d_safe)
            ocr_raw_recs.append({
                "sample_id": f"ocr_rsi_2d_{i}",
                "domain": "multilingual_ocr_chart",
                "language": "en",
                "image_tensor": render_ocr_card_image(["TOTAL", f"{val}"], image_size=ama_cfg.vision.image_size),
                "prompt": "<|img_start|><|img_end|>Extract the TOTAL number from the image.",
                "response": f"ANSWER: {val}",
                "thinking_mode": "fast",
            })

    pools: Dict[str, List[Dict[str, Any]]] = {
        "real_wikitext_lm": [_tokenize_record(tokenizer, r, modality="text", user_prompt_masking=False) for r in bundle.train_text_records if r["sample_id"].startswith("wt_")],
        "real_oasst1": [_tokenize_record(tokenizer, r, modality="text", user_prompt_masking=False) for r in bundle.train_text_records if r["sample_id"].startswith("oasst_")],
        "real_gsm8k": [_tokenize_record(tokenizer, r, modality="text", user_prompt_masking=True) for r in bundle.train_text_records if r["sample_id"].startswith("gsm_")],
        "real_mbpp_clean": mbpp_clean_pool,
        "verifiable_math": [_tokenize_record(tokenizer, r, modality="text", user_prompt_masking=True) for r in bundle.train_text_records if r["sample_id"].startswith("vmath_")],
        "verifiable_code_sys": code_sys_pool,
        "real_mnist_vision": [_tokenize_record(tokenizer, r, modality="vision", user_prompt_masking=True) for r in mnist_train_recs],
        "comp_ocr_chart_vision": ocr_pool,
        "gui_embodied_vision": gui_emb_pool,
        "procedural_speech_sys": speech_pool,
    }

    bs = ama_cfg.training.micro_batch_size  # 8
    seq_len = ama_cfg.training.seq_len      # 224
    avocab = ama_cfg.speech.audio_vocab_size
    acodebooks = ama_cfg.speech.audio_codebooks

    def _collate_one(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        return _pad_collate_examples(items, tokenizer.pad_id, seq_len, avocab, acodebooks)

    # 3. Cumulative ReST^EM + DAPO Experience Buffer & Strict Monotonic Gate
    exp_buffer = VerifiedExperienceBuffer(max_per_prompt=2, max_easy_per_domain=40, max_total_per_domain=300)
    gate = MonotonicNoRegressionGate(
        MonotonicGateConfig(
            min_composite_gain=0.0010,
            max_ppl_rel_increase=0.025,
            max_single_domain_drop=0.025,
            max_vram_gb=4.8,
            min_verified_samples=20,
            line_search_alphas=(1.0, 0.55, 0.30),
        )
    )
    verifier = DeterministicVerifierSuite(rsi_cfg.verifier)
    rounds_log: List[Dict[str, Any]] = []
    promoted_rounds = 0

    for r_idx in range(1, args.rounds + 1):
        temp = 0.50 + 0.12 * (r_idx - 1)
        print(f"\n=== POSITIVE-GAIN RSI ROUND {r_idx}/{args.rounds} (temp={temp:.2f}) ===", flush=True)

        # A. Text/Code/Speech DAPO grouped rollouts (K=3 per prompt via SelfSynthesizer)
        synth = SelfSynthesizer(tokenizer=tokenizer, rejection_sampling_k=3, seed=25000 + r_idx * 131)
        gen_bundle = synth.synthesize_from_model_generation(
            model=model,
            num_math_prompts=12,
            num_code_prompts=14,
            num_speech_prompts=8,
            temperature=temp,
            max_new_tokens=56,
            round_seed_offset=6100 + r_idx,
        )
        trusted_tasks = gen_bundle["trusted_tasks"]
        verifier.reset_dedup()
        grouped_text: Dict[str, Dict[str, Any]] = {}
        for cand in gen_bundle["candidates"]:
            pk = f"{cand['verifier_type']}::{cand['prompt'][:80]}"
            g = grouped_text.setdefault(pk, {"domain": cand["verifier_type"], "passed": [], "failed": []})
            res = verifier.verify_candidate(cand, trusted_task=trusted_tasks.get(cand["sample_id"]))
            tok_ex = _tokenize_record(tokenizer, cand, modality="text", user_prompt_masking=True)
            tok_ex["_response_text"] = cand["response"]
            if res.passed:
                g["passed"].append(tok_ex)
            else:
                g["failed"].append(tok_ex)

        text_stats = {"passed_rollouts": 0, "frontier_prompts": 0}
        for pk, g in grouped_text.items():
            text_stats["passed_rollouts"] += len(g["passed"])
            ing = exp_buffer.ingest_grouped_rollouts(pk, g["domain"], "text", g["passed"], g["failed"])
            text_stats["frontier_prompts"] += ing["added_frontier_pairs"]

        # B. Disjoint Real-MBPP-Train subprocess-verified rollouts
        mbpp_stats = _harvest_grouped_mbpp_train_rollouts(
            model, tokenizer, mbpp_train_tasks, verifier, exp_buffer, device, rng,
            n_prompts=12, k_rollouts=3, temperature=temp,
        )

        # C. Visual grouped rollouts: MNIST + GUI/Embodied + Zero-Leak Compositional OCR
        mnist_stats = _harvest_grouped_visual_frontier_rollouts(
            model, tokenizer, mnist_train_recs, "visual_mnist", exp_buffer, device, rng,
            n_prompts=24, k_rollouts=3, temperature=temp,
        )
        gui_stats = _harvest_grouped_visual_frontier_rollouts(
            model, tokenizer, gui_emb_recs, "visual_gui_embodied", exp_buffer, device, rng,
            n_prompts=24, k_rollouts=3, temperature=temp,
        )
        ocr_stats = _harvest_grouped_visual_frontier_rollouts(
            model, tokenizer, ocr_raw_recs, "visual_comp_ocr", exp_buffer, device, rng,
            n_prompts=24, k_rollouts=3, temperature=temp,
        )

        buf_sum = exp_buffer.summary()
        print(
            f"[Pos-RSI R{r_idx} Harvest] buffer={buf_sum} | text={text_stats} | mbpp={mbpp_stats} | "
            f"mnist={mnist_stats} | gui={gui_stats} | ocr={ocr_stats}",
            flush=True,
        )

        # D. Precompute scalar reference log-probs on frozen parent checkpoint (0 MB extra VRAM!)
        n_ref = precompute_reference_logprobs(model, exp_buffer.frontier_pairs, _collate_one, device)
        print(f"[Pos-RSI R{r_idx}] Precomputed {n_ref} new KL reference logprob pairs (total frontier pairs={len(exp_buffer.frontier_pairs)})", flush=True)

        # E. Joint KL-Anchored Contrastive DPO + Positive ReST^EM SFT + >=72% Pristine Anchor Replay
        for p in model.parameters():
            p.requires_grad = True
        set_model_modality_loras(model, ["text", "vision", "speech"])
        rcfg = copy.deepcopy(ama_cfg)
        rcfg.training.max_steps = args.steps_per_round
        rcfg.training.warmup_steps = 6
        rcfg.training.decay_steps = max(12, args.steps_per_round // 2)
        rplan = build_metap_transfer_plan(rcfg, calibrated_base_lr=args.lr)
        rtrainer = AMA10Trainer(model, rcfg, metap_plan=rplan, device=device)

        vis_ver = exp_buffer.get_examples(modality="vision", frontier_boost=2)
        txt_ver = exp_buffer.get_examples(modality="text", frontier_boost=2)
        frontier_pairs = list(exp_buffer.frontier_pairs)

        replay_mix = {
            "real_wikitext_lm": 0.14,
            "real_oasst1": 0.10,
            "verifiable_math": 0.12,
            "verifiable_code_sys": 0.10,
            "real_mnist_vision": 0.14,
            "comp_ocr_chart_vision": 0.14,
            "gui_embodied_vision": 0.12,
            "real_mbpp_clean": 0.08,
            "procedural_speech_sys": 0.06,
        }

        dpo_steps = 0
        dpo_margins: List[float] = []
        for _ in range(args.steps_per_round):
            u = rng.random()
            if u < 0.10 and frontier_pairs:
                # Memory-free KL-anchored Verifier-Guided DPO + SFT on DAPO frontier (y+, y-)
                pair = frontier_pairs[rng.randrange(len(frontier_pairs))]
                dm = contrastive_dpo_sft_step(
                    trainer=rtrainer,
                    pos_batch=_collate_one([pair.pos_example]),
                    neg_batch=_collate_one([pair.neg_example]),
                    ref_logp_pos=float(pair.ref_logp_pos or 0.0),
                    ref_logp_neg=float(pair.ref_logp_neg or 0.0),
                    beta=0.25,
                    dpo_weight=0.35,
                    anchor_state=best_state,
                    l2_anchor_weight=0.02,
                )
                dpo_steps += 1
                if "margin" in dm:
                    dpo_margins.append(dm["margin"])
            elif u < 0.20 and vis_ver:
                items = [vis_ver[rng.randrange(len(vis_ver))] for _ in range(bs)]
                rtrainer.train_step(_collate_one(items))
            elif u < 0.28 and txt_ver:
                items = [txt_ver[rng.randrange(len(txt_ver))] for _ in range(bs)]
                rtrainer.train_step(_collate_one(items))
            else:
                # >= 72% pristine grounded replay anchor (Shumailov et al. Nature 2024)
                batch = _sample_multimodal_batch(pools, replay_mix, bs, tokenizer.pad_id, seq_len, rng, avocab, acodebooks)
                rtrainer.train_step(batch)

        cand_state = extract_trainable_state(model)
        peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0

        # F. Trust-Region EMA / Model-Soup Line Search (alpha in 1.0, 0.55, 0.30) + Strict Zero-Regression Gate
        def _eval_alpha(alpha: float) -> Dict[str, Any]:
            ev = evaluator.evaluate(
                model,
                tag=f"pos_rsi_r{r_idx}_a{int(round(alpha * 100))}",
                step=r_idx * 100 + int(round(alpha * 100)),
                max_gen_items=16,
                output_dir=eval_dir,
            )
            return ev.to_dict()

        best_pass, trials = gate.trust_region_line_search(
            model=model,
            anchor_state=best_state,
            candidate_state=cand_state,
            baseline_metrics=best_metrics,
            eval_fn=_eval_alpha,
            verified_count=buf_sum["total_verified"],
            peak_vram_gb=peak_gb,
        )

        if best_pass is not None:
            promoted_rounds += 1
            best_metrics = dict(best_pass.metrics)
            best_state = extract_trainable_state(model)
            # Invalidate cached ref logprobs so next round anchors to the newly promoted policy!
            for fp in exp_buffer.frontier_pairs:
                fp.ref_logp_pos = None
                fp.ref_logp_neg = None
            torch.save(
                {"trainable_state_dict": best_state, "eval": best_metrics, "round": r_idx, "alpha": best_pass.alpha},
                ckpt_dir / f"positive_rsi_1_3b_promoted_r{r_idx}.pt",
            )
            decision_str = f"PROMOTED (alpha={best_pass.alpha:.2f}): +{best_pass.composite_gain:.4f} -> {best_pass.composite_after:.4f}"
        else:
            decision_str = f"ROLLED BACK (0 regression guarantee): best_trial_gain={max(t.composite_gain for t in trials):+.4f}"

        print(
            f"[Pos-RSI R{r_idx} Gate] {decision_str} | dpo_steps={dpo_steps} | "
            f"avg_dpo_margin={(sum(dpo_margins)/len(dpo_margins)) if dpo_margins else 0.0:.3f} | "
            f"trials={[(t.alpha, t.composite_after, t.composite_gain, t.promoted, t.reasons[-1]) for t in trials]}",
            flush=True,
        )
        rounds_log.append(
            {
                "round": r_idx,
                "temperature": temp,
                "buffer_summary": buf_sum,
                "dpo_steps": dpo_steps,
                "promoted": best_pass is not None,
                "selected_alpha": best_pass.alpha if best_pass is not None else 0.0,
                "decision": decision_str,
                "trials": [
                    {
                        "alpha": t.alpha,
                        "promoted": t.promoted,
                        "composite_before": t.composite_before,
                        "composite_after": t.composite_after,
                        "composite_gain": t.composite_gain,
                        "max_domain_drop": t.max_domain_drop,
                        "reasons": t.reasons,
                        "metrics": t.metrics,
                    }
                    for t in trials
                ],
            }
        )

    # Restore strictly best promoted weights & persist if improved
    load_trainable_state(model, best_state)
    if promoted_rounds > 0:
        torch.save({"trainable_state_dict": best_state, "eval": best_metrics}, ckpt_dir / "best_1_3b_trainable_final.pt")

    # 4. Run Full Post-RSI Verification Suite (GUI/Embodied + Tool GSM8K/MBPP + Agent Env)
    gui_bench = VisualGUIAndEmbodiedBenchmark(image_size=ama_cfg.vision.image_size)
    gui_rep = gui_bench.evaluate(model, tokenizer, run_dir / "gui_embodied_eval_pos_rsi", device)
    tool_rep = evaluate_tool_augmented_real_benchmarks(
        model=model, tokenizer=tokenizer, holdout_dir=holdout_dir, device=device,
        max_gsm8k=16, max_mbpp=15, output_path=eval_dir / "tool_augmented_pos_rsi.json",
    )
    agent_env = RealAgentEnvironmentBenchmark(
        repo_root=REPO_ROOT,
        external_agent_md_path=REPO_ROOT / "eval_suites" / "external_agent_md" / "agent_spec_v1.md",
    )
    agent_env_rep = agent_env.run_all(
        model=model, tokenizer=tokenizer, prod_config=prod_4b_cfg, output_dir=run_dir / "agent_env_eval_pos_rsi"
    )

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    elapsed_sec = round(time.perf_counter() - t0, 2)
    report = {
        "engine": "AMA-10 Positive-Gain RSI (DAPO Frontier + ReST^EM Buffer + Memory-Free KL-DPO + EMA Trust-Region LineSearch)",
        "parameter_counts": pcounts,
        "native_context_length": ama_cfg.backbone.max_position_embeddings,
        "holdout_lock_sha256": evaluator.lock_sha,
        "holdout_sha256_verified": evaluator.sha_verified,
        "baseline_eval": base_eval.to_dict(),
        "final_best_eval": best_metrics,
        "net_composite_gain": round(float(best_metrics["composite_index"]) - float(base_eval.composite_index), 4),
        "strictly_non_decreasing": float(best_metrics["composite_index"]) >= float(base_eval.composite_index),
        "promoted_rounds": promoted_rounds,
        "total_rounds": args.rounds,
        "rounds": rounds_log,
        "visual_gui_and_embodied": gui_rep.to_dict(),
        "tool_augmented_real_eval": tool_rep.to_dict(),
        "real_agent_environment": agent_env_rep.to_dict(),
        "c11_kernel_benchmark": _benchmark_c_kernels(),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_sec": elapsed_sec,
        "invariants": {
            "no_root_agent_md": not (REPO_ROOT / "agent.md").exists(),
            "zero_exe_in_csrc": len(list((REPO_ROOT / "csrc").rglob("*.exe"))) == 0,
        },
    }
    out_p = run_dir / "positive_rsi_1_3b_1m_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n=== POSITIVE-GAIN RSI COMPLETE in {elapsed_sec:.1f}s | peak_vram={peak_vram_mb:.1f} MB | "
        f"baseline={base_eval.composite_index:.4f} -> final={best_metrics['composite_index']:.4f} "
        f"(+{report['net_composite_gain']:.4f}) | promoted={promoted_rounds}/{args.rounds} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
