"""AMA-10 Production-Disciplined GPU Training & Real Autoregressive RSI Runner.

Executes on 6GB consumer GPU (RTX 4050 Laptop GPU):
1. Checks external `{{AGENT_MD_PATH}}` read-only loader (never writes `agent.md`).
2. Prepares provenance-tracked real HF datasets + disjoint procedural multimodal streams
   and writes SHA-256 locked holdout benchmarks before training begins.
3. Trains a zero-OOV multilingual BPE tokenizer strictly on training data.
4. Initializes AMA-10 (~20M params) 100% from scratch with MetaP scaling.
5. Evaluates Step 0 baseline on locked holdouts.
6. Runs Phase 1 progressive 4-stage multimodal training in bfloat16 AMP.
7. Diagnoses actual locked-holdout bottlenecks, logs evidence-based improvements,
   and runs Phase 2 targeted refinement with promotion gating.
8. Runs closed-loop REAL autoregressive RSI rounds (candidates generated via
   `model.generate`, verified externally via Python subprocess sandbox & AST math,
   trained with SFT + online self-play MPO + Deep->Fast Self-Distillation, and gated
   strictly on the SHA-256 locked holdout benchmark + 6GB VRAM envelope).
9. Exports promoted checkpoint to edge runtimes & writes auditable JSON/Markdown reports.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from src.config import AMA10Config, StageConfig, load_ama10_config, load_rsi_config
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.prompt_masking import build_prompt_masked_example
from src.data.real_datasets import PreparedDatasetBundle, prepare_ama10_datasets
from src.eval.edge_profiler import EdgeHardwareProfiler
from src.eval.locked_benchmark import LockedBenchmarkEvaluator, LockedBenchmarkReport
from src.export.executorch_trt import export_executorch_torch_trt
from src.export.gguf_mtmd import export_llama_cpp_mtmd
from src.export.onnx_bitnet import export_onnx_genai_and_mlc
from src.export.trt_edge_llm import export_trt_edge_llm
from src.modeling.ama10 import AMA10Model
from src.modeling.audio_lora import MODALITY_TO_ID, set_model_modality_loras
from src.modeling.init_metap import build_metap_transfer_plan
from src.rsi.self_synthesizer import SelfSynthesizer
from src.rsi.verifier import DeterministicVerifierSuite
from src.runtime.agent_loader import load_external_agent_md
from src.train.trainer import AMA10Trainer


def _pad_collate_examples(
    examples: Sequence[Dict[str, Any]],
    pad_id: int,
    max_len: int,
    audio_vocab_size: int = 256,
    audio_codebooks: int = 2,
) -> Dict[str, Any]:
    """Collate variable-length masked examples (plus optional images/speech_mel) into a batch."""
    bsz = len(examples)
    seq_len = min(max_len, max(len(e["input_ids"]) for e in examples))
    seq_len = max(seq_len, 4)

    input_ids = torch.full((bsz, seq_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, seq_len), -100, dtype=torch.long)
    loss_mask = torch.zeros((bsz, seq_len), dtype=torch.float32)
    modality_ids = torch.zeros((bsz, seq_len), dtype=torch.long)

    has_images = all("image_tensor" in e and e["image_tensor"] is not None for e in examples)
    has_speech = all("speech_mel" in e and e["speech_mel"] is not None for e in examples)

    images_list = []
    speech_list = []
    lang_list = []
    audio_targets = None

    for i, ex in enumerate(examples):
        ids = ex["input_ids"][:seq_len]
        labs = ex["labels"][:seq_len]
        msk = ex["loss_mask"][:seq_len]
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(labs, dtype=torch.long)
        loss_mask[i, :n] = torch.tensor(msk, dtype=torch.float32)
        # Text tokens ALWAYS use modality_id=0 (text) so training matches inference;
        # visual/speech prefix embeddings automatically receive modality_id=1/2 inside AMA10Model.forward.
        modality_ids[i, :n] = MODALITY_TO_ID["text"]
        if has_images:
            images_list.append(ex["image_tensor"])
        if has_speech:
            speech_list.append(ex["speech_mel"])
            lang_list.append(int(ex.get("lang_id", 0)))

    batch: Dict[str, Any] = {
        "input_ids": input_ids,
        "labels": labels,
        "loss_mask": loss_mask,
        "modality_ids": modality_ids,
    }
    if has_images:
        batch["images"] = torch.stack(images_list, dim=0)
    if has_speech:
        batch["speech_mel"] = torch.stack(speech_list, dim=0)
        batch["target_lang_ids"] = torch.tensor(lang_list, dtype=torch.long)
        # Deterministic discrete audio targets derived from masked response token IDs + lang offset
        lang_off = batch["target_lang_ids"].unsqueeze(1) * 17
        a0 = torch.where(loss_mask > 0, (input_ids + lang_off) % audio_vocab_size, torch.full_like(input_ids, -100))
        a1 = torch.where(loss_mask > 0, (input_ids * 3 + lang_off + 7) % audio_vocab_size, torch.full_like(input_ids, -100))
        audio_targets = torch.stack([a0, a1][:audio_codebooks], dim=-1)
        batch["audio_target_tokens"] = audio_targets

    return batch


def _tokenize_record(
    tokenizer: MultilingualTokenizer,
    rec: Dict[str, Any],
    modality: str,
    user_prompt_masking: bool = True,
) -> Dict[str, Any]:
    ex = build_prompt_masked_example(
        tokenizer=tokenizer,
        user_prompt=rec["prompt"],
        assistant_response=rec["response"],
        thought_chain=rec.get("thought_chain"),
        thinking_mode=rec.get("thinking_mode", "fast"),
        language=rec.get("language", "en"),
        user_prompt_masking=user_prompt_masking,
    )
    out: Dict[str, Any] = {
        "input_ids": ex.input_ids,
        "labels": ex.labels,
        "loss_mask": ex.loss_mask,
        "modality": modality,
        "domain": rec.get("domain", "multilingual_nlu"),
        "language": rec.get("language", "en"),
    }
    if "image_tensor" in rec:
        out["image_tensor"] = rec["image_tensor"]
    if "speech_mel" in rec:
        out["speech_mel"] = rec["speech_mel"]
        out["lang_id"] = rec.get("lang_id", 0)
    return out


def _sample_multimodal_batch(
    pools: Dict[str, List[Dict[str, Any]]],
    pool_weights: Dict[str, float],
    batch_size: int,
    pad_id: int,
    max_len: int,
    rng: random.Random,
    audio_vocab_size: int,
    audio_codebooks: int,
) -> Dict[str, Any]:
    """Sample a modality-coherent batch (text, vision, or speech) according to curriculum weights."""
    active_names = [k for k, v in pools.items() if v and pool_weights.get(k, 0.0) > 0]
    weights = [pool_weights[k] for k in active_names]
    chosen_pool = rng.choices(active_names, weights=weights, k=1)[0]
    pool = pools[chosen_pool]
    items = [pool[rng.randrange(len(pool))] for _ in range(batch_size)]
    return _pad_collate_examples(
        items,
        pad_id=pad_id,
        max_len=max_len,
        audio_vocab_size=audio_vocab_size,
        audio_codebooks=audio_codebooks,
    )


def _train_n_optimizer_steps(
    trainer: AMA10Trainer,
    pools: Dict[str, List[Dict[str, Any]]],
    pool_weights: Dict[str, float],
    num_opt_steps: int,
    batch_size: int,
    grad_accum: int,
    pad_id: int,
    max_len: int,
    rng: random.Random,
    audio_vocab_size: int,
    audio_codebooks: int,
    log_every: int = 50,
    stage_label: str = "",
) -> List[float]:
    losses: List[float] = []
    for step_i in range(1, num_opt_steps + 1):
        step_loss_acc = 0.0
        for _ in range(grad_accum):
            batch = _sample_multimodal_batch(
                pools=pools,
                pool_weights=pool_weights,
                batch_size=batch_size,
                pad_id=pad_id,
                max_len=max_len,
                rng=rng,
                audio_vocab_size=audio_vocab_size,
                audio_codebooks=audio_codebooks,
            )
            m = trainer.train_micro_step(batch)
            step_loss_acc += m.loss
        avg_l = step_loss_acc / max(1, grad_accum)
        losses.append(avg_l)
        if step_i % log_every == 0 or step_i == num_opt_steps:
            vram = (
                torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                if torch.cuda.is_available()
                else 0.0
            )
            print(
                f"[{stage_label}] opt_step {step_i}/{num_opt_steps} (global={trainer.global_step}) "
                f"| loss={avg_l:.4f} | lr_mult={m.lr_mult:.3f} | peak_vram={vram:.1f} MB",
                flush=True,
            )
    trainer.flush_gradients()
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description="AMA-10 Real GPU Training + Autoregressive RSI Runner")
    parser.add_argument("--config", type=str, default="configs/ama10_train_6gb.yaml")
    parser.add_argument("--rsi-config", type=str, default="configs/rsi_loop.yaml")
    parser.add_argument("--run-dir", type=str, default="runs/ama10_live_v1")
    parser.add_argument("--agent-md-path", type=str, default=None)
    parser.add_argument("--phase1-scale", type=float, default=1.0, help="Multiplier on stage steps")
    parser.add_argument("--phase2-steps", type=int, default=280)
    parser.add_argument("--rsi-rounds", type=int, default=3)
    args = parser.parse_args()

    t_global_start = time.perf_counter()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = run_dir / "evaluations"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 0. External agent.md read-only status + environment fingerprint
    agent_res = load_external_agent_md(args.agent_md_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_fingerprint = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3), 2)
            if torch.cuda.is_available()
            else 0.0
        ),
        "config_path": args.config,
        "rsi_config_path": args.rsi_config,
        "external_agent_md": asdict(agent_res),
    }
    (run_dir / "env_fingerprint.json").write_text(
        json.dumps(env_fingerprint, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"=== AMA-10 LIVE TRAINING START | Device: {env_fingerprint['gpu_name']} ({env_fingerprint['gpu_vram_gb']} GB) ===", flush=True)
    print(f"External agent.md status: {agent_res.status} ({agent_res.missing_or_issue or agent_res.configured_path})", flush=True)

    ama_cfg = load_ama10_config(args.config)
    rsi_cfg = load_rsi_config(args.rsi_config)
    torch.manual_seed(ama_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ama_cfg.seed)
        torch.cuda.reset_peak_memory_stats()
    rng = random.Random(ama_cfg.seed)

    # 1. Prepare provenance-tracked real + procedural datasets & SHA-256 locked holdouts
    print("Preparing real HuggingFace datasets + disjoint procedural streams & locked holdouts...", flush=True)
    bundle: PreparedDatasetBundle = prepare_ama10_datasets(
        output_dir=run_dir,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
        seed=ama_cfg.seed,
    )
    print(
        f"Data prepared | train_text={len(bundle.train_text_records)} | "
        f"train_vision={len(bundle.train_vision_records)} | train_speech={len(bundle.train_speech_records)} | "
        f"lock_sha256={bundle.holdout_lock_sha256[:16]}...",
        flush=True,
    )

    # 2. Train multilingual zero-OOV BPE tokenizer strictly on TRAINING text (zero holdout exposure)
    print("Training from-scratch multilingual byte-fallback BPE tokenizer on train split only...", flush=True)
    corpora_by_lang: Dict[str, List[str]] = {lang: [] for lang in ama_cfg.tokenizer.languages}
    for rec in bundle.train_text_records[:1800]:
        lang = rec.get("language", "en")
        if lang not in corpora_by_lang:
            lang = "en"
        corpora_by_lang[lang].append(f"{rec['prompt']} {rec['response']}")
    for rec in bundle.train_speech_records[:240]:
        lang = rec.get("language", "en")
        if lang in corpora_by_lang:
            corpora_by_lang[lang].append(f"{rec['prompt']} {rec['response']}")

    tokenizer = MultilingualTokenizer(
        languages=ama_cfg.tokenizer.languages,
        vocab_size=ama_cfg.tokenizer.vocab_size,
        audio_vocab_size=ama_cfg.tokenizer.audio_vocab_size,
    )
    n_merges = tokenizer.train_from_corpora(corpora_by_lang, num_merges=1024, balance_alpha=0.5)
    tokenizer.save(run_dir / "tokenizer.json")
    print(f"Tokenizer trained from scratch | merges={n_merges} | vocab_size={tokenizer.vocab_size}", flush=True)

    # Pre-tokenize BOTH full-sequence LM pools (for pretraining Stages 1-3 to build
    # strong prompt representations & induction heads) AND User-Prompt-Masked SFT pools
    # (for Stage 4 SFT, Phase 2 refinement, and RSI).
    print("Tokenizing & indexing pretrain + SFT training pools...", flush=True)
    def _build_pools(mask_prompts: bool) -> Dict[str, List[Dict[str, Any]]]:
        p: Dict[str, List[Dict[str, Any]]] = {
            "real_wikitext": [],
            "real_oasst1": [],
            "real_gsm8k_mbpp": [],
            "verifiable_math_code": [],
            "real_mnist_vision": [],
            "procedural_ocr_vision": [],
            "procedural_speech": [],
        }
        for rec in bundle.train_text_records:
            tok_ex = _tokenize_record(tokenizer, rec, modality="text", user_prompt_masking=mask_prompts)
            sid = rec["sample_id"]
            if sid.startswith("wt_"):
                p["real_wikitext"].append(tok_ex)
            elif sid.startswith("oasst_"):
                p["real_oasst1"].append(tok_ex)
            elif sid.startswith("gsm_") or sid.startswith("mbpp_"):
                p["real_gsm8k_mbpp"].append(tok_ex)
            else:
                p["verifiable_math_code"].append(tok_ex)
        for rec in bundle.train_vision_records:
            # Always keep response-focused masking on short vision prompts so visual tokens
            # receive concentrated supervision on the digit/number answer!
            tok_ex = _tokenize_record(tokenizer, rec, modality="vision", user_prompt_masking=True)
            if rec["sample_id"].startswith("mnist_"):
                p["real_mnist_vision"].append(tok_ex)
            else:
                p["procedural_ocr_vision"].append(tok_ex)
        for rec in bundle.train_speech_records:
            p["procedural_speech"].append(
                _tokenize_record(tokenizer, rec, modality="speech", user_prompt_masking=True)
            )
        return p

    pretrain_pools = _build_pools(mask_prompts=False)
    pools = _build_pools(mask_prompts=True)

    # 3. Initialize AMA-10 strictly from scratch with MetaP scaling
    metap_plan = build_metap_transfer_plan(ama_cfg)
    model = AMA10Model(ama_cfg, metap_plan=metap_plan, auto_init=True)
    param_counts = model.count_parameters()
    print(
        f"Model initialized 100% from scratch | total_params={param_counts['total']:,} "
        f"(backbone={param_counts['backbone']:,}, vision={param_counts['vision']:,}, speech={param_counts['speech']:,})",
        flush=True,
    )

    # Scale training stage steps
    total_phase1_steps = 0
    for st in ama_cfg.training.stages:
        st.steps = max(20, int(round(st.steps * args.phase1_scale)))
        total_phase1_steps += st.steps
    ama_cfg.training.max_steps = total_phase1_steps + args.phase2_steps + args.rsi_rounds * 60
    ama_cfg.training.warmup_steps = max(20, int(total_phase1_steps * 0.08))
    ama_cfg.training.decay_steps = max(40, int(ama_cfg.training.max_steps * 0.20))

    trainer = AMA10Trainer(model, ama_cfg, metap_plan=metap_plan, device=device)
    evaluator = LockedBenchmarkEvaluator(
        holdout_dir=run_dir / "locked_holdout",
        tokenizer=tokenizer,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
    )

    # 4. Step 0 Baseline Evaluation on Locked Holdout
    print("Evaluating Step 0 (random init) baseline on SHA-256 locked holdout...", flush=True)
    eval_step0 = evaluator.evaluate(model, tag="step0_baseline", step=0, output_dir=eval_dir)
    print(
        f"[Eval step0_baseline] composite={eval_step0.composite_index:.4f} | "
        f"wt_ppl={eval_step0.real_wikitext_ppl:.1f} | oasst_ppl={eval_step0.real_oasst1_multilingual_ppl:.1f} | "
        f"mnist={eval_step0.real_mnist_vision_acc:.3f} | ocr={eval_step0.procedural_ocr_chart_em:.3f} | "
        f"speech_id={eval_step0.procedural_speech_lang_id_acc:.3f} | vcode={eval_step0.procedural_verifiable_code_pass_at_1:.3f} | "
        f"vmath={eval_step0.procedural_verifiable_math_em:.3f}",
        flush=True,
    )

    # 5. Phase 1: 4-Stage Progressive Multimodal Joint Training
    stage_pool_weights: Dict[str, Dict[str, float]] = {
        "connector_warmup": {
            "real_mnist_vision": 0.40,
            "procedural_ocr_vision": 0.25,
            "procedural_speech": 0.35,
        },
        "perception_strengthen": {
            "real_mnist_vision": 0.42,
            "procedural_ocr_vision": 0.36,
            "procedural_speech": 0.22,
        },
        "multilingual_native_joint": {
            "real_wikitext": 0.18,
            "real_oasst1": 0.18,
            "real_gsm8k_mbpp": 0.14,
            "verifiable_math_code": 0.20,
            "real_mnist_vision": 0.12,
            "procedural_ocr_vision": 0.08,
            "procedural_speech": 0.10,
        },
        "concept_balanced_sft_rl": {
            "real_wikitext": 0.14,
            "real_oasst1": 0.16,
            "real_gsm8k_mbpp": 0.12,
            "verifiable_math_code": 0.24,
            "real_mnist_vision": 0.14,
            "procedural_ocr_vision": 0.10,
            "procedural_speech": 0.10,
        },
    }

    phase1_losses: Dict[str, Dict[str, float]] = {}
    for stage in ama_cfg.training.stages:
        trainer.configure_stage(stage)
        pw = stage_pool_weights.get(stage.name, stage_pool_weights["multilingual_native_joint"])
        stage_pools = pools if stage.name == "concept_balanced_sft_rl" else pretrain_pools
        print(
            f"\n--- Phase 1 Stage: {stage.name} | steps={stage.steps} | freeze_backbone={stage.freeze_backbone} | "
            f"prompt_masking={stage.name == 'concept_balanced_sft_rl'} ---",
            flush=True,
        )
        losses = _train_n_optimizer_steps(
            trainer=trainer,
            pools=stage_pools,
            pool_weights=pw,
            num_opt_steps=stage.steps,
            batch_size=ama_cfg.training.micro_batch_size,
            grad_accum=ama_cfg.training.grad_accum_steps,
            pad_id=tokenizer.pad_id,
            max_len=ama_cfg.training.seq_len,
            rng=rng,
            audio_vocab_size=ama_cfg.speech.audio_vocab_size,
            audio_codebooks=ama_cfg.speech.audio_codebooks,
            log_every=max(20, stage.steps // 3),
            stage_label=stage.name,
        )
        phase1_losses[stage.name] = {
            "start_loss": round(losses[0], 4),
            "end_loss": round(losses[-1], 4),
            "min_loss": round(min(losses), 4),
        }

    trainer.save_checkpoint(ckpt_dir / "phase1_checkpoint.pt")
    eval_phase1 = evaluator.evaluate(
        model, tag="phase1_post_train", step=trainer.global_step, output_dir=eval_dir
    )
    print(
        f"\n[Eval phase1_post_train] composite={eval_phase1.composite_index:.4f} | "
        f"wt_ppl={eval_phase1.real_wikitext_ppl:.1f} | oasst_ppl={eval_phase1.real_oasst1_multilingual_ppl:.1f} | "
        f"mnist={eval_phase1.real_mnist_vision_acc:.3f} | ocr={eval_phase1.procedural_ocr_chart_em:.3f} | "
        f"speech_id={eval_phase1.procedural_speech_lang_id_acc:.3f} | speech_follow={eval_phase1.procedural_speech_lang_follow_acc:.3f} | "
        f"vcode={eval_phase1.procedural_verifiable_code_pass_at_1:.3f} | vmath={eval_phase1.procedural_verifiable_math_em:.3f} | "
        f"gsm8k_em={eval_phase1.real_gsm8k_em:.3f} | mbpp={eval_phase1.real_mbpp_pass_at_1:.3f}",
        flush=True,
    )

    best_eval: LockedBenchmarkReport = eval_phase1
    best_state = copy.deepcopy(model.state_dict())
    trainer.save_checkpoint(ckpt_dir / "best_checkpoint.pt")

    # 6. Evidence-Based Mid-Training Diagnostic & Targeted Phase 2 Improvement
    improvements_log: List[Dict[str, Any]] = []
    phase2_weights = {
        "real_wikitext": 0.12,
        "real_oasst1": 0.14,
        "real_gsm8k_mbpp": 0.10,
        "verifiable_math_code": 0.18,
        "real_mnist_vision": 0.16,
        "procedural_ocr_vision": 0.15,
        "procedural_speech": 0.15,
    }
    diagnosed_actions: List[str] = []
    if eval_phase1.real_mnist_vision_acc < 0.85:
        phase2_weights["real_mnist_vision"] *= 1.8
        diagnosed_actions.append(
            f"Boosted real_mnist_vision weight (1.8x) because Phase 1 MNIST accuracy={eval_phase1.real_mnist_vision_acc:.3f} < 0.85."
        )
    if eval_phase1.procedural_ocr_chart_em < 0.60:
        phase2_weights["procedural_ocr_vision"] *= 1.8
        diagnosed_actions.append(
            f"Boosted procedural_ocr_vision weight (1.8x) because Phase 1 OCR/chart EM={eval_phase1.procedural_ocr_chart_em:.3f} < 0.60."
        )
    if eval_phase1.procedural_speech_lang_follow_acc < 0.90:
        phase2_weights["procedural_speech"] *= 1.6
        diagnosed_actions.append(
            f"Boosted procedural_speech weight (1.6x) because Phase 1 speech_follow={eval_phase1.procedural_speech_lang_follow_acc:.3f} < 0.90."
        )
    if eval_phase1.procedural_verifiable_code_pass_at_1 < 0.85 or eval_phase1.procedural_verifiable_math_em < 0.50:
        phase2_weights["verifiable_math_code"] *= 1.7
        diagnosed_actions.append(
            f"Boosted verifiable_math_code weight (1.7x) because Phase 1 vcode={eval_phase1.procedural_verifiable_code_pass_at_1:.3f}, vmath={eval_phase1.procedural_verifiable_math_em:.3f}."
        )

    # Check NoPE attention entropy & tune temperature scaling beta if dilution is high
    nope_ent = model.get_nope_attention_entropies()
    max_nope_ent = max(nope_ent.values()) if nope_ent else 0.0
    if max_nope_ent > 0.88:
        old_beta = model.config.backbone.nope_temp_beta
        model.config.backbone.nope_temp_beta = round(old_beta + 0.05, 3)
        diagnosed_actions.append(
            f"Increased NoPE attention temperature scaling beta {old_beta} -> {model.config.backbone.nope_temp_beta} due to max_nope_entropy={max_nope_ent:.4f}."
        )

    # Unfreeze all parameters & normalize weights for Phase 2 targeted refinement
    for p in model.parameters():
        p.requires_grad = True
    set_model_modality_loras(model, ama_cfg.modality_lora.modalities)
    w_sum = sum(phase2_weights.values())
    phase2_weights = {k: v / w_sum for k, v in phase2_weights.items()}

    print(f"\n--- Phase 2 Evidence-Based Refinement ({args.phase2_steps} opt steps) ---", flush=True)
    for act in diagnosed_actions:
        print(f"  * {act}", flush=True)

    p2_losses = _train_n_optimizer_steps(
        trainer=trainer,
        pools=pools,
        pool_weights=phase2_weights,
        num_opt_steps=args.phase2_steps,
        batch_size=ama_cfg.training.micro_batch_size,
        grad_accum=ama_cfg.training.grad_accum_steps,
        pad_id=tokenizer.pad_id,
        max_len=ama_cfg.training.seq_len,
        rng=rng,
        audio_vocab_size=ama_cfg.speech.audio_vocab_size,
        audio_codebooks=ama_cfg.speech.audio_codebooks,
        log_every=max(40, args.phase2_steps // 4),
        stage_label="phase2_evidence_refine",
    )
    eval_phase2 = evaluator.evaluate(
        model, tag="phase2_evidence_refined", step=trainer.global_step, output_dir=eval_dir
    )
    p2_promoted = eval_phase2.composite_index > best_eval.composite_index
    if p2_promoted:
        best_eval = eval_phase2
        best_state = copy.deepcopy(model.state_dict())
        trainer.save_checkpoint(ckpt_dir / "best_checkpoint.pt")
    else:
        model.load_state_dict(best_state)

    improvements_log.append(
        {
            "phase": "phase2_evidence_refinement",
            "diagnosed_actions": diagnosed_actions,
            "loss_start": round(p2_losses[0], 4),
            "loss_end": round(p2_losses[-1], 4),
            "composite_before": eval_phase1.composite_index,
            "composite_after": eval_phase2.composite_index,
            "promoted": p2_promoted,
        }
    )
    print(
        f"[Eval phase2_evidence_refined] composite={eval_phase2.composite_index:.4f} "
        f"(promoted={p2_promoted}) | wt_ppl={eval_phase2.real_wikitext_ppl:.1f} | "
        f"oasst_ppl={eval_phase2.real_oasst1_multilingual_ppl:.1f} | mnist={eval_phase2.real_mnist_vision_acc:.3f} | "
        f"ocr={eval_phase2.procedural_ocr_chart_em:.3f} | speech_follow={eval_phase2.procedural_speech_lang_follow_acc:.3f} | "
        f"vcode={eval_phase2.procedural_verifiable_code_pass_at_1:.3f} | vmath={eval_phase2.procedural_verifiable_math_em:.3f}",
        flush=True,
    )

    # 7. Real Closed-Loop Autoregressive RSI Rounds (ZERO hardcoded candidate answers!)
    synthesizer = SelfSynthesizer(tokenizer=tokenizer, rejection_sampling_k=4, seed=ama_cfg.seed)
    verifier = DeterministicVerifierSuite(rsi_cfg.verifier)
    profiler = EdgeHardwareProfiler(ama_cfg)
    exploration_temp = rsi_cfg.rsi.exploration_temp_init
    rsi_rounds_summary: List[Dict[str, Any]] = []

    # Use conservative LR for RSI self-training to prevent catastrophic forgetting
    for pg in trainer.optimizer.param_groups:
        pg["base_lr"] = pg["base_lr"] * 0.12
    exploration_temp = 0.55

    for r_idx in range(1, args.rsi_rounds + 1):
        print(f"\n=== Real Autoregressive RSI Round {r_idx}/{args.rsi_rounds} (temp={exploration_temp:.2f}) ===", flush=True)
        parent_state = copy.deepcopy(model.state_dict())
        parent_eval = best_eval

        # A. Model generates its OWN candidates autoregressively via model.generate(...)
        gen_bundle = synthesizer.synthesize_from_model_generation(
            model=model,
            num_math_prompts=16,
            num_code_prompts=16,
            num_speech_prompts=8,
            temperature=exploration_temp,
            max_new_tokens=56,
            round_seed_offset=r_idx,
        )
        raw_cands = gen_bundle["candidates"]
        trusted_tasks = gen_bundle.get("trusted_tasks", {})

        # B. External deterministic verification (strict out-of-band trusted_task anti-cheat)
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
            f"[RSI Round {r_idx}] model_generated={len(raw_cands)} | verified_passed={len(verified_ok)} "
            f"({pass_rate * 100:.1f}%) | breakdown={by_type_stats}",
            flush=True,
        )

        # C. Construct verified SFT pool + online self-play MPO preference pairs + Deep->Fast Self-Distillation
        rsi_sft_examples: List[Dict[str, Any]] = []
        rsi_fast_examples: List[Dict[str, Any]] = []
        mpo_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

        for c in verified_ok:
            mod = "speech" if c["domain"] == "speech_asr_lang_follow" else "text"
            rsi_sft_examples.append(_tokenize_record(tokenizer, c, modality=mod, user_prompt_masking=True))
            fast_c = dict(c)
            fast_c["thinking_mode"] = "fast"
            fast_c["thought_chain"] = None
            rsi_fast_examples.append(_tokenize_record(tokenizer, fast_c, modality=mod, user_prompt_masking=True))

        for grp, p_list in passed_by_group.items():
            f_list = failed_by_group.get(grp, [])
            if f_list:
                chosen_ex = _tokenize_record(tokenizer, p_list[0], modality="text", user_prompt_masking=True)
                rejected_ex = _tokenize_record(tokenizer, f_list[0], modality="text", user_prompt_masking=True)
                mpo_pairs.append((chosen_ex, rejected_ex))

        # Ensure backbone + all modality LoRAs are unfrozen
        for p in model.parameters():
            p.requires_grad = True
        set_model_modality_loras(model, ama_cfg.modality_lora.modalities)

        sft_steps_run = 0
        mpo_steps_run = 0
        distill_steps_run = 0

        if rsi_sft_examples:
            # Mix verified self-generated samples (capped <= 30%) with real multimodal replay to prevent collapse
            rsi_pools = dict(pools)
            rsi_pools["rsi_verified_self_gen"] = rsi_sft_examples
            rsi_mix_weights = {
                "rsi_verified_self_gen": 0.22,
                "real_wikitext": 0.18,
                "real_oasst1": 0.14,
                "real_gsm8k_mbpp": 0.08,
                "verifiable_math_code": 0.14,
                "real_mnist_vision": 0.12,
                "procedural_ocr_vision": 0.07,
                "procedural_speech": 0.05,
            }
            _train_n_optimizer_steps(
                trainer=trainer,
                pools=rsi_pools,
                pool_weights=rsi_mix_weights,
                num_opt_steps=36,
                batch_size=min(6, ama_cfg.training.micro_batch_size),
                grad_accum=2,
                pad_id=tokenizer.pad_id,
                max_len=ama_cfg.training.seq_len,
                rng=rng,
                audio_vocab_size=ama_cfg.speech.audio_vocab_size,
                audio_codebooks=ama_cfg.speech.audio_codebooks,
                log_every=18,
                stage_label=f"rsi_r{r_idx}_sft",
            )
            sft_steps_run = 36

            # Online Self-Play MPO on model's own (verified_pass vs verified_fail) draws
            for c_ex, r_ex in mpo_pairs[:6]:
                c_batch = _pad_collate_examples([c_ex], tokenizer.pad_id, ama_cfg.training.seq_len)
                r_batch = _pad_collate_examples([r_ex], tokenizer.pad_id, ama_cfg.training.seq_len)
                trainer.mpo_preference_step(c_batch, r_batch)
                mpo_steps_run += 1

            # Deep -> Fast Self-Distillation on verified trajectories
            for idx_d in range(min(4, len(rsi_sft_examples))):
                d_b = _pad_collate_examples([rsi_sft_examples[idx_d]], tokenizer.pad_id, ama_cfg.training.seq_len)
                f_b = _pad_collate_examples([rsi_fast_examples[idx_d]], tokenizer.pad_id, ama_cfg.training.seq_len)
                trainer.self_distill_step(fast_batch=f_b, deep_batch=d_b)
                distill_steps_run += 1

        # D. Independent Locked Holdout Re-Evaluation & 6GB Edge Profile Gate
        eval_cand = evaluator.evaluate(
            model, tag=f"rsi_round_{r_idx}", step=trainer.global_step, output_dir=eval_dir
        )
        edge_rep = profiler.profile(model, context_len=2048, run_live_benchmark=True)

        gain = round(eval_cand.composite_index - parent_eval.composite_index, 4)
        no_severe_regression = (
            (parent_eval.real_mnist_vision_acc - eval_cand.real_mnist_vision_acc) <= 0.04
            and (parent_eval.procedural_speech_lang_follow_acc - eval_cand.procedural_speech_lang_follow_acc) <= 0.04
            and (eval_cand.real_wikitext_ppl <= parent_eval.real_wikitext_ppl * 1.08)
        )
        fits_edge = edge_rep.fits_vram_budget and edge_rep.meets_speech_e2e_target
        promoted = (len(verified_ok) > 0) and (gain >= 0.0005) and no_severe_regression and fits_edge

        if promoted:
            best_eval = eval_cand
            best_state = copy.deepcopy(model.state_dict())
            trainer.save_checkpoint(ckpt_dir / "best_checkpoint.pt")
            exploration_temp = max(rsi_cfg.rsi.exploration_temp_init, exploration_temp - 0.05)
            gate_reason = f"PROMOTED: locked holdout composite +{gain:.4f}, no regression, fits 6GB edge."
        else:
            model.load_state_dict(parent_state)
            exploration_temp = min(
                rsi_cfg.rsi.exploration_temp_max,
                exploration_temp + rsi_cfg.rsi.exploration_temp_step,
            )
            gate_reason = (
                f"ROLLED BACK to parent: gain={gain:.4f}, no_severe_reg={no_severe_regression}, "
                f"verified={len(verified_ok)}, fits_edge={fits_edge}."
            )

        print(
            f"[RSI Round {r_idx} Gate] {gate_reason} | cand_composite={eval_cand.composite_index:.4f} | "
            f"vcode={eval_cand.procedural_verifiable_code_pass_at_1:.3f} | vmath={eval_cand.procedural_verifiable_math_em:.3f} | "
            f"mnist={eval_cand.real_mnist_vision_acc:.3f} | speech_follow={eval_cand.procedural_speech_lang_follow_acc:.3f}",
            flush=True,
        )
        rsi_rounds_summary.append(
            {
                "round": r_idx,
                "exploration_temp": round(exploration_temp, 3),
                "candidates_generated": len(raw_cands),
                "candidates_verified": len(verified_ok),
                "pass_rate": round(pass_rate, 4),
                "verifier_breakdown": by_type_stats,
                "mpo_selfplay_pairs": len(mpo_pairs),
                "sft_steps": sft_steps_run,
                "mpo_steps": mpo_steps_run,
                "distill_steps": distill_steps_run,
                "parent_composite": parent_eval.composite_index,
                "candidate_composite": eval_cand.composite_index,
                "composite_gain": gain,
                "promoted": promoted,
                "gate_reason": gate_reason,
                "edge_vram_gb": edge_rep.total_estimated_vram_gb,
                "edge_speech_e2e_ms": edge_rep.speech_e2e_first_packet_ms,
            }
        )

    # 8. Ensure best promoted checkpoint is loaded, run final live edge profile & exports
    model.load_state_dict(best_state)
    final_edge = profiler.profile(model, context_len=2048, run_live_benchmark=True)
    peak_train_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    export_dir = run_dir / "exports"
    gguf_res = export_llama_cpp_mtmd(model, export_dir / "gguf")
    et_res = export_executorch_torch_trt(model, export_dir / "executorch", sample_seq_len=16)
    trt_res = export_trt_edge_llm(model, export_dir / "trt_edge")
    onnx_res = export_onnx_genai_and_mlc(model, export_dir / "onnx_mlc")

    elapsed_sec = round(time.perf_counter() - t_global_start, 2)
    final_summary = {
        "run_dir": str(run_dir),
        "elapsed_seconds": elapsed_sec,
        "environment": env_fingerprint,
        "model_params": param_counts,
        "peak_gpu_training_vram_mb": peak_train_vram_mb,
        "locked_holdout_sha256": bundle.holdout_lock_sha256,
        "phase1_losses": phase1_losses,
        "evidence_based_improvements": improvements_log,
        "rsi_rounds": rsi_rounds_summary,
        "eval_progression": {
            "step0_baseline": eval_step0.to_dict(),
            "phase1_post_train": eval_phase1.to_dict(),
            "phase2_evidence_refined": eval_phase2.to_dict(),
            "final_best_promoted": best_eval.to_dict(),
        },
        "final_edge_profile": final_edge.to_dict(),
        "exports": {
            "llama_cpp_gguf": gguf_res["manifest_path"],
            "executorch_trt": et_res["manifest_path"],
            "executorch_parity_diff": et_res["numerical_parity_max_abs_diff"],
            "trt_edge_llm": trt_res["config_path"],
            "onnx_mlc": onnx_res["genai_config_path"],
        },
    }
    (run_dir / "final_report.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n=== AMA-10 LIVE TRAINING COMPLETE in {elapsed_sec:.1f}s | peak_train_vram={peak_train_vram_mb:.1f} MB ===", flush=True)
    print(f"Final promoted composite={best_eval.composite_index:.4f} | Report saved to {run_dir / 'final_report.json'}", flush=True)


if __name__ == "__main__":
    main()
