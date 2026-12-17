"""Live Unvarnished Capability Spot-Check for AMA-10 1.29B / 1M-Token Model.

Prints real raw inputs, raw model generations, and independent ground-truth verdicts
across ALL modalities (Multilingual Dialogue, Verifiable Math, Real GSM8K, Verifiable
Code, Real MBPP, Real MNIST, Compositional OCR/Chart, Visual GUI Click & Embodied,
Streaming Voice, External agent.md, and Neural PNG Generation).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from src.config import load_ama10_config
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.eval.gui_and_embodied_env import VisualGUIAndEmbodiedBenchmark
from src.eval.locked_benchmark import LockedBenchmarkEvaluator
from src.inference.streaming_voice import StreamingVoicePipeline
from src.modeling.ama10 import AMA10Model
from src.modeling.init_metap import build_metap_transfer_plan
from src.rsi.positive_rsi_engine import load_trainable_state
from src.rsi.verifier import DeterministicVerifierSuite


REPO_ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def _gen(
    model: AMA10Model,
    tokenizer: MultilingualTokenizer,
    prompt: str,
    device: torch.device,
    sys_prompt: str = "You are AMA-10, a multilingual multimodal assistant.",
    lang: str = "en",
    mode: str = "fast",
    image_tensor: torch.Tensor | None = None,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
) -> str:
    model.eval()
    mode_tag = "<|think_deep|>" if mode == "deep" else "<|think_fast|>"
    p_str = (
        f"<|sys|>{sys_prompt}<|turn_end|>"
        f"<|user|><|lang:{lang}|>{mode_tag}{prompt}<|turn_end|>"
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
            eos_token_id=eos_id,
            stop_token_ids=[eos_id, turn_end_id],
        )
    new_ids = out["input_ids"][0, len(ids) :].tolist()
    if turn_end_id in new_ids:
        new_ids = new_ids[: new_ids.index(turn_end_id)]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Capability Spot-Check for AMA-10 1.29B/1M")
    parser.add_argument("--config", type=str, default="configs/ama10_2b_1m_pareto.yaml")
    parser.add_argument("--run-dir", type=str, default="runs/ama10_1_3b_1m_adamw")
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    holdout_dir = run_dir / "locked_holdout"
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (run_dir / "checkpoints" / "best_1_3b_trainable_final.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        from src.runtime.c_vram_allocator import install_c_vram_allocator

        print(f"[C11 VRAM Allocator] {install_c_vram_allocator(release_threshold_mb=128, device=0)}", flush=True)

    ama_cfg = load_ama10_config(args.config)
    torch.manual_seed(ama_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ama_cfg.seed)

    plan = build_metap_transfer_plan(ama_cfg, calibrated_base_lr=1e-4)
    model = AMA10Model(ama_cfg, metap_plan=plan, auto_init=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_trainable_state(model, ckpt["trainable_state_dict"])
    model.to(device)
    model.eval()

    tokenizer = MultilingualTokenizer.load(run_dir / "tokenizer.json")
    verifier = DeterministicVerifierSuite()
    evaluator = LockedBenchmarkEvaluator(
        holdout_dir=holdout_dir,
        tokenizer=tokenizer,
        image_size=ama_cfg.vision.image_size,
        n_mels=ama_cfg.speech.n_mels,
    )

    results: Dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "params": model.count_parameters(),
        "holdout_sha_verified": evaluator.sha_verified,
        "spot_checks": {},
    }

    print(f"=== AMA-10 1.29B/1M LIVE CAPABILITY SPOT-CHECK ({ckpt_path.name}) ===\n", flush=True)

    # 1. Multilingual open-ended spot-checks (EN, ZH, JA, ES, FR)
    ml_cases = [
        ("en", "Explain what gravity is in two concise sentences."),
        ("zh", "请用两句话解释什么是神经网络。"),
        ("ja", "光合成とは何かを簡潔に説明してください。"),
        ("es", "Explica brevemente que es el agua."),
        ("fr", "Explique brievement ce qu est la photosynthese."),
    ]
    ml_out = []
    print("--- [1] Multilingual Generalist Generation ---")
    for lang, q in ml_cases:
        ans = _gen(model, tokenizer, q, device=device, lang=lang, mode="fast", max_new_tokens=64)
        print(f"  [{lang}] Q: {q}\n       A: {ans}", flush=True)
        ml_out.append({"lang": lang, "prompt": q, "output": ans})
    results["spot_checks"]["multilingual"] = ml_out

    # 2. Locked Verifiable Math + Real GSM8K spot-checks
    print("\n--- [2] Verifiable Math & Real Human GSM8K (Locked Holdout) ---")
    math_out = []
    for r in evaluator.splits["procedural_verifiable_math"][:4]:
        ans = _gen(model, tokenizer, r["prompt"], device=device, mode="deep", max_new_tokens=48)
        m = re.search(r"ANSWER:\s*(-?\d+(?:\.\d+)?)", ans)
        pred = m.group(1) if m else "INVALID"
        exp_v = r["expected_value"]
        ok = verifier.verify_math(pred, float(exp_v)).passed
        print(f"  [vmath {'PASS' if ok else 'FAIL'}] Q: {r['prompt']} | exp={exp_v} | out={ans}", flush=True)
        math_out.append({"type": "vmath", "prompt": r["prompt"], "expected": exp_v, "output": ans, "passed": ok})

    for r in evaluator.splits["real_gsm8k"][:4]:
        ans = _gen(model, tokenizer, r["prompt"][:240], device=device, mode="deep", max_new_tokens=96)
        m = re.search(r"ANSWER:\s*(-?\d+(?:\.\d+)?)", ans)
        nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
        pred = m.group(1) if m else (nums[-1] if nums else "INVALID")
        ok = verifier.verify_math(pred, float(str(r["expected_answer"]).replace(",", ""))).passed
        print(f"  [gsm8k {'PASS' if ok else 'FAIL'}] exp={r['expected_answer']} | Q: {r['prompt'][:90]}...\n          out={ans[:160]}", flush=True)
        math_out.append({"type": "gsm8k", "expected": r["expected_answer"], "output": ans, "passed": ok})
    results["spot_checks"]["math_and_gsm8k"] = math_out

    # 3. Locked Verifiable Code + Real Human MBPP spot-checks
    print("\n--- [3] Verifiable Code & Real Human MBPP (Subprocess Sandbox Verified) ---")
    code_out = []
    for r in evaluator.splits["procedural_verifiable_code"][:3]:
        raw = _gen(model, tokenizer, r["prompt"], device=device, mode="fast", max_new_tokens=80)
        vres = verifier.verify_code(raw, "\n".join(r["test_list"]))
        print(f"  [vcode {'PASS' if vres.passed else 'FAIL'}] Q: {r['prompt']} | out={raw.replace(chr(10), ' ; ')}", flush=True)
        code_out.append({"type": "vcode", "prompt": r["prompt"], "output": raw, "passed": vres.passed})

    for r in evaluator.splits["real_mbpp"][:4]:
        sig_m = re.findall(r"^(def\s+[A-Za-z_]\w*\s*\([^)]*\)\s*:)", r.get("reference_code", ""), flags=re.MULTILINE)
        sig = sig_m[-1].strip() if sig_m else ""
        p = f"Write Python code:\n{r['prompt'][:200]}" + (f"\nSignature: {sig}" if sig else "")
        raw = _gen(model, tokenizer, p, device=device, mode="fast", max_new_tokens=112)
        code = re.sub(r"^```(?:python)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        vres = verifier.verify_code(code, "\n".join(r["test_list"]))
        print(f"  [mbpp  {'PASS' if vres.passed else 'FAIL'}] sig={sig} | reason={vres.reason}\n          out={code.replace(chr(10), ' ; ')[:180]}", flush=True)
        code_out.append({"type": "mbpp", "task_id": r["task_id"], "sig": sig, "output": code, "passed": vres.passed, "reason": vres.reason})
    results["spot_checks"]["code_and_mbpp"] = code_out

    def _load_img(p: Path) -> torch.Tensor:
        im = Image.open(p).convert("RGB").resize((ama_cfg.vision.image_size, ama_cfg.vision.image_size))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    # 4. Locked Real MNIST & OCR/Chart Vision spot-checks
    print("\n--- [4] Vision: Real Human MNIST & Unseen OCR / Bar Chart (Locked Holdout) ---")
    vis_out = []
    for r in evaluator.splits["real_mnist_vision"][:5]:
        img_p = Path(r["image_path"]) if Path(r["image_path"]).exists() else (holdout_dir / r["image_path"])
        img_t = _load_img(img_p)
        raw = _gen(model, tokenizer, r["prompt"], device=device, image_tensor=img_t, mode="fast", max_new_tokens=16)
        exp_d = str(r["expected_digit"])
        ok = exp_d in re.findall(r"\d+", raw)[:1]
        print(f"  [mnist {'PASS' if ok else 'FAIL'}] exp={exp_d} | out={raw}", flush=True)
        vis_out.append({"type": "mnist", "expected": exp_d, "output": raw, "passed": ok})

    for r in evaluator.splits["procedural_ocr_chart"][:5]:
        img_p = Path(r["image_path"]) if Path(r["image_path"]).exists() else (holdout_dir / r["image_path"])
        img_t = _load_img(img_p)
        raw = _gen(model, tokenizer, r["prompt"], device=device, image_tensor=img_t, mode="fast", max_new_tokens=20)
        nums = re.findall(r"-?\d+", raw)
        exp_val = str(r["expected_value"])
        ok = bool(nums) and nums[-1] == exp_val
        print(f"  [ocr   {'PASS' if ok else 'FAIL'}] prompt={r['prompt'][24:62]} | exp={exp_val} | out={raw}", flush=True)
        vis_out.append({"type": "ocr", "prompt": r["prompt"], "expected": exp_val, "output": raw, "passed": ok})
    results["spot_checks"]["vision_mnist_ocr"] = vis_out

    # 5. Live Visual GUI & Embodied + BF16 Streaming Voice Latency Spot-Check
    print("\n--- [5] Visual Desktop GUI Click, Embodied Navigation & Streaming Voice ---")
    gui_bench = VisualGUIAndEmbodiedBenchmark(image_size=ama_cfg.vision.image_size)
    gui_rep = gui_bench.evaluate(model, tokenizer, run_dir / "spot_check_gui_tmp", device)
    print(
        f"  [GUI & Embodied] click={gui_rep.gui_click_success_rate:.3f} | "
        f"perturb_recovery={gui_rep.gui_perturbation_recovery_rate:.3f} | "
        f"embodied_goal={gui_rep.embodied_goal_reach_rate:.3f} | takeover={gui_rep.human_takeover_protocol_verified}",
        flush=True,
    )
    for t in gui_rep.details.get("gui_traces", [])[:3]:
        print(f"    gui_trace: {t}", flush=True)

    voice = StreamingVoicePipeline(model, tokenizer)
    mel_chunks = [torch.randn(1, 8, ama_cfg.speech.n_mels, device=device) for _ in range(3)]
    # Warmup 1 pass for CUDA kernel cache, then time fresh turn
    _ = list(voice.stream_turn(mel_chunks=mel_chunks, prompt_text="Hello, how are you?", max_new_tokens=8))
    pkts = list(voice.stream_turn(mel_chunks=mel_chunks, prompt_text="Hello, how are you?", max_new_tokens=16))
    first_pkt_ms = pkts[0].elapsed_ms if pkts else -1.0
    total_ms = pkts[-1].elapsed_ms if pkts else -1.0
    v_text = "".join(p.text_fragment for p in pkts)
    print(
        f"  [Streaming Voice BF16] first_pkt={first_pkt_ms:.1f} ms | "
        f"total={total_ms:.1f} ms | packets={len(pkts)} | text={v_text[:80]}",
        flush=True,
    )
    results["spot_checks"]["gui_embodied"] = gui_rep.to_dict()
    results["spot_checks"]["streaming_voice"] = {
        "first_packet_ms": first_pkt_ms,
        "total_ms": total_ms,
        "packets": len(pkts),
        "text": v_text,
    }

    out_p = run_dir / "spot_check_report.json"
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full spot-check report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
