"""CLI runner demonstrating the full AMA-10 workflow from scratch:
MetaP proxy calibration -> from-scratch init -> offline packing & WSD short training ->
multilingual/speech/vision dynamic audit -> RSI closed loop -> 6GB edge profile -> exports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_ama10_config, load_rsi_config
from src.data.document_ingest import markdown_to_samples
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.offline_packing import MultimodalSample, OfflineParallelPacker
from src.data.prompt_masking import build_prompt_masked_example
from src.eval.edge_profiler import EdgeHardwareProfiler
from src.export.executorch_trt import export_executorch_torch_trt
from src.export.gguf_mtmd import export_llama_cpp_mtmd
from src.export.onnx_bitnet import export_bitnet_cpp_litespark, export_onnx_genai_and_mlc
from src.export.trt_edge_llm import export_trt_edge_llm
from src.modeling.ama10 import AMA10Model
from src.modeling.init_metap import MetaPCalibrator
from src.rsi.rsi_controller import RSIController
from src.train.trainer import AMA10Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AMA-10 from-scratch RSI & edge export demo.")
    parser.add_argument("--config", type=str, default="configs/ama10_proxy.yaml")
    parser.add_argument("--rsi-config", type=str, default="configs/rsi_loop.yaml")
    parser.add_argument("--output-dir", type=str, default="outputs/ama10_demo")
    parser.add_argument("--rsi-rounds", type=int, default=1)
    parser.add_argument(
        "--agent-md",
        type=str,
        help="Optional UTF-8 Markdown training document. It is read as training text; no file is created.",
    )
    parser.add_argument(
        "--agent-language",
        type=str,
        default="en",
        help="Tokenizer language tag to associate with --agent-md.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ama_cfg = load_ama10_config(args.config)
    rsi_cfg = load_rsi_config(args.rsi_config)
    agent_document = None
    if args.agent_md:
        agent_path = Path(args.agent_md)
        if not agent_path.is_file():
            parser.error(f"--agent-md file does not exist: {agent_path}")
        if args.agent_language not in ama_cfg.tokenizer.languages:
            parser.error(
                f"--agent-language {args.agent_language!r} is not in configured tokenizer languages"
            )
        agent_document = agent_path.read_text(encoding="utf-8")

    # 1. Train zero-OOV multilingual byte-fallback tokenizer from scratch
    tokenizer = MultilingualTokenizer(
        languages=ama_cfg.tokenizer.languages,
        vocab_size=ama_cfg.tokenizer.vocab_size,
        audio_vocab_size=ama_cfg.tokenizer.audio_vocab_size,
    )
    tokenizer_corpora = {
        "en": ["AMA-10 generalist multimodal reasoning math code speech"] * 5,
        "zh": ["AMA-10 原生多模态大模型 支持多语言语音跟随回答与自我改进"] * 5,
        "ja": ["AMA-10 多言語マルチモーダルモデル 音声応答"] * 5,
        "es": ["AMA-10 modelo multimodal multilingüe con voz en tiempo real"] * 5,
    }
    if agent_document is not None:
        tokenizer_corpora.setdefault(args.agent_language, []).append(agent_document)
    tokenizer.train_from_corpora(
        tokenizer_corpora,
        num_merges=128,
    )
    tokenizer.save(out_dir / "tokenizer.json")

    # 2. MetaP proxy calibration + from-scratch initialization
    calibrator = MetaPCalibrator(ama_cfg, candidate_lrs=(1e-3, 3e-3), probe_steps=2)
    plan = calibrator.calibrate_and_transfer(
        model_factory=lambda c: AMA10Model(c, auto_init=False),
        target_config=ama_cfg,
    )
    model = AMA10Model(ama_cfg, metap_plan=plan, auto_init=True)
    trainer = AMA10Trainer(model, ama_cfg, metap_plan=plan)

    # 3. Offline Parallel Data Packing + progressive short training
    pack_seq_len = min(256, ama_cfg.training.seq_len)
    samples = []
    for i, (u, a, lang) in enumerate(
        [
            ("Compute 14 * 6.", "84", "en"),
            ("用中文简述光合作用。", "植物利用光能将二氧化碳和水转化为有机物。", "zh"),
            ("<|aud_in|>こんにちは。<|aud_out|>", "こんにちは！何かお手伝いできますか？", "ja"),
        ]
    ):
        ex = build_prompt_masked_example(tokenizer, u, a, language=lang, thinking_mode="fast")
        samples.append(
            MultimodalSample(
                sample_id=f"demo_{i}",
                text=u,
                modality="speech" if "<|aud_in|>" in u else "text",
                language=lang,
                input_ids=ex.input_ids,
                loss_mask=ex.loss_mask,
            )
        )
    agent_document_chunks = []
    if args.agent_md:
        agent_document_chunks = markdown_to_samples(
            args.agent_md,
            tokenizer=tokenizer,
            seq_len=pack_seq_len,
            language=args.agent_language,
        )
        samples.extend(agent_document_chunks)
    packer = OfflineParallelPacker(tokenizer, seq_len=pack_seq_len, num_workers=2)
    packed = packer.pack(samples)
    batches = [OfflineParallelPacker.collate_packed([p]) for p in packed]
    for st in ama_cfg.training.stages:
        st.steps = 2
    trainer.run_progressive_stages(batches, max_steps_override=8)

    # 4. Run closed-loop RSI cycle
    rsi_cfg.rsi.samples_per_weak_domain = 4
    rsi_cfg.rsi.micro_sft_steps = 4
    rsi_cfg.rsi.self_distill_steps = 2
    controller = RSIController(model, ama_cfg, rsi_cfg, tokenizer, trainer=trainer)
    records = controller.run_loop(num_rounds=args.rsi_rounds, output_dir=out_dir / "rsi", extra_replay_batches=batches)

    # 5. Edge 6GB hardware profiling & multi-framework export
    edge_report = EdgeHardwareProfiler(ama_cfg).profile(model, run_live_benchmark=True)
    gguf_res = export_llama_cpp_mtmd(model, out_dir / "export/gguf")
    et_res = export_executorch_torch_trt(model, out_dir / "export/executorch", sample_seq_len=16)
    trt_res = export_trt_edge_llm(model, out_dir / "export/trt_edge")
    onnx_res = export_onnx_genai_and_mlc(model, out_dir / "export/onnx_mlc")
    bit_res = export_bitnet_cpp_litespark(model, out_dir / "export/bitnet")

    summary = {
        "model_name": ama_cfg.model_name,
        "params": model.count_parameters(),
        "metap_calibrated_base_lr": plan.calibrated_base_lr,
        "rsi_rounds_completed": len(records),
        "agent_md_training_chunks": len(agent_document_chunks),
        "last_round_promoted": records[-1].decision.promoted if records else None,
        "edge_profile": edge_report.to_dict(),
        "exports": {
            "llama_cpp_gguf": gguf_res["manifest_path"],
            "executorch_trt": et_res["manifest_path"],
            "trt_edge_llm": trt_res["config_path"],
            "onnx_mlc": onnx_res["genai_config_path"],
            "bitnet_litespark": bit_res["manifest_path"],
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
