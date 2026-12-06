"""End-to-End Closed-Loop & Modular Verification Suite for AMA-10.

Covers the complete AMA-10 lifecycle:
1. Config loading & structural invariants (Dense/iRoPE, BitNet 1.58-bit/SubLN/MLA, Micro-MoE, PLE CPU offload)
2. From-scratch random initialization & MetaP proxy calibration -> target scale transfer
3. Multilingual byte-fallback tokenizer (zero OOV across EN/ZH/JA/AR/HI/ES) & Offline Parallel Data Packing
4. Multimodal forward/backward: High-Res ViT + Dynamic Tiling + Pixel Shuffle + DeepStack + Video 3D-Resampler
   + Streaming Conformer Speech-in / Language-Following Audio-out + Mixture-of-LoRAs gradient isolation
5. Progressive WSD training + User-Prompt Masking + MPO + Deep-to-Fast Self-Distillation
6. Dynamic Checkpoint Auditor (JSON/Markdown radar, saturation alerts, interference, NoPE entropy)
   & 6GB Edge Hardware Profiler (RTX 4050 Laptop VRAM/TTFT/Speech E2E latency)
7. Closed-loop RSI cycle: Audit -> Weakness Synthesis -> External Deterministic Verifiers
   (Python code sandbox, math AST, multilingual/speech consistency, visual IoU/OCR)
   -> Dynamic Mixer -> Candidate Adaptation -> No-Regression Promotion Gate & Rollback
8. Quantization (Entropy-aware PTQ, INT4 QAT with modality protection, BitNet 1.58-bit QtD)
9. Training-free Inference Optimization (VPRune VDS->STR->PPR + OCR auto-bypass, TOPS/ProViP,
   SPIN, OOD-VTP, Streaming Voice VAD + barge-in)
10. Multi-Framework Edge Export (llama.cpp libmtmd GGUF v3, ExecuTorch/Torch-TensorRT torch.export,
    NVIDIA TRT Edge-LLM FP8/DART/Speculative, ONNX GenAI/MLC-LLM/bitnet.cpp 2-bit ternary packing)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from src.config import AMA10Config, load_ama10_config, load_rsi_config
from src.data.dynamic_mixer import DynamicCurriculumMixer
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.data.offline_packing import MultimodalSample, OfflineParallelPacker
from src.data.prompt_masking import build_prompt_masked_example, select_thinking_mode
from src.eval.checkpoint_auditor import AuditReport, CheckpointAuditor
from src.eval.edge_profiler import EdgeHardwareProfiler
from src.export.executorch_trt import export_executorch_torch_trt
from src.export.gguf_mtmd import export_llama_cpp_mtmd, verify_gguf_v3_header
from src.export.onnx_bitnet import (
    export_bitnet_cpp_litespark,
    export_onnx_genai_and_mlc,
    pack_ternary_weights_2bit,
    unpack_ternary_weights_2bit,
)
from src.export.trt_edge_llm import export_trt_edge_llm
from src.inference.hallucination_guard import OODVisualTokenPruner, attach_hallucination_guards
from src.inference.streaming_voice import EnergySpectralVAD, StreamingVoicePipeline
from src.inference.vprune import InDecoderVisualPruner, VPRunePreLLM
from src.modeling.ama10 import AMA10Model
from src.modeling.attention import BitLinear, MLAAttention, SubLN
from src.modeling.audio_lora import MixtureOfLoRALinear, MODALITY_TO_ID
from src.modeling.init_metap import MetaPCalibrator, build_metap_transfer_plan
from src.quant.bitnet_distill import (
    BitNetDistiller,
    apply_perception_quantize_then_distill,
    convert_backbone_to_bitnet_student,
)
from src.quant.entropy_ptq import EntropyAwarePTQCalibrator
from src.quant.qat_torchao import export_qat_packed_state, prepare_int4_qat
from src.rsi.rsi_controller import RSIController
from src.rsi.verifier import DeterministicVerifierSuite
from src.train.trainer import AMA10Trainer


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


def _make_tiny_config(
    arch_type: str = "dense",
    attention_mode: str = "irope",
    use_ple: bool = False,
) -> AMA10Config:
    """Fast proxy-scale config for deterministic, rapid CPU/GPU testing."""
    cfg = load_ama10_config(CONFIG_DIR / "ama10_proxy.yaml")
    cfg.tokenizer.vocab_size = 512
    cfg.tokenizer.audio_vocab_size = 64
    cfg.backbone.arch_type = arch_type
    cfg.backbone.attention_mode = attention_mode
    cfg.backbone.hidden_size = 96
    cfg.backbone.intermediate_size = 192
    cfg.backbone.num_hidden_layers = 4
    cfg.backbone.num_attention_heads = 4
    cfg.backbone.num_key_value_heads = 2
    cfg.backbone.head_dim = 24
    cfg.backbone.irope_global_every = 2
    cfg.backbone.mla_kv_lora_rank = 32
    cfg.backbone.mla_q_lora_rank = 48
    cfg.backbone.mla_qk_rope_head_dim = 12
    cfg.backbone.mla_qk_nope_head_dim = 12
    cfg.backbone.mla_v_head_dim = 24
    cfg.backbone.use_ple = use_ple
    cfg.backbone.ple_dim = 16
    cfg.backbone.ple_offload_to_cpu = True
    cfg.backbone.kv_share_start_layer = 3
    if arch_type == "bitnet":
        cfg.backbone.norm_type = "subln"
        cfg.backbone.use_bias = False
    cfg.vision.image_size = 56
    cfg.vision.patch_size = 14
    cfg.vision.vision_hidden_size = 64
    cfg.vision.vision_num_layers = 2
    cfg.vision.vision_num_heads = 4
    cfg.vision.max_tiles = 2
    cfg.vision.deepstack_encoder_layers = [0, 1]
    cfg.vision.deepstack_decoder_layers = [0, 1]
    cfg.vision.video_pyramid_channels = [16, 32]
    cfg.vision.video_resampler_num_queries = 6
    cfg.speech.encoder_dim = 64
    cfg.speech.encoder_layers = 2
    cfg.speech.encoder_heads = 4
    cfg.speech.conformer_conv_kernel = 5
    cfg.speech.n_mels = 40
    cfg.speech.audio_vocab_size = 64
    cfg.speech.audio_codebooks = 2
    cfg.speech.vocoder_hidden_dim = 32
    cfg.training.seq_len = 128
    cfg.training.max_steps = 20
    cfg.training.warmup_steps = 4
    cfg.training.decay_steps = 4
    return cfg


def _build_trained_tokenizer(vocab_size: int = 512) -> MultilingualTokenizer:
    tok = MultilingualTokenizer(
        languages=["en", "zh", "ja", "es", "fr", "ar", "hi", "de"],
        vocab_size=vocab_size,
        audio_vocab_size=64,
    )
    tok.train_from_corpora(
        {
            "en": ["Hello world multimodal reasoning code math 12345"] * 4,
            "zh": ["你好世界 多模态大模型 支持中文语音与文档理解"] * 4,
            "ja": ["こんにちは 多言語モデル 音声対話"] * 4,
            "es": ["Hola mundo inteligencia multimodal"] * 4,
            "ar": ["مرحبا بالعالم نموذج متعدد الوسائط"] * 4,
            "hi": ["नमस्ते दुनिया बहुभाषी मॉडल"] * 4,
        },
        num_merges=64,
    )
    return tok


def test_yaml_configs_and_bitnet_invariants():
    proxy = load_ama10_config(CONFIG_DIR / "ama10_proxy.yaml")
    dense = load_ama10_config(CONFIG_DIR / "ama10_dense.yaml")
    bitnet = load_ama10_config(CONFIG_DIR / "ama10_bitnet.yaml")
    rsi = load_rsi_config(CONFIG_DIR / "rsi_loop.yaml")

    assert proxy.from_scratch and dense.from_scratch and bitnet.from_scratch
    assert bitnet.backbone.arch_type == "bitnet"
    assert bitnet.backbone.norm_type == "subln"
    assert bitnet.backbone.use_bias is False
    assert dense.backbone.use_ple and dense.backbone.ple_offload_to_cpu
    assert rsi.promotion_gate.max_vram_gb == 6.0

    # Verify analytical 6GB VRAM profiling on full-scale dense & bitnet configs
    dense_prof = EdgeHardwareProfiler(dense).profile(model=None, context_len=4096)
    bitnet_prof = EdgeHardwareProfiler(bitnet).profile(model=None, context_len=4096)
    assert dense_prof.ple_host_ram_mb > 0.0
    assert dense_prof.total_estimated_vram_gb < 6.0
    assert bitnet_prof.total_estimated_vram_gb < 6.0


def test_multilingual_tokenizer_zero_oov_and_offline_packing(tmp_path: Path):
    tok = _build_trained_tokenizer(vocab_size=512)
    samples_text = [
        "<|lang:en|><|think_deep|>Solve 17*23",
        "<|lang:zh|><|aud_in|>你好，请解释量子纠缠！",
        "<|lang:ja|>日本の首都は東京です。",
        "<|lang:ar|>مرحبا بالعالم 2026",
        "<|lang:hi|>नमस्ते भारत 🚀",
    ]
    for s in samples_text:
        ids = tok.encode(s, add_bos=True, add_eos=True)
        decoded = tok.decode(ids, skip_special_tokens=False)
        assert s in decoded

    save_p = tok.save(tmp_path / "tokenizer.json")
    reloaded = MultilingualTokenizer.load(save_p)
    assert reloaded.encode(samples_text[1]) == tok.encode(samples_text[1])

    # Offline parallel data packing
    mm_samples = [
        MultimodalSample(sample_id=f"s{i}", text=t, modality="text" if i % 2 == 0 else "speech")
        for i, t in enumerate(samples_text * 3)
    ]
    packer = OfflineParallelPacker(tok, seq_len=128, num_workers=2)
    packed = packer.pack(mm_samples)
    assert len(packed) >= 1
    assert packed[0].input_ids.shape == (128,)
    assert packed[0].fill_ratio > 0.6
    # Verify distinct doc_ids within packed sequence
    assert int(packed[0].doc_ids.max().item()) >= 2

    shard_path = OfflineParallelPacker.save_shard(packed, tmp_path / "shard0.pt")
    loaded = OfflineParallelPacker.load_shard(shard_path)
    assert torch.equal(loaded[0].input_ids, packed[0].input_ids)


def test_architectures_irope_mla_bitnet_moe_ple_and_lora_isolation():
    # 1. Dense + iRoPE + PLE CPU offload + Vision + Video + Speech
    cfg_irope = _make_tiny_config(arch_type="dense", attention_mode="irope", use_ple=True)
    model = AMA10Model(cfg_irope)
    assert model.ple is not None and model.ple.table.weight.device.type == "cpu"

    ids = torch.randint(0, 512, (2, 16))
    imgs = torch.randn(2, 3, 70, 90)  # arbitrary aspect ratio
    vid = torch.randn(2, 4, 3, 56, 56)
    mel = torch.randn(2, 32, 40)
    lang_ids = torch.tensor([0, 1], dtype=torch.long)
    aud_targets = torch.randint(0, 64, (2, 16, 2))

    out = model(
        input_ids=ids,
        images=imgs,
        video_frames=vid,
        speech_mel=mel,
        labels=ids,
        audio_target_tokens=aud_targets,
        target_lang_ids=lang_ids,
        use_cache=True,
    )
    assert torch.isfinite(out["loss"])
    assert out["audio_logits"].shape == (2, 16, 2, 64)
    assert out["response_lang_ids"].tolist() == [0, 1]
    out["loss"].backward()

    # Verify Mixture-of-LoRAs gradient isolation: speech-only batch must NOT accumulate vision LoRA grads
    model.zero_grad(set_to_none=True)
    sp_mod_ids = torch.full((1, 8), MODALITY_TO_ID["speech"], dtype=torch.long)
    out_sp = model(input_ids=ids[:1, :8], modality_ids=sp_mod_ids, labels=ids[:1, :8])
    out_sp["loss"].backward()
    for mod in model.modules():
        if isinstance(mod, MixtureOfLoRALinear) and "vision" in mod.adapters:
            g = mod.adapters["vision"].lora_a.weight.grad
            assert g is None or float(g.abs().sum().item()) == 0.0

    # 2. Native 1.58-bit BitNet + MLA + SubLN + Calibrated KNorm
    cfg_bit = _make_tiny_config(arch_type="bitnet", attention_mode="mla", use_ple=False)
    bit_model = AMA10Model(cfg_bit)
    assert any(isinstance(m, BitLinear) for m in bit_model.modules())
    assert any(isinstance(m, SubLN) for m in bit_model.modules())
    assert isinstance(bit_model.layers[0].self_attn, MLAAttention)
    bit_out = bit_model(input_ids=ids, labels=ids)
    assert torch.isfinite(bit_out["loss"])
    bit_out["loss"].backward()

    # 3. Micro-MoE backbone
    cfg_moe = _make_tiny_config(arch_type="micro_moe", attention_mode="irope")
    moe_model = AMA10Model(cfg_moe)
    moe_out = moe_model(input_ids=ids, labels=ids)
    assert float(moe_out["aux_loss"].item()) > 0.0


def test_deterministic_verifiers_anti_collapse():
    verifier = DeterministicVerifierSuite()
    # Safe passing code
    ok_code = verifier.verify_code(
        "def add(a, b):\n    return a + b",
        "assert add(2, 3) == 5\nassert add(-1, 1) == 0",
    )
    assert ok_code.passed
    # Unsafe import rejected by AST sandbox
    bad_import = verifier.verify_code("import os\ndef f(): return 1", "assert f() == 1")
    assert not bad_import.passed
    # Symbolic math
    assert verifier.verify_math("(17 * 23) + 9", 400.0).passed
    assert not verifier.verify_math("17 * 23", 400.0).passed
    # Multilingual + speech language-following verification
    assert verifier.verify_multilingual_speech("zh", "地球绕太阳公转约365天。", "zh", ["365"]).passed
    assert not verifier.verify_multilingual_speech("zh", "English reply", "en").passed
    # Visual grounding IoU + OCR
    assert verifier.verify_visual_grounding(
        pred_bbox=[0.1, 0.2, 0.6, 0.5],
        gt_bbox=[0.1, 0.2, 0.6, 0.5],
        ocr_pred="Total ¥128.50",
        ocr_gt="¥128.50",
    ).passed
    assert not verifier.verify_visual_grounding(
        pred_bbox=[0.7, 0.7, 0.9, 0.9], gt_bbox=[0.1, 0.2, 0.6, 0.5]
    ).passed
    # Candidate payloads cannot provide their own expected math/code/vision targets.
    assert not verifier.verify_candidate(
        {"verifier_type": "math", "answer": "9", "expected_value": 9}
    ).passed
    assert verifier.verify_candidate(
        {"verifier_type": "math", "answer": "5", "expected_value": 999},
        trusted_task={"expression": "2 + 3"},
    ).passed
    assert not verifier.verify_candidate(
        {"verifier_type": "math", "answer": "6", "expected_value": 6},
        trusted_task={"expression": "2 + 3"},
    ).passed
    assert not verifier.verify_candidate(
        {
            "verifier_type": "visual_grounding",
            "pred_bbox": [0, 0, 1, 1],
            "gt_bbox": [0, 0, 1, 1],
        }
    ).passed


def test_quantization_vprune_hallucination_guard_and_streaming_voice():
    cfg = _make_tiny_config()
    tok = _build_trained_tokenizer()
    model = AMA10Model(cfg)

    # 1. VPRune (VDS -> STR -> PPR) + OCR Auto-Bypass + TOPS/ProViP in-decoder pruning
    vprune = VPRunePreLLM(keep_ratio=0.5, entropy_bypass_threshold=0.95)
    in_dec = InDecoderVisualPruner(prune_layer=1, keep_ratio=0.6, entropy_bypass_threshold=0.95)
    model.attach_inference_hooks(vprune_hook=vprune, in_decoder_prune_hook=in_dec)

    ids = torch.randint(0, 512, (1, 12))
    low_ent_img = torch.ones(1, 3, 56, 56) * 0.5
    out_pruned = model(input_ids=ids, images=low_ent_img, task_hint="general")
    assert out_pruned["vprune_stats"]["bypassed"] is False
    assert out_pruned["vprune_stats"]["tokens_out"] < out_pruned["vprune_stats"]["tokens_in"]

    out_ocr = model(input_ids=ids, images=low_ent_img, task_hint="ocr")
    assert out_ocr["vprune_stats"]["bypassed"] is True
    assert out_ocr["vprune_stats"]["tokens_out"] == out_ocr["vprune_stats"]["tokens_in"]

    # 2. Zero-latency Anti-Hallucination: SPIN + OOD-VTP
    model.clear_inference_hooks()
    guards = attach_hallucination_guards(model, ids, torch.randn(1, 3, 56, 56), ood_z_threshold=1.2)
    assert len(guards["spin_masks"]) == cfg.backbone.num_hidden_layers
    out_guard = model(input_ids=ids, images=torch.randn(1, 3, 56, 56))
    assert torch.isfinite(out_guard["logits"]).all()
    model.clear_inference_hooks()

    # 3. Streaming Voice Pipeline (VAD + Conformer + language-following + barge-in)
    voice_pipe = StreamingVoicePipeline(model, tok, vad=EnergySpectralVAD(energy_threshold=0.01))
    chunks = [torch.randn(1, 16, 40) * 0.5, torch.randn(1, 16, 40) * 0.5, torch.zeros(1, 16, 40)]
    gen = voice_pipe.stream_turn(chunks, max_new_tokens=6, explicit_lang_id=1)
    packets = []
    for pkt in gen:
        packets.append(pkt)
        if len(packets) == 1:
            voice_pipe.interrupt()  # verify immediate barge-in stops further packets
    assert len(packets) == 1
    assert packets[0].response_language == "zh"
    assert packets[0].pcm_chunk.shape[1] > 0

    # 4. Entropy-aware PTQ (protects vision/speech/projectors)
    ptq = EntropyAwarePTQCalibrator(high_entropy_protect_fraction=0.2)
    ptq_report = ptq.calibrate(
        model,
        calibration_batches=[{"input_ids": ids, "images": torch.randn(1, 3, 56, 56)}],
        apply_simulated_quant=True,
    )
    assert ptq_report.protected_fp16_layers > 0
    assert ptq_report.quantized_int4_layers > 0
    for dec in ptq_report.decisions:
        if "vision_bridge" in dec.layer_name or "speech_io" in dec.layer_name:
            assert dec.target_bits == 16

    # 5. INT4 QAT with modality protection & packed export
    qat_model = copy.deepcopy(model)
    qat_summary = prepare_int4_qat(qat_model, group_size=32, prefer_torchao=False)
    assert len(qat_summary.quantized_modules) > 0
    assert any("vision_bridge" in m for m in qat_summary.protected_modules)
    qat_out = qat_model(input_ids=ids, labels=ids)
    qat_out["loss"].backward()
    packed_int4 = export_qat_packed_state(qat_model)
    assert len(packed_int4) == len(qat_summary.quantized_modules)

    # 6. BitNet 1.58-bit Distillation & Perception Quantize-then-Distill
    student = convert_backbone_to_bitnet_student(model)
    qtd_layers = apply_perception_quantize_then_distill(student)
    assert len(qtd_layers) > 0
    distiller = BitNetDistiller(teacher=model, student=student, lr=1e-3)
    dm = distiller.distill_step(
        {"input_ids": ids, "images": torch.randn(1, 3, 56, 56), "speech_mel": torch.randn(1, 24, 40)}
    )
    assert dm.total_loss > 0.0 and dm.perception_qtd_loss >= 0.0


def test_multi_framework_exporters(tmp_path: Path):
    cfg = _make_tiny_config(arch_type="dense", attention_mode="irope")
    model = AMA10Model(cfg)

    # 1. llama.cpp libmtmd + split GGUF v3
    gguf_res = export_llama_cpp_mtmd(model, tmp_path / "gguf")
    assert Path(gguf_res["artifacts"]["backbone_gguf"]).exists()
    assert Path(gguf_res["artifacts"]["vision_mmproj_gguf"]).exists()
    assert Path(gguf_res["artifacts"]["speech_mmproj_gguf"]).exists()
    assert verify_gguf_v3_header(gguf_res["artifacts"]["backbone_gguf"])["valid_magic"]
    assert gguf_res["quantization_applied"] is False
    assert gguf_res["quant_type"] == "F16/I32"

    # 2. ExecuTorch 1.6 + Torch-TensorRT 2.15 (ONNX-free torch.export)
    et_res = export_executorch_torch_trt(model, tmp_path / "executorch", sample_seq_len=16)
    assert et_res["onnx_free"] is True
    assert et_res["export_succeeded"] is True
    assert et_res["numerical_parity_max_abs_diff"] < 1e-4
    assert et_res["runtime_lowering"]["status"] == "not_performed"
    assert et_res["shared_gpu_memory_allocator"]["applied"] is False

    # 3. NVIDIA TensorRT Edge-LLM (FP8 ViT + DART + Media Prefix Cache + Speculative)
    trt_res = export_trt_edge_llm(model, tmp_path / "trt_edge")
    assert trt_res["engine_built"] is False
    assert trt_res["vision_engine"]["fp8_calibration_performed"] is False
    assert trt_res["vision_engine"]["fp8_weight_scale_estimate_count"] > 0
    assert trt_res["llm_engine"]["media_prefix_cache"]["enabled"] is False
    assert trt_res["llm_engine"]["speculative_decoding"]["enabled"] is False

    # 4. ONNX Runtime GenAI + MLC-LLM + bitnet.cpp/Litespark 2-bit ternary packing
    onnx_res = export_onnx_genai_and_mlc(model, tmp_path / "onnx_mlc")
    assert Path(onnx_res["genai_config_path"]).exists()
    assert Path(onnx_res["mlc_config_path"]).exists()

    bit_cfg = _make_tiny_config(arch_type="bitnet", attention_mode="mla")
    bit_model = AMA10Model(bit_cfg)
    bit_res = export_bitnet_cpp_litespark(bit_model, tmp_path / "bitnet_cpp")
    assert bit_res["ternary_layers_packed"] > 0
    assert bit_res["max_roundtrip_ternary_error"] < 1e-5
    assert bit_res["compression_ratio_vs_fp16"] >= 7.5  # 16-bit -> 2-bit = 8x

    # Direct 2-bit ternary round-trip sanity check
    w = torch.randn(17, 23)
    packed, scale, shape = pack_ternary_weights_2bit(w)
    unpacked = unpack_ternary_weights_2bit(packed, scale, shape)
    ref = (w / scale).round().clamp(-1.0, 1.0) * scale
    assert float((unpacked - ref).abs().max().item()) < 1e-6


def test_ama10_rsi_closed_loop_e2e(tmp_path: Path):
    """Full E2E closed-loop test:
    Proxy MetaP calibration -> from-scratch init -> progressive short training ->
    multilingual/speech/vision dynamic audit (JSON/MD) -> RSI synthesis & deterministic
    verification -> dynamic mixer update -> self-distillation -> promotion gate & rollback check.
    """
    proxy_cfg = _make_tiny_config(arch_type="dense", attention_mode="irope")
    target_cfg = _make_tiny_config(arch_type="dense", attention_mode="irope")
    target_cfg.metap.is_proxy = False
    target_cfg.metap.base_hidden_size = 96
    target_cfg.backbone.hidden_size = 128
    target_cfg.backbone.head_dim = 32
    rsi_cfg = load_rsi_config(CONFIG_DIR / "rsi_loop.yaml")
    rsi_cfg.rsi.samples_per_weak_domain = 4
    rsi_cfg.rsi.micro_sft_steps = 4
    rsi_cfg.rsi.self_distill_steps = 2
    rsi_cfg.promotion_gate.min_composite_gain = 0.0001

    tok = _build_trained_tokenizer(vocab_size=target_cfg.tokenizer.vocab_size)

    # 1. MetaP proxy calibration -> target scale transfer
    calibrator = MetaPCalibrator(proxy_cfg, candidate_lrs=(1e-3, 3e-3), probe_steps=2)
    plan = calibrator.calibrate_and_transfer(
        model_factory=lambda c: AMA10Model(c, auto_init=False),
        target_config=target_cfg,
    )
    assert plan.width_ratio == pytest.approx(128.0 / 96.0)
    assert plan.lr_by_group["hidden"] < plan.calibrated_base_lr

    # 2. From-scratch initialization with transferred MetaP plan
    model = AMA10Model(target_cfg, metap_plan=plan, auto_init=True)
    trainer = AMA10Trainer(model, target_cfg, metap_plan=plan)

    # 3. Short progressive joint training with User-Prompt Masking & Offline Packing
    seed_examples = [
        ("Translate to French: Good morning.", "Bonjour.", "en", "fast"),
        ("总结：多模态模型支持文本、图像与语音。", "多模态支持图文音。", "zh", "fast"),
        ("Compute 17 * 23 step by step.", "391", "en", "deep"),
        ("<|aud_in|>你好，请用中文回答。<|aud_out|>", "你好，我可以用中文回答。", "zh", "fast"),
    ]
    mm_samples = []
    for i, (u, a, lang, mode) in enumerate(seed_examples):
        ex = build_prompt_masked_example(
            tok, u, a, thought_chain="Step by step." if mode == "deep" else None,
            thinking_mode=mode, language=lang, user_prompt_masking=True
        )
        assert ex.loss_mask[0] == 0 and ex.loss_mask[-1] == 1
        mm_samples.append(
            MultimodalSample(
                sample_id=f"seed_{i}",
                text=u,
                modality="speech" if "<|aud_in|>" in u else "text",
                language=lang,
                input_ids=ex.input_ids,
                loss_mask=ex.loss_mask,
            )
        )
    packer = OfflineParallelPacker(tok, seq_len=128, num_workers=2)
    packed = packer.pack(mm_samples)
    train_batches = []
    for p in packed:
        b = OfflineParallelPacker.collate_packed([p])
        b["images"] = torch.randn(1, 3, target_cfg.vision.image_size, target_cfg.vision.image_size)
        b["speech_mel"] = torch.randn(1, 24, target_cfg.speech.n_mels)
        b["target_lang_ids"] = torch.tensor([1], dtype=torch.long)
        train_batches.append(b)

    # Configure short per-stage budgets so all 4 progressive stages execute in E2E test
    for st in target_cfg.training.stages:
        st.steps = 2

    stage_metrics = trainer.run_progressive_stages(train_batches, max_steps_override=8)
    assert len(stage_metrics) == 8
    assert len({m.stage for m in stage_metrics}) == 4
    assert stage_metrics[-1].loss < stage_metrics[0].loss * 1.2

    # 4. Run full RSI Controller round (Audit -> Synthesize -> Verify -> Mix -> SFT + Self-KD -> Gate)
    controller = RSIController(
        model=model,
        ama_config=target_cfg,
        rsi_config=rsi_cfg,
        tokenizer=tok,
        trainer=trainer,
    )
    # Simulate non-text saturation tracking on mixer
    controller.mixer.record_modality_exposure("image", 4.0)

    round_rec = controller.run_round(
        round_idx=1,
        output_dir=tmp_path / "rsi_artifacts",
        extra_replay_batches=train_batches,
    )
    assert round_rec.candidates_generated > 0
    assert round_rec.candidates_verified > 0
    assert 0.0 < round_rec.verification_pass_rate <= 1.0
    assert round_rec.audit_before["saturation_alerts"]["image"]["saturated"] is True
    assert (tmp_path / "rsi_artifacts" / "rsi_round_1_audit.json").exists()
    assert (tmp_path / "rsi_artifacts" / "rsi_round_1_audit.md").exists()
    assert (tmp_path / "rsi_artifacts" / "rsi_round_1_summary.json").exists()
    assert round_rec.edge_profile["fits_vram_budget"] is True

    # 5. Explicitly verify Promotion Gate rollback safety when gain constraint fails
    strict_rsi = copy.deepcopy(rsi_cfg)
    strict_rsi.promotion_gate.min_composite_gain = 0.99  # impossible gain -> must rollback
    weights_before = copy.deepcopy(model.state_dict())
    strict_controller = RSIController(
        model=model,
        ama_config=target_cfg,
        rsi_config=strict_rsi,
        tokenizer=tok,
        trainer=AMA10Trainer(model, target_cfg, metap_plan=plan),
    )
    rollback_rec = strict_controller.run_round(round_idx=2)
    assert rollback_rec.decision.promoted is False
    # Model weights must match pre-round parent snapshot byte-for-byte
    for k, v in weights_before.items():
        assert torch.equal(model.state_dict()[k], v)
