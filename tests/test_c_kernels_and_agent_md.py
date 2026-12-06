"""Tests for the Reusable C11 Shared-Library Kernel Backend (zero .exe)
and the Practical External `agent.md` Evaluation Suite.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from src.config import load_ama10_config
from src.data.multilingual_tokenizer import MultilingualTokenizer
from src.eval.agent_md_benchmark import ExternalAgentMDBenchmark
from src.export.onnx_bitnet import pack_ternary_weights_2bit, unpack_ternary_weights_2bit
from src.modeling.ama10 import AMA10Model
from src.quant.qat_torchao import FakeQuantInt4Linear
from src.runtime.c_backend import (
    c_bdh_hebbian_step,
    c_int4_gemv,
    c_q8_kv_scores,
    c_rmsnorm,
    c_ternary_gemv_2bit,
    c_vds_select,
    ensure_c_kernel_library,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_c_shared_library_kernels_parity_and_zero_exe():
    lib, info = ensure_c_kernel_library()
    assert lib is not None, f"Failed to build/load C shared library: {info}"
    assert Path(info["library"]).exists()
    # Strictly zero .exe files compiled anywhere under csrc/
    assert len(list((REPO_ROOT / "csrc").rglob("*.exe"))) == 0

    # 2nd load must hit cache without recompilation
    lib2, info2 = ensure_c_kernel_library()
    assert lib2 is not None and info2["status"] in {"cached_in_memory", "loaded_from_cache"}

    # 1. Ternary 1.58-bit 2-bit packed GEMV parity
    w = torch.randn(128, 256)
    x = torch.randn(256)
    pw, sc, shp = pack_ternary_weights_2bit(w)
    ref_t = unpack_ternary_weights_2bit(pw, sc, shp) @ x
    out_t = c_ternary_gemv_2bit(pw, x, 128, 256, sc)
    assert float((out_t - ref_t).abs().max().item()) < 1e-3

    # 2. Packed INT4 per-group GEMV parity
    lin = torch.nn.Linear(256, 128, bias=False)
    fq = FakeQuantInt4Linear(lin, group_size=64)
    p4 = fq.export_packed_int4()
    out_4 = c_int4_gemv(p4["packed_weights"], p4["scales"], x, 256, 64)
    ref_4 = fq._fake_quant_weight_int4(fq.weight.detach()) @ x
    assert float((out_4 - ref_4).abs().max().item()) < 5e-2

    # 3. Q8 KV-cache dot-product scoring parity
    q = torch.randn(64)
    k = torch.randn(96, 64)
    ks = k.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    kq = (k / ks.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
    out_kv = c_q8_kv_scores(q, kq, ks)
    ref_kv = ((kq.float() * ks.unsqueeze(-1)) @ q) / 8.0
    assert float((out_kv - ref_kv).abs().max().item()) < 1e-4

    # 4. Fused RMSNorm parity
    rx = torch.randn(8, 128)
    rw = torch.ones(128)
    out_rn = c_rmsnorm(rx, rw, eps=1e-6)
    ref_rn = rx * torch.rsqrt(rx.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rw
    assert float((out_rn - ref_rn).abs().max().item()) < 1e-5

    # 5. VPRune C Visual Diversity Selection
    vt = F.normalize(torch.randn(64, 96), dim=-1)
    idx = c_vds_select(vt, 16)
    assert idx.shape == (16,)
    assert len(set(idx.tolist())) == 16


def test_external_agent_md_practical_benchmark(tmp_path: Path):
    proxy_cfg = load_ama10_config(REPO_ROOT / "configs" / "ama10_proxy.yaml")
    prod_cfg = load_ama10_config(REPO_ROOT / "configs" / "ama10_prod_agent.yaml")
    proxy_cfg.tokenizer.vocab_size = 512
    proxy_cfg.backbone.hidden_size = 96
    proxy_cfg.backbone.intermediate_size = 192
    proxy_cfg.backbone.num_hidden_layers = 2
    proxy_cfg.backbone.head_dim = 24
    proxy_cfg.vision.image_size = 56
    proxy_cfg.vision.patch_size = 7
    proxy_cfg.vision.vision_hidden_size = 64
    proxy_cfg.vision.vision_num_layers = 2
    proxy_cfg.speech.encoder_dim = 64
    proxy_cfg.speech.encoder_layers = 1
    proxy_cfg.speech.n_mels = 32
    proxy_cfg.speech.audio_vocab_size = 64

    tok = MultilingualTokenizer(vocab_size=512, audio_vocab_size=64)
    model = AMA10Model(proxy_cfg)

    bench = ExternalAgentMDBenchmark(
        repo_root=REPO_ROOT,
        external_agent_md_path=REPO_ROOT / "eval_suites" / "external_agent_md" / "agent_spec_v1.md",
    )
    rep = bench.run(
        model=model,
        tokenizer=tok,
        prod_config=prod_cfg,
        output_path=tmp_path / "agent_md_report.json",
    )
    assert rep.loader_contract_passed is True
    assert rep.no_root_agent_md_invariant is True
    assert rep.c_shared_lib_loaded is True
    assert rep.zero_exe_invariant is True
    assert rep.anti_cheat_rejection_rate == 1.0
    assert rep.fits_win11_4_8gb_redline is True
    assert rep.overall_passed is True
    assert (tmp_path / "agent_md_report.json").exists()


def test_bdh_cq_neuroscience_architecture_and_c_hebbian_kernel():
    from src.modeling.bdh_cq import BDHGPUBlock

    # 1. C sparse Hebbian kernel parity vs PyTorch reference
    state = torch.randn(128, 32)
    x_sp = F.relu(torch.randn(128) - 0.8)  # ~80% sparse positive neurons
    v = torch.randn(32)
    decay = 0.92
    out_c, state_c = c_bdh_hebbian_step(state, x_sp, v, decay)
    state_ref = state * decay + torch.outer(x_sp, v)
    out_ref = x_sp @ state_ref
    assert float((state_c - state_ref).abs().max().item()) < 1e-5
    assert float((out_c - out_ref).abs().max().item()) < 1e-4

    # 2. Parallel GPU training vs O(1)-memory recurrent inference exact equivalence
    cfg = load_ama10_config(REPO_ROOT / "configs" / "ama10_bdh_cq.yaml")
    cfg.tokenizer.vocab_size = 512
    cfg.backbone.hidden_size = 96
    cfg.backbone.intermediate_size = 192
    cfg.backbone.num_hidden_layers = 2
    cfg.backbone.num_attention_heads = 4
    cfg.backbone.num_key_value_heads = 2
    cfg.backbone.head_dim = 24
    cfg.backbone.use_ple = False
    cfg.vision.enabled = False
    cfg.speech.enabled = False

    blk = BDHGPUBlock(cfg.backbone).eval()
    h = torch.randn(1, 10, 96)
    with torch.no_grad():
        out_par, _ = blk(h, use_cache=True)
        # Split into 6-token prefill + 4-token recurrent O(1)-state decode
        out_pre, st = blk(h[:, :6, :], use_cache=True)
        out_dec, _ = blk(h[:, 6:, :], past_kv=st, use_cache=True)
        out_rec = torch.cat([out_pre, out_dec], dim=1)
    assert float((out_par - out_rec).abs().max().item()) < 1e-4
    assert blk.last_sparsity > 0.3

    # 3. Full AMA10Model under arch_type="bdh_cq" (forward, backward, and generate)
    model = AMA10Model(cfg)
    ids = torch.randint(0, 512, (2, 12))
    out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    gen = model.generate(ids[:1, :6], max_new_tokens=4, temperature=0.0)
    assert gen["input_ids"].shape[1] == 10


def test_image_generator_coordconv_and_pcm_wav_verifier(tmp_path: Path):
    """Verify CoordConv AMA10ImageGenerator (gen + edit), independent PNG verifier, and 16kHz WAV."""
    import wave

    from src.eval.agent_env_benchmark import save_pcm_wav
    from src.modeling.image_gen import (
        AMA10ImageGenerator,
        render_target_scene,
        verify_generated_image_independent,
    )

    gen = AMA10ImageGenerator(cond_dim=64, image_size=56, base_ch=32)
    cond = torch.randn(2, 64)
    ref = render_target_scene("circle", "red", "left", image_size=56).unsqueeze(0).repeat(2, 1, 1, 1)
    out_gen = gen(cond)
    out_edit = gen(cond, ref_image=ref)
    assert out_gen.shape == (2, 3, 56, 56)
    assert out_edit.shape == (2, 3, 56, 56)
    assert float(out_gen.detach().min()) >= 0.0 and float(out_gen.detach().max()) <= 1.0

    # Independent PNG verifier must pass on matching artifact & fail on wrong color/position
    gt_img = render_target_scene("square", "blue", "right", image_size=56)
    png_ok = AMA10ImageGenerator.save_png(gt_img, tmp_path / "blue_sq_right.png")
    chk_ok = verify_generated_image_independent(png_ok, "blue", "right", "square")
    chk_wrong_color = verify_generated_image_independent(png_ok, "red", "right", "square")
    chk_wrong_pos = verify_generated_image_independent(png_ok, "blue", "left", "square")
    assert chk_ok.passed
    assert not chk_wrong_color.passed
    assert not chk_wrong_pos.passed

    # Real 16kHz 16-bit mono PCM WAV export check
    wav_t = torch.sin(torch.linspace(0, 20.0, 1600))
    wav_p = save_pcm_wav(wav_t, tmp_path / "reply.wav", sample_rate=16000)
    assert wav_p.exists() and wav_p.stat().st_size > 1000
    with wave.open(str(wav_p), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600


def test_packed_bitnet_2bit_adafactor_and_gui_embodied():
    """Verify 2-bit packed ternary BitNet pack/unpack, FactoredAdafactorBF16, and GUI/embodied frames."""
    from src.eval.gui_and_embodied_env import (
        build_disjoint_gui_and_embodied_train_records,
        render_embodied_frame,
        render_gui_screen,
    )
    from src.modeling.packed_bitnet import PackedBitLinear2Bit, pack_ternary_2bit, unpack_ternary_2bit
    from src.train.streaming_adafactor import FactoredAdafactorBF16

    # 1. Exact 2-bit ternary pack/unpack round-trip
    raw = torch.randint(-1, 2, (32, 67), dtype=torch.int8)
    packed = pack_ternary_2bit(raw)
    assert packed.dtype == torch.uint8 and packed.shape == (32, 17)
    unpacked = unpack_ternary_2bit(packed, in_features=67, dtype=torch.float32)
    assert torch.equal(unpacked.to(torch.int8), raw)

    # 2. PackedBitLinear2Bit autograd + FactoredAdafactorBF16 convergence
    layer = PackedBitLinear2Bit(64, 32, adapter_rank=8)
    assert layer.logical_param_count == 64 * 32 + 32 + 8 * 64 + 32 * 8
    opt = FactoredAdafactorBF16(layer.parameters(), lr=5e-2)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    target = torch.randn(4, 32, dtype=torch.bfloat16)
    loss0 = float(torch.nn.functional.mse_loss(layer(x), target).item())
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(layer(x), target)
        loss.backward()
        opt.step()
    loss1 = float(torch.nn.functional.mse_loss(layer(x), target).item())
    assert loss1 < loss0

    # 3. Visual GUI & embodied frame rendering + disjoint train records
    gui_img, hitboxes = render_gui_screen(("red", "green", "blue"), image_size=56)
    assert gui_img.shape == (3, 56, 56) and set(hitboxes.keys()) == {"left", "center", "right"}
    emb_img = render_embodied_frame(14, 42, image_size=56)
    assert emb_img.shape == (3, 56, 56)
    recs = build_disjoint_gui_and_embodied_train_records(image_size=56, n_gui=24, n_embodied=12)
    assert len(recs) == 36


