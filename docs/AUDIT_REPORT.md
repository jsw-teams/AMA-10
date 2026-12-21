# AMA-10 Production-Readiness Audit Report

## 1. Model Configuration

- **Parameters**: `950441` (FP32: `3.626 MB` | Native b1.58 Edge: `0.288 MB`)
- **Backbone**: `d_model=128`, `4` core layers (3:1 Gated DeltaNet : GQA+RoPE), default recurrent depth `R=2`
- **Quantization**: Native b1.58 QAT = `1`, QuEST FWHT = `1`
- **Hardware Kernels**: AVX2+FMA = `ON`, OpenMP = `ON`, Throughput = `4871.0` omni-steps/s

## 2. Quantitative Gate Results

| Gate Metric | Measured | v1.0 Production Target | Status |
| :--- | :---: | :---: | :---: |
| Held-out Languages | 20 | >= 20 (50-100+ goal) | PASS |
| Multilingual UTF-8 BPB | 5.256 | <= 1.10 | FAIL |
| Vision Flow ODE PSNR | 5.75 dB | >= 24.0 dB | FAIL |
| Audio Flow ODE SNR | -19.43 dB | >= 15.0 dB | FAIL |
| H-Net Dynamic Chunk Ratio | 0.284 | 0.15 - 0.70 (no collapse) | PASS |
| Verifiable RLVR Pass Rate | 0.0% | >= 80.0% | FAIL |

## 3. Release Verdict

- **Pure-C11 Framework (`v0.1.0-framework`)**: **READY FOR RELEASE**
- **Trained Checkpoint (`v1.0-production`)**: **ALPHA / VALIDATION CHECKPOINT ONLY (Not Yet Frontier Production Ready)**

> **Honest Engineering Assessment**: The pure-C11 AMA-10 architecture, analytical autograd (75/75 gradchecked), AVX2/OpenMP kernels, Muon+AdamW, QuEST/b1.58 QAT, streaming `.ama10d` loader, Multi-Teacher Logits Distillation, and GRPO RLVR trainer are production-grade and verified. However, the included validation-scale weights trained locally on CPU are an **alpha validation checkpoint** -- reaching frontier v1.0 production quality (`BPB <= 1.10`, `PSNR >= 24 dB`, `RLVR >= 80%`) requires multi-billion-byte pretraining at `val50m`/`edge1b` scale with multi-teacher distillation and RLVR.
