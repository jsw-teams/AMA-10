# AMA-10: 100% Pure C11 Frontier MoE · Loop · BDH · OpenCL · 1M-Context Multimodal Engine

**[English](README.md) | [简体中文](README_zh.md) | [Phase-4/4.5 Live Research Report (2026-12-08)](docs/PHASE4_PROGRESS_REPORT.md)**

> **Crafted from scratch with sincerity and craftsmanship by developer [`toewpq`](https://github.com/jsw-teams) and collaborator `Antigravity`.**
> Zero third-party pretrained weights. Zero Python inside `src/`. Zero `nvcc`. Built, trained, audited, and benchmarked live on a single **6 GB NVIDIA RTX 4050 Laptop GPU (`sm_89`, `6,140 MiB`)** plus **Intel Iris Xe iGPU (Pure C11 OpenCL)**.

> **Live Phase-4.5 Research Snapshot (`2026-12-08`, Source-Only Sync — No Weights Uploaded Yet):**
> Ongoing large-scale pretraining has scaled our Pure C11 engine natively to **`1.034B` Multimodal Sparse `Top-2/13 MoE`** (`P_core=1,031.98M`, `P_active=201.51M`, `P_legacy_unused=0`) running at **`5,187–5,320 tok/s` (`B=4, T=512, GA=64`, `5,892 MB` train / `3,610.5 MB` eval VRAM, `<190 MB` RAM)** on a 6 GB RTX 4050, fed by a **`1.15B+`-RefToken** globally deduplicated sliding warehouse. At **`175.00M` fresh zero-repetition tokens** (continuing past `178M+`), locked holdouts reached new records across every metric: **`wt_ppl = 41.25`**, **`ml_5lang_ppl = 44.08`** (`EN=37.29, ZH=66.38, JA=64.71, ES=32.89, FR=31.60`), **`oasst_ppl = 19.49`**, **`AbnEOS = 0.0%`**, plus Native Pure C11 GPU LA-AHE `20.36M` **`ValBPB = 2.8388`**. Full unvarnished curves, engineering diffs & open gaps: **[`docs/PHASE4_PROGRESS_REPORT.md`](docs/PHASE4_PROGRESS_REPORT.md)**. (Historical released weights below remain `R-12B` until `1.034B` completes full Section 16 + `lm-eval` acceptance.)

---

## 0. Honest Release Summary (`R-12B` Live Audit — `2026-12-07`)

We believe engineering honesty matters more than hype. Every metric below is **`MEASURED`** directly on the exact released weights (`ama10_best.bin` = `R-12B`, **`P_core = 276.89M`** / **`P_active = 201.39M`** Sparse Top-2/3 SwiGLU MoE, `P_optional = 1.68M`, `P_adapter = 0.13M`, `P_total = 278.70M`, `32,768` Byte-Level BPE, `seq_len = 1024`, native `1,048,576`-token VMM context):

- **Verified Breakthroughs (`v1 Base 07072` -> `R-12B`):**
  - **Official EleutherAI `lm-evaluation-harness==0.4.13` (8 Public Benchmarks, 0-Shot, Zero Eval Leakage):**
    - **8-Benchmark Avg (norm)**: **`28.72% -> 33.91%` (`+5.19pp`, `R-12`: `33.94%`)**
    - **`ARC-Easy` (full 2,376)**: **`34.30% (32.45% norm) -> 38.05% (37.25% norm, +4.80pp)`**
    - **`ARC-Challenge` (full 1,172)**: **`16.81% (21.59% norm) -> 17.41% (23.55% norm, +1.96pp)`**
    - **`HellaSwag` (200 offline)**: **`30.50% (31.00% norm) -> 34.00% (38.00% norm, +7.00pp)`**
    - **`LAMBADA-OpenAI` (full 5,153)**: **`9.26% (ppl 4034.5) -> 12.09% (ppl 1375.6, -65.9% PPL)`** (`PT5` pure pretrain reached **`ppl 1148.4, -71.5%`**)
    - **`WinoGrande` (full 1,267)**: **`50.59% -> 51.46%` (`+0.87pp`)**
    - **`BoolQ` (full 3,270)**: **`37.92% -> 60.40%` (`+22.48pp`, `R-12`: `62.29%`)**
    - **`C-Eval Chinese` (52 subj, 1,346)**: **`21.03% -> 22.73%` (`PT5/R-11B`: `23.48%`, `+2.45pp`)**
    - **`MMLU` (57 subj, 570 stratified)**: **`25.79%`** (**`STEM 27.37% [+2.11pp]`**, **`Humanities 26.92% [+3.07pp]`**)
  - **Multi-Language Live-Executed Programming (`gcc` / `g++` / `node` / `python` / `sqlite3`):**
    - Jumped **`0 / 15 (0.0%) -> 12 / 15 (80.0%)`** on strictly unseen live-compiled/executed tasks: **`JavaScript 3/3 (100%)`**, **`SQL 3/3 (100%)`**, **`C11 2/3`**, **`C++17 2/3`**, **`Python 2/3`** (plus Rust/Go/Java training coverage).
    - **Unseen Python-10 Live `assert` `pass@1`**: **`2 / 10 -> 7 / 10 (70.0%)`**.
  - **Universal Cognitive, Pragmatics & Dialect Understanding (12 Locked Zero-Leakage Probes):**
    - Jumped **`0 / 12 (0.0%) -> 11 / 12 (91.7%)`**: **`CSM 3/3 (100%)`** (conflict resolution, object tracking, goal shift), **`Causal 1/1`**, **`Counterfactual 1/1`**, **`Implicit Chinese Pragmatics 4/4 (100%)`**, **`Cantonese & Sichuanese Zero-Shot Translation 2/2 (100%)`**.
  - **Locked Holdout & Structured Reasoning (`0.7072 -> 0.7117`, `R-12`: `0.7122`):**
    - Beats `v1` on every locked component simultaneously: `wt_ppl 56.19 -> 51.41`, `ml_5lang_ppl 75.47 -> 66.83` (`PT5` pure pretrain: **`56.60`**, first sub-100 Chinese **`zh=95.77`**), `oasst_ppl 23.95 -> 21.27`, `math = 1.000 (16/16)`, `code = 1.000 (16/16)`.
  - **Systems & Multimodal Engineering (`100% Pure C11`):**
    - **Exact Parameter Accounting & Memory Reclamation (`-224 MB` VRAM, `-240 MB` RAM)**: `4,968.5 MB` train / `3,912.5 MB` eval (`1,058 MB` physically unmapped via CUDA 12 VMM).
    - **Incremental `O(T)` GPU KV-Cache**: **`3.54×`** decode speedup (`155.7 tok/s`), **`+0.0 MB`** extra VRAM, bit-exact token parity.
    - **Dual-GPU Pure C11 OpenCL 1.2/3.0 Backend (Stage A–E Verified)**: Full Transformer layer passes numerical parity on **Intel Iris Xe (`8.131 ms/layer`, `max_abs_err=2.24e-5`)** and **RTX 4050 OpenCL (`2.874 ms/layer`, `max_abs_err=5.48e-6`)**.
    - **Exact `Loop=2` BPTT + Normalized `rel_dH` Adaptive Stopping (`Stop_k`)**: Gradient-checkpointed BPTT verified by finite-difference (`rel_err=4.98e-3`); `Loop=3 + Stop_k` improves `wt_ppl -2.11` with `1.28×` speedup.
    - **BDH Associative Memory + InfoNCE Cross-Lingual Adapter (`L_align`, `0.20M`)**: Deep `Layer-16 h_final` paraphrase recall jumped **`4/12 -> 9–10/12`** (`Hybrid = 11/12`), live multi-turn QA **`0/8 -> 4/8`**, and `L_align` achieved **`51.3%` 1,000-way held-out `EN←ZH` R@1** (`513×` random).
    - **Multimodal**: **`0.954`** real 10-class MNIST, **`5/5 (100%)`** `Vision -> LLM QA`, **`1.000`** GUI Click / Perturbation Recovery / Embodied Reach, **`9.21 ms`** avg 5-language streaming voice latency (`0.000 ms` barge-in).

---

## 1. Innovations & Experimental Attempts (What Worked & What We Learned)

1. **Zero-`nvcc` Pure C11 + CUDA 12 VMM + Dual-GPU OpenCL Portability:**
   - Every core training/inference/memory/multimodal component in [`src/`](src/) is 100% Pure C11 (`SRC_PY=0`, `0` warnings under `-O3 -std=c11 -Wall -Wextra`), loading CUDA/NVRTC/OpenCL dynamically at runtime.
   - Reclaimed `224 MB` of dead legacy dense FFN buffers and verified a full Pure C11 OpenCL Stage-E Transformer layer on an integrated Intel Iris Xe GPU (`498 GFLOP/s` FP32, `494 GFLOP/s` FP16 `half4`, SIMD16 subgroup GQA attention `4.37×` faster).
2. **Breaking the `19.2M`-Token Pretraining Repetition Ceiling (`+94.3M` Fresh Tokens):**
   - Diagnosed that cycling `19.2M` legacy tokens `~18` epochs caused severe epoch-memorization and flat public benchmark scores.
   - Built two strictly 0%-overlap high-density shards (`pretrain_mega_r11.bin` + `pretrain_mega_r12.bin`: `Cosmopedia-v2`, `FineWeb-Edu`, `WikiHow`, `Stories`, `FineWeb-2`, 5-Lang `Wikipedia`, `Magicoder-75K`, `Evol-Code-80K`) and trained `+94.3M` fresh tokens (`PT1–PT5`), driving monotonic drops across all 5 languages (`ml_5lang_ppl 75.47 -> 56.60`) and `LAMBADA` (`ppl 4034 -> 1148`).
3. **Exact `Loop=2` BPTT + `rel_dH` Adaptive Stopping (`Stop_k`):**
   - Discovered that naive `Loop=2` without recurrence-aware training degraded PPL; implemented pass-1 gradient-checkpointed exact BPTT (`+3 MB` VRAM) and normalized `rel_dH = ||H_k - H_{k-1}|| / ||H_{k-1}||` stopping, proving both exact gradients and `1.28×` adaptive compute savings.
4. **BDH Associative Memory + InfoNCE Cross-Lingual Alignment (`L_align`):**
   - Replaced hash-only keys with a **Hybrid Key (`Semantic + Position-Invariant Lexical + Episodic`)**, exact **Lazy Decay** (`max_err=5.96e-8`), and **Epistemic Guard** (`0.000` emotion leak).
   - Ablated a 1-layer regularized linear InfoNCE adapter (`0.20M`) vs a 2-layer MLP (`0.39M`): the linear adapter strictly outperformed the MLP on out-of-distribution cross-lingual retrieval (`51.3%` 1,000-way R@1, `EN←ZH` statement↔question `1/12 -> 4/12`) without collapsing monolingual geometry.
5. **Understanding-First Alignment & Online-SWA Zero-Regression RSI:**
   - Replaced rote SFT definition templates with 1× unique conceptual explanations and strictly verified zero-regression Online-SWA RSI (`2/3` rounds promoted in `R-12`, `1/1` in `R-12B`; automatic rollback whenever any holdout metric regresses).

---

## 2. Honest Remaining Limitations & Known Boundaries (Unvarnished)

We explicitly document what AMA-10 **cannot** do reliably yet so users and researchers have an accurate picture:

1. **Cumulative Pretraining Token Scale (`~114M` Total vs `10B–2T` for Mainstream Small LLMs):**
   - Although we broke the old `19.2M` ceiling with `+94.3M` fresh tokens, `~114M` cumulative tokens split across 5+ languages and 8 programming languages is still ~`50×–100×` below Chinchilla/SmolLM2/Qwen2.5 scale.
   - **Observed effect**: On completely unseen open-ended 2-sentence encyclopedic science questions (`gravity`, `神经网络`, `光合成`, `agua`, `photosynthèse`), `R-12B` no longer recites rote templates, **but** still exhibits factual drift or sentence repetition (e.g., `gravity` identifies "a physical force" cleanly, while `神经网络`/`光合成`/`agua`/`photosynthèse` drift).
2. **University-Level 4-Way Exam Ceiling (`MMLU 25.79%`, `C-Eval 22.73%–23.48%`) & `BoolQ` Calibration:**
   - `ARC-E (38.05%)`, `HellaSwag (38.00% norm)`, `WinoGrande (51.46%)`, and `LAMBADA (12.09%, ppl 1375)` sit cleanly in the expected range for `~100M`-token `200M–300M` scratch models.
   - However, `MMLU` (`25.79%`, STEM `27.37%`, Humanities `26.92%`) and `C-Eval` (`22.73%` post-SFT / `23.48%` pure pretrain) remain close to the `25%` 4-way random baseline because broad factual exam recall emerges at `1B+` tokens. On `BoolQ` (`60.40%` in `R-12B`, `62.29%` in `R-12`), predictions remain close to the `62.17%` majority-class baseline despite stronger log-likelihood separation.
3. **Multilingual & Regional Dialect Depth (Active Phase-2 Expansion):**
   - Current pretraining covers `EN/ZH/JA/ES/FR` deeply plus Cantonese and Sichuanese dialect probes (`2/2` translation PASS), **not** yet deep multi-paragraph fluency across all major global languages (German, Russian, Arabic, Korean, Portuguese, Hindi, etc.) and broad Chinese regional dialects (Cantonese, Wu/Shanghainese, Minnan/Hokkien, Sichuanese, Northeastern, Hakka, etc.). **Phase-2 continuous pretraining (`Shard-3` / `PT6+`) is actively targeting multi-paragraph, high-diversity global multilingual & dialect depth** rather than short phrase templates.
4. **Edge-Case Spot Glitches:**
   - Strictly excluded unseen voice prompt `"你好，请简短介绍一下你自己。"` showed minor lexical drift in `R-12B` (`EN/JA/FR/ES` were warm & coherent), and 1/12 Universal probe (`Code-Switching` on `"memory coalescing"`) answered with shared-memory tiling instead of global-memory coalescing.
5. **OpenCL on NVIDIA (`R=0.24` vs CUDA TF32):**
   - NVIDIA's OpenCL driver exposes `fp16=0` and `subgroups=0`, so CUDA remains `~4×` faster on NVIDIA GPUs; OpenCL shines primarily on non-NVIDIA edge GPUs (Intel Iris Xe / AMD / ARM Mali).

---

## 3. Quick Start: Download Weights & Run in Llama GUI / HuggingFace

All verified `R-12B` release artifacts live on **[GitHub Releases](https://github.com/jsw-teams/AMA-10/releases)** in BOTH **GGUF v3 (`LLAMA`-MoE)** and **HuggingFace `MixtralForCausalLM` (`model.safetensors`)** formats:

| Release Artifact | Format & Precision | Recommended Use |
|---|---|---|
| `ama10-277m-moe-q8_0.gguf` | GGUF v3 `LLAMA`-MoE (`Q8_0`, 2/3 experts) | **Recommended for Llama GUI / LM Studio / Ollama / Jan** (`~296 MB`) |
| `ama10-277m-moe-f16.gguf` | GGUF v3 `LLAMA`-MoE (`FP16`, 2/3 experts) | Lossless FP16 reference in `llama-server` / `llama.cpp` (`~555 MB`) |
| `ama10-277m-moe-hf.zip` | HuggingFace `MixtralForCausalLM` (`model.safetensors` + tokenizer + chat template) | Direct loading in `transformers` / PyTorch / `lm-evaluation-harness` (`~556 MB`) |
| `SHA256SUMS.txt` | SHA-256 checksums for all release files | Integrity verification |

### Option A: `llama.cpp` Built-In Web GUI (`llama-server`)
```bash
llama-server -m ama10-277m-moe-q8_0.gguf --port 8080 -ngl 99 --ctx-size 4096 --temp 0.5 --top-p 0.85
```
Open **`http://127.0.0.1:8080`** in your browser to chat directly.

### Option B: HuggingFace `transformers` (`MixtralForCausalLM`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./ama10-277m-moe-hf"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map="auto")

prompt = (
    "<|sys|>You are AMA-10, a helpful multilingual multimodal assistant.<|turn_end|>"
    "<|user|><|lang:en|><|think_fast|>Write a C function `int max_val(int a, int b)` that returns the larger of a and b.<|turn_end|>"
    "<|assistant|><|lang:en|>"
)
inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=96, do_sample=True, temperature=0.4, top_p=0.85)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## 4. Complete Measured Benchmark Progression (`Base 07072` -> `R-12B`)

| Benchmark / Suite (`MEASURED`) | `v1` Base (`07072`) | `R-11B (+45M)` | `R-12 (+94M)` | **`R-12B (+94M, Released)`** |
|---|---:|---:|---:|---:|
| **EleutherAI `ARC-Easy`** (full 2,376, 0-shot) | `34.30%` (`32.45%` norm) | `35.52%` (`36.07%`) | `37.29%` (`37.08%`) | **`38.05%` (`37.25%` norm)** |
| **EleutherAI `ARC-Challenge`** (full 1,172, 0-shot) | `16.81%` (`21.59%` norm) | `17.66%` (`22.27%`) | **`17.49%` (`23.81%` norm)** | `17.41%` (`23.55%` norm) |
| **EleutherAI `BoolQ`** (full 3,270, 0-shot) | `37.92%` | `50.64%` | **`62.29%`** | `60.40%` |
| **EleutherAI `WinoGrande`** (full 1,267, 0-shot) | `50.59%` | `49.57%` | `51.14%` | **`51.46%`** |
| **EleutherAI `LAMBADA-OpenAI`** (full 5,153, 0-shot) | `9.26%` (`ppl 4034.5`) | `11.47%` (`1780.3`) | **`12.13%` (`1361.6`)** | `12.09%` (`ppl 1375.6`) |
| **EleutherAI `HellaSwag`** (200 offline, 0-shot) | `30.50%` (`31.00%` norm) | `33.50%` (`35.50%`) | `34.50%` (`37.00%`) | **`34.00%` (`38.00%` norm)** |
| **EleutherAI `C-Eval Chinese`** (52 subj, 1,346, 0-shot) | `21.03%` | **`23.48%`** | `22.81%` (`PT5: 23.48%`) | `22.73%` |
| **EleutherAI `MMLU`** (57 subj, 570 strat., 0-shot) | `25.96%` (`STEM 25.26%`) | **`26.67%`** | `25.26%` (`STEM 27.89%`) | `25.79%` (`STEM 27.37%`, `Hum 26.92%`) |
| **EleutherAI 8-Bench Avg (norm)** | `28.72%` | `31.96%` | **`33.94%`** | **`33.91%` (`+5.19pp`)** |
| **Locked Eval Composite** (`wt/ml/oa/math/code`) | `0.7072` (`56.19/75.47/23.95/1.0/1.0`) | `0.5607` | **`0.7122`** (`50.80/65.74/21.01/1.0/1.0`) | **`0.7117`** (`51.41/66.83/21.27/1.0/1.0`) |
| **Multi-Language Live Code** (`gcc/g++/node/py/sqlite3`) | `0 / 15` (`0.0%`) | `10 / 15` (`66.7%`) | `10 / 15` (`66.7%`) | **`12 / 15 (80.0%)`** (`JS 3/3, SQL 3/3, C11 2/3, C++ 2/3, PY 2/3`) |
| **Unseen Python-10 Live Execution** | `2 / 10` (`20.0%`) | `6 / 10` (`60.0%`) | `5 / 10` (`50.0%`) | **`7 / 10 (70.0%)`** |
| **Universal Cognitive 12 Probes** | `0 / 12` (`0.0%`) | `8 / 12` (`66.7%`) | `10 / 12` (`83.3%`) | **`11 / 12 (91.7%)`** |
| **Multimodal Vision-QA / MNIST / GUI / Voice** | `5/5`, `0.954`, `1.0`, `9.6 ms` | `1/5`, `0.954` | `5/5`, `0.954`, `1.0`, `10.1 ms` | **`5/5`, `0.954`, `1.0`, `9.21 ms`** |
| **BDH Paraphrase Recall & Live QA** | `L16=4/12`, `0/8->4/8` | `L16=5/12` | **`L16=10/12`, `Hyb=11/12`** | **`L16=9/12`, `Hyb=11/12`, `0/8->4/8`** |

---

## 5. Phase-II Autonomous Research: NeDO · EwokOS · LA-AHE (`2026-12-07` — Pure C11 + Controlled Audits)

> **Epistemic Boundary**: All public benchmark scores in Section 0 & Section 4 remain strictly measured on the released `v1.1-r12b` weights (`ama10_best.bin`). The Phase-II systems, learned-optimization, and LA-AHE results below were newly implemented in Pure C11 [`src/`](src/) (`0` warnings, `SRC_PY=0`) and verified via independent controlled ablations & finite-difference checks.

### 5.1 NeDO Learned Optimization & EwokOS Low-Resource Runtime (`Pure C11`)
- **Exact Arbitrary-`K` Generic BPTT & Dynamic Top-`K` MoE (`PART 1 & 6`, [`ama10_model.c`](src/model/ama10_model.c), [`ama10_gpu_kernels.c`](src/kernels/ama10_gpu_kernels.c))**:
  - Replaced hardcoded `Loop=2` backward with checkpointed generic `K = 1..8` BPTT + strict causal training guard (`in_train_accum` disables global `rel_dH` stop) + general `1 <= K_e <= E` MoE router Jacobian.
  - Strict FP32 Finite-Difference check (`exp_stage1_verify.exe`): **`K=1: E_g=2.72e-3`, `K=2: 3.66e-3`, `K=3: 2.87e-3`, `K=4: 3.77e-3`**, **`TopK=1/3: 3.91e-3`, `TopK=3/3: 4.29e-3` (`EXACT_PASS`)**.
- **Pure C11 NeDO Causal Cross-Step Latent RSI Controller (`PART 2`, `--nedo-ctrl`)**:
  - Controlled 3-seed ablation (`A..E`, scalar/grouped/channel) proved scalar cross-step control beats per-channel (`D:scalar 7.8006 < D:grouped 7.8299 < D:channel 7.8863`) and beats fixed `alpha=0.30` (`7.8425 ± 0.0925`) with **`E:scalar = 7.7874 ± 0.0773 (-0.055 nats)`** and **`C:scalar = 7.7925 ± 0.0363` (`2.5×` lower variance)**; causal proxy-gradient `Q_psi` improved **`100%`** of unseen batches at `eta=0.10` (`dL=-0.0266`, honest degradation at `eta=0.50: +0.1844`).
  - Implemented directly on GPU in Pure C11 (`k_nedo_step_fwd` / `k_nedo_step_bwd`) with **`5.72e-09` step-0 equivalence to `0.30`** and **exact Extended-State BPTT FD `E_g = 2.107e-04` (`K=3`, `EXACT_PASS`)**; verified live on `276.9M` `Loop=2 (24L)` training at **`2,085 tok/s` (`5,002 / 6,140 MB` VRAM, `composite = 0.7109`, `math=1.000`, `code=1.000`)**.
- **EwokOS-Inspired GPU-Resident Decode & VMM Lifecycle (`PART 7`, [`ama10_gpu_kernels.c`](src/kernels/ama10_gpu_kernels.c), [`ama10_vmm.c`](src/memory/ama10_vmm.c))**:
  - Added fused QKV decode GEMV (`k_qkv_gemv_bf16`), **zero-D2H GPU-resident Top-`K` MoE decode**, and **loop-aware phase-indexed KV-Cache** (`+0 MB` at `Loop=1`, `+20 MB` at `Loop=2`, `+38 MB` at `Loop=3`):
    - **`Loop=1 (16L)`**: `155.7 ->` **`229.4 tok/s`** (**`+47.3%`** over previous KV-cache, `2.59×` vs `O(T^2)`, exact token parity).
    - **`Loop=2 (24L)`**: **`171.6 tok/s`** (**`2.78×`** speedup, faster than old `Loop=1`!).
    - **`Loop=3 (32L)`**: **`140.1 tok/s`** (**`3.13×`** speedup).
  - Added VMM DMA pin/event guard (`owner_count == 0 && pending_events == 0`), **16 MB chunked streaming weight lerp** (eliminating `1.1 GB` peak malloc), and **full RSI Rollback Transaction `Omega_t`** (`theta + 8-bit AdamW + opt_step + BDH + RNG + cursor`, bit-exact `0.00e+00` restore) + exhaustive `argmax` alpha search.
- **BDH Local Plasticity, Lazy Decay Fix, Coarse Query & Direct Fusion (`PART 3 & 4`, [`ama10_bdh.c`](src/runtime/ama10_bdh.c))**:
  - Fixed `dt > 100000` zeroing bug (`decay=0.99999 @ dt=100001 -> 0.367874, err=0.00e+00`).
  - Added **C11 NeDO Adaptive Local Plasticity** (breaking the stability-plasticity frontier: `1-shot MSE = 0.00001`, `fact revision = 0.9994`, AND highest `200-step retention = 0.8274` vs `0.7951–0.8083` fixed Delta) and **2-Level Coarse-Cluster Index** (**`2.51×–2.74×` faster** full query across `N=1K..16K`, `32-fact cos = 0.9794–0.9983`).
  - Verified **Direct In-Forward BDH Gated Fusion (`Delta L_M = +5.2889 nats`, `Acc 3.37% -> 98.88%`)** and **Causal Value Head `V_psi` Stopping (`98.93%` at `1.35 avg loops` vs `2.58` for naive `rel_dH` — `1.91×` fewer loops!)**.
- **Weight Optimizer, Differentiable Physics `G(X)` & OpenCL Audit (`PART 5.1, 7.6, 8`)**:
  - 3-seed weight optimizer study: **`Muon-Hybrid (NS-5)` (`7.4544 ± 0.0236`, `ppl 1727`)** beat both equal-step `AdamW` (`7.8654`, `ppl 2606`) AND equal-wall-clock 590-step `AdamW` (`7.7408`, `ppl 2300`, **`-24.9%` PPL**); simple `NeDO-Scale AdamW` gave only marginal `-0.029 nats` with higher variance (`±0.054`).
  - Self-supervised differentiable physics `G(X)` (Route B, zero teacher trajectories): **`AMA-10 NeDO Physics (K=4)`** matched `GD (K=20)` single-step energy (`G=0.984`) at **`4.1×` speedup (`4.75 vs 19.46 ms`)**, while honestly noting slight 10-step closed-loop rollout overshoot (`19.38` vs `18.03` without multi-step unrolling).
  - OpenCL vs strict FP32 cuBLAS (`1024^3`): CUDA `5,835.6 GF/s`, RTX 4050 OCL `2,114.7 GF/s` (`R=0.362, fp16=0, sg=0`), Intel Iris Xe OCL `463.1 GF/s` (`R=0.079, fp16=1, sg=1, max_err=8.05e-7`).

### 5.2 LA-AHE: Adaptive Hierarchical Byte Encoding & Autonomous Semantic Cognition
- **Pure C11 Lossless Byte + Disjoint Trusted Protocol Codec ([`ama10_runtime.c`](src/runtime/ama10_runtime.c)) & LA-AHE Engine ([`ama10_laahe.c`](src/runtime/ama10_laahe.c))**:
  - Separates raw bytes (`0..255`, NUL/UTF-8/Emoji/invalid-octet lossless `Decode(Encode(x)) == x`) from disjoint trusted protocol IDs (`256..319`), eliminating the `<|sys|>` prompt-spoofing hijack observed on legacy `v1.1-r12b`.
  - Pure C11 LA-AHE engine implements H-Net Cosine Router + `L_ratio`, EwokOS compact CSR packing (`U_batch`), exact Causal EMA Dechunking (Forward, Reverse-Mode BPTT `FD E_g = 1.39e-04`, and bit-exact Streaming `err = 0.00e+00`), low-rank Sherman-Morrison ByteFlow coding-rate increment, and FP32 multi-label Bernoulli JS divergence.
- **Controlled `A00..A16` Findings (`MEASURED` on Real Multilingual/Dialect/Code/Math UTF-8 Bytes)**:
  - **Mathematical Certifications**: Prefix Invariance **`0.00e+00`** across all 6 chunkers, Streaming Parity **`1.49e-07`**, Smooth EMA BPTT FD **`E_g = 6.459e-08` (`EXACT_PASS`)**.
  - **Label Dropout (`A01`)**: `p = 50%–75%` eliminated tag dependency (**`R_dep: 11.3% -> 0.0%`**, `D_tag = 0.0pp`) and lifted plain-prompt accuracy **`43.8% -> 50.0%`**.
  - **Unified BPB Matrix (Equal Raw Bytes `491 KB`, Random Init)**: **`A12 Joint All Boundaries (H-Net + Bernoulli JS + ByteFlow + BLT Entropy)`** achieved the **#1 best byte-level BPB (`4.7066`)**, beating uncompressed Pure Byte (`A05 = 4.7368`), Fixed Patch (`A06 = 4.8742`), H-Net (`A07 = 4.8004`), ByteFlow (`A10 = 4.7290`), and BLT (`A11 = 4.7760`) at **`1.84×` lower FLOPs/byte (`4.86 vs 8.92 MF/B`, `R=4.44`, `U_b=0.81`)** with positive gradient alignment (`cos(lm,rat)=+0.09, cos(lm,sem)=+0.13`). (Honest boundary: at tiny `491 KB` scale, pretrained BPE `A00` still starts lower at `3.3563` BPB due to baked merge statistics, but exhibits `5.2×` EN-vs-Hakka/Code disparity and spoof vulnerability; Stage-1 `A16` Bolmo retrofitting on frozen `v1.1-r12b` reached `5.04 BPB` in 200 steps and requires full Stage-2 joint unfreezing at scale.)

### 5.3 Phase-3: Unified Native Architecture Scaling, Pure C11 GPU Muon & LA-AHE (`2026-12-07`)
- **Pure C11 GPU Production Integrations (`src/`, `SRC_PY=0`, `0` Compiler Warnings, All 9 C11 Self-Tests PASS in `9.5s`)**:
  - **Pure C11 GPU Muon-Hybrid NS-5 (`--muon --muon-nedo-scale`, [`ama10_gpu_kernels.c`](src/kernels/ama10_gpu_kernels.c), [`ama10_model.c`](src/model/ama10_model.c))**: Exact nonlinear 8-bit AdamW slice codebook + 5-step quintic Newton-Schulz via cuBLAS right-Gram trick (`19×` fewer SwiGLU FLOPs) with **`+0.0 MB` extra VRAM** (reusing `m->logits`, `5,000.5 / 6,140 MB` on `276.9M`). Controlled C11 benchmark on real AMA-10 tokens: **`Muon+NeDO-Scale` (`val_ppl 3367.5`) beat equal-step `8-bit AdamW` (`3707.3`, `-9.2%`) and 200-step `AdamW` (`3933.6`, `-14.4%`)** with bit-exact `Omega_t` rollback (`restore_diff=0.00e+00`, `post_step_w_diff=1.49e-08`).
  - **Pure C11 Native GPU LA-AHE Engine (`--mode laahe`, [`ama10_laahe_gpu.h`](src/include/ama10_laahe_gpu.h), [`ama10_laahe_gpu.c`](src/model/ama10_laahe_gpu.c))**: End-to-end byte+protocol (`V=320`) causal conv -> `A12` dynamic boundary router -> CSR chunking -> `K=2` recursive causal transformer core -> exact reverse-mode BPTT Causal EMA Dechunking -> Muon NS-5 on RTX 4050 (`prefix_diff = 2.09e-07`, `FD_Eg = 2.31e-03`). Trained `3.56M` from scratch on real `16.50 MB` multilingual UTF-8 in **`25.4s`** (`88,973 B/s`, `1,456 MB` VRAM) -> **`Locked Holdout BPB = 3.3282`** (`R=4.34`, `TTFT=2.10 ms`, `488.4 Bytes/s`).
  - **Causal Value Stopping `V_psi` (`--value-stop`) & Disjoint Dev/Locked-Test RSI**: Integrated into Pure C11 decode and RSI trust-region selection (`ama10_main.c`).
- **Controlled Phase-3 Research Results (`MEASURED`, Honest Positive & Negative Findings)**:
  - **Multi-Step Unrolled Self-Supervised Physics `G(X)` (`H=1..16`, zero teacher solver)**: Completely solved 20-step closed-loop rollout overshoot — **`H=16` reached `20st_G = 5.82`** (`41.2×` lower energy than `H=1` `239.58`, **`3.72×` lower than `GD K=20` `21.65`**, `3.64×` lower penetration, **`3.64×` faster `105.6 vs 384.1 ms`**).
  - **LA-AHE Scaling Law (`0.5 -> 15.0 MB` zero-repetition real UTF-8)**: `gap(A12 - A00 BPE)` more than halved (`+1.6483 -> +0.7769 BPB`, power-law exponent `alpha=0.121` vs `0.064`); at equal compute (`57.76 TFLOPs`), **`A12 (4.0327)` led all byte models** (`A07 4.0569`, `A05 4.1105`, `1.81×` fewer FLOPs than `A05`); at equal wall-clock (`115.1s`), `A07 H-Net (3.4325, 1.44× faster than Pure Byte)` beat Python `A12 (3.6703)`, confirming production routing should stay fused in C11 GPU kernels.
  - **Joint Compute Budget `Q(R, K)`**: Under Pure Byte's budget (`6.98M FLOP/B`), `LA-AHE (R=4, K=1)` cuts compute `1.71×` (`4.07M`), and reinvesting savings into `LA-AHE+NeDO (R=4, K=2)` (`5.63M`) improves algorithmic reasoning (`AlgBPB 2.7717 -> 2.7473`), while over-compressing (`R=6`) degrades both.
  - **276.9M Causal `Q_psi`, `V_psi`, and Real NL BDH Fact Revision**: `Q_psi` reached `Pearson_r=+0.4642, SignAcc=87.5%` across 4 domains; `V_psi` cleanly separated `Easy=1.00` vs `Hard=2.10` loops with zero labels; **readout-level (`h_final_norm`) zero-shot BDH fusion** across 24 unseen EN/ZH/Cross-lingual revisions yielded `Hebbian Append (-0.143) < Base (+0.254) < Fixed-Delta (+0.301) < NeDO Adaptive (+0.611, 2.41× margin)` (resolving the Layer-4 frozen-backbone bottleneck `41.7%`).
  - **276.9M Phase-3 Candidate Acceptance Gate**: Training `ama10_cand_p3_muon` with `Muon NS-5 + NeDO Loop=2 + 50% Label Dropout FormatSpread + 2-Round Disjoint RSI` lifted plain-prompt `Q_plain` **`0.0% -> 20.8% (+20.8 pp)`** (`R_dep 100.0% -> 66.7%`), improved Hakka BPB (`3.097 -> 3.088`), `ARC-E norm` (`37.25% -> 37.84%`), `LAMBADA` (`12.09% -> 12.42%`), and all 3 Locked-Test RSI holdouts (`2/2` promoted). However, because `muon_lr_mult=8.0x` on a converged checkpoint slightly regressed overall Macro BPB (`2.2532 -> 2.2746`), 6-bench mean (`34.58% -> 34.13%`), and open-ended fluency, **the protected baseline `v1.1-r12b` (`ama10_best.bin`, SHA256 `a1caf667bbcc9475...`) remains untouched and active**.

---

## 6. Build & Run Pure C11 Engine From Source

Requires `gcc` (MinGW-w64 on Windows or GCC/Clang on Linux) and NVIDIA CUDA 12 runtime libraries (`nvcuda.dll`, `cublas64_12.dll`, `nvrtc64_120_0.dll`) — or OpenCL 1.2+ for `ama10_opencl.c`. Zero `nvcc`, zero Python in `src/`:

```powershell
mingw32-make -C src all

# Full Pure C11 self-test (all 9 checks: ggml_gallocr + BDH + Byte Codec + CPU/GPU LA-AHE + 1M VMM)
.\src\build\ama10_engine.exe --resume --ckpt runs/ama10_data/ama10_best.bin --test --spot-only --multimodal

# Adaptive Looped Latent Depth + Pure C11 NeDO Controller + Causal Value Stopping + Muon-Hybrid NS-5
.\src\build\ama10_engine.exe --resume --ckpt runs/ama10_data/ama10_best.bin --think-loops 2 --nedo-ctrl --value-stop 0.15 --spot-only

# Native Pure C11 GPU Byte-Level LA-AHE (A12 + K=2 + Muon NS-5) Training & Streaming Generation
.\src\build\ama10_engine.exe --mode laahe --test --laahe-bytes runs/ama10_data/laahe_utf8_p3.txt --laahe-steps 1000 --laahe-out runs/ama10_data/ama10_laahe_a12_p3.bin
```

---

## 7. Roadmap (Next Scaling Cycle)

- **Large-Scale Fresh Pretraining (`Shard-3` / `PT6+`) with Calibrated Muon-Hybrid (`1–2×` fine-tune LR, `6–8×` pretrain LR) & Label Dropout (`p=50%`)**: Scaling fresh pretraining beyond `150M+` tokens with deep multi-paragraph global multilingual & Chinese regional dialect corpora while eliminating FormatSpread tag dependency without hurting open-ended fluency.
- **Multi-Hundred-MB Native Pure C11 GPU LA-AHE (`A12`) Scaling**: Scaling `ama10_laahe_gpu.c` (`D=512..768`) past `50 MB -> 500 MB+` raw UTF-8 streams to close the remaining byte-vs-BPE BPB crossover.
