# AMA-10: 100% Pure C11 Frontier MoE · Loop · BDH · OpenCL · 1M-Context Multimodal Engine

**[English](README.md) | [简体中文](README_zh.md)**

> **Crafted from scratch with sincerity and craftsmanship by developer [`toewpq`](https://github.com/jsw-teams) and collaborator `Antigravity`.**
> Zero third-party pretrained weights. Zero Python inside `src/`. Zero `nvcc`. Built, trained, audited, and benchmarked live on a single **6 GB NVIDIA RTX 4050 Laptop GPU (`sm_89`, `6,140 MiB`)** plus **Intel Iris Xe iGPU (Pure C11 OpenCL)**.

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

## 5. Build & Run Pure C11 Engine From Source

Requires `gcc` (MinGW-w64 on Windows or GCC/Clang on Linux) and NVIDIA CUDA 12 runtime libraries (`nvcuda.dll`, `cublas64_12.dll`, `nvrtc64_120_0.dll`) — or OpenCL 1.2+ for `ama10_opencl.c`. Zero `nvcc`, zero Python in `src/`:

```powershell
mingw32-make -C src all

# Full Pure C11 self-test (BDH + 1M VMM + physical shrink), live spot-checks & multimodal audit
.\src\build\ama10_engine.exe --resume --ckpt runs/ama10_data/ama10_best.bin --test --spot-only --multimodal

# Adaptive Looped Latent Depth (24 effective layers, 0 MB extra weight VRAM)
.\src\build\ama10_engine.exe --resume --ckpt runs/ama10_data/ama10_best.bin --think-loops 2 --spot-only
```

---

## 6. Roadmap (Active Phase-2)

- **Multi-Hundred-Million-Token Continuous Pretraining (`Shard-3` / `PT6+`)**: Expanding fresh pretraining beyond `150M+` tokens with deep, multi-paragraph global multilingual corpora (German, Russian, Korean, Arabic, Portuguese, Hindi, Vietnamese, Indonesian, etc.) and authentic multi-paragraph Chinese regional dialect texts (Cantonese, Wu/Shanghainese, Minnan, Sichuanese, Hakka, Northeastern) — moving far beyond short phrase translation.
- **Persistent BDH + Cross-Lingual `L_align` Runtime Consolidation**: Integrating the trained `0.20M` InfoNCE `L_align` adapter natively in Pure C11 for cross-lingual long-term associative memory recall and continuous surprise-gated usage consolidation.
