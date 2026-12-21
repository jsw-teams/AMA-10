# AMA-10: Predictive-Surprise Dynamic Chunking and Cross-Loop Error-Feedback for Tokenizer-Free Any-to-Any Edge Intelligence in Pure C11

**Authors:** AMA-10 Research Project (`jsw-teams` / `toewpq`)  
**Date:** December 2026  
**Code & Artifacts:** [GitHub (`jsw-teams/AMA-10`)](https://github.com/jsw-teams/AMA-10) · [HuggingFace (`toewpq/AMA-10`)](https://huggingface.co/toewpq/AMA-10)

---

## Abstract

Deploying unified **Any-to-Any** (text, vision, audio) multilingual foundation models on edge devices from random weights is impeded by four coupled bottlenecks: (1) static subword vocabularies waste up to 35% of edge parameters and fragment morphologically rich or low-resource scripts; (2) existing cosine-only dynamic chunking architectures such as H-Net (*Hwang et al., 2025, arXiv:2507.07955*) are blind to continuous signal energy innovations and blur fine-grained intra-chunk details via first-order exponential smoothing; (3) open-loop recurrent-depth backbones apply static input injection across latent iterations without cross-loop error feedback; and (4) standard velocity-parameterized flow matching destabilizes shared backbones when trained jointly on raw pixels and waveforms.

We introduce **AMA-10**, a zero-PyTorch, pure-C11 (AVX2+FMA / OpenMP + zero-SDK dynamic OpenCL GPU) foundation model framework built around three original architectural contributions:

1. **Predictive-Surprise Dynamic Chunking (PS-DC)**: augments cosine boundary routing with a causal one-step local state predictor, log-energy predictive innovation $\psi_t = \log(1 + \|e_t - \hat{e}_t\|_2^2/D)$, and modality-adaptive threshold biases $\beta_{\text{mod}[t]}$.
2. **Surprise-Gated Residual U-Net Fusion**: preserves fine-grained UTF-8 multi-byte, visual edge, and acoustic transient details inside compressed chunks via a learned elementwise innovation gate $g_t \odot \Delta_t$.
3. **Cross-Loop Error-Feedback (CLEF)**: replaces static recurrent-depth input injection with a Nesterov-like latent residual momentum term $\eta_{\text{fb}}(h^{(r)} - h^{(r-1)})$ trained with exact BPTT.

In strictly controlled, identical-seed, identical-data ablations over 20 world languages + real RGB images + contiguous PCM speech, **PS-DC + CLEF** adds only **+0.068% parameters** (`+646` weights at 0.95M scale), reduces held-out 20-language UTF-8 Bits-Per-Byte (BPB) by **-0.088 BPB** (`3.449 -> 3.361`), achieves tighter target compression (`0.357` vs `0.372` for target `0.35`), and accelerates end-to-end wall-clock training by **1.40×** (`171.3 -> 240.1 samples/s`). All 83/83 parameter tensors pass numerical finite-difference gradient verification with zero mismatches.

---

## 1. Motivation: Beyond Static Cosine Chunking (`arXiv:2507.07955`)

H-Net (*Hwang, Wang, and Gu, 2025*) demonstrated that end-to-end dynamic chunking over raw bytes can match or exceed BPE Transformers. However, deploying dynamic chunking to **unified continuous-and-discrete omni-modal edge streams** exposes three fundamental limitations of pure cosine routing:

1. **Scale-Invariance Blindness on Continuous Modalities**: Cosine dissimilarity $c_t = \frac{1}{2}(1 - \cos(q_t, k_{t-1}))$ is invariant to vector norm. In raw audio waveforms and continuous image patches, sudden acoustic onsets or high-contrast luminance steps pointing in similar directions produce small $c_t$ despite high information content.
2. **Mid-Character UTF-8 Fragmentation**: Multi-byte UTF-8 sequences (e.g., 3-byte CJK, Devanagari, or Thai codepoints) transition between distinct byte value ranges (`0xE0..0xEF` $\to$ `0x80..0xBF`). Static angle differences fire false boundaries mid-character even when continuation bytes are highly predictable from local context.
3. **Intra-Chunk Detail Blurring & Open-Loop Recurrence**: Inside skipped steps ($p_t \ll 1$), H-Net's causal EMA upsampler $\tilde{z}_t = p_t \bar{z}_t + (1 - p_t)\tilde{z}_{t-1}$ exponentially attenuates high-frequency local details. Meanwhile, static recurrent-depth injection $u^{(r)} = \text{Norm}(h^{(r)} + \gamma x_{\text{prelude}})$ lacks cross-iteration error feedback to accelerate latent fixed-point convergence.

---

## 2. Method: AMA-10 Original Contributions

### 2.1 Predictive-Surprise Dynamic Chunking (PS-DC)

Given the local causal-Conv1D encoded omni-stream $e_0, \dots, e_{T-1} \in \mathbb{R}^D$ with per-step modality tags $m_t \in \{\text{TEXT}, \text{VISION}, \text{AUDIO}\}$, PS-DC introduces a lightweight depthwise causal one-step state predictor ($2D + D$ parameters):

$$\hat{e}_{t,d} = b_{\text{pred}, d} + w_{\text{pred}, d, 0}\, e_{t-1, d} + \mathbb{I}(t \ge 2)\, w_{\text{pred}, d, 1}\, e_{t-2, d}, \qquad \Delta_t = e_t - \hat{e}_t$$

The log-energy predictive surprise scalar $\psi_t$ captures both directional and amplitude innovation:

$$E_t = \frac{1}{D}\sum_{d=0}^{D-1} \Delta_{t,d}^2, \qquad \psi_t = \log(1 + E_t) \ge 0$$

PS-DC combines predictive surprise, normalized cosine dissimilarity $c_t = \frac{1}{2}(1 - \hat{q}_t \cdot \hat{k}_{t-1})$, and a **modality-adaptive compression bias** $\beta_{m_t}$:

$$p_t = \sigma\!\Big(\gamma_s \cdot \psi_t + \gamma_c \cdot (2c_t - 1) + \beta_{m_t}\Big), \qquad b_t = \mathbb{I}(p_t \ge 0.5)$$

**Modality-Aware Compression Prior**: Raw UTF-8 text bytes exhibit high multi-byte redundancy ($\beta_{\text{TEXT}} = -0.05$), whereas continuous visual patches ($48\text{-D}$) and acoustic frames ($32\text{-D}$) are already dense local aggregates ($\beta_{\text{VISION}} = \beta_{\text{AUDIO}} = +0.65$). This prevents early-training collapse of visual/acoustic tokens while encouraging ~3× byte compression on multilingual text.

### 2.2 Surprise-Gated Residual U-Net Fusion

After the deep Delta-Latent Recurrent Backbone processes the $M \le T$ selected chunks and the causal EMA dechunker upsamples $\hat{z} \in \mathbb{R}^{M \times D} \to \tilde{z} \in \mathbb{R}^{T \times D}$, PS-DC fuses three explicit pathways via an elementwise innovation gate:

$$g_{t,d} = \sigma\!\big(w_{\text{sgate}, d}\,\Delta_{t,d} + b_{\text{sgate}, d}\big), \qquad o_t = \text{RMSNorm}\!\big(e_t + W_{\text{dec}}\tilde{z}_t + g_t \odot \Delta_t\big)$$

Crucially, gradients from **all three output objectives** (UTF-8 AR cross-entropy, Vision Rectified Flow, Audio Rectified Flow) propagate directly through both $g_t \odot \Delta_t$ and the EMA router $p_t$ into the causal state predictor $W_{\text{pred}}$ and modality biases $\beta_{m_t}$.

### 2.3 Cross-Loop Error-Feedback (CLEF)

AMA-10's core backbone stacks $L$ hybrid layers (3:1 **Gated DeltaNet** with L2-normalized keys for $O(1)$ spectrally-stable associative memory + 1 **GQA with QK-Norm & RoPE**) iterated $R$ times in latent space. For iterations $r \ge 1$, CLEF injects the cross-loop state velocity:

$$u^{(r)} = \text{RMSNorm}\!\Big(h^{(r)} + \gamma_{\text{inj}}\, x_{\text{prelude}} + \eta_{\text{fb}}\big(h^{(r)} - h^{(r-1)}\big)\Big)$$

We derive and implement exact reverse-mode BPTT across all $R$ loops using a dual-adjoint recursion $(\nabla h_{\text{curr}}, \nabla h_{\text{skip}})$, verified numerically across all 83 parameter tensors.

### 2.4 Singularity-Free Clean-Manifold ($x_1$) Rectified Flow + Progressive QuEST/b1.58

For continuous RGB patches and normalized PCM audio frames $x_1 \in [-1, 1]^P$, rather than predicting unbounded noise velocity $v = x_1 - \epsilon$, AMA-10 directly predicts the bounded clean manifold $\hat{x}_1 = \tanh(\text{MLP}([x_\tau; o_t + \phi(\tau)]))$ trained with MSE $\|\hat{x}_1 - x_1\|_2^2$, and integrates Heun 2nd-order ODE trajectories using clamped straight-line velocity $v = (\hat{x}_1 - x_\tau) / \max(1 - \tau, 0.15)$. All 2D hidden matrices are trained with **Muon** (5-step quintic Newton-Schulz orthogonalization) and progressive **QuEST FWHT + BitNet b1.58** ternary STE quantization.

---

## 3. Systems Architecture: Pure C11 + Zero-SDK OpenCL RTX 4050 Backend

AMA-10 requires **zero PyTorch / Python runtime** for training, alignment, or edge deployment:
- **CPU Engine**: Portable ISO C11 (`-Wall -Wextra -Wpedantic`), 8-wide AVX2+FMA inner kernels, 16-thread OpenMP worker-clone mini-batching (shared read-only master weights + thread-private gradient reduction), and parallelized Newton-Schulz Muon updates (**>100× faster** than single-sample scalar baseline).
- **Zero-SDK Dynamic OpenCL GPU Backend**: Loads `OpenCL.dll` / `libOpenCL.so` at runtime via `LoadLibraryA` / `dlopen` (zero external SDK headers), auto-selects discrete NVIDIA/AMD GPUs, and compiles tiled $16 \times 16$ shared-local-memory SGEMM kernels. On an **NVIDIA GeForce RTX 4050 Laptop GPU (20 SMs, 6 GB VRAM)**, $512^3$ SGEMM achieves **`255.7 GFLOP/s`** (inclusive of PCIe transfer) with **`3.10e-06`** max error vs CPU.

---

## 4. Experimental Verification & Controlled Ablations

### 4.1 Exact Analytical Gradient Verification
Every operator in AMA-10—including PS-DC causal predictor, surprise log-energy router, surprise-gated fusion, CLEF $R=2$ BPTT, Gated DeltaNet state recurrence, GQA+QK-Norm+RoPE, JiT $x_1$-Flow, and Forward+Reverse KL Distillation—is verified against central finite differences:
- **Full Model Gradcheck**: **83 / 83 tensors passed (0 mismatches)**.
- **Forward+Reverse KL Distillation Gradcheck**: max error **`7.57e-04`**.

### 4.2 Controlled Ablation: Classic H-Net (`arXiv:2507.07955`) vs. AMA-10 `PS-DC + CLEF`
Trained from identical random seed (`20261221`) on identical disjoint HuggingFace omni-shards (**15,500 train / 1,000 official held-out test records** spanning 20 languages from `papluca/language-identification`, real RGB images from `uoft-cs/cifar10`, and contiguous peak-normalized PCM speech from `LibriSpeech`) for 300 steps $\times$ batch 16 (4,800 omni sequences), `AMA-10-Nano` (`d_model=128`, `R=2`):

| Configuration | Params | Wall Time (Throughput) | Held-Out 20-Lang BPB | Dynamic Chunk Ratio (Target 0.35) | Held-Out UTF-8 Prompt Pass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classic H-Net (`--no-psdc`) | 950,441 | 28.03 s (`171.3 samp/s`) | `3.449` | `0.372` | 1 / 2 (empty on ZH prompt) |
| **AMA-10 `PS-DC + CLEF` (Ours)** | 951,087 (`+0.068%`) | **19.99 s (`240.1 samp/s`, 1.40×)** | **`3.361` (-0.088)** | **`0.357`** | **2 / 2 (fluent multi-byte)** |

### 4.3 Multi-Generation Scaling Progression (`v0.1` $\to$ `v0.4`)

| Iteration | Architecture & Scale (b1.58 Edge) | Held-Out 20-Lang BPB | Vision PSNR | Audio SNR | Dynamic Chunk Ratio | RLVR Pass Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v0.1` | Nano 0.95M (`0.29 MB`), Velocity Flow | `5.256` | `5.75 dB` | `-19.43 dB` | `0.284` | `0.0%` |
| `v0.2` | Nano 0.95M (`0.29 MB`), JiT $x_1$-Flow | `3.983` | `8.99 dB` | `-2.84 dB` | `0.380` | `0.0%` |
| `v0.3` | Small 3.55M (`0.97 MB`), H-Net (1200×16) | **`3.135`** | `13.08 dB` | `+0.07 dB` | `0.363` | **`66.7%`** |
| **`v0.4`** | **Small 3.55M (`0.97 MB`), PS-DC+CLEF + RTX 4050 (800×16)** | `3.226` | **`14.03 dB`** | **`+0.21 dB`** | **`0.350`** (exact!) | **`66.7%`** |

**OpenCL RTX 4050 Telemetry**: Over the 800-step `v0.4` run, the zero-SDK OpenCL backend executed **930,477 GPU kernel launches (14.33 TFLOPs)** with zero numerical failures, and validated **`AMA-10-Val50M` (27.09M params, 6.72 MB native b1.58 edge)** over 2,280 GPU launches (83.33 GFLOPs, 4-step loss `5.936 -> 5.299`). Profiling further revealed that single-sequence PCIe lock contention under 16 OpenMP threads slows small matrices (`d=256`); accordingly, the production auto-offload threshold is set to `>= 20M FMAs` (`val50m`/`edge1b`), keeping small models on 16-core AVX2+FMA while saturating the RTX 4050 on large layers. See [docs/AUDIT_REPORT.md](../docs/AUDIT_REPORT.md) for the live quantitative gate audit.

---

## 5. Honest Limitations & Path to v1.0 Frontier Production Gates

While our pure-C11 framework, analytical autograd, OpenCL GPU kernels, and PS-DC+CLEF architecture are verified and open-source ready, achieving frontier **v1.0 production weight gates** (`20+ Lang BPB <= 1.10`, `Vision PSNR >= 24 dB`, `Audio SNR >= 15 dB`, `RLVR >= 80%`) requires scaling beyond single-laptop minutes of pretraining:
1. **Data Scale**: Scaling from 15k sentences (~12 MB) to 500 MB–10 GB of balanced 50–100+ language UTF-8 corpora, high-resolution paired vision-language data, and mel/codec-aligned speech streams.
2. **Model & GPU Compute Scale**: Keeping full model state resident in VRAM on `AMA-10-Val50M` (27M params / 6.7 MB native b1.58 edge) and `AMA-10-Edge1B` (1.05B params / 220 MB native b1.58 edge) with multi-teacher Top-K logits distillation and long-horizon GRPO RLVR.

---

## 6. Reproducibility Commands

```bash
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure
./build/ama10 gpu-test

# Reproduce controlled H-Net vs PS-DC+CLEF ablation
./build/ama10 train --preset nano --data data/ama10_train.ama10d --steps 300 --batch-size 16 --depth 2 --no-psdc --out build/ablation_hnet.ama10
./build/ama10 train --preset nano --data data/ama10_train.ama10d --steps 300 --batch-size 16 --depth 2 --out build/ablation_psdc.ama10
```
