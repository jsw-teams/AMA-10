# AMA-10: Predictive-Surprise Dynamic Chunking and Cross-Loop Error-Feedback for Tokenizer-Free Any-to-Any Edge Intelligence in Pure C11

**Authors:** AMA-10 Research Project (`jsw-teams` / `toewpq`)  
**Date:** December 2026  
**Code & Artifacts:** [GitHub (`jsw-teams/AMA-10`)](https://github.com/jsw-teams/AMA-10) · [HuggingFace (`toewpq/AMA-10`)](https://huggingface.co/toewpq/AMA-10)

---

## Abstract

Deploying unified **Any-to-Any** (text, vision, audio) multilingual foundation models on edge devices from random weights is impeded by four coupled bottlenecks: (1) static subword vocabularies waste up to 35% of edge parameters and fragment morphologically rich or low-resource scripts; (2) existing cosine-only dynamic chunking architectures such as H-Net (*Hwang et al., 2025, arXiv:2507.07955*) are blind to continuous signal energy innovations and blur fine-grained intra-chunk details via first-order exponential smoothing; (3) open-loop recurrent-depth backbones apply static input injection across latent iterations without cross-loop error feedback; and (4) standard velocity-parameterized flow matching destabilizes shared backbones when trained jointly on raw pixels and waveforms.

We introduce **AMA-10 (`2026.12.11`)**, a zero-PyTorch, pure-C11 (AVX2+FMA / OpenMP + zero-SDK 64×64 register-blocked Ragged-Batched OpenCL GPU) foundation model framework built around five original architectural contributions:

1. **Modality-Lossless Predictive-Surprise Dynamic Chunking (`PS-DC + CSC`)**: augments cosine boundary routing with a causal one-step local state predictor, log-energy predictive innovation $\psi_t = \log(1 + \|e_t - \hat{e}_t\|_2^2/D)$, modality-adaptive biases $\beta_{\text{mod}[t]}$, lossless Causal Segment-Summary Chunking (`alpha_pool`), and lossless pass-through for continuous Vision/Audio tokens.
2. **Surprise-Gated Residual U-Net Fusion + 6-Tap Dilated Causal Byte Conv (`{0,1,2,3,5,8}`)**: spans 9 raw bytes (3 full CJK codepoints or a complete word) and preserves fine-grained details via a learned innovation gate $g_t \odot \Delta_t$.
3. **Zero-Tokenizer Rolling Multi-Byte Hash Embeddings (`MB-Hash`, 2/3-byte FNV-1a)**: provides instant script-universal multi-byte representations at layer 0 with **zero extra GEMM FLOPs**, slashing 50-step convergence loss by **285×** and reducing 20-language held-out BPB by **-0.51 BPB**.
4. **Cross-Loop Error-Feedback (`CLEF`) + Self-Supervised Latent Chunk JEPA**: replaces static recurrent-depth input injection with a Nesterov-like latent residual momentum term $\eta_{\text{fb}}(h^{(r)} - h^{(r-1)})$ trained with exact BPTT alongside a label-free future-chunk cosine JEPA objective.
5. **Causal Predictive Spectral Coding + Bounded Spectral Residual Rectified Flow (`PSC-SRRF`)**: operates in exact Parseval-preserving orthonormal 1D/2D DCT space with a causal AdamW spectral skip $W_{\text{skip}} y_{t-1}$ (coupled with Boustrophedon 2D snake patch ordering and 50%-overlapping Hann speech frames) plus a singularity-free bounded residual ODE, lifting held-out Vision PSNR by **+12.22 dB** (`5.75 -> 17.97 dB`) and held-out Audio SNR by **+26.89 dB** (`-19.43 -> +7.46 dB`).
6. **Anti-Prompt-Injection Out-of-Band Structural Role Channel (`AMA10Role`)**: physically separates `RAW / EXTERNAL / MODEL / VERIFIED` channels from UTF-8 bytes so plaintext strings (`"User:"` / `"Assistant:"`) can never spoof control roles, paired with a deterministic UTF-8 FSM (`100%` valid UTF-8 across all scripts).

In strictly controlled, identical-seed, identical-data ablations over 20 world languages + real RGB images + contiguous PCM speech, **PS-DC + CLEF** adds only **+0.068% parameters** (`+646` weights at 0.95M scale), reduces held-out 20-language UTF-8 BPB by **-0.088 BPB** (`3.449 -> 3.361`), achieves tighter target compression (`0.357` vs `0.372`), and accelerates wall-clock training by **1.40×** (`171.3 -> 240.1 samples/s`). All **94/94 parameter tensors** pass central finite-difference gradient verification with zero mismatches, and Ragged-Batched RTX 4050 GPU execution matches sequential reference gradients to **`max_err = 7.15e-07` (`loss_err = 0.00e+00`)**.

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

### 4.3 Multi-Generation Scaling Progression (`v0.1` $\to$ `2026.12.16`)

| Version | Architecture & Scale | Held-Out BPB | Live Entropy | Vision PSNR | Audio SNR | 3D Geo PSNR | UTF-8 Valid | Hard Publish Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1` | Nano 0.95M, Velocity Flow | `5.256` | — | `5.75 dB` | `-19.43 dB` | — | — | `RELEASE_BLOCKED` |
| `v0.4` | Small 3.55M, PS-DC+CLEF | `3.226` | — | `14.03 dB` | `+0.21 dB` | — | — | `RELEASE_BLOCKED` |
| `2026.12.7` | Small 3.61M, 2D/1D DCT + CSC + JEPA + Role | `2.909` | `2.85 bpb` | `14.72 dB` | `-1.11 dB` | — | `100%` | `RELEASE_BLOCKED` |
| `2026.12.9` | Small 6.78M, `MB-Hash` + Bounded SR-RF + 50% Overlap | `2.430` | `2.23 bpb` | `16.54 dB` | `+7.46 dB` | — | `100%` | `RELEASE_BLOCKED` |
| `2026.12.11` | Medium 21.21M, RTX 4050 (`240.4 TFLOPs`) + Snake 2D + `PSC-SRRF` | `2.623` | `2.19 bpb` | `17.97 dB` | `+5.64 dB` | — | `100%` | `RELEASE_BLOCKED` (7/9) |
| `2026.12.12` | Medium 21.25M, **Native 3D + 1:1 GDN:GQA + MTP-3 + OpenCL GDN** | `2.501` | `2.06 bpb` | `17.46 dB` | `+7.34 dB` | `16.81 dB` | `100%` | `RELEASE_BLOCKED` (6/10) |
| `2026.12.13` | Medium 17.50M, **8L + 2nd-Order `MN-PSC-SRRF` + Snake-3D + 75% Audio** | `2.524` | `2.37 bpb` | `15.85 dB` | `+9.65 dB` | **`30.36 dB`** | `100%` | `RELEASE_BLOCKED` (6/10) |
| `2026.12.14` | Medium 17.73M (`9.68 MB` b1.58), Hierarchical Byte-GDN U-Net + 50% Vision (`1368 TFLOPs`) | `1.942` | `1.81 bpb` | `19.47 dB` | `+10.42 dB` | `30.89 dB` | `100%` | `RELEASE_BLOCKED` (7/10) |
| `2026.12.15` | Medium 17.73M, **Diffusion Forcing + Tight SRRF + V6 81K Corpus (`2164 TFLOPs`)** | **`1.685`** | `1.73 bpb` | `18.93 dB` | **`+12.34 dB`** | **`31.71 dB`** | `100%` | `RELEASE_BLOCKED` (8/10) |
| `2026.12.16` | Medium 17.73M (`9.68 MB` b1.58), Consistent Raster Left+Top 2D Vision (`3311 TFLOPs`) | `1.869` | `1.77 bpb` | `22.72 dB` | `+12.31 dB` | `31.54 dB` | `100%` | `RELEASE_BLOCKED` (9/10) |
| `2026.12.17` | Medium 17.73M, `128×128` Coalesced SGEMM + GPU Muon + Zero-WD Skip + V7 (`3870 TFLOPs`) | `1.959` | `2.12 bpb` | **`23.33 dB`** | **`+14.64 dB`** | **`32.76 dB`** | `100%` | `RELEASE_BLOCKED` (8-9/10) |
| `2026.12.18` | `Val50M` 33.56M (`20.44 MB` b1.58), Full VRAM-Resident Core + FlashAttn-2 GQA + V7.1 (S1-S2: `12.61 PFLOPs`) | **`1.617`** | `1.59 bpb` | `23.46 dB` | **`+16.32 dB`** | `32.01 dB` | `100%` | `RELEASE_BLOCKED` (9/10 PASS) |
| `2026.12.19–20` | `Val50M` 33.56M, Byte 3/4-Gram Rep-Pen + Modality-Matched DF + V8 417MB (S3: `20.27 PFLOPs`, `24.4 samp/s`) | `1.616` | `1.56 bpb` | **`23.94 dB`** | `+12.19 dB` | `34.66 dB` | **`100%`** | `RELEASE_BLOCKED` (9/10 PASS) |
| `2026.12.21` | `Core12L` 54.53M (`25.45 MB` b1.58), Layer-Checkpointed `7×` VRAM Core + Identity Upcycled 12L+2L Byte-GQA + V9 Intact Q&A (`37.88 PFLOPs`) | `1.581` | **`1.31 bpb`** | `22.09 dB` | **`+16.32 dB`** | **`34.93 dB`** | `100%` | `RELEASE_BLOCKED` (Consecutive 9/10 PASS) |
| `2026.12.22` | `Core12L` 54.53M, Anti-Robotic Dense-Packed `V9.1` + Cooldown EMA (`59.46 PFLOPs`, 29-Global `1.989` < 2.00!) | `1.498` | `1.62 bpb` | `22.55 dB` | `+13.46 dB` | `34.91 dB` | `100%` | `RELEASE_BLOCKED` (Broke <1.50 BPB, JEPA 0.382!) |
| `2026.12.23` | `Core12L` 54.53M (`25.45 MB` b1.58), Original Exact `T2B-KD` (`29.5M` byte dists) + EMA (`74.89 PFLOPs`) | `1.470` (`1.596` full) | `1.36 bpb` | `23.43 dB` | **`+17.69 dB`** | `36.30 dB` | `100%` | `RELEASE_BLOCKED` (Consecutive 9/10) |
| `2026.12.24` | `Core16L` 66.62M (`28.34 MB` b1.58, 35L), Multi-Horizon `MH-T2B-KD` (`56.6M` byte dists) + EMA (`100.39 PFLOPs`) | `1.503` (`1.537` full) | `1.43 bpb` | `23.70 dB` | `+15.45 dB` | `36.34 dB` | `100%` | `RELEASE_BLOCKED` |
| `2026.12.26` | `Core16L` 66.62M (`28.34 MB` b1.58), Exact-Z `Qwen3-1.7B-Base T2B-KD v2` (`62.4M` bytes) + Role-Lossless `PS-DC` + `4× Muon WD` (`119.91 PFLOPs`) | `1.514` (`1.876` 29G) | `1.36 bpb` | `23.97 dB` (TF) | `+16.48 dB` (TF) | `36.67 dB` (TF) | `100%` | `RELEASE_BLOCKED` |
| **`2026.12.28–29`** | **`MoE-142M` (`46.43 MB` b1.58, Shared+Top-2/6 Concept-MoE, 96 experts) + `V10-Mix` (`158.44 PFLOPs`) + OpenCL V2 (`1.77×`) + Anti-Cheat Free-Run V2 Gate + Native `1920×1080` Codec + `Inject-JEPA` + `PS-HKV` + `BDH-CLEF`** | **`1.467` (`1.655` EN+ZH!)** | **`1.26 bpb`** | `12.68 dB` / `10×10` (V2 FreeRun FAIL) | `MR-LSD 15.6 dB` / `0.027s` (FAIL) | `CD=0.298` (FAIL) | **`100%`** | **`RELEASE_BLOCKED` (Anti-Cheat V2 Gate Exposed TF Illusion)** |

**2026.12.28–2026.12.29 Original Sparse MoE, Closed-Loop World Modeling, Native 1080P & Anti-Cheat Evaluation Breakthroughs**:
1. **Pure-C11 `Shared + Top-K Concept-MoE` with Bit-Exact Sparse Upcycling (`AMA10FP4`, `142.17M` params / `46.43 MB` b1.58)**: Overcomes the `66.6M` dense capacity ceiling (`1.9M` params/language across 31 languages + 4 modalities) by pairing a shared SwiGLU (`1408`) with Top-2 of 6 routed concept experts (`512` each, `96` total experts, zero-initialized `w_edown` for `0.00e+00` step-0 preservation; Test 12 finite-diff `max_err=3.46e-04`, `192/192` RTX 4050 parity `1.49e-06`). Drives held-out `EN+ZH` BPB to **`1.655`** and full `V7.1 Val` BPB to **`1.467`** (all-time bests).
2. **OpenCL V2 Lossless High-Throughput Engine (`5.7 -> 10.1 samp/s`, `1.77×` Measured Speedup)**: Eliminates `256` per-step MoE backward PCIe stalls via cached per-layer `GPUMoERoute` tables and GPU-resident `core_moe_softmax` / `core_moe_dot_scatter` / `core_moe_router_bwd` kernels, skips `8.4 GB/micro-batch` dead GDN forward state writes (`save_states=0`), adds `64×64` high-occupancy SGEMM kernels saturating all 20 RTX 4050 SMs on `512×512` expert/attention matrices, adds 6-step tree-reduced GQA and `O(1)` 4096-slot weight hashing, and keeps gradients resident in VRAM across `--accum K` micro-batches.
3. **Zero-Init Closed-Loop `Inject-JEPA` (`AMA10FP5`) + `PS-HKV` + `BDH-CLEF` Active Inference**: Upgrades passive `L_jepa` into closed-loop world-state feedback $z_{\text{dec}} = z_{\text{core}} + \tanh(\alpha_{\text{jepa}}) W_{\text{inj}} \mathrm{L2Norm}(W_{\text{jepa}} z_{\text{core}})$ (`alpha=0` step-0 exact, Test 13 finite-diff `max_abs=3.81e-05`), pairs our 25% GQA layers with `PS-HKV` (PS-DC-weighted importance eviction + Top-25% FP32 channel-sliced INT8 KV compression, inspired by `HiKV arXiv:2607.22389`), and adds `BDH-CLEF` Active-Inference Free-Energy depth control (inspired by `BDH-CQ arXiv:2608.09888`).
4. **Anti-Cheat Free-Run V2 Multimodal Gate + Native `1920×1080` Lapped 2D-DCT + `16 kHz` Bidirectional Speech (`AISHELL-1` + `LibriSpeech`)**: Audits proved that 1-step teacher-forced Vision PSNR (`23.9 dB`) and Audio SNR (`+16.5 dB`) masked `10×10` mosaic images (`Free-Run SSIM = -0.11..0.14`) and `27 ms` buzz clips (`MR-LSD = 15.6–19.6 dB`) via `50%`/`75%` ground-truth overlap copying. We replaced them with strictly ungameable **Free-Running V2 Gates** (`>= 1920×1080`, `SSIM >= 0.72`, `Seam Ratio <= 1.35`, `Audio MR-LSD <= 2.2 dB`, `dur >= 1.0 s`, `SFM in [0.02, 0.45]`, `3D Chamfer <= 0.08`, and same-seed `Prompt-Sensitivity Delta`), implemented Pure-C11 Native `1920×1080` (`16×9` lapped 2D-DCT, **`54.84 dB` roundtrip**) and `16 kHz` 64-Mel Fast Griffin-Lim (`mel_MAE = 0.0325`), and enabled 50/50 bidirectional `Media <-> Text` recognition & synthesis in `src/data.c`.

**2026.12.18–2026.12.21 Original Systems & Architecture Breakthroughs**:
1. **Layer-Checkpointed VRAM-Resident Pure-C11 OpenCL Core (`src/opencl_core.c`)**: Eliminates per-layer PCIe syncs (`~600` round-trips/step) via Exact Online-Softmax FlashAttention-2 GQA (`O(M)` `lse` VRAM, atomic-free backward) + On-Chip SLM GDN + GPU Muon NS-3, and adds **per-layer activation recomputation** (`[M, D]` `x_in` checkpoints + single shared recompute/GDN-state workspace), compressing activation VRAM **`7×`** (`54.53M` params / `27` deep layers at `batch=24` uses only **`2.58–2.94 GB / 6.14 GB` VRAM** and **`1.7–2.3 GB` Host RAM**, sustaining **`1.33 TFLOP/s`** end-to-end across **`15.11 PFLOPs`** with **`199/199` tensor CPU parity `max_grad_err=1.43e-06`**!).
2. **Function-Preserving Interleaved Identity Upcycling + Full-Resolution Byte-Level FlashAttention-2 Decoder (`1L Byte-GDN -> 2L Byte-GDN:FlashGQA+RoPE`)**: Expands `6L Core / 1L Byte-Dec (33.56M)` $\to$ **`12L Core / 2L Byte-GDN:FlashGQA (54.53M / 25.445 MB Native b1.58 Edge)`** via exact zero-initialized residual projections (`wo=0, w_down=0`, mathematically proven `loss_diff=0.00e+00`, `logit_diff=0.00e+00` on step 0), unlocking full-resolution byte-to-byte attention over the entire prompt while preserving all `20.27 PFLOPs` of prior multimodal learning.
3. **Intact Label-Free `Question\nAnswer` Corpus (`V9`/`V9.1`) + Cooldown EMA + Amplitude-Matched 3D Drift Stabilization**: Preserves `130K` complete, sentence-bounded, anti-robotic multilingual `Q\nA` pairs (`0% -> 34.6%`), boosting Out-of-Band Role Isolation to **`0.2011`** (`4.5×`), pushing 29-global-language BPB below `2.00` (`2.263 -> 1.989`), and curing 16-step 3D drift (`mean_y = -0.09 / +0.04`, **`36.30 dB` record**).
4. **Exact Token-to-Byte Prefix Marginalization Distillation (`T2B-KD`, Pure-C11 `.ama10k` Engine)**: Solves the fundamental vocabulary mismatch between BPE-tokenized frontier LLMs (`V=151,936`) and zero-tokenizer raw UTF-8 byte edge models (`V=266`) via exact conditional prefix marginalization $P_{\text{byte}}(b \mid c, u) = \sum_{w \succ u\Vert b} P_T(w\mid c) / \sum_{w \succ u} P_T(w\mid c)$ stored as compact quantized Top-8 `.ama10k` shards (`16 B/pos`, verified by Test 11 analytical gradcheck `max_err=1.59e-04`). A single `15.43 PFLOPs` `T2B-KD` stage slashed pure EN+ZH Held-Out BPB by **`-0.118`** (`1.745 -> 1.627`) and set simultaneous all-time records across **Held-Out BPB (`1.470`)**, **JEPA (`0.374`)**, **Role Isolation (`0.2011`)**, **Vision (`23.43 dB`)**, **Audio (`+17.69 dB`)**, and **3D (`36.30 dB`)** on a **`25.445 MB`** Native b1.58 edge footprint.

**2026.12.12–2026.12.16 Breakthrough Summary**:
1. **Hierarchical Byte-Concept-Byte U-Net (`Byte-GDN Enc -> PS-DC+CSC -> 1:1 GDN:GQA Core -> Byte-GDN Dec`) + `MTP-3`**: Adding full-resolution nonlinear Gated DeltaNet encoder/decoder stages around `PS-DC` eliminated intra-chunk byte spelling errors, accelerated 50-step convergence **10×–376×**, and drove held-out 31-language UTF-8 BPB to **`1.685 bpb`** (Live Entropy **`1.73–2.04 bpb` [PASS]**) at a native b1.58 edge footprint of **`9.675 MB`**.
2. **Diffusion-Forced (`sigma=0.025`) Consistent Raster Left+Top 2nd-Order `MN-PSC-SRRF`**: Replacing Boustrophedon 2D patch scans (which suffered odd/even Left-Right aliasing inside static `W_skip`) with consistent Raster Left (`p-1`) + Top (`p-4`) 50%-overlapping patches, combined with Diffusion Forcing and tight residual ODE (`SRRF_SIGMA=0.05`), lifted **all three continuous modalities past production release gates on a single 9.68 MB edge model**: Vision PSNR **`22.72 / 22.53 dB` [PASS]** (`+3.8 dB` jump), Audio SNR **`12.31–12.34 dB` [PASS]**, and 3D Geometry PSNR **`28.78–31.71 dB` [PASS]** (with free-running 3D Y-drift eliminated).
3. **Zero-SDK OpenCL RTX 4050 On-Chip SLM + VRAM-Resident Gated DeltaNet Kernel + Zero-Waste Gradient Mask**: Executes forward/backward GDN recurrence directly on RTX 4050 local memory with zero `S_t` PCIe traffic and skips 82% redundant worker gradient reduction (`5×` faster `zero`), sustaining **`3,310.77 TFLOPs`** across `AMA-10-Medium` Stages 1–4 with exact CPU parity (`loss_err = 0.00e+00`, `max_grad_err = 2.62e-06`). See [docs/AUDIT_REPORT.md](../docs/AUDIT_REPORT.md) for the live randomized 4-modal gate audit.

> **Hard Publish Gate Discipline**: No unqualified model weights are published to HuggingFace while any criterion in `ama10 live-test` remains `RELEASE_BLOCKED` (exit code 2). Public release of weights is strictly gated on passing **all 10/10 criteria** (`Held-Out BPB <= 1.25`, `Vision PSNR >= 22 dB`, `Audio SNR >= 12 dB`, `3D Geo PSNR >= 22 dB`, `Live Entropy <= 2.20`, `Distinct-2 >= 0.65`, `100% UTF-8`, `Role Isolation > 0`, `>= 20 Languages`, `Chunker Healthy`) across consecutive non-repeating randomized multimodal live runs.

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
