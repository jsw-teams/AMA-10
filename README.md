# AMA-10

[![Pure C11](https://img.shields.io/badge/language-C11-blue.svg)](#)
[![Zero PyTorch](https://img.shields.io/badge/dependencies-Zero%20PyTorch-brightgreen.svg)](#)
[![AVX2+FMA OpenMP](https://img.shields.io/badge/kernels-AVX2%2BFMA%20%2B%20OpenMP-blueviolet.svg)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

**AMA-10** 是一个零 PyTorch 依赖、纯 C11（AVX2+FMA / 16 线程并行 Mini-Batch）实现的边缘端原生全模态（**Any-to-Any**：文本 + 图像 + 语音）与广覆盖多语言基础模型训练/推理一体化框架。架构综合 **2025–2026 前沿研究突破**，支持从随机权重起步训练、全链路解析反向传播校验、高速流式多模态数据加载、多教师 Logits 蒸馏、纯 C GRPO（RLVR）与原生 2-bit 三值端侧导出。

- **原创研究论文（PS-DC + CLEF + 严格消融实测）**：[paper/AMA10_PSDC_CLEF_PAPER.md](paper/AMA10_PSDC_CLEF_PAPER.md)
- **技术架构规范**：[docs/AMA-10_ARCHITECTURE.md](docs/AMA-10_ARCHITECTURE.md)
- **最新量化生产门禁审计报告**：[docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md)
- **HuggingFace 模型与验证权重**：`https://huggingface.co/toewpq/AMA-10`

---

## 核心技术突破（2025–2026 综合）

1. **零分词器全模态动态分块 (OS-DC)**：参考 *H-Net (arXiv:2507.07955)* 与 *H-Net++*，采用 **264 词表（原始 UTF-8 字节 + 8 个模态控制符）** 与原始连续图像 Patch / 波形 Frame 输入，由端到端可微余弦边界路由器与因果 EMA 反分块动态压缩冗余流，Embedding 体积缩小 **1000×**，零 OOV 原生支持全球多语。
2. **Delta-Latent 混合骨干 (DLRB)**：每 4 层采用 **3 层谱稳定 Gated DeltaNet**（L2 归一化键，$O(1)$ 矩阵状态联想擦除与覆写）+ **1 层 GQA（QK-Norm + RoPE）**。
3. **自适应循环深度潜空间推理**：参考 *Huginn / Recurrent Depth (NeurIPS 2025)*，支持测试时动态扩展循环次数 $R$（如训练 $R=2$、推理 $R=4 \sim 8$），以潜空间计算深度换取参数容量。
4. **单骨干统一 AR + JiT/PITA 干净流形 ($x_1$) 整流流匹配**：参考 *JiT / PITA (2025–2026)*，连续图像与语音头直接预测干净流形 $\hat{x}_1 = \tanh(f_\theta(x_\tau, \tau \mid c))$，消除传统速度场预测的高斯噪声干扰，配合 Heun 2 阶 ODE 直接合成 `.ppm` 图像与 `.wav` 音频。
5. **纯 C 并行 Muon + AdamW、渐进式 QuEST/b1.58 QAT 与 GRPO RLVR**：16 线程并行 Mini-Batch 工作克隆 + AVX2/FMA 并行 Newton-Schulz **Muon** 优化器（相比单样本单线程提速 **>100×**），支持先 FP32 收敛再切入 **QuEST FWHT + BitNet b1.58 三值 QAT**。

---

## 迭代实测进展（严格无泄露官方 Held-Out 审计）

在 **15,500 条真实训练 / 1,000 条官方测试** 20 语种文本（`papluca/language-identification`）+ 真实 RGB 图像（`uoft-cs/cifar10`）+ 连续峰值归一化真实人声（`LibriSpeech`）上的持续迭代实测：

| 迭代版本 | 规模（b1.58 端侧体积） | Held-Out 20语 BPB | Held-Out Vision PSNR | Held-Out Audio SNR | H-Net 压缩比 | RLVR 通过率 | 生产门禁结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1` (`Nano`, 200步) | 0.95M (`0.29 MB`) | `5.256` | `5.75 dB` | `-19.43 dB` | `0.284` | `0.0%` | Alpha 验证 |
| `v0.2` (`Nano`, 400×16) | 0.95M (`0.29 MB`) | `3.983` | `8.99 dB` | `-2.84 dB` | `0.380` | `0.0%` | Alpha 验证 |
| `v0.3` (`Small`, H-Net 1200×16) | 3.55M (`0.97 MB`) | **`3.135`** | `13.08 dB` | `+0.07 dB` | `0.363` | **`66.7%`** | Beta 验证 |
| **`v0.4` (`Small`, 原创 PS-DC+CLEF + RTX 4050, 800×16)** | **3.55M (`0.97 MB`)** | `3.226` | **`14.03 dB`** | **`+0.21 dB`** | **`0.350`** | **`66.7%`** | **Beta 验证（PSNR/SNR/压缩比新高）** |
| **v1.0 生产目标** | `val50m / edge1b` | **`<= 1.10`** | **`>= 24.0 dB`** | **`>= 15.0 dB`** | `0.15~0.70` | **`>= 80.0%`** | 需 VRAM 常驻长程预训练 + 多教师蒸馏 |

> **当前发布状态**：
> - **纯 C11 框架引擎 (`v0.3.0-framework`)**：**READY**（零警告编译、16 线程并行 AVX2+FMA、75/75 张量 + KL 蒸馏梯度校验全过、渐进式 QAT + GRPO 全闭环）。
> - **模型权重 (`ama10_small_v0.3`)**：**验证爬坡中（未达 v1.0 生产阈值）**——单机 CPU 约 8 分钟内已把 20 语种 BPB 从 `5.26` 压至 `3.135`、Vision PSNR 提至 `13.08 dB`、Audio SNR 提升 `+19.5 dB`、未见 RLVR 任务通过率升至 `66.7%`（零分词器下已能自发按中文冒号输出完整 3 字节 UTF-8 汉字与规范 JSON 闭合）；下一阶段重点是接入 **无 SDK 动态 OpenCL RTX 4050 GPU 后端** 与 **多教师 Logits 蒸馏**，将 `val50m` 档位推过全部 v1.0 生产门禁。

---

## 快速开始

### 1. 编译与全套校验（含 75/75 数值梯度校验）

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

### 2. 高速直链拉取 HuggingFace 多语 / 图像 / 语音数据

```bash
# 在环境变量或本地 .env 中配置 HF_TOKEN
python -u tools/fetch_hf_data.py --out-dir data --patch-side 4 --audio-dim 32 --text-rows 15000 --vision-rows 80 --audio-rows 45
```

### 3. 16 线程并行渐进式 QAT 训练、GRPO 对齐与严格生产审计

```bash
./build/ama10 train --preset small --data data/ama10_train.ama10d --steps 600 --batch-size 16 --depth 2 \
  --progressive-qat --lr-muon 0.015 --lr-adamw 0.003 \
  --out build/ama10_small_v0.3.ama10 --export-q build/ama10_small_v0.3.ama10q

./build/ama10 rlvr --ckpt build/ama10_small_v0.3.ama10 --steps 24 --group-size 8 --depth 2 \
  --out build/ama10_small_v0.3.ama10 --export-q build/ama10_small_v0.3.ama10q

./build/ama10 audit --ckpt build/ama10_small_v0.3.ama10 --val data/ama10_val.ama10d --depth 2 --report docs/AUDIT_REPORT.md
```
