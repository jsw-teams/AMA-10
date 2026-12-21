# AMA-10

[![Pure C11](https://img.shields.io/badge/language-C11-blue.svg)](#)
[![Zero PyTorch](https://img.shields.io/badge/dependencies-Zero%20PyTorch-brightgreen.svg)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

**AMA-10** 是一个零 PyTorch 依赖、纯 C11（AVX2+FMA / OpenMP）实现的边缘端原生全模态（**Any-to-Any**：文本 + 图像 + 语音）与广覆盖多语言基础模型训练/推理一体化框架。架构综合 **2025–2026 前沿研究突破**，支持从随机权重起步训练、全链路解析反向传播校验、流式多模态数据加载、多教师 Logits 蒸馏、纯 C GRPO（RLVR）与原生 2-bit 三值端侧导出。

- **技术架构论文级规范**：[docs/AMA-10_ARCHITECTURE.md](docs/AMA-10_ARCHITECTURE.md)
- **最新量化生产门禁审计报告**：[docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md)
- **HuggingFace 模型与 Alpha 验证权重**：`https://huggingface.co/toewpq/AMA-10`

---

## 核心技术突破（2025–2026 综合）

1. **零分词器全模态动态分块 (OS-DC)**：参考 *H-Net (arXiv:2507.07955)* 与 *H-Net++*，采用 **264 词表（原始 UTF-8 字节 + 8 个模态控制符）** 与原始连续图像 Patch / 波形 Frame 输入，由端到端可微余弦边界路由器与因果 EMA 反分块动态压缩冗余流，Embedding 体积缩小 **1000×**，天然支持 50–100+ 语种零 OOV。
2. **Delta-Latent 混合骨干 (DLRB)**：每 4 层采用 **3 层谱稳定 Gated DeltaNet**（L2 归一化键，$O(1)$ 矩阵状态联想擦除与覆写）+ **1 层 GQA（QK-Norm + RoPE）**。
3. **自适应循环深度潜空间推理**：参考 *Huginn / Recurrent Depth (NeurIPS 2025)*，支持测试时动态扩展循环次数 $R$（如训练 $R=2$、推理 $R=4 \sim 8$），以潜空间计算深度换取参数容量。
4. **单骨干统一 AR + 条件整流流匹配 (Rectified Flow)**：参考 *PITA / FUDOKI / AR-Omni / UniFlow-Audio*，同一骨干同时执行多语文本自回归与图像/语音连续速度场预测（支持 Heun 2 阶 ODE 直接输出 `.ppm` 图像与 `.wav` 音频）。
5. **纯 C 原生 Muon + AdamW、QuEST/b1.58 QAT 与 RLVR 引擎**：2D 矩阵走 5 步 Newton-Schulz 正交化 **Muon** 优化器，内置 **Walsh-Hadamard 旋转（QuEST）** + **BitNet b1.58 三值 STE 训练** + **多教师 Forward/Reverse KL 蒸馏** + **纯 C GRPO 可验证奖励强化学习**。

---

## 发布状态（诚实量化门禁审计）

| 发布维度 | 状态 | 说明 |
| :--- | :---: | :--- |
| **纯 C11 框架引擎 (`v0.1.0-framework`)** | **READY** | 零警告编译、AVX2+FMA/OpenMP 加速（CPU 实测 `4,871 omni-steps/s`）、75/75 张量解析反向传播 + KL 蒸馏数值梯度校验 100% 通过、2-bit 端侧导出（`3.63 MB -> 0.288 MB`）。 |
| **已发布权重 (`v0.1.0-alpha-nano`)** | **ALPHA 验证版** | 在真实 20 语种文本 + CIFAR-10 图像 + LibriSpeech 语音上单机 CPU 从随机权重跑通训练与 GRPO（实测见 [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md)），尚未达到对齐主流大模型的 `v1.0` 集群预训练生产指标（`BPB <= 1.10 / PSNR >= 24 dB / RLVR >= 80%`）。 |

---

## 快速开始

### 1. 编译与全套校验（含数值梯度校验）

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

### 2. 拉取 HuggingFace 多语言/图像/语音数据并打包 `.ama10d`

```bash
export HF_TOKEN="hf_your_token_here"   # PowerShell: $env:HF_TOKEN = "hf_..."
python tools/fetch_hf_data.py --out-dir data --patch-side 4 --audio-dim 32
```

### 3. 从随机权重训练、GRPO 对齐、严格审计与多模态生成

```bash
# 训练 AMA-10-Nano（启用原生 b1.58 QAT + QuEST FWHT）并导出 2-bit 端侧权重
./build/ama10 train --preset nano --data data/ama10_train.ama10d --steps 200 --depth 2 --qat --quest \
  --out build/ama10_nano.ama10 --export-q build/ama10_nano.ama10q

# 纯 C GRPO 可验证奖励后训练
./build/ama10 rlvr --ckpt build/ama10_nano.ama10 --steps 12 --depth 2 --out build/ama10_nano.ama10

# 执行严格生产门禁审计
./build/ama10 audit --ckpt build/ama10_nano.ama10 --val data/ama10_val.ama10d --depth 2 --report docs/AUDIT_REPORT.md

# 测试时循环深度扩展 (R=4) 全模态生成（文本 + PPM图像 + WAV音频）
./build/ama10 generate --ckpt build/ama10_nano.ama10 --prompt "AMA-10:" --depth 4 \
  --ppm build/sample.ppm --wav build/sample.wav
```
