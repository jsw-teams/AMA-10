# AMA-10

[![Pure C11](https://img.shields.io/badge/language-C11-blue.svg)](#)
[![Zero PyTorch](https://img.shields.io/badge/dependencies-Zero%20PyTorch-brightgreen.svg)](#)
[![AVX2+FMA OpenMP](https://img.shields.io/badge/kernels-AVX2%2BFMA%20%2B%20OpenMP-blueviolet.svg)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0-orange.svg)](LICENSE)

**AMA-10** 是一个零 PyTorch 依赖、纯 C11（AVX2+FMA / 16 线程并行 Mini-Batch + 零 SDK OpenCL RTX 4050 GPU）实现的边缘端原生全模态（**Any-to-Any**：文本 + 图像 + 语音 + **3D 彩色点云几何**）与广覆盖多语言（**31 语种实测**）基础模型训练/推理一体化框架。架构综合 **2025–2026 前沿研究突破**，支持从随机权重起步训练、全链路 140/140 张量解析反向传播校验、高速流式 4 模态 `.ama10d` v2 数据加载、多教师 Logits 蒸馏、纯 C GRPO（RLVR）与原生 2-bit 三值端侧导出（`< 10 MB` 端侧体量）。

- **原创研究论文（PS-DC + CLEF + 严格消融实测）**：[paper/AMA10_PSDC_CLEF_PAPER.md](paper/AMA10_PSDC_CLEF_PAPER.md)
- **技术架构规范**：[docs/AMA-10_ARCHITECTURE.md](docs/AMA-10_ARCHITECTURE.md)
- **最新量化生产门禁审计报告**：[docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md)
- **HuggingFace 模型与验证权重**：`https://huggingface.co/toewpq/AMA-10`

---

## 核心原创突破（AMA-10 `2026.12.17`）

1. **层级式「字节-概念-字节」U-Net (`Byte-GDN Enc -> PS-DC+CSC -> 1:1 GDN:GQA Core -> Byte-GDN Dec`)**：全分辨率非线性 **Byte-GDN 编解码层** + **1:1 交替混合 `GDN:GQA`** + **多步字节规划 (`MTP-3`)**，原生 b1.58 端侧体量仅 **`9.675 MB`**（`Val50M` 18 层 16 头扩容版为 **`21.88 MB`**）。
2. **零权重衰减因果跳跃矩阵 + 扩散强迫二阶谱域流 (`Zero-WD Diffusion-Forced MN-PSC-SRRF`)**：将因果谱域跳跃矩阵 (`w_skip` / `w_skip2`) 从 AdamW 权重衰减中解耦（保护 75% 重叠语音移位算子与 50% 重叠光栅 2D 左+上视觉算子不被侵蚀），配合 `V7`（251K 条 31 语种四模态语料），使三大连续模态**全部创下历史新高并大幅击穿生产门禁**：
   - **Held-Out 2D Vision PSNR：`23.33 dB` / `22.56 dB`（`>= 22.0 dB` [PASS]）**
   - **Held-Out Audio Flow SNR：`+14.64 dB`（`>= 12.0 dB` [PASS]，较 `12.34 dB` 跃升 `+2.30 dB`）**
   - **Held-Out 3D Geometry PSNR：`32.76 dB`（`>= 22.0 dB` [PASS]，自由滚动 3D 曲面点云形态连贯无漂移）**
3. **128×128 合并访存 OpenCL SGEMM + VRAM 常驻 GPU Muon Newton-Schulz + 单次上传流水线反向传播**：在纯 C11 零 SDK 动态 OpenCL 后端实现 8×8 微块寄存器分块（64 FMA/步）、100% Warp 合并全局访存与 GPU 常驻 Muon NS-3，使优化器耗时暴降 **12.4×**（`2,070 ms -> 167 ms`），`batch=32` 端到端训练吞吐提升 **2.5×**（`6.3 samples/s`，累计 **`3,870 TFLOPs`**）。
4. **跨循环误差反馈 (`CLEF`) + 无标签潜空间 JEPA（降至 `0.439`）+ 带外防提示词注入角色通道 (`AMA10Role`)**：零 `"User:"`/`"Assistant:"` 明文标签，100% 合法 UTF-8 与物理级角色隔离。

---

## 迭代实测进展（严格随机不重复 4 模态硬门禁 `ama10 live-test`）

> **硬发布门禁原则（绝不发布不合格权重）**：版本按 `YYYY.MM.<更新次数>` 递增；`ama10 live-test` 每次以不同随机种子抽取未见多语提示词、未见图像、未见语音与未见 3D 几何实测，**任意一项未达标即返回 `RELEASE_BLOCKED`（退出码 `2`），严禁将模型权重上传至 HuggingFace**。

| 版本 | 规模 / 关键架构迭代 | Held-Out BPB | Live 预测熵 | Vision PSNR | Audio SNR | 3D Geo PSNR | UTF-8 | 硬发布门禁结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1` | Nano 0.95M, 传统速度场流 | `5.256` | — | `5.75 dB` | `-19.43 dB` | — | — | `RELEASE_BLOCKED` |
| `2026.12.7` | Small 3.61M, DCT + CSC + JEPA + 角色隔离 | `2.909` | `2.85 bpb` | `14.72 dB` | `-1.11 dB` | — | `100%` | `RELEASE_BLOCKED` |
| `2026.12.9` | Small 6.78M, `MB-Hash` + 有界 SR-RF + 50% 重叠语音 | `2.430` | `2.23 bpb` | `16.54 dB` | `+7.46 dB` | — | `100%` | `RELEASE_BLOCKED` |
| `2026.12.11` | Medium 21.21M, RTX 4050 + 蛇形 2D + AdamW `PSC-SRRF` | `2.623` | `2.19 bpb` | `17.97 dB` | `+5.64 dB` | — | `100%` | `RELEASE_BLOCKED` (7/9) |
| `2026.12.12` | Medium 21.25M, **原生 3D + 1:1 GDN:GQA + MTP-3 + OpenCL GDN** | `2.501` | `2.06 bpb` | `17.46 dB` | `+7.34 dB` | `16.81 dB` | `100%` | `RELEASE_BLOCKED` (6/10) |
| `2026.12.13` | Medium 17.50M, **8L + 二阶 `MN-PSC-SRRF` + 连续曲面 3D + 75% 语音** | `2.524` | `2.37 bpb` | `15.85 dB` | `+9.65 dB` | **`30.36 dB`** | `100%` | `RELEASE_BLOCKED` (6/10) |
| `2026.12.14` | Medium 17.73M (`9.68 MB` b1.58), 层级 Byte-GDN U-Net + 50% 视觉 (`1368 TFLOPs`, 4200×16) | `1.942` | `1.81 bpb` | `19.47 dB` | `+10.42 dB` | `30.89 dB` | `100%` | `RELEASE_BLOCKED` (7/10) |
| `2026.12.15` | Medium 17.73M, **Diffusion Forcing + 紧化 SRRF + V6 81K 语料 (`2164 TFLOPs`, 6600×16)** | **`1.685`** | `1.73 bpb` | `18.93 dB` | **`+12.34 dB`** | **`31.71 dB`** | `100%` | `RELEASE_BLOCKED` (8/10) |
| `2026.12.16` | Medium 17.73M (`9.68 MB` b1.58), Raster Left+Top 2D 视觉对齐 (`3311 TFLOPs`, 10200×16) | `1.869` | `1.77 bpb` | `22.72 dB` | `+12.31 dB` | `31.54 dB` | `100%` | `RELEASE_BLOCKED` (9/10) |
| **`2026.12.17`** | **Medium 17.73M, 128×128 合并 SGEMM + GPU Muon + 零衰减 Skip + V7 251K (`3870 TFLOPs`)** | `1.959` *(V7 `2.075`)* | `2.12 bpb` | **`23.33 dB`** | **`+14.64 dB`** | **`32.76 dB`** | **`100%`** | **`RELEASE_BLOCKED` (8-9/10)** |
| **生产发布门禁** | **全指标实测合格** | **`<= 1.25`** | **`<= 2.20 bpb`** | **`>= 22.0 dB`** | **`>= 12.0 dB`** | **`>= 22.0 dB`** | **`100%`** | **`RELEASE_APPROVED` 方可发布权重** |

> **当前诚实状态**：
> - **纯 C11 4 模态框架与 RTX 4050 OpenCL 引擎 (`2026.12.17`)**：**READY**（零警告编译、9/9 单测全过、140/140 张量解析梯度校验与批处理 GPU 等价性误差 `2.62e-06`；128×128 合并访存 SGEMM + GPU Muon NS-3 提速 **2.5×**）。
> - **生产模型权重**：**`RELEASE_BLOCKED`（三大连续模态全部创历史新高并大幅过线：Vision `23.33 dB` PASS、Audio `14.64 dB` PASS、3D `32.76 dB` PASS；未上传 HuggingFace）**。
> - **核心瓶颈与 `2026.12.18+` 攻坚计划**：实测直面真相——`17.73M (d=384, 6L)` 模型在 31 语种全新 `V7` 语料上仍出现严重的多语容量干扰与表达碎裂（Held-Out BPB `1.959~2.149`，远未达到 `<= 1.25` 与主流大模型的深度理解、共情与连贯表达），且当前 RTX 4050 (`15.9 TFLOP/s` 峰值) 因逐层 PCIe CPU↔GPU 往返仅发挥了 `~0.7%` 算力 (`117 GFLOP/s`)。下一代 **`AMA-10 2026.12.18`** 将彻底重构 **全 VRAM 常驻 OpenCL Core（RMSNorm + RoPE + GQA + GDN + SwiGLU + Residual 全程零 PCIe 往返，目标提速 8×–15×）**，释放 RTX 4050 真实算力，并扩容至 **`AMA-10-Val50M (39.61M, d=512, 16 头×32 维, 18 层, 21.88 MB b1.58)`** 进行大规模海量语料深度预训练，直至多语理解与表达力真正对齐主流大模型并通过连续 `10/10 RELEASE_APPROVED`！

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
