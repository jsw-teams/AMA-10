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

## 核心原创突破（AMA-10 `2026.12.18`）

1. **全 VRAM 常驻纯 C11 OpenCL Core 引擎 (`src/opencl_core.c`) — 单张 RTX 4050 实测 `1.25 TFLOP/s` 端到端吞吐**：彻底消除逐层 600 次 PCIe CPU↔GPU 同步往返！将 **Prelude RMSNorm + `R` 轮 CLEF 循环 × `L` 层混合 `GDN:GQA`（零 `O(M^2)` 显存 FlashAttention-2 在线 Softmax GQA + 片上 SLM GDN + RoPE + L2Norm + SwiGLU FFN）+ Coda RMSNorm** 全部常驻 GDDR6 VRAM 执行（前向仅 1 次上传 + 1 次下载，反向零原子竞争），使 **`AMA-10-Val50M` (`33.56M`, `d=512`, `16×32` Warp 对齐多头, 14 层)** 在单张 RTX 4050 笔记本 GPU 上飙升至 **`29.0 samples/s` (`827 ms/step` @ `batch=24`, 较 `2026.12.16` 有效算力吞吐暴涨 `16×`)**，`140/140` 张量批处理梯度与 CPU 完全等价（`loss_err=0.00e+00`, `max_grad_err=2.74e-06`）！
2. **层级式「字节-概念-字节」U-Net (`Byte-GDN Enc -> PS-DC+CSC -> 1:1 GDN:GQA Core -> Byte-GDN Dec`) + `MTP-3`**：扩容至 **`AMA-10-Val50M` (`33.56M` 参数 / `20.435 MB` 原生 b1.58 端侧体量)**，从随机权重仅训练 80 分钟（`4.53 PFLOPs` / 0.38 Epoch）即在零 SEO 污染 `V7.1` 31 语种文学与对话语料上将 JEPA 压至历史最低 **`0.432`**，并同步击穿三大连续模态门禁（Vision `22.32 dB`、Audio `12.23 dB`、3D `30.36 dB`）。
3. **零权重衰减因果跳跃矩阵 + 扩散强迫二阶谱域流 (`Zero-WD Diffusion-Forced MN-PSC-SRRF`)**：保护 75% 重叠语音移位算子与 50% 重叠光栅 2D 左+上视觉算子不被权重衰减侵蚀，使 `Medium` (`9.68 MB`) 在 `2026.12.17` 创下 **Vision `23.33 dB`、Audio `14.64 dB`、3D `32.76 dB`** 三模态全优记录。
4. **跨循环误差反馈 (`CLEF`) + 无标签潜空间 JEPA + 带外防提示词注入角色通道 (`AMA10Role`)**：零 `"User:"`/`"Assistant:"` 明文标签，100% 合法 UTF-8 与物理级角色隔离。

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
| `2026.12.17` | Medium 17.73M, `128×128` 合并 SGEMM + GPU Muon + 零衰减 Skip + V7 (`3870 TFLOPs`) | `1.959` | `2.12 bpb` | **`23.33 dB`** | **`+14.64 dB`** | **`32.76 dB`** | `100%` | `RELEASE_BLOCKED` (8-9/10) |
| **`2026.12.18`** | **`Val50M` 33.56M (`20.44 MB` b1.58), 全 VRAM 常驻 OpenCL Core + FlashAttn-2 GQA + V7.1 (S1: `4.53 PFLOPs`, 80m!)** | `1.976` *(S1 0.38ep)* | `2.17 bpb` | **`22.32 dB`** | **`+12.23 dB`** | **`30.36 dB`** | **`100%`** | **`RELEASE_BLOCKED` (S1 推进中)** |
| **生产发布门禁** | **全指标实测合格** | **`<= 1.25`** | **`<= 2.20 bpb`** | **`>= 22.0 dB`** | **`>= 12.0 dB`** | **`>= 22.0 dB`** | **`100%`** | **`RELEASE_APPROVED` 方可发布权重** |

> **当前诚实状态**：
> - **纯 C11 全 VRAM 常驻 RTX 4050 引擎 (`2026.12.18`)**：**READY**（零警告编译、9/9 单测全过、140/140 张量真 GPU 批处理等价性 `loss_err=0.00e+00, max_grad_err=2.74e-06`；单张 RTX 4050 实测 **`29.0 samples/s` / `1.25 TFLOP/s` 端到端吞吐**，较 `2026.12.16` 有效算力提升 **`16×`**！）。
> - **生产模型权重**：**`RELEASE_BLOCKED`（未上传 HuggingFace）**——`AMA-10-Val50M (33.56M, d=512, 16×32 头)` 从随机权重仅训练 80 分钟（`4.53 PFLOPs`，不足 0.4 Epoch）即在零 SEO 污染 `V7.1` 上达到 Vision `22.32 dB` [PASS]、Audio `12.23 dB` [PASS]、3D `30.36 dB` [PASS] 与 JEPA `0.432`，但 Held-Out BPB (`1.976`) 与多语连贯表达仍处于早期预训练阶段，正在 RTX 4050 上以 `29 samples/s` (`batch=24`) 推进 Stage 2 (`+8,000×24 = +192,000` 样本 / `~8.2 PFLOPs`) 及后续深度预训练，直至连续两轮 **`10/10 RELEASE_APPROVED`** 方可发布权重！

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
