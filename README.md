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

## 核心原创突破（AMA-10 `2026.12.28–29`）

1. **纯 C11 稀疏概念混合专家 + 比特无损稀疏扩容 (`Shared + Top-2 of 6 Concept-MoE` / `142.17M` 参数 / `46.43 MB` 原生 b1.58 端侧体量)**：在 `16L` 概念核心每层引入共享 SwiGLU(`1408`) + Top-2/6 路由专家(`512`，共 `96` 个概念专家、`4,480` FFN 神经元/层)，零初始化 `w_edown` 实现第 0 步保函数误差 **`0.00e+00`**，`192/192` 张量 RTX 4050 GPU 等价性 `max_grad_err=1.49e-06`，将 `EN+ZH` 纯文本 BPB 刷至 **`1.655`**、全量 `V7.1 Val` BPB 刷至 **`1.467`** 历史新低！
2. **OpenCL V2 100% 无损高吞吐引擎 (`5.7 -> 10.1 samples/s`, 实测 `1.77×` 无损提速)**：引入 `64×64` 高占用率 SGEMM 吃满 RTX 4050 全部 20 个 SM、全显存 MoE 路由缓存与 `core_moe_dot_scatter`/`core_moe_router_bwd`（反向同步停顿 **`256 -> 0`**）、Layer-Checkpointing 前向 `save_states=0` 省 **`8.4 GB`/微批**无效显存写、`GQA` 6 步树形归约、`O(1)` 4096 槽哈希权重缓存与显存常驻 `--accum` 梯度累积。
3. **防作弊 V2 自由自回归多模态硬门禁 + 原生 1080P (`1920×1080`) + 真实 16 kHz 语音库双向对齐**：
   - 彻底废除 1 步 Teacher-Forced 重叠拷贝作为发布门禁，改为全自由展开 **Vision (`>=1920px` + Free-Run PSNR/SSIM + Seam Ratio + pDelta)**、**Audio (`MR-LSD` + `>=1.0s` + 谱平坦度 `SFM` + pDelta)**、**3D 双向 `Chamfer Distance`** 硬拦截。
   - 新增纯 C11 原生 **`1920×1080` `16×9` 交叠 2D-DCT 全高清编解码（回环 `54.84 dB PSNR`，零马赛克）**、**纯 C11 Radix-2 FFT `16 kHz` 64-Mel Fast Griffin-Lim 声码器（`1.29s`, `mel_MAE=0.0325`）** 与 **50/50 双向识别+生成流**（`AISHELL-1` 中文 + `LibriSpeech` 英文真实 16 kHz 录音）。
4. **前沿架构原创融合 (`Inject-JEPA` + `PS-HKV` + `BDH-CLEF`)**：落地 **零初始化闭环 `Inject-JEPA`**（`AMA10FP5`，将预测未来隐表征回注解码流，第 0 步误差 `0.00e+00`，有限差分 `max_abs=3.81e-05`）、**`PS-HKV` 分层重要性感知有界 KV 缓存**（融合 PS-DC 边界分与 Top-25% FP32 通道保留）与 **`BDH-CLEF` 主动推理自由能深度控制**（**13/13 全套单测 0 失败、0 警告通过**）。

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
| `2026.12.18` | `Val50M` 33.56M (`20.44 MB` b1.58), 全 VRAM 常驻 OpenCL Core + V7.1 (S2: `12.61 PFLOPs`) | `1.617` | `1.59 bpb` | `23.46 dB` | **`+16.32 dB`** | `32.01 dB` | `100%` | `RELEASE_BLOCKED` (9/10) |
| `2026.12.19–20` | `Val50M` 33.56M, V8 514K 语料 (`20.27 PFLOPs`) + 3/4-Gram 序列惩罚 + 3D 漂移抑制 | **`1.616`** | **`1.56 bpb`** | **`23.94 dB`** | `+12.19 dB` | **`34.66 dB`** | **`100%`** | `RELEASE_BLOCKED` (9/10) |
| `2026.12.21` | `Core12L` 54.53M (`25.45 MB` b1.58), 逐层重计算 VRAM 引擎 + 保函数扩容 12L+2L Byte-GQA + V9 (`37.9 PFLOPs`) | `1.581` | **`1.31 bpb`** | `22.09 dB` | **`+16.32 dB`** | **`34.93 dB`** | `100%` | `RELEASE_BLOCKED` (连续 9/10 PASS) |
| `2026.12.22` | `Core12L` 54.53M, 反模板化高密 `V9.1` + 冷却 EMA (`59.5 PFLOPs`, 29 全球语种首次破 `2.00`!) | `1.498` | `1.62 bpb` | `22.55 dB` | `+13.46 dB` | `34.91 dB` | `100%` | `RELEASE_BLOCKED` (首次破 1.50 BPB!) |
| `2026.12.23` | `Core12L` 54.53M (`25.45 MB` b1.58), 原创精确 `T2B-KD` (`Qwen2.5-1.5B` 29.5M 字节分布) + EMA (`74.9 PFLOPs`) | `1.470` | `1.36 bpb` | `23.43 dB` | **`+17.69 dB`** | `36.30 dB` | `100%` | `RELEASE_BLOCKED` (连续 9/10) |
| `2026.12.24` | `Core16L` 66.62M (`28.34 MB` b1.58, 35 层), 多步 `MH-T2B-KD` (`56.6M` 字节分布) + EMA (`100.4 PFLOPs`, 29 语种 `2.008`) | `1.503` (`1.537` 全量) | `1.43 bpb` | `23.70 dB` | `+15.45 dB` | `36.34 dB` | `100%` | `RELEASE_BLOCKED` |
| `2026.12.26` | `Core16L` 66.62M (`28.34 MB` b1.58), `Exact-Z Qwen3-1.7B-Base T2B-KD v2` + Role 无损 `PS-DC` + `4× Muon WD` (`119.9 PFLOPs`) | `1.514` (`1.876` 29G) | `1.36 bpb` | `23.97 dB` (TF) | `+16.48 dB` (TF) | `36.67 dB` (TF) | `100%` | `RELEASE_BLOCKED` |
| **`2026.12.28`** | **`MoE-142M` (`46.43 MB` b1.58, Shared+Top-2/6, 96 专家), 统一 `V10-Mix` (`158.4 PFLOPs`) — 首次启用防作弊 V2 自由展开门禁** | **`1.467` (`1.655` EN+ZH!)** | **`1.26 bpb`** | `12.68 dB` / `10×10` (FreeRun FAIL) | `MR-LSD 15.6 dB` / `0.027s` (FAIL) | `CD=0.298` (FAIL) | **`100%`** | **`RELEASE_BLOCKED` (V2 门禁击穿旧 TF 假通过!)** |
| **生产发布门禁 (V2)** | **全指标自由自回归实测合格** | **`<= 1.25`** | **`<= 2.20 bpb`** | **`>=18 dB` / `SSIM>=0.72` / `1920×1080`** | **`MR-LSD<=2.2` / `>=1.0s` / `16 kHz`** | **`Chamfer<=0.08`** | **`100%`** | **`RELEASE_APPROVED` 方可发布权重** |

> **当前诚实状态 (`2026.12.29`)**：
> - **纯 C11 OpenCL V2 + 原生 1080P + 16 kHz 语音声码器 + `Inject-JEPA` + `PS-HKV` + `BDH-CLEF` 引擎**：**READY**（零警告编译、**13/13 单测全过**、OpenCL V2 实测 **`5.7 -> 10.1 samp/s` (`1.77×`)** 无损提速、1080P 回环 **`54.84 dB`**、16 kHz 64-Mel 声码器 `mel_MAE=0.0325`）。
> - **生产模型权重**：**`RELEASE_BLOCKED`（未上传 HuggingFace）**——`AMA-10-MoE-142M (2026.12.28)` 刷新全量 `V7.1 Val BPB = 1.467` 与 `EN+ZH = 1.655` 纪录，同时新版防作弊 V2 自由展开门禁如实暴露了历史 `10×10` 视觉与 `0.027s` 语音的不合格。现已构建完毕 `300,774` 条 **`V11-1080P + AISHELL-1/LibriSpeech`** 真实双向多模态语料，即将启动 **`AMA-10 2026.12.29`** 冲刺，直至连续两轮通过全部防作弊 V2 门禁方可发布权重！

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
