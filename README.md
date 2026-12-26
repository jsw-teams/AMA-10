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

## 核心原创突破（AMA-10 `2026.12.21`）

1. **逐层重计算全 VRAM 常驻纯 C11 OpenCL Core 引擎 (`src/opencl_core.c`) — 激活显存压缩 `7×`，单张 6GB RTX 4050 轻松跑 54.5M / 27 层全模态模型**：在零 PCIe 同步全 VRAM 常驻引擎（`128×128` 合并 SGEMM + 零 `O(M^2)` 显存 FlashAttention-2 在线 Softmax GQA + 片上 SLM GDN + VRAM 常驻 GPU Muon NS-3）基础上，引入 **Layer-Checkpointed 逐层重计算**（每层仅驻留 `[M, D]` 输入 + 共享单一重计算与 GDN 状态槽），将激活显存暴降 **`7×`**（`54.53M` 参数、`27` 深度层在 RTX 4050 仅占 **`1.88 GB / 6.14 GB` VRAM**、`2.1 GB` 主机内存！），`199/199` 张量真 GPU 批处理梯度与 CPU 完全等价（`max_grad_err=1.43e-06`）！
2. **保函数交错恒等扩容 + 全分辨率字节级 FlashAttention-2 解码器 (`Function-Preserving Identity Upcycling + 2L Byte-GDN:FlashGQA`)**：以精确恒等残差初始化（`wo=0, w_down=0`）将已训练 `20.27 PFLOPs` 的 `Val50M (6L Core + 1L Byte-GDN)` 无损扩容为 **`AMA-10-Core12L (54.53M 参数 / 25.445 MB 原生 b1.58 端侧体量, 12L 1:1 GDN:GQA × R=2 + 2L Byte-GDN:FlashGQA+RoPE = 27 深度层)`**，第 0 步预测误差 **`0.00e+00`**，同时将字节解码端升级为全分辨率 `GDN + FlashAttention-2 GQA+RoPE` 以直接对齐长程提示词与 31 语种多字节拼写。
3. **幅值匹配扩散强迫 + 零权重衰减因果跳跃矩阵 (`Amplitude-Matched Zero-WD MN-PSC-SRRF`) + 3/4-Gram 序列去重惩罚**：彻底修复 UTF-8 多字节首字节惩罚导致的跨语种乱码与 16 步自回归 3D 漂移（`mean_y=0.14` 居中稳定），`Val50M` S2–S3 已连续创下 **Vision `23.94 dB`、Audio `16.32 dB`（峰值）/ `12.19 dB`（稳态）、3D `34.66 dB`、JEPA `0.396`** 四模态全优记录。
4. **跨循环误差反馈 (`CLEF`) + 无标签潜空间 JEPA + 纯自然换行带外防提示词注入角色通道 (`AMA10Role`)**：零 `"User:"`/`"Assistant:"` 明文标签，100% 合法 UTF-8 与物理级角色隔离。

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
| **`2026.12.26`** | **`Core16L` 66.62M (`28.34 MB` b1.58), `Exact-Z Qwen3-1.7B-Base T2B-KD v2` (`62.4M` 字节) + Role 无损 `PS-DC` + `4× Muon WD` + `eff_batch=48` (`119.9 PFLOPs`, 29 语种暴降至 `1.876`!)** | **`1.514` (`1.876` 29 语种!)** | **`1.36 bpb`** | **`23.97 dB`** | **`+16.48 dB`** | **`36.67 dB`** | **`100%`** | **`RELEASE_BLOCKED` (29 语种/视觉/3D 三项刷历史纪录!)** |
| **生产发布门禁** | **全指标实测合格** | **`<= 1.25`** | **`<= 2.20 bpb`** | **`>= 22.0 dB`** | **`>= 12.0 dB`** | **`>= 22.0 dB`** | **`100%`** | **`RELEASE_APPROVED` 方可发布权重** |

> **当前诚实状态**：
> - **纯 C11 逐层重计算全 VRAM 常驻 RTX 4050 引擎 (`2026.12.26`)**：**READY**（零警告编译、**11/11 单测全过**、三轴保函数无损扩容验证 `0.00e+00`、210/210 张量 RTX 4050 GPU 等价性 `max_grad_err=1.49e-06`、新增角色无损 `PS-DC` + 梯度累积 `--accum` + `4× Muon WD` + 末段 25% EMA）。
> - **生产模型权重**：**`RELEASE_BLOCKED`（未上传 HuggingFace）**——`AMA-10-Core16L (66.62M, 28.336 MB b1.58)` 经 **`Exact-Z Qwen3-1.7B-Base T2B-KD v2` (`62.4M` 精确全词表字节分布, 教师熵 `+50.4%` 至 `0.868 bpb`)** 与 `eff_batch=48` 零震荡训练（累计 **`119.91 PFLOPs`**）后，同步刷新三项历史最高纪录：**29 全球语种纯文本暴降 `-0.132` 至 `1.876 BPB`（英文单语已达 `1.199 BPB <= 1.25`!）、Vision `23.97 dB`、3D `36.67 dB`（居中零漂移 `mean_z=0.00/-0.09`）**，Audio 达 **`+16.48 dB`**。已离线拉取构建 `316,677` 条 **`V10` 全球 31 语种维基百科 + `Cosmopedia-v2` 教科书 + `Aya` 真人多语问答**语料，即将启动 `V10` 世界知识与深度理解冲刺，直至连续两轮 **`10/10 RELEASE_APPROVED`** 且实测对话具备真正理解力与表达力方可发布权重！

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
