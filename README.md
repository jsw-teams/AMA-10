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

## 核心原创突破（AMA-10 `2026.12.14`）

1. **层级式「字节-概念-字节」U-Net (`Byte-GDN Enc -> PS-DC+CSC -> 1:1 GDN:GQA Core -> Byte-GDN Dec`)**：在 `PS-DC + CSC`（预测惊异动态分块 + 6-Tap 膨胀因果字节卷积 `{0,1,2,3,5,8}` + 无损分段汇总）外侧新增全分辨率非线性 **Byte-GDN 编解码层**，配合 **1:1 交替混合 `GDN:GQA`** 与 **多步字节规划 (`MTP-3`: `t+1/t+2/t+3`)**，使 50 步收敛速度提升 **10×–376×**、Held-Out 31 语种 BPB 首次击穿 `2.0` 至 **`1.942 bpb`**。
2. **原生 3D 彩色几何模态 + 二阶多邻域因果谱域整流流 (`2nd-Order MN-PSC-SRRF`)**：在正交 1D/2D/3D DCT 域引入双邻域因果跳跃预测（`W_skip @ prev1 + W_skip2 @ prev2`），统一支撑 **50% 重叠蛇形 2D 视觉（左+上邻域预测，PSNR `19.47 dB`）**、**75% 重叠语音（二阶频谱 LPC，SNR `10.42 dB`）** 与 **连续曲面蛇形 3D 彩色点云（二阶曲率外推 + `.ply` 原生合成，Held-Out 3D PSNR 达 `27.46 ~ 30.89 dB [PASS]`）**。
3. **紧凑抗过拟合零分词器滚动多字节哈希嵌入 (`MB-Hash`, 2/3-Byte FNV-1a)**：零分词器、零 OOV、零额外 GEMM FLOPs，精简哈希桶至 `2048/4096`（将原生 b1.58 端侧体量压降至 **`9.675 MB`**，同时把更多容量集中到深层 1:1 `GDN:GQA` 语义理解核心）。
4. **跨循环误差反馈 (`CLEF`) + 无标签潜空间 JEPA + 带外防提示词注入角色通道 (`AMA10Role`)**：彻底弃用 `"User:"`/`"Assistant:"` 明文标签，结合单文档连贯长上下文（`max_seq=512`、零跨文档 `\n\n` 拼接）与确定性 UTF-8 状态机，实现 `100%` 合法 UTF-8 与物理级角色隔离。
5. **零 SDK 动态 OpenCL RTX 4050 GPU 引擎（64×64 SGEMM + 48 KB 片上共享内存 Gated DeltaNet Kernel）**：零外部 SDK 动态加载 `OpenCL.dll`，`512^3` SGEMM 达 **`536.9 GFLOP/s`**；新增 **VRAM 常驻状态 + 片上 SLM 批处理 Gated DeltaNet 前/反向 Kernel**（零 `S_t` PCIe 往返，与 CPU 梯度误差 `8.34e-07`），`AMA-10-Medium (17.73M)` 双阶段稳定执行 **`1,635,721` 次 GPU Kernel / `1,367.73 TFLOPs`**。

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
| **`2026.12.14`** | **Medium 17.73M (`9.68 MB` b1.58), 层级 Byte-GDN U-Net + 50% 视觉 (`1368 TFLOPs`, 4200×16)** | **`1.942`** | **`1.81 bpb`** | **`19.47 dB`** | **`+10.42 dB`** | **`30.89 dB`** | **`100%`** | **`RELEASE_BLOCKED` (7/10 PASS)** |
| **生产发布门禁** | **全指标实测合格** | **`<= 1.25`** | **`<= 2.20 bpb`** | **`>= 22.0 dB`** | **`>= 12.0 dB`** | **`>= 22.0 dB`** | **`100%`** | **`RELEASE_APPROVED` 方可发布权重** |

> **当前诚实状态**：
> - **纯 C11 4 模态框架与原创研究 (`2026.12.14`)**：**READY**（零警告编译、9/9 单测全过、140/140 张量解析梯度校验全过、RTX 4050 OpenCL SGEMM + GDN 批处理梯度完全等价，误差 `8.34e-07`）。
> - **生产模型权重**：**`RELEASE_BLOCKED`（7/10 硬门禁连续两次随机实测通过，未上传 HuggingFace）**——已彻底攻克 **原生 3D 几何 (`27.46~30.89 dB` PASS)**、Live 预测熵 (`1.81~2.07 bpb` PASS)、Distinct-2 (`0.75~0.80` PASS)、31 语种覆盖 (`PASS`)、100% UTF-8 (`PASS`)、动态分块 (`0.417` PASS) 与防提示词注入隔离 (`PASS`)，且 Held-Out BPB 首次突破 2.0 至 **`1.942`**、Vision 升至 **`19.47 dB`**、Audio 升至 **`10.42 dB`**。但深度多语语义理解/共情表达力（距 `BPB <= 1.25` 仍有 `0.69 BPB` 差距）、Vision (`-2.53 dB`)、Audio (`-1.58 dB`) 以及 3D 自由滚动漂移仍未达主流大模型生产可用标准；下一轮 (`2026.12.15+`) 将引入 **无标签前沿教师 Logits 蒸馏 (`ama10 distill`)**、**暴露偏差免疫噪声注入（解决 3D/2D 自由滚动漂移）** 与 **全 GPU 驻留 GQA/RMSNorm 加速**，持续迭代直至 `10/10 RELEASE_APPROVED`。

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
