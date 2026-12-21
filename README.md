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

## 核心原创突破（AMA-10 `2026.12.11`）

1. **模态无损预测惊异动态分块 (`PS-DC + CSC`) + 6-Tap 膨胀因果字节卷积 (`{0,1,2,3,5,8}`)**：在 *H-Net (arXiv:2507.07955)* 基础上原创提出因果一步局部预测惊异路由 $\psi_t = \log(1 + \|e_t - \hat{e}_t\|_2^2/D)$、跨跳过字节无损汇总 (`alpha_pool`) 与连续视觉/语音无损直通，同种子严格消融下 BPB 优于 H-Net `-0.088` 且提速 `1.40×`。
2. **零分词器滚动多字节哈希嵌入 (`MB-Hash`, 2/3-Byte FNV-1a)**：零分词器、零 OOV、零额外矩阵乘 FLOPs 即可在底层直接表达 3 字节 CJK 汉字与多语词素，50 步收敛损失直降 **285×**，20 语种 Held-Out BPB 单代直降 **`-0.51 BPB`**。
3. **Delta-Latent 混合骨干 + 原创跨循环误差反馈 (`CLEF`) + 无标签潜空间 JEPA**：3:1 **Gated DeltaNet**（AVX2+FMA 向量化，$O(1)$ 状态）+ **GQA (QK-Norm + RoPE)**，配合循环深度 Nesterov 误差反馈 $\eta_{\text{fb}}(h^{(r)} - h^{(r-1)})$ 与无标签未来分块 JEPA 对齐。
4. **原创因果谱域预测有界残差整流流 (`PSC-SRRF`) + 蛇形 2D 扫描 + 50% 重叠 Hann 声学帧**：在正交 1D/2D DCT 域联合学习 Parseval-MMSE 因果跳跃预测与无奇点有界残差流，Held-Out 视觉 PSNR 累计提升 **`+12.22 dB`**（`5.75 -> 17.97 dB`），语音 SNR 累计提升 **`+26.89 dB`**（`-19.43 -> +7.46 dB`）。
5. **无标签防提示词注入带外角色隔离通道 (`AMA10Role`) + 确定性 UTF-8 状态机**：训练与推理彻底弃用 `"User:"`/`"Assistant:"` 明文标签，从物理结构层隔离外部输入与模型输出，确保 `100%` 合法 UTF-8。
6. **无 SDK 动态 OpenCL 64×64 寄存器分块 RTX 4050 GPU 引擎**：零外部 SDK 头文件动态加载 `OpenCL.dll`，`512^3` SGEMM 达 **`488.1 GFLOP/s`**（误差 `3.10e-06`），已实现 Ragged-Batched 批量 GPU 卸载（`Medium 21.21M` 单轮稳定执行 **255,000 次 GPU Kernel / `240.37 TFLOPs`**，与 CPU 梯度误差 `7.15e-07`）。

---

## 迭代实测进展（严格随机不重复多模态硬门禁 `ama10 live-test`）

> **硬发布门禁原则（绝不发布不合格权重）**：版本按 `YYYY.MM.<更新次数>` 递增；`ama10 live-test` 每次以不同随机种子抽取未见多语提示词、未见图像与未见语音实测，**任意一项未达标即返回 `RELEASE_BLOCKED`（退出码 `2`），严禁将模型权重上传至 HuggingFace**。

| 版本 | 规模 / 关键架构迭代 | Held-Out 20语 BPB | Live 预测熵 | Vision PSNR | Audio SNR | UTF-8 合法率 | 硬发布门禁结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1` | Nano 0.95M, 传统速度场流 | `5.256` | — | `5.75 dB` | `-19.43 dB` | — | `RELEASE_BLOCKED` |
| `2026.12.7` | Small 3.61M, DCT + CSC + JEPA + 角色隔离 | `2.909` | `2.85 bpb` | `14.72 dB` | `-1.11 dB` | `100%` | `RELEASE_BLOCKED` |
| `2026.12.8` | Small 3.63M, 6-Tap 膨胀卷积 + SR-RF | `2.944` | `2.72 bpb` | `13.60 dB` | `-0.39 dB` | `100%` | `RELEASE_BLOCKED` |
| `2026.12.9` | Small 6.78M, **`MB-Hash` + 有界 SR-RF + 50% 重叠语音** | `2.430` | `2.23 bpb` | `16.54 dB` | **`+7.46 dB`** | `100%` | `RELEASE_BLOCKED` |
| `2026.12.10` | Small 6.78M, `MB-Hash` + `PSC-SRRF` (2400×16) | **`2.359`** | `2.24 bpb` | `17.07 dB` | `+6.81 dB` | `100%` | `RELEASE_BLOCKED` |
| **`2026.12.11`** | **Medium 21.21M, RTX 4050 (`240.4 TFLOPs`) + 蛇形 2D + AdamW `PSC-SRRF` (1000×16)** | `2.623` *(0.18 ep)* | **`2.19 bpb`** | **`17.97 dB`** | `+5.64 dB` | **`100%`** | **`RELEASE_BLOCKED` (7/9 PASS)** |
| **生产发布门禁** | **全指标实测合格** | **`<= 1.25`** | **`<= 2.20 bpb`** | **`>= 22.0 dB`** | **`>= 12.0 dB`** | **`100%`** | **`RELEASE_APPROVED` 方可发布权重** |

> **当前诚实状态**：
> - **纯 C11 框架与原创研究 (`2026.12.11`)**：**READY**（零警告编译、9/9 单测全过、94/94 张量数值梯度校验全过、Ragged-Batched RTX 4050 GPU 梯度完全等价）。
> - **生产模型权重**：**`RELEASE_BLOCKED`（7/9 门禁通过，未上传 HuggingFace）**——当前 `AMA-10-Medium`（21.21M）仅完成 `0.18` 轮 V3 预训练，已攻克 Live 预测熵 (`2.19 bpb`)、Distinct-2 (`0.77`)、100% UTF-8、20 语覆盖与抗注入隔离，但 Held-Out BPB (`2.36~2.62`)、Vision PSNR (`17.97 dB`)、Audio SNR (`5.64~7.46 dB`) 以及实测多语深度对话连贯性仍未达主流大模型可用标准；下一轮 (`2026.12.12+`) 将把 Gated DeltaNet 与 Muon 全量迁入 RTX 4050 局部显存以提速 10×、接入无标签多教师 Top-K KL 蒸馏并扩展 `2D 上+左邻域` 谱域跳跃预测，持续迭代直至 `RELEASE_APPROVED`。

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
