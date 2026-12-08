# AMA-10：100% 纯 C11 前沿稀疏 MoE · 递归计算 Loop · BDH 记忆 · OpenCL · 1M 上下文多模态引擎

**[English](README.md) | [简体中文](README_zh.md) | [Phase-4/4.5 实时研发进度与联合分析报告 (2026-12-08)](docs/PHASE4_PROGRESS_REPORT.md)**

> **由开发者 [`toewpq`](https://github.com/jsw-teams) 与协作者 `Antigravity` 从零真诚打造。**
> 零第三方预训练权重、`src/` 目录零 Python、零 `nvcc` 依赖。全部架构实现、预训练、对齐、评测与验证均在单张 **6 GB NVIDIA RTX 4050 笔记本 GPU（`sm_89`，`6,140 MiB`）** 以及 **Intel Iris Xe 核显（纯 C11 OpenCL）** 上完成。

> **Phase-4.5 实时研发快照（`2026-12-08`，仅同步源码与实测报告供联合分析，暂未打包上传新权重）：**
> 纯 C11 引擎已原生扩展至 **`1.034B` 多模态稀疏 `Top-2/13 MoE`**（`P_core=1,031.98M`，`P_active=201.51M`，`P_legacy_unused=0`），在单张 6 GB RTX 4050 上通过 BF16-SR + NVMe 分块 8-bit AdamW + 激活共享/重算实现 **`5,187–5,320 tok/s`（`B=4, T=512, GA=64`，训练显存 `5,892 MB` / 评估显存 `3,610.5 MB` / 主机内存 `<190 MB`）**，并由 **`1.15B+` RefTokens** 全局三层去重滑动仓库持续供数。当前训练至 **`175.00M` 独立无重复新 Token**（正向 `178M+` 持续推进），全项锁定指标刷新历史最佳：**`wt_ppl = 41.25`**、**`ml_5lang_ppl = 44.08`**（`EN=37.29, ZH=66.38, JA=64.71, ES=32.89, FR=31.60`）、**`oasst_ppl = 19.49`**、**`AbnEOS = 0.0%`**；原生纯 C11 GPU LA-AHE `20.36M` 达 **`ValBPB = 2.8388`**。完整学习曲线、源码改动与诚实局限见 **[`docs/PHASE4_PROGRESS_REPORT.md`](docs/PHASE4_PROGRESS_REPORT.md)**。（下方历史发布权重指标仍为 `R-12B`，新权重待通过全量 Section 16 + `lm-eval` 验收后发布。）

---

## 0. 诚实发布总览（`R-12B` 实测审计 — `2026-12-07`）

我们始终坚持**工程诚实高于营销噱头**。以下每一项指标均为当前发布权重（`ama10_best.bin` = `R-12B`）的**真实实测值（`MEASURED`）**，按精确参数口径统计：核心参数 **`P_core = 276.89M`**，单次前向实际激活参数 **`P_active = 201.39M`（Top-2/3 稀疏 SwiGLU MoE，72.7% 激活）**，可选多模态编码器 `P_optional = 1.68M`，适配器 `P_adapter = 0.13M`，总计 `P_total = 278.70M`，32,768 字节级 BPE 词表，训练窗口 `seq_len = 1024`，原生 VMM 1M（`1,048,576`）上下文。

### 核心实测突破（相对初代 `v1 Base 07072`）

1. **权威公开评测平台 EleutherAI `lm-evaluation-harness==0.4.13`（8 大榜单，0-Shot，严格零测试集泄漏）：**
   - **8 榜综合平均分（norm）**：**`28.72% -> 33.91%`（`+5.19pp`；`R-12` 达 `33.94%`）**
   - **`ARC-Easy`（全量 2,376 题）**：**`34.30% (32.45% norm) -> 38.05% (37.25% norm，+4.80pp)`**
   - **`ARC-Challenge`（全量 1,172 题）**：**`16.81% (21.59% norm) -> 17.41% (23.55% norm，+1.96pp)`**
   - **`HellaSwag`（200 题离线对照）**：**`30.50% (31.00% norm) -> 34.00% (38.00% norm，+7.00pp)`**
   - **`LAMBADA-OpenAI`（全量 5,153 题）**：**`9.26% (ppl 4034.5) -> 12.09% (ppl 1375.6，困惑度暴降 -65.9%)`**（纯预训练 `PT5` 阶段更是达到 **`ppl 1148.4，-71.5%`**）
   - **`WinoGrande`（全量 1,267 题）**：**`50.59% -> 51.46%`（`+0.87pp`）**
   - **`BoolQ`（全量 3,270 题）**：**`37.92% -> 60.40%`（`+22.48pp`；`R-12` 达 `62.29%`）**
   - **`C-Eval 中文 52 学科`（全量 1,346 题）**：**`21.03% -> 22.73%`**（`PT5` 与 `R-11B` 峰值 **`23.48%`，`+2.45pp`**）
   - **`MMLU 57 学科`（570 分层抽样）**：**`25.79%`**（其中 **`STEM 27.37% [+2.11pp]`**、**`Humanities 26.92% [+3.07pp]`**）
2. **多语言真实编译执行编程能力（`gcc` / `g++` / `node` / `python` / `sqlite3` 实时运行验证）：**
   - 在 15 道严格未见的跨语言编程题上从 **`0 / 15 (0.0%)` 跃升至 `12 / 15 (80.0%)`**：**`JavaScript 3/3 (100%)`**、**`SQL 3/3 (100%)`**、**`C11 2/3`**、**`C++17 2/3`**、**`Python 2/3`**（语料同时覆盖 Rust / Go / Java）。
   - 未见 **Python-10 真实 `assert` 执行 `pass@1`**：从 **`2 / 10` 提升至 `7 / 10 (70.0%)`**。
3. **认知状态建模、隐含语用与方言理解（12 项严格零泄漏锁定探针）：**
   - 从 **`0 / 12 (0.0%)` 跃升至 `11 / 12 (91.7%)`**：**认知状态更新 `CSM 3/3 (100%)`**（时间冲突更新、物体追踪、目标切换）、**因果推理 `1/1`**、**反事实推理 `1/1`**、**中文隐含语用/潜台词 `4/4 (100%)`**、**粤语/四川话零样本普通话转写 `2/2 (100%)`**。
4. **锁定综合指标与多模态全链路（`0.7072 -> 0.7117`，`R-12`: `0.7122`）：**
   - 5 项锁定指标全面超越旧版基线：`wt_ppl 56.19 -> 51.41`，`ml_5lang_ppl 75.47 -> 66.83`（`PT5` 纯预训练阶段达 **`56.60`**，中文首次跌破 100 达到 **`zh=95.77`**），`oasst_ppl 23.95 -> 21.27`，`math = 1.000 (16/16)`，`code = 1.000 (16/16)`。
   - **视觉/GUI/具身/语音**：真实 10 类手写数字 MNIST **`0.954`**，端到端 `Vision -> LLM QA` **`5/5 (100%)`**，GUI 点击/扰动恢复/具身导航 **`1.000`**，5 语言 16 kHz 流式语音平均首包延迟 **`9.21 ms`**（`0.000 ms` 实时打断）。

---

## 1. 核心创新点与工程实验尝试（含正反经验总结）

在有限的 6 GB 消费级显存下，我们没有靠无脑堆参数，而是围绕**计算架构、底层算子、记忆系统、递归深度与数据缩放**展开了系统化的实证创新：

1. **100% 纯 C11 零 `nvcc` 引擎 + 精确显存回收 + 双 GPU OpenCL 后端：**
   - [`src/`](src/) 下所有训练、推理、VMM 显存管理与多模态代码全部为标准 C11（`SRC_PY=0`，`-O3 -std=c11 -Wall -Wextra` 零警告），运行时动态加载 CUDA/NVRTC/OpenCL，不依赖任何 Python 或 PyTorch 训练框架。
   - 修复了早期参数统计口径偏差，清理了冗余的遗留稠密 FFN 缓冲区，直接回收 **`224 MB` 显存与 `240 MB` 主机内存**（训练峰值 `4,968.5 MB`，评估经 CUDA 12 VMM 物理卸载后仅 **`3,912.5 MB`**）。
   - 从零实现了 **纯 C11 OpenCL 1.2/3.0 后端（Stage A–E）**（[`ama10_opencl.c`](src/memory/ama10_opencl.c)），在 **Intel Iris Xe 核显（80 EUs，零独显）** 上跑通完整 Transformer 层数值对齐（`8.131 ms/层`，`max_abs_err=2.24e-5`，SIMD16 GQA 注意力加速 **`4.37×`**，FP32 `498.4 GFLOP/s`，FP16 `half4` `494.3 GFLOP/s`），并在 RTX 4050 OpenCL 上达到 `2,169 GFLOP/s` / `2.874 ms/层`。
2. **零额外显存增量 `O(T)` GPU KV-Cache：**
   - 复用预分配显存块实现严格位级一致的增量 KV-Cache，推理速度提升 **`3.54×`（`155.7 tok/s`）**，额外显存开销 **`+0.0 MB`**，语音首包压至 `9.21 ms`。
3. **打破 `19.2M` Token 预训练复读墙（`+94.3M` 全新高质量正向预训练）：**
   - 审计发现旧版在 `19.2M` 语料上反复刷近 18 个 epoch，导致严重复读过拟合与公开榜单停滞。
   - 构建两个严格 `0%` 重叠的高密度多语种+多语言编程分片（`pretrain_mega_r11.bin` + `pretrain_mega_r12.bin`，融合 `Cosmopedia-v2`、`FineWeb-Edu`、`WikiHow`、`Stories`、`FineWeb-2`、5 语言 `Wikipedia`、`Magicoder-75K`、`Evol-Code-80K`），连续正向预训练 `+94.3M` 全新 Token（`PT1–PT5`），实证复现清晰的单调缩放曲线（`LAMBADA` 困惑度 `4034 -> 1148`，5 语种 `ml_5lang_ppl 75.47 -> 56.60`）。
4. **精确 `Loop=2` 递归计算 BPTT + 归一化 `rel_dH` 自适应停机（`Stop_k`）：**
   - 实验发现未做递归反向传播直接开启 `Loop=2` 反而损害 PPL；我们在 [`ama10_model.c`](src/model/ama10_model.c) 中实现了带 Pass-1 梯度检查点重算的精确 `Loop=2` BPTT（仅增加 `3 MB` 显存，有限差分检验 `rel_err = 4.98e-3` 精确通过），并结合归一化状态变化率 `rel_dH` 实现 `Stop_k` 自适应早停——在 `Loop=3` 上不仅让 `wt_ppl` 再降 **`-2.11`**，还提速 **`1.28×`**。
5. **BDH 关联记忆升级 + 轻量跨语言 InfoNCE 语义对齐适配器（`L_align`）：**
   - 在 [`ama10_bdh.c`](src/runtime/ama10_bdh.c) 中构建了 **混合检索键（语义 + 位置无关词法 + 情景）**、数学精确 **Lazy Decay**（误差 `5.96e-8`）及 **认知/情绪隔离门控**（`0.000` 情绪泄漏）。
   - 经 `94.3M` 新 Token 预训练后，模型深层 `Layer-16 h_final` 的同义句召回能力从旧版的 `4/12` 跃升至 **`9–10/12`**（`Hybrid = 11/12`），实时多轮 BDH 记忆问答从无记忆 `0/8` 提升至 **`4/8`**。
   - 消融对比了 `0.20M` 正则线性 InfoNCE 适配器与 `0.39M` 双层 MLP：轻量线性适配器在 1,000 选 1 的未见中英跨语言检索上取得 **`51.3% R@1`（随机基线的 513 倍）**，并使跨语言陈述↔问句检索翻 4 倍（`1/12 -> 4/12`），且不破坏单语语义空间。
6. **去死记硬背的理解型对齐 + 零回归 Online-SWA RSI：**
   - 移除旧版重复背诵式科普模板，改用过滤传记/词条噪音后的 `1×` 唯一概念机制解释进行 SFT；结合在线权重平均（Online-SWA）与严格零回归信赖域回滚，`R-12`（2/3 轮晋级）与 `R-12B`（1/1 轮晋级）均实现无退化正向自我改进。

---

## 2. 诚实的局限性与当前能力边界（不夸大、不遮掩）

我们明确列出 `R-12B` 当前尚未解决的真实瓶颈，作为下一阶段持续研发的直接目标：

1. **总预训练 Token 规模仍为根本瓶颈（累计 `~114M` vs 主流小模型 `10B–2T`）：**
   - 尽管本次打破了 `19.2M` 复读上限并正向新训了 `+94.3M` Token，但 `~114M` 总 Token 平摊到 5 种以上自然语言与 8 种编程语言后，单语种仅约 `12M–25M` Token，距 Chinchilla/SmolLM2/Qwen2.5 仍差约 `50×–100×`。
   - **真实表现**：在完全未见过的开放式两句话科普题（`gravity`、`神经网络`、`光合成`、`agua`、`photosynthèse`）上，模型已经不再背诵旧版死板模板，**但仍会出现事实漂移或句式重复**（例如英文 `gravity` 能准确说出物理力概念但重复第二句，中/日/西/法开放科普仍存在概念漂移）。
2. **大学级四选一知识榜单上限（`MMLU 25.79%`、`C-Eval 22.73%–23.48%`）与 `BoolQ` 校准说明：**
   - `ARC-E (38.05%)`、`HellaSwag (38.00% norm)`、`WinoGrande (51.46%)`、`LAMBADA (12.09%, ppl 1375)` 已稳步进入 `~100M` Token 从零训练 `200M–300M` 级别模型的正常区间。
   - 但 `MMLU (25.79%)` 与 `C-Eval (22.73%–23.48%)` 仍接近 4 选 1 的 `25%` 随机基线，说明大规模学科事实知识涌现需要 `1B+` Token 以上的持续预训练；此外 `BoolQ`（`R-12B 60.40%` / `R-12 62.29%`）尽管真假对数似然分离度大幅提升，但整体预测仍接近 `62.17%` 多数类先验，特此如实说明。
3. **多语言广度与方言深度仍处于早期阶段（正在 Phase-2 重点突破）：**
   - 当前深度覆盖 `中/英/日/西/法` 五语，以及粤语/四川话探针测试（`2/2` 通过），但**尚未达到对全球主流多语种（德、俄、韩、阿、葡、印地、越、印尼等）以及中国各大方言区（粤语、吴语/上海话、闽南语、川渝方言、东北话、客家话等）的深入多段落理解与自然生成**，而不是只靠几句简短对话应付。下一阶段（`Shard-3` / `PT6+`）将把**真实长文本多语种 + 多段落方言深度语料**作为核心预训练增量。
4. **局部边界瑕疵：**
   - 被严格排除在训练集之外的中文语音问候题 `"你好，请简短介绍一下你自己。"` 在 `R-12B` 中仍偶发词面漂移（英/日/法/西语音正常温暖）；12 项认知探针中第 12 题（中英混排 CUDA `memory coalescing`）仍误答为 shared-memory 分块优化（总分 `11/12`）。
5. **NVIDIA 平台上的 OpenCL 硬件限制：**
   - 因 NVIDIA OpenCL 驱动不开放 `fp16` 与 `subgroups` 扩展，OpenCL 在 N 卡上约为 CUDA TF32 的 `0.24×` 吞吐；OpenCL 后端的核心价值在于 Intel Iris Xe / AMD / 边缘端无 CUDA 设备的可迁移部署。

---

## 3. 快速上手：下载权重并在 Llama GUI / HuggingFace 中运行

所有经校验的 `R-12B` 发布包均可在 **[GitHub Releases](https://github.com/jsw-teams/AMA-10/releases)** 获取，同时提供 **GGUF v3（`LLAMA`-MoE）** 与 **HuggingFace `MixtralForCausalLM`（`model.safetensors`）** 两种格式：

| 发布文件 | 格式与精度 | 推荐用途 |
|---|---|---|
| `ama10-277m-moe-q8_0.gguf` | GGUF v3 `LLAMA`-MoE（`Q8_0`，2/3 专家） | **推荐用于 Llama GUI / LM Studio / Ollama / Jan**（约 `296 MB`，轻量高速） |
| `ama10-277m-moe-f16.gguf` | GGUF v3 `LLAMA`-MoE（`FP16`，2/3 专家） | `llama-server` / `llama.cpp` 无损 FP16 参考推理（约 `555 MB`） |
| `ama10-277m-moe-hf.zip` | HuggingFace `MixtralForCausalLM`（含权重、词表与对话模板） | 直接通过 `transformers` / PyTorch / `lm-eval` 加载（约 `556 MB`） |
| `SHA256SUMS.txt` | 全部发布包 SHA-256 校验值 | 下载完整性校验 |

### 方式 A：`llama.cpp` 自带网页界面（`llama-server`）
```bash
llama-server -m ama10-277m-moe-q8_0.gguf --port 8080 -ngl 99 --ctx-size 4096 --temp 0.5 --top-p 0.85
```
浏览器打开 **`http://127.0.0.1:8080`** 即可直接对话。

### 方式 B：HuggingFace `transformers` 加载
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./ama10-277m-moe-hf"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map="auto")

prompt = (
    "<|sys|>You are AMA-10, a helpful multilingual multimodal assistant.<|turn_end|>"
    "<|user|><|lang:en|><|think_fast|>Write a SQL query on `users(id, name, age, score)` to count rows where `score > 80`.<|turn_end|>"
    "<|assistant|><|lang:en|>"
)
inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**inputs, max_new_tokens=96, do_sample=True, temperature=0.4, top_p=0.85)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## 4. 完整实测演进对比表（`Base 07072` -> `R-12B`）

| 评测基准 / 能力维度（`MEASURED`） | 初代基线 (`07072`) | `R-11B (+45M)` | `R-12 (+94M)` | **`R-12B (+94M，当前发布版)`** |
|---|---:|---:|---:|---:|
| **EleutherAI `ARC-Easy`**（全量 2,376，0-shot） | `34.30%` (`32.45%` norm) | `35.52%` (`36.07%`) | `37.29%` (`37.08%`) | **`38.05%` (`37.25%` norm)** |
| **EleutherAI `ARC-Challenge`**（全量 1,172，0-shot） | `16.81%` (`21.59%` norm) | `17.66%` (`22.27%`) | **`17.49%` (`23.81%` norm)** | `17.41%` (`23.55%` norm) |
| **EleutherAI `BoolQ`**（全量 3,270，0-shot） | `37.92%` | `50.64%` | **`62.29%`** | `60.40%` |
| **EleutherAI `WinoGrande`**（全量 1,267，0-shot） | `50.59%` | `49.57%` | `51.14%` | **`51.46%`** |
| **EleutherAI `LAMBADA-OpenAI`**（全量 5,153，0-shot） | `9.26%` (`ppl 4034.5`) | `11.47%` (`1780.3`) | **`12.13%` (`1361.6`)** | `12.09%` (`ppl 1375.6`) |
| **EleutherAI `HellaSwag`**（200 离线对照，0-shot） | `30.50%` (`31.00%` norm) | `33.50%` (`35.50%`) | `34.50%` (`37.00%`) | **`34.00%` (`38.00%` norm)** |
| **EleutherAI `C-Eval 中文`**（52 科 1,346，0-shot） | `21.03%` | **`23.48%`** | `22.81%` (`PT5: 23.48%`) | `22.73%` |
| **EleutherAI `MMLU`**（57 科 570 抽样，0-shot） | `25.96%` (`STEM 25.26%`) | **`26.67%`** | `25.26%` (`STEM 27.89%`) | `25.79%` (`STEM 27.37%`, `人文 26.92%`) |
| **EleutherAI 8 榜均值（norm）** | `28.72%` | `31.96%` | **`33.94%`** | **`33.91%`（`+5.19pp`）** |
| **锁定综合指标**（`wt/ml/oa/math/code`） | `0.7072` (`56.19/75.47/23.95/1.0/1.0`) | `0.5607` | **`0.7122`** (`50.80/65.74/21.01/1.0/1.0`) | **`0.7117`** (`51.41/66.83/21.27/1.0/1.0`) |
| **多语言实时编译执行编程**（`gcc/g++/node/py/sqlite3`） | `0 / 15` (`0.0%`) | `10 / 15` (`66.7%`) | `10 / 15` (`66.7%`) | **`12 / 15 (80.0%)`**（`JS 3/3, SQL 3/3, C11 2/3, C++ 2/3, PY 2/3`） |
| **未见 Python-10 实时执行** | `2 / 10` (`20.0%`) | `6 / 10` (`60.0%`) | `5 / 10` (`50.0%`) | **`7 / 10 (70.0%)`** |
| **通用认知/语用/方言 12 探针** | `0 / 12` (`0.0%`) | `8 / 12` (`66.7%`) | `10 / 12` (`83.3%`) | **`11 / 12 (91.7%)`** |
| **多模态 Vision-QA / MNIST / GUI / Voice** | `5/5`, `0.954`, `1.0`, `9.6 ms` | `1/5`, `0.954` | `5/5`, `0.954`, `1.0`, `10.1 ms` | **`5/5`, `0.954`, `1.0`, `9.21 ms`** |
| **BDH 语义召回 & 实时多轮问答** | `L16=4/12`, `0/8->4/8` | `L16=5/12` | **`L16=10/12`, `Hyb=11/12`** | **`L16=9/12`, `Hyb=11/12`, `0/8->4/8`** |

---

## 5. 第二阶段自主研究进展：NeDO · EwokOS · LA-AHE（`2026-12-07` 纯 C11 实现与对照实测）

> **口径声明**：第 0 节与第 4 节的公开榜单成绩均严格对应已发布的 `v1.1-r12b` 权重（`ama10_best.bin`）。以下为本轮在纯 C11 [`src/`](src/)（`0` 警告、`SRC_PY=0`）与独立对照实验中新完成的 NeDO 学习型优化、EwokOS 低资源执行与 LA-AHE 动态分层字节编码实测结果（含正面收益与诚实的负向/边界结论）。

### 5.1 NeDO 学习型优化与 EwokOS 低资源运行时（纯 C11）
- **通用任意 `K` 轮递归 BPTT 与真动态 Top-`K` MoE（[`ama10_model.c`](src/model/ama10_model.c)、[`ama10_gpu_kernels.c`](src/kernels/ama10_gpu_kernels.c)）**：
  - 将原固定 `Loop=2` 反向传播重构为基于 `last_loop_steps` 的通用 `K = 1..8` 检查点重算 BPTT，并在训练期强制禁用跨序列全局早停（保证严格自回归因果性）；支持任意 `1 <= K_e <= E` 动态路由 Jacobian。
  - 严格 FP32 有限差分验证：`K=1: E_g=2.72e-3`，`K=2: 3.66e-3`，`K=3: 2.87e-3`，`K=4: 3.77e-3`，`TopK=1/3: 3.91e-3`，`TopK=3/3: 4.29e-3`（**全部 `EXACT_PASS`**）。
- **纯 C11 NeDO 跨轮隐状态控制器（`--nedo-ctrl`）**：
  - 3 种子消融证实标量跨轮控制优于逐通道（`D:scalar 7.8006 < D:grouped 7.8299 < D:channel 7.8863`），且全面优于固定 `0.30` 基线（`7.8425 ± 0.0925`）：**`E:scalar = 7.7874 ± 0.0773 (-0.055 nats)`**、**`C:scalar = 7.7925 ± 0.0363`（方差降 `2.5×`）**；因果代理梯度 `Q_psi` 在未见样本 `eta=0.10` 下使 **`100%`** 批次降损（`dL=-0.0266`，大步长 `eta=0.50` 退化 `+0.1844`）。
  - 已原生实现于纯 C11 GPU 核（`k_nedo_step_fwd/bwd`）：初始步与 `0.30` 等价误差 **`5.72e-09`**，扩展状态 BPTT 有限差分 **`E_g = 2.107e-04`（`K=3`, `EXACT_PASS`）**；已在 `276.9M` 实模 `Loop=2 (24L)` 上跑通真实训练（**`2,085 tok/s`，`5,002 / 6,140 MB` 显存，`composite=0.7109`，`math=1.000`，`code=1.000`**）。
- **EwokOS 启发式 GPU 常驻解码与 VMM 生命周期管理（[`ama10_gpu_kernels.c`](src/kernels/ama10_gpu_kernels.c)、[`ama10_vmm.c`](src/memory/ama10_vmm.c)）**：
  - 实现融合 QKV GEMV（`k_qkv_gemv_bf16`）、**零 D2H 同步的 GPU 常驻稀疏 Top-`K` MoE 解码** 与 **分循环阶段独立 KV-Cache**：
    - **`Loop=1 (16L)`**：`155.7 ->` **`229.4 tok/s`**（相对旧 KV-Cache 再提速 **`+47.3%`**，`2.59×` 于 `O(T^2)`，输出位级一致）。
    - **`Loop=2 (24L)`**：**`171.6 tok/s`**（**`2.78×`** 加速，速度反超旧版 `Loop=1`！）。
    - **`Loop=3 (32L)`**：**`140.1 tok/s`**（**`3.13×`** 加速）。
  - 新增 VMM DMA Pin/事件计数保护、**16 MB 分块流式权重插值**（消除 `1.1 GB` 临时堆峰值）及 **完整 RSI 事务回滚 `Omega_t`**（权重 + 8-bit AdamW + 步数 + BDH + RNG + 游标，位级还原误差 `0.00e+00`）与穷举 `argmax` Alpha 搜索。
- **BDH 局部可塑性、Lazy Decay 修复、两级粗聚类加速与前向门控融合（[`ama10_bdh.c`](src/runtime/ama10_bdh.c)）**：
  - 修复 `dt > 100000` 错误清零（`decay=0.99999 @ dt=100001 -> 0.367874`，误差 `0.00e+00`）。
  - 新增 **纯 C11 NeDO 自适应局部可塑性**（同时突破单次写入与长期遗忘权衡：`1-shot MSE = 0.00001`、事实修正 `0.9994`、200 步长期保持 **`0.8274`** 全面超越固定 Delta `0.7951–0.8083`）及 **2 级球面粗聚类索引**（`N=1K..16K` 完整检索提速 **`2.51×–2.74×`**，32 事实召回 `0.9794–0.9983`）。
  - 验证前向门控 BDH 隐状态融合（`Delta L_M = +5.2889 nats`，准确率 `3.37% -> 98.88%`）与 **因果价值头 `V_psi` 自适应早停**（平均仅 **`1.35` 轮** 达 `98.93%`，相对朴素 `rel_dH` `2.58` 轮省算 **`1.91×`**）。
- **权重优化器、可微物理势能 `G(X)` 与 OpenCL 实测审计**：
  - 3 种子优化器对照：**`Muon-Hybrid (NS-5)`（`val_ce = 7.4544`, `ppl 1727`）** 在等步数与**等训练耗时（`~22s`，对比 590 步 `AdamW 7.7408 / ppl 2300`）** 下均显著胜出（**`-24.9%` PPL**）；简单 `NeDO-Scale AdamW` 仅微弱改善 `-0.029 nats` 且方差更高。
  - 自监督可微物理 `G(X)`（无教师轨迹）：`K=4` 单步能量匹配 `GD (K=20)`（`G=0.984`，**`4.1×` 提速**），诚实记录未做多步展开训练时 10 步闭环滚动存在轻微过冲（`19.38` vs `18.03`）。
  - OpenCL vs 严格 FP32 cuBLAS（`1024^3`）：CUDA `5,835.6 GF/s`，RTX 4050 OCL `2,114.7 GF/s`（`R=0.362, fp16=0, sg=0`），Intel Iris Xe OCL `463.1 GF/s`（`R=0.079, fp16=1, sg=1, max_err=8.05e-7`）。

### 5.2 LA-AHE：无损字节分层编码与自主语义认知
- **纯 C11 无损字节+可信协议分离编解码（[`ama10_runtime.c`](src/runtime/ama10_runtime.c)）与 LA-AHE 引擎（[`ama10_laahe.c`](src/runtime/ama10_laahe.c)）**：
  - 彻底分离普通原始字节（`0..255`，NUL/UTF-8/Emoji/非法字节全无损）与独立可信协议空间（`256..319`），根治 `v1.1-r12b` 实测暴露的用户文本 `<|sys|>` 权限劫持漏洞。
  - 纯 C11 原生实现 H-Net 余弦边界路由与 `L_ratio`、EwokOS 紧凑 CSR 变长打包（`U_batch`）、精确因果 EMA Dechunking（前向、反向 BPTT 有限差分 `E_g = 1.39e-04` 与流式位级一致 `0.00e+00`）、Sherman-Morrison 低秩 ByteFlow 编码率增量与 FP32 多标签 Bernoulli JS 散度。
- **`A00..A16` 统一 Bits-per-Byte（BPB）对照实测**：
  - **数学认证全通过**：全部 6 种动态分块前缀不变性 **`0.00e+00`**、全量/逐字节流式一致性 **`1.49e-07`**、平滑 EMA BPTT 有限差分 **`E_g = 6.459e-08`（`EXACT_PASS`）**。
  - **Label Dropout 扫频（`A01`）**：`p = 50%–75%` 将标签依赖率从 **`11.3%` 降至 `0.0%`**（`D_tag = 0.0pp`），无标签准确率提升 **`43.8% -> 50.0%`**。
  - **统一 BPB 架构矩阵（等原始字节 `491 KB`、随机初始化）**：**`A12 联合边界（H-Net + 语义 Bernoulli JS + ByteFlow + BLT 局部熵）`** 以 **`BPB = 4.7066`** 夺得全部 9 种字节架构第 1，同时击败纯字节（`A05 = 4.7368`）、固定分块（`A06 = 4.8742`）、单 H-Net（`A07 = 4.8004`）、ByteFlow（`A10 = 4.7290`）与 BLT（`A11 = 4.7760`），每字节计算量降 **`1.84×`（`4.86 vs 8.92 MF/B`，`R=4.44`）** 且梯度冲突为正对齐（`cos=+0.09 / +0.13`）。（诚实边界：在 `491 KB` 小语料随机初始化下，预训练 BPE `A00` 因内置词表统计起点更低 `3.3563 BPB`，但存在 `5.2×` 跨语种/方言失衡与协议劫持问题；冻结主干的 `A16` Bolmo Stage-1 适配 200 步为 `5.04 BPB`，需要更大规模 Stage-2 联合解冻。）

### 5.3 Phase-3：统一原生架构扩展、纯 C11 GPU Muon 与 LA-AHE（`2026-12-07`）
- **纯 C11 GPU 生产路径完整集成（`src/`，`SRC_PY=0`，0 编译警告，9 项全量自检 `9.5s` 全 PASS）**：
  - **纯 C11 GPU Muon-Hybrid NS-5（`--muon --muon-nedo-scale`，[`ama10_gpu_kernels.c`](src/kernels/ama10_gpu_kernels.c)、[`ama10_model.c`](src/model/ama10_model.c)）**：采用与主优化器一致的非线性 8-bit AdamW 切片码本 + cuBLAS 右 Gram 5 步牛顿-舒尔茨正交化（SwiGLU 算力省 `19×`），复用 `m->logits` 实现 **`+0.0 MB` 额外显存**（276.9M `5,000.5 / 6,140 MB`）。纯 C11 真实 token 对照：**`Muon+NeDO-Scale`（`val_ppl 3367.5`）优于等步 `8-bit AdamW`（`3707.3`，`-9.2%`）与 200 步 `AdamW`（`3933.6`，`-14.4%`）**，`Omega_t` 全事务回滚位级精确（`restore_diff=0.00e+00`, `post_step_w_diff=1.49e-08`）。
  - **纯 C11 原生 GPU LA-AHE 引擎（`--mode laahe`，[`ama10_laahe_gpu.h`](src/include/ama10_laahe_gpu.h)、[`ama10_laahe_gpu.c`](src/model/ama10_laahe_gpu.c)）**：端到端无损字节+协议（`V=320`）因果卷积 → `A12` 动态边界路由 → CSR 压缩 → `K=2` 递归因果核心 → 精确反向 BPTT 因果 EMA 反分块 → Muon NS-5（`prefix_diff = 2.09e-07`, `FD_Eg = 2.31e-03`）。在 `16.50 MB` 真实多语种 UTF-8 上纯 C11 GPU 从零训练 `3.56M` 仅耗时 **`25.4s`**（`88,973 B/s`，`1,456 MB` 显存），留出测试 **`BPB = 3.3282`**（`R=4.34`, `TTFT=2.10 ms`, `488.4 Bytes/s`）。
  - **因果价值早停 `V_psi`（`--value-stop`）与严格 Dev / Locked Test 分离的 RSI** 已集成入主引擎。
- **Phase-3 受控研究实测（正负结果全部如实披露）**：
  - **多步展开自监督可微物理 `G(X)`（`H=1..16`，零教师求解器）**：彻底根治 20 步闭环滚动过冲——**`H=16` 达 `20st_G = 5.82`**（较 `H=1` `239.58` 降 **`41.2×`**，较 **`GD K=20` `21.65` 降 `3.72×`**，穿透降 `3.64×`，且快 **`3.64×`（`105.6 vs 384.1 ms`）**）。
  - **LA-AHE Scaling Law（`0.5 -> 15.0 MB` 零重复真实 UTF-8）**：`A12` 与 `A00 BPE` 的 BPB 差距随规模缩窄过半（`+1.6483 -> +0.7769`，幂律指数 `0.121` vs `0.064`）；**等算力（`57.76 TFLOPs`）下 `A12 (4.0327)` 在全部字节架构中排名第 1**（`A07 4.0569`、`A05 4.1105`，比纯字节省 `1.81×` FLOPs）；等时间（`115.1s`）下 `A07 H-Net (3.4325)` 比纯字节快 `1.44×` 且优于 Python 版 `A12 (3.6703)`，印证生产路由必须融合在 C11 GPU 核内。
  - **联合计算预算 `Q(R, K)`**：在纯字节预算（`6.98M FLOP/B`）内，`LA-AHE (R=4, K=1)` 省算 `1.71×`，将节省算力投入 `LA-AHE+NeDO (R=4, K=2)`（`5.63M`）可改善算法推理 `AlgBPB (2.7717 -> 2.7473)`，而过度压缩 `R=6` 会同时损伤语言与推理。
  - **276.9M 因果 `Q_psi`、`V_psi` 与真实自然语言 BDH 事实修正**：`Q_psi` 四领域留出 `Pearson_r=+0.4642, SignAcc=87.5%`；`V_psi` 零标签精准分流 `Easy=1.00 / Hard=2.10`；24 组零样本 EN/ZH/跨语言事实修正中，**读出侧（`h_final_norm`）BDH 融合**呈现清晰排序 `Hebbian Append (-0.143 干扰退化) < Base (+0.254) < Fixed-Delta (+0.301) < NeDO Adaptive (+0.611, 2.41× 边际)`（解决了冻结骨干 Layer-4 瓶颈 `41.7%`）。
  - **276.9M Phase-3 候选验收与安全门禁**：`Muon NS-5 + NeDO Loop=2 + 50% 标签丢弃 FormatSpread + 2 轮 Dev/Test 分离 RSI` 将纯自然语言无标签准确率 **`Q_plain` 从 `0.0%` 提升至 `20.8%`（`+20.8pp`）**（`R_dep 100.0% -> 66.7%`），客家话 BPB（`3.097 -> 3.088`）、`ARC-E norm`（`37.25% -> 37.84%`）、`LAMBADA`（`12.09% -> 12.42%`）及 3 项 Locked-Test RSI 均改善；但因 `muon_lr_mult=8.0x` 对已收敛权重微调步长偏大导致总 Macro BPB（`2.2532 -> 2.2746`）、6 项公开均值（`34.58% -> 34.13%`）及开放生成流畅度回退，**严格执行安全门禁，受保护稳定基线 `v1.1-r12b`（`ama10_best.bin`，SHA256 `a1caf667bbcc9475...`）保持原样未覆盖**。

---

## 6. 从源码编译与运行（纯 C11）

```powershell
mingw32-make -C src all

# 运行完整纯 C11 自检（全部 9 项：ggml_gallocr + BDH + 无损字节编解码 + CPU/GPU LA-AHE + 1M VMM）
.\src\build\ama10_engine.exe --resume --ckpt runs/ama10_data/ama10_best.bin --test --spot-only --multimodal

# 开启自适应递归计算深度 + 纯 C11 NeDO 跨轮控制器 + 因果价值早停 V_psi
.\src\build\ama10_engine.exe --resume --ckpt runs/ama10_data/ama10_best.bin --think-loops 2 --nedo-ctrl --value-stop 0.15 --spot-only

# 原生纯 C11 GPU 字节级 LA-AHE（A12 + K=2 + Muon NS-5）训练与流式推理
.\src\build\ama10_engine.exe --mode laahe --test --laahe-bytes runs/ama10_data/laahe_utf8_p3.txt --laahe-steps 1000 --laahe-out runs/ama10_data/ama10_laahe_a12_p3.bin
```

---

## 7. 下一阶段持续研发路线

- **校准学习率 Muon-Hybrid（预训练 `6–8×`、微调 `1–2×`）+ Label Dropout (`p=50%`) 大规模持续预训练**：向 `150M–300M+` 全新多语种与方言长文语料推进，在保持开放生成流畅度的同时彻底消除 FormatSpread 标签依赖。
- **百 MB 级纯 C11 原生 GPU LA-AHE（`A12`）扩展**：将 `ama10_laahe_gpu.c`（`D=512..768`）推进至 `50 MB -> 500 MB+` 原始 UTF-8 语料流，验证字节级分层编码对 BPE 的大规模超越点。
