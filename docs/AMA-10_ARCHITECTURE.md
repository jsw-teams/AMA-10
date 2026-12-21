# AMA-10 技术架构与从零训练研究蓝图

> **定位**：面向边缘设备的原生全模态（Any-to-Any：文本 + 图像 + 语音）、广覆盖多语言（50–100+ 语种）、零 PyTorch 依赖纯 C11 训练与推理一体化架构。
> **核心理念**：不以“参数规模与算力堆砌”作为对齐主流大模型能力的唯一路径，而是基于 **2025–2026 前沿研究突破**，从随机权重出发重构表征压缩、线性记忆、潜空间循环推理、统一流匹配生成与矩阵谱优化。

---

## 1. 2025–2026 前沿文献调研与 AMA-10 五大核心突破

AMA-10 的架构不是已有组件的简单拼接，而是针对“端侧全模态 + 广覆盖多语言 + 从零训练”五大结构性矛盾的系统性综合：

| 端侧核心矛盾 | 2025–2026 前沿参考 | AMA-10 突破性融合设计 |
| :--- | :--- | :--- |
| **1. 词表膨胀与小语种碎片化**（256k BPE 吃掉 35% 端侧参数且破坏 100+ 语种公平性） | **H-Net** (*Hwang, Wang, Gu, Jul 2025, arXiv:2507.07955*), **H-Net++** (Aug 2025), **BLT** (Meta, 2024/2026) | **全模态动态分块 (OS-DC)**：文本采用 264 词表（原始 UTF-8 字节 + 8 个模态控制符），图像/音频直接输入连续 Patch/Frame，由端到端可微余弦边界路由器自动按信息熵动态压缩序列，Embedding 体积缩小 **1000×**，天然支持 100+ 语种零 OOV。 |
| **2. 全模态长上下文 KV Cache 爆炸**（多图 + 长语音 + 长对话撑爆内存） | **Gated DeltaNet / Stable GDN-2** (2025–2026), **Titans** (*Behrouz et al., Jan 2025*) | **Delta-Latent 混合骨干 (DLRB)**：采用 `3:1` 混合层结构——每 3 层 **Gated DeltaNet**（$O(1)$ 状态内存、L2 归一化键保证谱稳定、精准联想擦除与覆写）搭配 1 层 **GQA + QK-Norm + RoPE**（保证全局精确检索）。 |
| **3. 静态参数量受限 vs 复杂推理深度**（小模型难以直接输出深层推理） | **Recurrent Depth Latent Reasoning / Huginn** (*Geiping et al., NeurIPS 2025*), **LRT** (2026) | **自适应循环深度潜空间推理**：将核心骨干封装为 Prelude → Recurrent Core ($R$ 次循环，带输入注入) → Coda。以“计算深度换参数体积”，简单输入 $R=1$，复杂多模态/多步推理在测试时动态提升 $R=4 \sim 8$，无需增加任何参数。 |
| **4. 理解与生成表征割裂**（离散码本损失细节，外部扩散模型臃肿） | **PITA** (Dec 2026), **FUDOKI** (2025/2026), **AR-Omni** (Jan 2026), **UniFlow-Audio** (2025) | **单骨干双目标统一 Any-to-Any**：文本字节走**因果自回归 (AR Cross-Entropy)**；图像 Patch 与语音 Frame 走**连续条件整流流匹配 (Conditional Rectified Flow Matching)**，共享同一潜空间骨干与无外部 VAE/Codec 的原生态前端，4–8 步 ODE 即可高质量生成。 |
| **5. 随机权重训练收敛慢 + 端侧量化掉点** | **Muon Optimizer** (*Jordan 2024; Scalable Muon 2025; MuonQ 2026*), **QuEST** (*Feb 2025, arXiv:2502.05003*), **BitNet b1.58** (ACL 2025) | **纯 C 原生 Muon + QuEST/b1.58 QAT**：所有 2D 隐藏权重矩阵使用 Newton-Schulz 正交化 **Muon** 优化器，1D/嵌入/路由参数使用 **AdamW**；线性层内置 **Walsh-Hadamard 旋转 + b1.58 三值 STE 量化感知训练**，从第 0 步起即面向极低比特端侧部署训练。 |

---

## 2. AMA-10 数学形式化与数据流

```text
  [UTF-8 Bytes (264)]    [Raw Image Patches]    [Raw Audio Frames]
          │                      │                      │
    Byte Embed             Linear Proj            Linear Proj
          └──────────────┬───────┴──────────────────────┘
                         ▼  (+ Modality Embed)
          ┌──────────────────────────────────────────┐
          │  Stage A: Local Causal Encoder (Conv1D)  │  (Length T, Dim D)
          └──────────────────────┬───────────────────┘
                                 │  Residual Skip e_t ───────────────────────┐
                                 ▼                                           │
          ┌──────────────────────────────────────────┐                       │
          │  Stage B: Dynamic Boundary Router (H-Net)│  p_t = 0.5(1-cos(q_t, k_{t-1}))
          │  Dynamic Chunking: T ──► M  (M << T)     │  Ratio Balance Loss L_ratio
          └──────────────────────┬───────────────────┘                       │
                                 ▼                                           │
          ┌──────────────────────────────────────────┐                       │
          │  Stage C: Recurrent DLRB Core (R loops)  │                       │
          │   Input Injection: u^(r) = Norm(h + γx)  │                       │
          │   ├─ Layer 0..2: Gated DeltaNet + SwiGLU │  (O(1) matrix state)  │
          │   └─ Layer 3:    GQA (QK-Norm)  + SwiGLU │  (Global retrieval)   │
          └──────────────────────┬───────────────────┘                       │
                                 ▼                                           │
          ┌──────────────────────────────────────────┐                       │
          │  Stage D: Causal EMA Dechunker (M ──► T) │  z̃_t = p_t z̄_t + (1-p_t) z̃_{t-1}
          │  U-Net Fusion: o_t = RMSNorm(e_t + W z̃_t)│◄──────────────────────┘
          └──────────┬───────────────────┬───────────┘
                     ▼                   ▼
        ┌─────────────────────┐  ┌────────────────────────────────┐
        │ AR UTF-8 Byte Head  │  │ Conditional Rectified Flow Head│
        │  P(byte_{t+1} | o_t)│  │ v_θ(x_τ, τ | o_t) ≈ x_1 - ε    │
        │  (100+ Languages)   │  │ (Raw Image Patch & Audio Frame)│
        └─────────────────────┘  └────────────────────────────────┘
```

### 2.1 全模态动态分块 (OS-DC)
对任意模态的局部编码序列 $e_0, \dots, e_{T-1} \in \mathbb{R}^D$：
1. 计算边界概率 $p_0 = 1$，对 $t \ge 1$：
   $$p_t = \frac{1}{2}\left(1 - \frac{\langle q_t, k_{t-1} \rangle}{\|q_t\|_2 \|k_{t-1}\|_2 + \epsilon}\right) \in [0, 1]$$
2. 选取 $b_t = \mathbb{I}(p_t \ge 0.5)$ 对应的 $M$ 个高信息密度位置进入深层核心骨干。
3. **动态压缩率平衡损失**（设目标压缩率 $r = 1/N$，$F = \frac{1}{T}\sum_t b_t$ 截断梯度，$G = \frac{1}{T}\sum_t p_t$ 保留梯度）：
   $$\mathcal{L}_{\text{ratio}} = \frac{N}{N-1}\Big((N-1) F \cdot G + (1 - F)(1 - G)\Big)$$
4. **因果 EMA 反分块**（同时将任务梯度直接反传至边界概率 $p_t$）：
   $$\tilde{z}_t = p_t \cdot \bar{z}_{m(t)} + (1 - p_t) \cdot \tilde{z}_{t-1}$$

### 2.2 谱稳定 Gated DeltaNet
每个头维护矩阵状态 $S_t \in \mathbb{R}^{d \times d}$，对归一化键 $\hat{k}_t = k_t / \|k_t\|_2$ 与归一化查询 $\hat{q}_t = q_t / \|q_t\|_2$：
$$u_t = S_{t-1}\hat{k}_t, \qquad S_t = \alpha_t S_{t-1} + \beta_t (v_t - \alpha_t u_t)\hat{k}_t^\top, \qquad y_t = S_t \hat{q}_t$$
其中 $\alpha_t = \sigma(a_t) \in (0, 1)$ 控制遗忘衰减，$\beta_t = \sigma(b_t) \in (0, 1)$ 控制联想覆写步长。由于 $\|\hat{k}_t\|_2 = 1$，擦除算子 $I - \beta_t \hat{k}_t \hat{k}_t^\top$ 的特征值严格落在 $(0, 1]$，彻底消除长序列发散风险。

### 2.3 条件整流流匹配 (Rectified Flow Matching)
对于连续模态目标 $x_1$（图像 RGB Patch 或音频波形 Frame），采样 $\epsilon \sim \mathcal{N}(0, I)$ 与 $\tau \sim \mathcal{U}(0, 1)$：
$$x_\tau = (1 - \tau)\epsilon + \tau x_1, \qquad \mathcal{L}_{\text{flow}} = \mathbb{E}_{\tau, \epsilon}\left[\|v_\theta(x_\tau, \tau \mid o_t) - (x_1 - \epsilon)\|_2^2\right]$$
推理时从纯噪声 $x_0 \sim \mathcal{N}(0, I)$ 出发，沿直路径执行 8 步 Heun/Euler 积分即可直接合成原始图像块或波形帧。

### 2.4 混合 Muon + AdamW 优化与原生低比特
- **Muon (2D 矩阵)**：对动量缓冲区 $M_t = \mu M_{t-1} + G_t$ 执行 5 步五次多项式 Newton-Schulz 迭代近似极分解正交化 $\text{Ortho}(M_t)$，使每一层矩阵更新沿谱范数最速下降方向推进，显著提升随机权重起步阶段的样本效率。
- **QuEST/b1.58 原生 QAT**：可选开启快速 Walsh-Hadamard 变换（FWHT）将激活与权重能量均匀扩散消除离群值，再执行 AbsMean 三值量化 $Q(W) = \gamma \cdot \text{clip}(\text{round}(W/\gamma), -1, 1)$ 与直通估计器（STE）反传。

---

## 3. 从验证级小尺度到生产级端侧的演进谱系

本仓库统一支持同一套纯 C 引擎下的多档位缩放（仅修改 `AMA10Config` 预设）：

| 档位 | `d_model` | `core_layers` | 默认循环深度 $R$ | 约总参数量 | 原生 b1.58 权重体积 | 用途 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **AMA-10-Micro** | 64 | 4 (3 GDN + 1 GQA) | 2 | ~0.25M | ~50 KB | CPU 秒级梯度校验、算法消融、全流程单测 |
| **AMA-10-Nano** | 192 | 4 (3 GDN + 1 GQA) | 2–4 | ~2.3M | ~0.5 MB | 单机从零训练验证多语 UTF-8 + 图/音流匹配涌现 |
| **AMA-10-Val-50M** | 512 | 8 (6 GDN + 2 GQA) | 4 | ~48M | ~10 MB | 端侧 Scaling Law 验证、多教师蒸馏与 RLVR 试点 |
| **AMA-10-Edge-1B** | 1536 | 16 (12 GDN + 4 GQA) | 4–8 | ~1.05B | ~220 MB | 生产级手机/PC/边缘端主力全模态多语言模型 |

---

## 4. 纯 C11 框架工程设计原则（零 PyTorch 依赖）

1. **零外部重型依赖**：仅依赖标准 C11 (`libc`, `libm`)，可选 OpenMP 多线程加速与 AVX2/NEON 向量化；编译产物为单个极简原生可执行文件。
2. **解析反向传播 + 自动数值梯度校验**：所有核心算子（Gated DeltaNet、GQA+RoPE、H-Net 动态分块/反分块、循环深度 BPTT、Rectified Flow、RMSNorm、SwiGLU）均手写精确解析反向传播，并通过有限差分 `test_gradcheck` 逐一验证误差 $< 10^{-3}$。
3. **统一参数注册表 (`AMA10ParamList`)**：自动将参数分为 2D 矩阵（路由至 Muon）与 1D/嵌入/标量（路由至 AdamW），统一实现全局梯度裁剪、`.ama10` 二进制权重持久化与 **2-bit 三值紧缩包 (`.ama10q`)** 导出。
4. **后续硬件后端扩展路径**：当前核心 GEMM/FWHT/DeltaNet 核已隔离在 `src/tensor.c` 与 `src/core.c`，未来无需改动模型逻辑即可平滑接入 AVX2/AVX-512、ARM NEON/SME、CUDA/Vulkan Compute Shader 与多线程数据管线。

---

## 5. 从随机权重对齐主流大模型的训练课程路线（中后期规模化指南）

1. **Stage 1（统一表征筑基）**：原始 UTF-8 全球多语平衡语料（50–100+ 语种按温度采样）+ 密集图文配对 + 语音-文本对齐，联合优化 $\mathcal{L}_{\text{AR}} + \mathcal{L}_{\text{flow}} + \lambda \mathcal{L}_{\text{ratio}}$。
2. **Stage 2（多教师分布蒸馏 + 交错长程退火）**：引入前沿开源强模型的 Top-K Logits 蒸馏（On-Policy Reverse+Forward KL）与合成高质量教科书/代码/多图交错数据，随机采样循环深度 $R \in [1, 6]$ 培养潜空间迭代收敛性。
3. **Stage 3（RLVR 可验证强化学习 + 工具协同）**：在数学、代码、OCR、空间定位、语音指令与 JSON 函数调用上使用 GRPO 可验证奖励，训练模型学会自适应切换 $R$ 与调用端侧检索/工具，实现以极小体积逼近主流大模型端到端能力。
