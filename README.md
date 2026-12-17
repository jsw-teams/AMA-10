# AMA-10：统一多模态智能研究

AMA-10 正在探索一种面向边缘设备的统一多模态模型：以动态事件单元、稀疏突触式计算、层级记忆和自监督未来状态预测为共同主干，覆盖语言、图像、音频、视频、数学、编程与工具操作。项目坚持 C11 主机端实现和单一 OpenCL 计算后端，并以实测结果决定后续结构与训练方向。

**当前阶段：首次大规模文本/JEPA 流式更新已按要求终止，候选未生成；初始化种子保留。此工作区状态不是可发布模型。** 受保护基线内容保存在本地，研发期间不覆盖。任何权重的公开发布都需要项目负责人明确批准。

## 设计概览

模型以无损 UTF-8 字节和类型化控制事件作为输入基础，由可学习的因果路由器按上下文组合动态 cell；有序递归扫描将 cell 汇聚为更高层 page。BDH 启发的稀疏突触图负责跨特征交互，层级状态记忆保存长程信息。预测分支使用同一模型初始化的 EMA 自目标，预测未来 cell/page 表征，并与事件级语言目标共同训练；不依赖外部生成模型作为教师。

长上下文目标为 200K–1M tokens。容量规划通过分层 cell/page 状态、分段 BPTT 和流式输入实现；只有完成端到端长序列的预填充、跨段检索、持续对话及生成测量后，才能报告相应上下文能力。

各模态使用统一事件接口，分别接入视觉、音频、视频/物理预测与动作/工具目标。它们是否已形成可用的联合模型，以本 README 的实测状态为准；存在代码或接口不等于能力已验收。

## 已完成的本地实测

以下结果是在当前工作区执行并记录的工程检查，不代表模型能力榜单或发布验收：

- 使用 `-O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter` 构建成功。
- RTX 4050（OpenCL P0:D0）和 Intel Iris Xe（OpenCL P1:D0）的 `--self-test` 均通过。
- 两卡动态 cell 前向与反向向量积对照通过；最大绝对误差约为 `1.2e-7`。层级记忆的状态、梯度及有限差分检查通过。
- 两卡序列扫描在 1、16、128 cells 上通过 CPU/GPU 对照；最大绝对误差约为 `3.51e-7`。
- 训练数据流完整性自检通过。当前这项检查验证数据流读取和恢复一致性，不代表训练收敛或任务效果。
- 上述检查发现并修复了 OpenCL 动态路由特征偏移，以及层级记忆反向参考缓冲区越界；随后在两卡复测通过。
- Lean 4 规格位于 `formal/`。它们对若干离散结构性质和梯度公式进行形式化检查；不证明 GPU C 实现与规格完全等价，也不证明训练收敛、长上下文质量或产品能力。

当前候选没有训练后验证损失、长上下文、通用任务、多模态感官审计或正式基准结果。本 README 不沿用既有模型分数代表当前候选。

## Lean 4 形式化检查

`formal/` 使用 Lean 4.36.0 和 Mathlib v4.36.0。当前源码命名下的 `lake build` 完成 4,784 个 jobs、零警告。形式化规格覆盖稀疏图结构与密度界、动态分段/流式扫描性质、JEPA 查询与目标位置隔离性质，以及部分记忆、递归状态和预测损失的实数域性质。

在 `formal/` 下复现：

```powershell
lake exe cache get
lake build
```

这些证明约束抽象规格和所声明的数学性质；没有证明 C/OpenCL 实现与 Lean 规格的完整精化，也没有证明生产训练的联合梯度、数值稳定性、训练收敛或任务质量。相关能力仍需通过 C/OpenCL 对照测试和训练后实验验证。

## 当前训练与交接

本次使用真实 SFT 字节流进行的文本/JEPA 更新在运行约 **3 小时 57 分钟**后按用户要求终止。终止前 RTX 4050 仍有活动计算负载；没有段计数、loss 或完成时间遥测，现有证据无法区分“计算仍在推进”与“某个段异常变慢”。

本地相关文件：

- 初始化种子：`runs/p4_warehouse/checkpoints/initialization.ama`，284,915,904 bytes，终止后 SHA-256 为 `B3602152A4E128CA7AD9E55D09DC3982762C5A4DFE32A428C20DED1FCE526CA1`。
- 受保护基线：`runs/p4_warehouse/checkpoints/protected_baseline.ama`，530,660,948 bytes；重命名后 SHA-256 仍为 `43DA8C2635D047A98F6C934719790673CC341C18A97E60B3B5233D36424E135A`。
- 训练数据：`runs/p4_warehouse/shards_sft/sft_c001_train_bytes.bin`
- 候选目标：`runs/p4_warehouse/checkpoints/candidate.ama`
- 候选及 `.opt` 均未生成；受保护基线保持未触碰。

根因来自单次更新的工作量配置与可观测性：最多 200,000 cells、每段容量 4,096、BPTT chunk 32、学习率 `1e-5`。runner 按 `segment_cells / 8` 计算每段 512 个 cell，因而为本次上限预留最多 **391 段**。它先顺序前扫并把每段状态留在进程内存，再从末段向前逐段重读、重算前向并执行反向传播；直到整个反向遍历成功后才应用优化器并原子写候选。日志只在全量前扫/反向结束后打印，段间没有进度回调、磁盘恢复点或中间候选。`checkpoint estimate=1,064,051,072` 是容量估算，不是已落盘检查点。

终止时没有持久化梯度，因此本次内存更新已舍弃；初始化种子的修改时间与内容保持不变，候选路径和 `.opt` 路径均不存在。没有生成训练 loss、实际段数、cell 数、JEPA 配对数或 checkpoint，不能据此评价更新质量。

下一轮训练结构需要把“训练窗口长度”与“语料遍历上限”分开：按 4,096-event 窗口做有界 BPTT，窗口间延续前向记忆状态，明确梯度截断边界；每个有界更新完成后原子保存模型、优化器、数据游标和随机数状态，并输出段级吞吐、loss 和 cell/JEPA 计数。需要用 Lean 规格描述确定性续训与边界状态不变量，再以短序列精确梯度对照和双卡实测验收。该结构变更和新训练尚未执行。

此前的长任务命令记录如下；同样的 200,000-cell 上限不作为下一轮默认配置：

```powershell
.\src\build\ama10_engine.exe `
  --core-dynamic-text-stream-step `
  --core-dynamic-text-train runs/p4_warehouse/shards_sft/sft_c001_train_bytes.bin `
  --core-dynamic-text-seed runs/p4_warehouse/checkpoints/initialization.ama `
  --core-dynamic-text-stream-candidate runs/p4_warehouse/checkpoints/candidate.ama `
  --core-dynamic-text-max-cells 200000 --platform 0 --device 0
```

当前种子仅作为本地实验起点保留。新候选通过完整性、双卡前向一致性、训练/验证指标后，才进入长上下文、双语、数学/编程/工具执行、在线基准和多模态验收。

## 构建与基础检查

Windows PowerShell，需安装 MinGW-w64 GCC、GNU Make 和支持 OpenCL 的 GPU 驱动：

```powershell
mingw32-make -C src all CFLAGS="-O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter -Iinclude"
.\src\build\ama10_engine.exe --self-test --platform 0 --device 0
.\src\build\ama10_engine.exe --self-test --platform 1 --device 0
```

动态 cell、序列扫描和训练数据流的专项检查可从 `src/train/ama10_main.c` 中相应的专项自检命令入口运行。具体参数以当前引擎 `--help` 和源码为准。

## 数据与复现资产

本地 `runs/` 快照约为 **65.87 GB**，低于 100 GB 工作区预算。它包含训练分片、多模态样本、模型/优化器检查点、缓存、验证与评测资产；这些类别不能视为同一种可公开文件。源代码、固定随机种子、配置、数据生成脚本、必要的训练数据和校验清单，是形成可复现实验包的核心内容。

本地主要数据目录的文件系统盘点如下（十进制 GB，包含该目录下全部文件）：

| 本地目录 | 文件数 | 大小 | 内容分组 |
|---|---:|---:|---|
| `p4_warehouse/shards_v3/` | 18 | 2.112 GB | 通用文本分片及索引/元数据 |
| `p4_warehouse/shards_bytes/` | 160 | 11.761 GB | 字节格式训练分片 |
| `p4_warehouse/shards_tok/` | 160 | 9.726 GB | token 格式训练分片 |
| `p4_warehouse/shards_sft/` | 2 | 0.151 GB | 对话与任务 SFT 数据 |
| `multimodal_prod/` | 79 | 5.158 GB | 视觉、语音、Vocos、视频/物理数据及派生文件 |
| `p4_warehouse/checkpoints/` | 54 | 17.897 GB | 模型与优化器检查点 |
| `p4_warehouse/hf_cache/` | 158 | 7.262 GB | 上游数据/模型缓存 |

这些是目录级原始大小，含有不同用途与格式，不能直接相加后当作新的复现包。根目录 `DATA_MANIFEST.csv` 为获准上传的四个目录列出 259 个文件的相对路径、字节数、SHA-256 与用途分组；其中 66 个标为锁定测试。生成脚本与训练命令仍需随训练流程记录。

已知多模态分片包括 `vision_flickr224.bin`（3,200 train / 400 test）、`speech_continuous_mel80.bin`（保留 204 条测试记录）、`ljspeech_vocos_stft.bin` 和 `video_physics_64rgb.bin`。划分信息以对应二进制记录格式和本地 manifest 为准；复现上传清单需要给各资产生成 SHA-256，并分别标识训练、验证和锁定测试用途。

项目负责人已确认使用 Git LFS 上传约 19.2 GB 当前训练/多模态复现数据。授权的 259 个数据文件由 LFS 管理；检查点、优化器状态和模型权重留在本地，直至获得明确的公开发布批准。训练、验证和锁定评测资产在清单中分开标注。

## 发布状态

当前状态是研发交接，不是发布候选通过：训练更新已终止且没有候选权重。先重构可观测、可恢复的有界训练步骤，再执行文本与长上下文评测、通用代码/数学/工具执行测试、双卡 Pareto、多模态 held-out 指标和人工感官审计。产品视频及多语言发布片应使用最终验收模型的真实生成素材。

源码文件与训练接口已统一采用中性 Core 命名；检查点 magic 与各自格式号保留，确保现有读取器按格式区分输入。当前 README 是项目中文总览；后续状态更新应维护本文件，避免重复堆叠阶段报告。
