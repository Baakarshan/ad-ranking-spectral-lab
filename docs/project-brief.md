# 项目二：工业级统一序列建模与特征交叉架构评测及门控机制优化

方法与范式

#### 统一输入与逐点自回归监督
将每次曝光样本表示为三组异质特征：非序列用户/上下文特征 $\mathcal{F}$、目标物品特征 $\mathcal{V}$，以及目标时刻 $t$ 之前严格按时间排序的完整反馈历史 $\mathcal{S}_{<t} = (s_1, \dots, s_{t-1})$（同时保留点击等正反馈与曝光未点击等隐式负反馈）。
与传统仅监督最新一次曝光的范式不同，本项目采用**时序逐点自回归监督（Chronological Pointwise Autoregressive Supervision）**：
$$\mathcal{L}_{\mathrm{AR}} = \sum_{t \in \mathcal{T}} \sum_{k=1}^{K} \mathrm{BCE}\!\left(y_{t,k},\, f_\theta(\mathcal{S}_{<t}, \bm{x}_t)\right)$$
其中 $K=6$ 对应多任务二分类头。该目标从单条用户轨迹中生成密集因果梯度，使动作类型直接参与后续目标的兴趣演化建模。

#### 两类统一交互骨干的机制分化
1. **堆叠式统一交互（Stacked Unified Interaction）**：代表模型 **`RankMixer`**。先通过目标注意力 $g_{\mathrm{agg}}(\mathcal{S}, \mathcal{V})$ 将序列压缩为定长摘要矩阵 $\bm{H}_g$，再与非序列及目标特征拼接切块，交替执行无参数 Token 混合与逐 Token MLP：
   $$\bm{H}_g = g_{\mathrm{agg}}(\bm{H}_{\mathcal{S}}, \bm{H}_{\mathcal{F},\mathcal{V}}), \quad \hat{y} = \phi_{\mathrm{stack}}(\bm{H}_{\mathcal{F},\mathcal{V}}, \bm{H}_g)$$
   *核心瓶颈*：前端压缩丢弃了细粒度序列结构，导致加深网络或拉长历史序列收益有限，主要依赖拓宽 Token 维度提升表达。
2. **逐层融合式统一交互（Layer-wise Unified Interaction）**：代表模型 **`OneTrans`、`HyFormer`、`UltraHSTU`**。在每一层网络 $l$ 中同时维持序列 Token 与非序列 Token，并在层内实时交互：
   $$\bigl(\bm{H}_{\mathcal{S}}^{(l+1)},\, \bm{H}_{\mathcal{F},\mathcal{V}}^{(l+1)}\bigr) = g^{(l)}\!\left(\bm{H}_{\mathcal{S}}^{(l)},\, \bm{H}_{\mathcal{F},\mathcal{V}}^{(l)}\right)$$
   *核心特点*：`OneTrans` 采用混合因果/双向注意力与金字塔逐层缩减策略；`HyFormer` 交替解码全局查询并与静态字段交互；`UltraHSTU` 则采用逐点非归一化门控激活（SiLU/Pointwise）与 FlexAttention 混合稀疏模式。

#### 改进机制：面向噪声序列的门控与平滑激活增强
针对真实行为流中“与当前候选无关的高频历史点击噪声多、静态特征与动态行为幅度失衡”的问题，在 `OneTrans` 骨干上构建组合改进模块：
1. **注意力输出门控（AttGate）**：在多头注意力输出后引入可学习的输入依赖 Sigmoid 门控向量，对目标无关的序列更新进行显式抑制。
2. **查询-键归一化（QKNorm）**：在点积注意力前对 $Q, K$ 做 L2/RMS 归一化，稳定多任务梯度尺度，防止长序列下注意力熵坍塌。
3. **平滑带符号激活与自适应稠密优化**：对比将注意力激活由 Softmax 替换为带符号平滑激活（`GeLU` / `SiLU`），保留负向抑制信号，并将稠密网络优化器替换为在 `KuaiRand` 上表现最优的 **`LaProp`**（稀疏 Embedding 保持 `Adagrad`）。

### 4. 数据集与评测协议（确定配置）
* **唯一主数据集**：**`salmon1802/KuaiRand`（UniRank 官方预处理 Parquet 版，总计 11.6 GB）**。通过 `hf download salmon1802/KuaiRand --repo-type dataset` 直接拉取，与 `UniRank` 仓库内 `config/dataset_config.yaml` 的词表和特征声明严格对齐。包含 **40 个特征字段**及 **6 个并发二分类任务**：`is_click`、`is_follow`、`is_like`、`is_comment`、`is_forward`、`long_view`。
* **代码与环境确定**：主代码库为 `salmon1802/UniRank`（v0.7.2）；Python 3.10，`torch==2.8.0`（CUDA 12.6），配置直接复用并扩展 `run_expid.py` 与 `config/model_config.yaml`。
* **确定评测矩阵（5 基线 + 1 改进）**：
  * 传统基线：**`DIN`**
  * 堆叠式代表：**`RankMixer`**
  * 逐层式代表：**`OneTrans`**、**`HyFormer`**（KDD Cup 2026 基准）、**`UltraHSTU`**（Meta HSTU 演进版）
  * 改进模型：**`OneTrans-Enhanced`**（`Field` Token 化 + `QKNorm` + `AttGate` + `LaProp`）
* **严格公平与显著性协议**：
  1. **容量对齐**：所有统一骨干统一固定 `embedding_dim=16`、`token_dim=256`、`num_layers=3`（与 UniRank 论文主表对齐），采用全局时序 8:1:1 切分与 `epochs: 1` 训练。
  2. **评估指标**：对每个任务单独汇报 **`AUC`**、**`gAUC`**（按 `user_index` 分组加权 AUC，最贴近线上推荐体验） 及概率校准指标 **`Logloss`**，同时统计 6 项任务平均 AUC。
  3. **统计显著性检验（严格遵守 UniRank Issue #11 协议）**：第一阶段用固定种子 `20262027` 完成全部 5 个基线对比，选出最强基线；第二阶段仅对**改进模型**与**最强基线**使用 **3 个独立随机种子**重跑，执行双侧 $t$ 检验并汇报 $p$ 值（绝不拿单次 `0.0001` 的波动宣称显著提升）。

### 5. 实验阶段与硬件资源规划（2× RTX 4090 48GB）

| 实验阶段 | 模型与变量设置 | 双卡 4090 48GB 运行配置 | 核心观测现象与验证目标 |
| :--- | :--- | :--- | :--- |
| **1. 主基准横评** | `DIN`、`RankMixer`、`OneTrans`、`HyFormer`、`UltraHSTU` | `max_len=100`，2 卡 DDP，单卡 `batch_size=4096`（有效 `8192`），`bf16` + `torch.compile`，稀疏 `Adagrad(0.05)` + 稠密 `AdamW(1e-4)` | 复现各任务表现分化（如长播/点击与评论/转发对不同范式的偏好差异），记录参数量与单轮耗时 |
| **2. One-Epoch 诊断** | `RankMixer` 与 `OneTrans` | 同上配置，强制设 `epochs: 2`，记录每 0.25 epoch 验证集 AUC | 实证验证推荐排序进入第 2 轮后测试 AUC 出现下降的过拟合规律，确认 `epochs=1` 合理性 |
| **3. 缩放定律评测** | `RankMixer` vs `OneTrans` | 扫描 `max_len ∈ {100, 500, 1000}`、`token_dim ∈ {128, 256}`、`layers ∈ {2, 3, 4}`；`L≥500` 时开启 `gradient_checkpointing: True` 且单卡 `batch_size=1024, accum=4` | 验证 `RankMixer` 仅对 `token_dim` 敏感而 `OneTrans` 随序列长度和深度协同增长（前提是序列足够长以支撑金字塔层削减） |
| **4. 消融与显著性** | `OneTrans` 消融矩阵 | 消融 `Field vs Chunk`、`Softmax vs GeLU`、`AttGate`、`QKNorm`、`LaProp`；最终方案与最强基线各跑 3 种子 | 完成改进点贡献度拆解，输出配对 $t$ 检验 $p$ 值 |
| **5. Infra 吞吐压测** | `OneTrans` (`max_len=1000`) | 逐项开关测试：`FP32基线` → `+BF16` → `+SDPA/torch.compile` → `+Activation Checkpointing` → `+2卡DDP` | 量化记录吞吐加速比（samples/s）与单卡峰值显存降幅，输出帕累托效率曲线 |

---
