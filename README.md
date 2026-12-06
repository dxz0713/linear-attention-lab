# linear-attention-lab

> Linear Attention 组件复现 —— 大模型技术基础课程大作业

## 项目名称

`linear-attention-lab`

## 方向

复现论文提出的 Transformer 组件：**Linear Attention（线性注意力）**。
当前已完成模块 A：线性注意力核心与数值单测，CPU 验证通过。模型集成、训练与正式 GPU 对照实验尚未完成。

## 背景

标准自注意力的计算与显存开销随序列长度呈平方增长（$O(n^2)$），限制了长上下文场景的效率。
Katharopoulos 等人提出基于特征映射的线性注意力，将训练阶段的注意力计算降至线性复杂度 $O(n)$，
并使自回归推理具备 RNN 式的逐步状态更新形式。

本课程大作业以"复现论文组件"为主题，本项目选择 Linear Attention 作为复现对象。
目标不是提出新算法，而是完成一个**可运行、可测试、可对照、可复现**的组件复现项目。

## 方法概述

- **Baseline（与课程实验 lab8 对齐）**：标准 softmax 注意力

  $$
  \mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
  $$

  与 lab8 的 `scaled_dot_product_attention` / `MultiHeadSelfAttention` 保持一致：输入布局 `(N, H, T, d_k)`、缩放因子 $\sqrt{d_k}$、布尔掩码语义（True 表示可见）、被完全掩码的 query 输出严格为零、联合 QKV 投影与无 bias 的 `out_proj`。TODO：baseline 实现完成后与 lab8 逐项核对数值一致性。

- **线性注意力**：以特征映射 $\phi(\cdot)$ 替代 softmax 与 $QK^\top$，非因果形式为

  $$
  \mathrm{LinearAttention}(Q,K,V)_i = \frac{\phi(q_i)^\top \sum_j \phi(k_j)v_j^\top}{\phi(q_i)^\top \sum_j \phi(k_j)}
  $$

  因果版本通过前缀累积和实现，第 $i$ 个位置的输出为

  $$
  y_i = \frac{\phi(q_i)^\top\sum_{j=1}^{i}\phi(k_j)v_j^\top}{\phi(q_i)^\top\sum_{j=1}^{i}\phi(k_j)}
  $$

  核心采用论文 §3.2–3.3 的 $\phi(x)=\mathrm{ELU}(x)+1$，分母用 `clamp_min(eps)` 稳定化。实现接口、测试范围和内存限制见[模块 A 方法与交接说明](docs/linear-attention.md)。数值一致性针对同一核的朴素实现，softmax 作为后续质量与性能对照。

- **对照方式**：保持模型结构、训练数据、超参数与随机种子一致，仅替换注意力模块；在多个序列长度下比较损失、吞吐、显存与生成表现。
- 详细范围与风险见本仓库的[《实验方案.md》](实验方案.md)（保留讨论初稿）；当前分工与协作约定见下文。

## 环境依赖

- Python >= 3.11
- 运行依赖：`pytest`、`numpy`、`matplotlib`；`torch` 按硬件选 extra（见下方运行命令）
- 包管理：`uv`（用于依赖解析与虚拟环境）
- 同一份 `uv.lock` 锁定两套 torch：CPU 版（`2.15.0+cpu`）与 CUDA 13.0 版（`2.14.1+cu130`），按机器选择，无需维护多个 lock 文件

## 项目结构

```text
linear-attention/
├── pyproject.toml          # 项目元数据与依赖声明
├── uv.lock                 # uv 依赖锁定文件
├── README.md               # 项目说明
├── 实验方案.md             # 实验方案讨论初稿
├── report-template.md      # 实验报告模板
├── train.py                # 命令行入口（占位）
├── .gitignore
├── docs/
│   ├── team-workflow.svg       # 实验流程与分工示意图
│   ├── experiment-flow.svg     # 对照实验操作流程图
│   └── linear-attention.md    # 模块 A 方法、接口、验证与交接
├── src/
│   ├── __init__.py
│   ├── attention.py        # 线性注意力核心（已完成）
│   ├── models.py           # 模型集成（TODO）
│   ├── data.py             # 数据管道（TODO）
│   └── training.py         # 训练循环（TODO）
└── tests/
    └── test_attention.py   # 核注意力数值、梯度、因果性与 CPU smoke
```

`.venv/`、`.git/`、`.pytest_cache/` 等为本地生成目录，已由 `.gitignore` 忽略，不纳入版本控制。

## 运行命令

按机器选择 torch 后端（`cpu` 与 `cu130` 互斥，不可同时启用）：

```bash
# dxz（本机 RTX 4060，CUDA 13.0）：首次会下载约 2-3GB
uv sync --extra cu130
uv run --extra cu130 pytest -q
uv run --extra cu130 python train.py --help

# lhl（无独显，CPU 版）：安装快，写实现与单测足够
uv sync --extra cpu
uv run --extra cpu pytest -q
uv run --extra cpu python train.py --help
```

`pytest` 已覆盖核心算法；`train.py` 当前仅能解析参数，尚不能执行训练。模块 A 的 CPU 验证记录见[交接说明](docs/linear-attention.md#验证记录)。

## 实验计划

对照实验流程：固定控制变量 → 两种注意力各自扫描序列长度 → 按相同长度配对比较 → 分析复杂度与质量的权衡。

![对照实验操作流程图](docs/experiment-flow.svg)

1. 论文精读与公式整理，明确特征映射与因果实现细节。
2. 线性注意力核心实现与数值一致性单元测试。
3. baseline 与 linear 模型的可运行版本。
4. 单变量对照实验：序列长度、注意力类型，必要时加入特征映射变体。
5. 指标统计（吞吐、显存、损失/准确率）与曲线可视化。
6. 实验报告整理与结果复核。

### 实验配置（实验开始前已锁定）

| 配置项 | 取值 |
| --- | --- |
| 设备 | 本机 NVIDIA GeForce RTX 4060 Laptop GPU（8GB），正式对照实验统一在此设备完成 |
| 随机种子 | 42（baseline 与 linear 一致，每组实验固定） |
| 超参数 | `d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`（沿用 lab8 默认值） |
| 序列长度 | `T ∈ {128, 256, 512, 1024}` |
| 评价指标 | loss、训练吞吐（tokens/s）、峰值显存；按序列长度画对比曲线 |

> **torch 后端**：dxz 用 `uv sync --extra cu130` 获得 CUDA 版 torch（`2.14.1+cu130`，可调用 RTX 4060），lhl 用 `--extra cpu` 获得 CPU 版（`2.15.0+cpu`）。实际 PyTorch / CUDA 版本以执行时 `torch.__version__` 与 `torch.version.cuda` 为准，记入实验报告。

> 数据划分待定（TODO）：lab8 数据管道无 train/val 切分（全量语料 repeat 20 次），需确定本项目是否沿用。

## 参考资料

- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020. <https://arxiv.org/abs/2006.16236>
- 大模型技术基础课程实验 lab8：本项目 baseline softmax 注意力的实现参考。 <https://selearning.nju.edu.cn/mod/assign/view.php?id=5982>
- 更多参考资料待补充（TODO）。

## 组员与分工

组员：lhl、dxz（共 2 人）。分工依据《实验方案.md》的四类模块（核心实现 / 集成训练 / 实验分析 / 文档仓库）与硬件条件：正式对照实验在 dxz 的 RTX 4060（8GB）上完成，lhl 负责实现、单测、CPU smoke 与文档复核。lhl 已接受以下分工，并按当前约定直接在 main 开发。

![实验流程与分工示意图](docs/team-workflow.svg)

| 组员 | 主责模块 | 具体职责 | 环境 |
| --- | --- | --- | --- |
| lhl | 模块 A：核心实现 + 数值单测；模块 D：文档与报告 | 论文精读与公式整理；`src/attention.py` 线性注意力（非因果 + 因果 + padding 掩码）实现；数值一致性单元测试；README / 实验报告撰写与引用整理 | CPU（无独显），负责 CPU smoke |
| dxz | 模块 B：集成训练 + checkpoint；模块 C：对照实验 + 可视化 | `src/models.py` / `src/data.py` / `src/training.py` 集成与训练脚本；baseline 与 linear 模型统一接口；序列长度对照、计时/显存统计、曲线与样例输出；正式 GPU 实验执行 | RTX 4060（8GB），正式对照实验机器 |

**协作规则**

- 直接在 main 分支开发，以小步提交同步；提交前运行对应测试并确认没有混入敏感信息。
- lhl 先完成模块 A（核心实现与数值单测），完成后同步进展，再推进模块 D；模块 B、C 由 dxz 主责。
- 交叉复核：lhl 的注意力实现由 dxz 复核数值与因果正确性；dxz 的训练/实验代码由 lhl 复核接口与可复现性。
- 用 issue 记录待办、风险与实验决策，避免结论只存在于私聊。
- 所有对比实验保持同一设备（dxz 的 RTX 4060）、同一 seed、同一数据划分，避免跨设备数据混用。
- 实验产物统一命名，记录设备、PyTorch/CUDA 版本、随机种子、是否使用 `--max-batches`。

《实验方案.md》保留原始讨论文本，其中的 feature branch + PR 设想已由本节的 main 开发约定替代。
