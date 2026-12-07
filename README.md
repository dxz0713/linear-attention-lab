# linear-attention-lab

> Linear Attention 组件复现 —— 大模型技术基础课程大作业

## 项目名称

`linear-attention-lab`

## 方向

复现论文提出的 Transformer 组件：**Linear Attention（线性注意力）**。
模块 A（线性注意力核心与数值单测）、模块 B（模型集成与训练）、模块 C（序列长度对照实验）均已完成：模块 A 的 86 项测试（含 6 项 CUDA 测试）已在 RTX 4060 上真实执行通过，正式对照实验结果见[实验报告](report-template.md)与 [`docs/results/`](docs/results/)。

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

  与 lab8 的 `scaled_dot_product_attention` / `MultiHeadSelfAttention` 保持一致：输入布局 `(N, H, T, d_k)`、缩放因子 $\sqrt{d_k}$、布尔掩码语义（True 表示可见）、被完全掩码的 query 输出严格为零、联合 QKV 投影与无 bias 的 `out_proj`。baseline 已在 `src/models.py` 实现，并与 lab8 的 `scaled_dot_product_attention`、`MultiHeadSelfAttention`、`TinyGPT` 在相同权重下核对：eval 模式的输出误差为 0。与 lab8 的一处有意偏离：lab8 的 softmax 对注意力权重做 dropout，而线性注意力没有显式权重，为保证两组对称，本项目两种模型都不做权重 dropout，`dropout=0.1` 只施加在共同层（残差处与 FFN 内部）。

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
├── report-template.md      # 实验报告
├── train.py                # 单次训练入口（softmax / linear）
├── experiment.py           # 序列长度 × 注意力类型对照实验入口
├── benchmark.py            # 合成 token 的训练核与缓存推理对照
├── .gitignore
├── data/
│   └── tiny_corpus.txt     # 训练语料（与 lab8 同一文件，40 句）
├── docs/
│   ├── team-workflow.svg       # 实验流程与分工示意图
│   ├── experiment-flow.svg     # 对照实验操作流程图
│   ├── linear-attention.md    # 模块 A 方法、接口、验证与交接
│   ├── optimization-backlog.md # 后续优化任务清单（TODO 与责任人）
│   └── results/               # 正式实验的曲线图与 summary.csv
├── src/
│   ├── __init__.py
│   ├── attention.py        # 线性注意力核心（模块 A）
│   ├── models.py           # TinyGPT 骨架与两种注意力核（模块 B）
│   ├── data.py             # 分词、数据划分与定长块打包（模块 B）
│   ├── training.py         # 训练循环、吞吐/显存统计（模块 B）
│   └── experiment.py       # 对照实验矩阵、汇总与绘图（模块 C）
└── tests/
    ├── test_attention.py   # 核注意力数值、梯度、因果性与 CUDA 验证
    ├── test_models.py      # 模型接口、padding、baseline 对齐
    ├── test_training.py    # 数据划分、可复现性、训练入口
    └── test_experiment.py  # 指标字段、汇总与绘图脚本
```

`.venv/`、`.git/`、`.pytest_cache/` 等为本地生成目录，已由 `.gitignore` 忽略，不纳入版本控制。

## 运行命令

按机器选择 torch 后端（`cpu` 与 `cu130` 互斥，不可同时启用）：

```bash
# dxz（本机 RTX 4060，CUDA 13.0）：首次会下载约 2-3GB
uv sync --frozen --extra cu130
uv run --frozen --extra cu130 pytest -q
uv run --frozen --extra cu130 python train.py --help

# lhl（无独显，CPU 版）：安装快，写实现与单测足够
uv sync --frozen --extra cpu
uv run --frozen --extra cpu pytest -q
uv run --frozen --extra cpu python train.py --help
```

训练与对照实验（GPU 机器）：

```bash
# 单次训练：--attention {softmax,linear}，--max-length 为序列长度 T，默认 128
uv run --frozen --extra cu130 python train.py --attention linear --max-length 256

# 冒烟检查（几秒钟）：请指定单独的输出目录，汇总会收录该目录下的全部运行
uv run --frozen --extra cu130 python experiment.py --smoke --max-batches 2 --epochs 2 --output-dir outputs/smoke

# 正式对照实验：T ∈ {128, 256, 512, 1024} × {softmax, linear}，共 8 组，RTX 4060 上约 1-2 分钟
uv run --frozen --extra cu130 python experiment.py --output-dir outputs/experiment --seed 42 --lengths 128 256 512 1024 --epochs 20 --batch-size 16

# 只根据已有结果重画曲线
uv run --frozen --extra cu130 python experiment.py --plot-only --output-dir outputs/experiment
```

### RTX 4060 模型优化验收

```powershell
uv run --frozen --extra cu130 pytest -q
uv run --frozen --extra cu130 python benchmark.py --device cuda --output outputs/benchmark.csv
uv run --frozen --extra cu130 python experiment.py --device cuda --corpus data/formal_corpus.txt --output-dir outputs/optimized
```

正式实验的 `--corpus` 使用实际语料路径。基准使用合成 token，记录原线性核（块长 64）、新版线性核（块长 16、32、64）和 SDPA 的训练吞吐、GPU 前后向耗时及峰值显存。推理用同一模型权重比较全前缀和缓存，报告首 token 延迟、后续解码吞吐、峰值显存与注意力缓存字节数。

训练默认启用块长 32 的线性核和 SDPA softmax，CUDA 自动选择 BF16 混合精度并启用 fused AdamW。可用 `--precision fp32` 对比全精度，用 `--linear-kernel prefix --chunk-size 64` 和 `--softmax-backend explicit` 选择历史注意力实现。正常生成默认启用缓存，调用 `generate(..., use_cache=False)` 可对照全前缀。

历史 GPU 结果来自 `fcff8ae`，当时 `125 passed`（其中 6 项 CUDA 测试真实执行）。对应曲线图与 CSV 见 [`docs/results/`](docs/results/)，优化版使用独立输出目录。

## 实验计划

对照实验流程：固定控制变量 → 两种注意力各自扫描序列长度 → 按相同长度配对比较 → 分析复杂度与质量的权衡。

![对照实验操作流程图](docs/experiment-flow.svg)

1. 论文精读与公式整理，明确特征映射与因果实现细节。（已完成）
2. 线性注意力核心实现与数值一致性单元测试。（已完成）
3. baseline 与 linear 模型的可运行版本。（已完成）
4. 单变量对照实验：序列长度、注意力类型，必要时加入特征映射变体。（序列长度 × 注意力类型已完成；特征映射变体未做）
5. 指标统计（吞吐、显存、损失/准确率）与曲线可视化。（已完成）
6. 实验报告整理与结果复核。（结果已填入 `report-template.md`，待组内复核）

### 实验配置（实验开始前已锁定）

| 配置项 | 取值 |
| --- | --- |
| 设备 | 本机 NVIDIA GeForce RTX 4060 Laptop GPU（8GB），正式对照实验统一在此设备完成 |
| 随机种子 | 42（baseline 与 linear 一致，每组实验固定） |
| 超参数 | `d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`（沿用 lab8 默认值） |
| 序列长度 | `T ∈ {128, 256, 512, 1024}` |
| 评价指标 | loss、训练吞吐（tokens/s）、峰值显存；按序列长度画对比曲线 |

> **torch 后端**：dxz 用 `uv sync --extra cu130` 获得 CUDA 版 torch（`2.14.1+cu130`，可调用 RTX 4060），lhl 用 `--extra cpu` 获得 CPU 版（`2.15.0+cpu`）。实际 PyTorch / CUDA 版本以执行时 `torch.__version__` 与 `torch.version.cuda` 为准，记入实验报告。

> **数据划分（已确定，实现在 `src/data.py`）**：语料沿用 lab8 的 `data/tiny_corpus.txt`（40 句）。先做句子级划分、再做 repeat：用 `torch.Generator().manual_seed(seed)` 生成确定性随机排列，按 80/20 划为 32 句训练 / 8 句验证；每句编码为 `<bos> … <eos>`，两个划分各自把句子流重复若干次后切成定长 T 的块（训练 128 块 = 8 个 batch × 16，验证 16 块），块内无 padding。因为划分发生在 repeat 之前，验证句子不会进入训练块。词表在全部 40 句上构建（211 个 token，视为固定分词器）。已知局限：验证集只有 8 句且靠 repeat 填充，验证 loss 只是弱泛化指标。

### 正式对照实验结果（2026-12-07，RTX 4060 Laptop 8GB，torch 2.14.1+cu130 / CUDA 13.0，seed=42，未使用 `--max-batches`）

每组 20 epoch × 8 步 = 160 步；吞吐取去掉第 1 个 epoch 的稳态值。完整数据见 [`docs/results/summary.csv`](docs/results/summary.csv)，曲线见 [`docs/results/comparison_curves.png`](docs/results/comparison_curves.png)。

| T | 注意力 | 最终 train loss | 最佳 val loss（epoch） | 稳态吞吐 tokens/s | 峰值显存 MiB |
| --- | --- | --- | --- | --- | --- |
| 128 | softmax | 0.027 | 4.617 (2) | 256 006 | 55.7 |
| 128 | linear | 0.041 | 4.616 (2) | 146 972 | 65.6 |
| 256 | softmax | 0.022 | 4.535 (3) | 293 592 | 138.5 |
| 256 | linear | 0.046 | 4.544 (3) | 128 958 | 109.1 |
| 512 | softmax | 0.026 | 4.593 (3) | 239 000 | 455.8 |
| 512 | linear | 0.065 | 4.586 (3) | 186 153 | 196.1 |
| 1024 | softmax | 0.065 | 4.725 (2) | 134 767 | 1677.4 |
| 1024 | linear | 0.153 | 4.723 (2) | 219 038 | 375.0 |

如实呈现的观察：

- **吞吐**：T ≤ 512 时 linear 慢于 softmax（T=256 仅为 softmax 的 44%）；只有在 T=1024 时 linear 更快（约为 softmax 的 1.6 倍）。
- **显存**：T ≥ 256 时 linear 的峰值显存更低，T=1024 时约为 softmax 的 22%（375 MiB vs 1677 MiB）；T=128 时反而略高。
- **质量**：两种注意力的最佳验证 loss 几乎相同（差值 ≤ 0.01）；两者都严重过拟合（训练 loss 降到 0.02–0.15，验证 loss 从约 4.6 升到 7–8），linear 的最终训练 loss 略高。语料只有 40 句，这组 loss 不能说明泛化能力的差异。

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
