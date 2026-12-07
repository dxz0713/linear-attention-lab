# linear-attention-lab

> Linear Attention 组件复现 —— 大模型技术基础课程大作业

## 项目名称

`linear-attention-lab`

## 方向

复现论文提出的 Transformer 组件：**Linear Attention（线性注意力）**。
模块 A（线性注意力核心与数值单测，含缓存推理状态接口）、模块 B（模型集成与训练）、模块 C（序列长度对照实验 + 多 seed 重复 + 缓存推理对照）均已完成。正式实验使用 Tiny Shakespeare 语料、3 个随机种子，在 RTX 4060 上完成 24 组运行；结果见[实验报告](report-template.md)与 [`docs/results/`](docs/results/)。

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
│   ├── formal_corpus.txt   # 正式实验语料（Tiny Shakespeare，40 000 行）
│   └── tiny_corpus.txt     # lab8 的 40 句，仅用于 smoke 与 baseline 对齐复验
├── docs/
│   ├── team-workflow.svg       # 实验流程与分工示意图
│   ├── experiment-flow.svg     # 对照实验操作流程图
│   ├── linear-attention.md    # 模块 A 方法、接口、验证与交接
│   ├── optimization-backlog.md # 后续优化任务清单（TODO 与责任人）
│   └── results/               # 正式实验的曲线图、summary.csv 与多 seed 统计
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

# 冒烟检查（几秒钟，用小语料）：请指定单独的输出目录；smoke 运行默认不进入汇总
uv run --frozen --extra cu130 python experiment.py --smoke --max-batches 2 --epochs 2 --output-dir outputs/smoke

# 正式对照实验：T ∈ {128, 256, 512, 1024} × {softmax, linear}，共 8 组
# 每个 seed 用独立输出目录；RTX 4060 上单 seed 约 1 分钟
for s in 42 43 44; do
  uv run --frozen --extra cu130 python experiment.py \
    --output-dir outputs/formal_v2_s$s --seed $s --corpus data/formal_corpus.txt \
    --lengths 128 256 512 1024 --epochs 20 --batch-size 16
done

# 多 seed 汇总（均值 ± 样本标准差）
uv run --frozen --extra cu130 python experiment.py \
  --multiseed-dirs outputs/formal_v2_s42 outputs/formal_v2_s43 outputs/formal_v2_s44 \
  --multiseed-csv docs/results/summary_multiseed.csv

# 只根据已有结果重画曲线（smoke 运行默认被排除）
uv run --frozen --extra cu130 python experiment.py --plot-only --output-dir outputs/formal_v2_s42

# 训练核与缓存推理基准（合成 token，单独隔离注意力核的开销）
uv run --frozen --extra cu130 python benchmark.py --device cuda --output outputs/benchmark.csv
```

### RTX 4060 模型优化验收

```powershell
uv run --frozen --extra cu130 pytest -q
uv run --frozen --extra cu130 python benchmark.py --device cuda --output outputs/benchmark.csv
uv run --frozen --extra cu130 python experiment.py --device cuda --corpus data/formal_corpus.txt --output-dir outputs/optimized
```

正式实验的 `--corpus` 使用实际语料路径。基准使用合成 token，记录原线性核（块长 64）、新版线性核（块长 16、32、64）和 SDPA 的训练吞吐、GPU 前后向耗时及峰值显存。推理用同一模型权重比较全前缀和缓存，报告首 token 延迟、后续解码吞吐、峰值显存与注意力缓存字节数。

训练默认启用块长 32 的线性核和 SDPA softmax，CUDA 自动选择 BF16 混合精度并启用 fused AdamW。可用 `--precision fp32` 对比全精度，用 `--linear-kernel prefix --chunk-size 64` 和 `--softmax-backend explicit` 选择历史注意力实现。正常生成默认启用缓存，调用 `generate(..., use_cache=False)` 可对照全前缀。

`fcff8ae` 及更早的 GPU 结果基于 40 句小语料，已由本轮 Tiny Shakespeare 结果取代（旧数值作废）。当前结果来自 `df6fbe3` 上运行的 24 组实验（3 个 seed），`135` 项既有测试与本轮新增 3 项合计 `138 passed`，其中 10 项 CUDA 测试真实执行。曲线图与 CSV 见 [`docs/results/`](docs/results/)，原始输出目录为 `outputs/formal_v2_s{42,43,44}`（已被 gitignore）。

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
| 随机种子 | `42 / 43 / 44`，每个 seed 跑一次全矩阵（共 24 组）；同一次运行内 baseline 与 linear 用同一 seed |
| 超参数 | `d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`（沿用 lab8 默认值） |
| 序列长度 | `T ∈ {128, 256, 512, 1024}` |
| 评价指标 | loss、训练吞吐（tokens/s）、峰值显存；按序列长度画对比曲线，数值以 3 个 seed 的均值 ± 样本标准差呈现 |
| 语料 | Tiny Shakespeare（`data/formal_corpus.txt`，40 000 行），word-level 分词，词表 11 473 |

> **torch 后端**：dxz 用 `uv sync --extra cu130` 获得 CUDA 版 torch（`2.14.1+cu130`，可调用 RTX 4060），lhl 用 `--extra cpu` 获得 CPU 版（`2.15.0+cpu`）。实际 PyTorch / CUDA 版本以执行时 `torch.__version__` 与 `torch.version.cuda` 为准，记入实验报告。

### 语料

| 项目 | 值 |
| --- | --- |
| 文件 | `data/formal_corpus.txt`（正式实验）、`data/tiny_corpus.txt`（lab8 的 40 句，只用于 smoke 与 baseline 对齐复验） |
| 来源 | <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt> |
| 规模 | 40 000 行（其中非空句子 32 777 行），1 155 390 字节；下载后仅去除 2 行的行尾空格 |
| 校验 | 原始下载 md5 `6fb458f1232090904fb40fe944165e91`；入库版本 md5 `bb6cc66b367779dc1eca77d500c90ac7` |
| 许可证 | 仓库 karpathy/char-rnn 为 MIT；文本为莎士比亚作品子集，属公有领域 |
| 下载日期 | 2026-12-07 |
| 词表/切分 | word-level（正则 `\w+|[^\w\s]` + 小写化，与 lab8 一致），词表 11 473 个 token；每句编码为 `<bos> … <eos>` |

> **数据划分（实现在 `src/data.py`）**：先做句子级划分、再做 repeat：用 `torch.Generator().manual_seed(seed)` 生成确定性随机排列，按 80/20 划为 26 222 句训练 / 6 555 句验证；两个划分各自切成长度 T 的块（训练 128 块 = 8 个 batch × 16，验证 16 块），块内无 padding。划分发生在 repeat 之前，验证句子不会进入训练块。**正式运行强制 `repeats == 1`**（`require_unique_blocks=True`），语料不足以填满 128/16 块时直接报错，不再静默重复文本；smoke 模式允许重复。词表在全部句子上构建（视为固定分词器）。

### 正式对照实验结果（2026-12-07，RTX 4060 Laptop 8GB，torch 2.14.1+cu130 / CUDA 13.0，`df6fbe3`，未使用 `--max-batches`）

每组 20 epoch × 8 步 = 160 步；吞吐取去掉第 1 个 epoch 的稳态值。数值为 3 个 seed（42/43/44）的**均值 ± 样本标准差**；峰值显存不随 seed 变化，因此标准差为 0。完整数据见 [`docs/results/summary_multiseed.csv`](docs/results/summary_multiseed.csv)（汇总）与 [`docs/results/summary.csv`](docs/results/summary.csv)（seed=42 逐组明细），曲线见 [`docs/results/comparison_curves.png`](docs/results/comparison_curves.png)。

| T | 注意力 | 最终 train loss | 最佳 val loss | 稳态吞吐 tokens/s | 峰值显存 MiB |
| --- | --- | --- | --- | --- | --- |
| 128 | softmax | 3.402 ± 0.276 | 4.989 ± 0.042 | 215 313 ± 23 877 | 303.5 ± 0.0 |
| 128 | linear | 3.285 ± 0.144 | 4.984 ± 0.045 | 136 258 ± 22 331 | 314.5 ± 0.0 |
| 256 | softmax | 3.720 ± 0.104 | 4.795 ± 0.046 | 297 931 ± 6 570 | 582.8 ± 0.0 |
| 256 | linear | 3.546 ± 0.049 | 4.765 ± 0.030 | 175 901 ± 1 887 | 604.6 ± 0.0 |
| 512 | softmax | 4.004 ± 0.187 | 4.653 ± 0.058 | 335 304 ± 4 227 | 1 136.9 ± 0.0 |
| 512 | linear | 3.807 ± 0.127 | 4.624 ± 0.035 | 269 568 ± 1 073 | 1 184.2 ± 0.0 |
| 1024 | softmax | 4.052 ± 0.064 | 4.549 ± 0.017 | 343 797 ± 3 893 | 2 249.3 ± 0.0 |
| 1024 | linear | 3.986 ± 0.013 | 4.538 ± 0.021 | 302 602 ± 14 212 | 2 341.2 ± 0.0 |

如实呈现的观察：

- **吞吐**：在全部四个长度上 softmax（SDPA 后端）都比 linear 快——T=128 时快 1.58 倍、256 时 1.69 倍、512 时 1.24 倍、1024 时 1.14 倍。差距随 T 缩小，到 T=1024 已接近，但没有出现反转。
- **显存**：linear 的峰值显存比 softmax 高约 3.6%–4.2%（303.5 → 314.5、582.8 → 604.6、1 136.9 → 1 184.2、2 249.3 → 2 341.2 MiB）。这与小语料时期「linear 在长序列省显存」的结论相反：SDPA 不显式构造 $T\times T$ 矩阵，而词表 11 473 维的输出投影（logits 及其梯度）成为峰值显存的主要来源，注意力核的差异因此被掩盖。
- **质量**：最佳验证 loss 在两组之间几乎相同（差值 0.001–0.030，小于 seed 间标准差），linear 略低；最终训练 loss 也是 linear 略低（3.29 vs 3.40 到 3.99 vs 4.05）。没有观察到线性注意力带来的质量损失，也没有观察到收益。
- **过拟合**：T=128 时验证 loss 从最佳 4.989 回升到 5.15（每 epoch 只看 16 384 个 token，20 个 epoch 反复看同一批块）；T=1024 时最佳与最终几乎相同（4.549 → 4.551）。这与每个 epoch 处理的 token 数随 T 增长有关。

### 训练核与缓存推理基准（`df6fbe3`，合成 token，词表 211，`benchmark.py`）

正式实验里 11 473 维输出投影主导了耗时与显存，注意力核的差异被掩盖；基准用 211 词表的合成 token 隔离出核本身的开销（batch=16，BF16，10 步取中位数）：

| T | 实现 | 训练 tokens/s | 峰值 MiB |
| --- | --- | --- | --- |
| 128 | softmax SDPA | 260 830 | 31.9 |
| 128 | linear chunked (32) | 114 675 | 44.8 |
| 1024 | softmax SDPA | 2 252 028 | 129.9 |
| 1024 | linear chunked (32) | 1 211 245 | 238.1 |

缓存推理（`generate`，生成长度 64，batch=4，T=1024）：linear 缓存解码 1 905 tokens/s（全前缀 1 561，提升 1.22 倍），softmax 缓存解码 3 244 tokens/s（全前缀 3 054，提升 1.06 倍）；注意力缓存为线性常数 34 816 字节（≈34 KiB），softmax 为 2 226 176 字节（≈2.2 MiB），相差约 64 倍（T=1024、batch=4）。cached 与 full 的逐 token 输出一致性由 `tests/test_models.py` 的 `torch.equal` 断言覆盖。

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
