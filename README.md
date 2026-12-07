# linear-attention-lab

> Linear Attention 组件复现 —— 大模型技术基础课程大作业

## 项目名称

`linear-attention-lab`

## 方向

复现论文提出的 Transformer 组件：**Linear Attention（线性注意力）**。
模块 A（线性注意力核心与数值单测，含缓存推理状态接口）、模块 B（模型集成与训练）、模块 C（三方基线对照 + 序列长度扩展到 16 384 + 缓存/解码推理对照）均已完成，实验在 **v4 冻结终止**。v4 在 RTX 4060 上锁定 SM 2550 MHz / mem 8001 MHz，完整跑 3 轮配对（每轮 16 组 linear+SDPA、12 组 linear+explicit，共 84 组，同一会话内相邻运行）。**linear 相对 SDPA 在 T=4096 首次稳定反超（三轮 1.087/1.096/1.095，中位 1.095；插值交叉约 T≈2.7–2.9k），8192 为 1.35×、16384 为 1.87×**；对 explicit softmax，T≤2048 的同会话比值为 0.71/0.73/1.42/2.16/3.50。v4 的绝对吞吐在 T=256–2048 比 v3 高约 19–20%（T=4096 +15.7%，8192/16384 约 +6%），绝对值不可与 v3 混比。结果见[实验报告](report-template.md)与 [`docs/results/`](docs/results/)，交接见 [`docs/handover-module-d.md`](docs/handover-module-d.md)。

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
│   ├── linear-attention.md    # 模块 A 方法、接口、验证与交接（含 v4 GPU 验收记录）
│   ├── optimization-backlog.md # 后续优化任务清单（已完成/终止状态）
│   ├── handover-module-d.md   # 模块 D（报告/文档）交接：数据位置、关键数字与待办
│   └── results/               # v4 曲线图、summary_v4.csv / summary_v4_ratios.csv
│                              # （inference_*.png 来自 outputs/benchmark_v3.csv）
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

### GPU 锁频/解锁（v4 正式实验的前提）

v3 的教训是未锁频时 GPU 热漂移会污染吞吐（见「版本沿革」）。v4 的 84 组结果全部在固定时钟下采集。**以下命令需要管理员 PowerShell**：

```powershell
# 实验前锁定：SM 2550 MHz、mem 8001 MHz（RTX 4060 Laptop 实测稳定值）
nvidia-smi -lgc "2550,2550"
nvidia-smi -lmc "8001,8001"
nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv   # 确认生效

# 全部实验与作图结束后解锁，避免影响其他任务
nvidia-smi -rgc
nvidia-smi -rmc
```

锁定值在跑前用 `nvidia-smi --query-gpu` 验证。`outputs/formal_v4_paired/gpu_telemetry.csv` 覆盖 23:37:37–23:43:34（最后一组已于 23:36:34 结束）：大部分为 210 MHz/7–8 W 空闲，但夹有 29 个 2370 MHz、28 个 mem 8001、最高约 20.9 W 的短时突发（来自其他进程）；**实验期间无采样**，不能逐秒证明运行中锁在 2550 MHz。该锁定由 v4 的绝对吞吐（T=256–2048 比 v3 高约 19–20%）和轮间重复性（T=1024–16384 的比值相对波动 ≤0.9%）间接支持。

训练与对照实验（GPU 机器）：

```bash
# 单次训练：--attention {softmax,linear}，--max-length 为序列长度 T，默认 128
uv run --frozen --extra cu130 python train.py --attention linear --max-length 256

# 冒烟检查（几秒钟，用小语料）：请指定单独的输出目录；smoke 运行默认不进入汇总
uv run --frozen --extra cu130 python experiment.py --smoke --max-batches 2 --epochs 2 --output-dir outputs/smoke

# v4 正式实验（3 轮完整配对；每轮两个会话：linear+SDPA 到 16384，linear+explicit 到 4096）
for r in 1 2 3; do
  uv run --frozen --extra cu130 python experiment.py     --output-dir outputs/formal_v4_paired/r${r}_sdpa --seed 42 --corpus data/formal_corpus.txt     --lengths 128 256 512 1024 2048 4096 8192 16384     --epochs 20 --batch-size 16 --softmax-backend sdpa
  uv run --frozen --extra cu130 python experiment.py     --output-dir outputs/formal_v4_paired/r${r}_explicit --seed 42 --corpus data/formal_corpus.txt     --lengths 128 256 512 1024 2048 4096     --epochs 20 --batch-size 16 --softmax-backend explicit
done

# 三方吞吐图（linear 只取 SDPA 会话；explicit 只画到 T=2048，之后按 O(T²) 预测）
uv run --frozen --extra cu130 python experiment.py   --three-way-dirs outputs/formal_v4_paired/r1_sdpa outputs/formal_v4_paired/r1_explicit     outputs/formal_v4_paired/r2_sdpa outputs/formal_v4_paired/r2_explicit     outputs/formal_v4_paired/r3_sdpa outputs/formal_v4_paired/r3_explicit   --three-way-figure docs/results/three_way_throughput.png --three-way-explicit-max 2048

# 只根据已有结果重画某一轮的曲线（smoke 运行默认被排除；docs/results 的曲线来自 r1_sdpa）
uv run --frozen --extra cu130 python experiment.py --plot-only --output-dir outputs/formal_v4_paired/r1_sdpa

# 训练核与缓存推理基准（v3 产物，v4 未重跑；推理两张图直接由它生成）
uv run --frozen --extra cu130 python benchmark.py --device cuda   --lengths 1024 2048 4096 --decode-batches 1 4 8 --new-tokens 64   --batch-size 8 --output outputs/benchmark_v3.csv
uv run --frozen --extra cu130 python experiment.py   --inference-csv outputs/benchmark_v3.csv --inference-plot-dir docs/results --cache-batch 4
```

### RTX 4060 模型优化验收

```powershell
uv run --frozen --extra cu130 pytest -q                 # 151 passed（10 项 CUDA 真实执行）
uv run --frozen --extra cu130 pytest -q -m cuda -rs     # 10 passed
uv run --frozen --extra cu130 python experiment.py --plot-only --output-dir outputs/formal_v4_paired/r1_sdpa
```

正式实验的 `--corpus` 使用实际语料路径。基准使用合成 token，记录原线性核（块长 64）、新版线性核（块长 16、32、64）和 SDPA 的训练吞吐、GPU 前后向耗时及峰值显存。推理用同一模型权重比较全前缀和缓存，报告首 token 延迟、后续解码吞吐、峰值显存与注意力缓存字节数。

训练默认启用块长 32 的线性核和 SDPA softmax，CUDA 自动选择 BF16 混合精度并启用 fused AdamW。可用 `--precision fp32` 对比全精度，用 `--linear-kernel prefix --chunk-size 64` 和 `--softmax-backend explicit` 选择历史注意力实现。正常生成默认启用缓存，调用 `generate(..., use_cache=False)` 可对照全前缀。

**当前有效结果**：`2a55eab` 上的 v4 三轮 84 组（锁频、同会话配对）。`fcff8ae`（v1）、`df6fbe3`/`f4c80f2`（v2）、`c3e69a3`/`2a55eab`（v3）的旧数值只用于版本沿革，不进入任何结论。`uv run --frozen --extra cu130 pytest -q` 为 **151 passed**，其中 10 项 CUDA 测试真实执行；`pytest -q -m cuda -rs` 为 10 passed。曲线图与 CSV 见 [`docs/results/`](docs/results/)（SDPA 组与 explicit 组分开，见结果章节），原始输出目录 `outputs/formal_v4_paired/r{1,2,3}_{sdpa,explicit}`（被 gitignore）。

## 实验计划

对照实验流程：固定控制变量 → 两种注意力各自扫描序列长度 → 按相同长度配对比较 → 分析复杂度与质量的权衡。

![对照实验操作流程图](docs/experiment-flow.svg)

1. 论文精读与公式整理，明确特征映射与因果实现细节。（已完成）
2. 线性注意力核心实现与数值一致性单元测试。（已完成）
3. baseline 与 linear 模型的可运行版本。（已完成）
4. 单变量对照实验：序列长度、注意力类型，必要时加入特征映射变体。（序列长度 × 注意力类型已完成；特征映射变体未做）
5. 指标统计（吞吐、显存、损失/准确率）与曲线可视化。（已完成）
6. 实验报告整理与结果复核。（v4 数据冻结；报告/文档（模块 D）已交接给 lhl，见 `docs/handover-module-d.md`）

### 实验配置（实验开始前已锁定）

| 配置项 | 取值 |
| --- | --- |
| 设备 | 本机 NVIDIA GeForce RTX 4060 Laptop GPU（8GB），正式对照实验统一在此设备完成 |
| GPU 时钟 | v4 锁定 SM 2550 MHz / mem 8001 MHz（`nvidia-smi -lgc/-lmc`），跑前验证、实验后解锁；v1–v3 未锁频 |
| 随机种子 | 42（同一 T 下三组基线用同一 seed）；v4 每轮完整重跑 3 次（r1/r2/r3）以评估轮间漂移 |
| 超参数 | `d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`（沿用 lab8 默认值；长序列的 batch 按 `min(16, 16384 // T)` 自适应） |
| 序列长度 | `T ∈ {128, 256, 512, 1024, 2048, 4096}`（linear、SDPA、explicit 全做，v4 的 explicit T=4096 不采用）；`T ∈ {8192, 16384}`（只做 linear 与 SDPA，原因见结果章节） |
| 评价指标 | loss、训练吞吐（tokens/s）、峰值显存、缓存字节与解码吞吐；按序列长度画对比曲线并在图中标注交叉点 |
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

> **数据划分（实现在 `src/data.py`）**：先做句子级划分、再做 repeat：用 `torch.Generator().manual_seed(seed)` 生成确定性随机排列，按 80/20 划为 26 222 句训练 / 6 555 句验证；两个划分各自切成长度 T 的块，块内无 padding。划分发生在 repeat 之前，验证句子不会进入训练块。**正式运行强制 `repeats == 1`**（`require_unique_blocks=True`），语料不足以填满块数时**只减少块数、不重复文本**：T ≤ 2048 为训练 128 块 / 验证 16 块，T=4096 为 64/16，T=8192 为 32/8，T=16384 为 16/4（训练流 262 327 token 的容量上限）；连一个块都填不满时直接报错。batch 同理自适应：`min(16, 16384 // T)`，即 1024→16、2048→8、4096→4、8192→2、16384→1，因此每一步的 token 数恒定在 16 384。词表在全部句子上构建（视为固定分词器）。

### 正式对照实验结果（v4，2026-12-07，RTX 4060 Laptop 8GB，torch 2.14.1+cu130 / CUDA 13.0，`2a55eab`）

v4 是当前唯一有效的正式结果：SM 锁 2550 MHz、mem 锁 8001 MHz，完整跑 3 轮（r1/r2/r3），每轮两个会话——`*_sdpa`（linear + softmax SDPA，T=128–16384，16 组）与 `*_explicit`（linear + softmax explicit，T=128–4096，12 组），共 **84 组**；每组 20 epoch，未使用 `--max-batches`。吞吐取去掉第 1 个 epoch 的稳态值；**比值一律用同一会话、同一 T 的相邻运行相除**，表中数值为三轮中位数。逐组明细见 [`docs/results/summary_v4.csv`](docs/results/summary_v4.csv)（84 行），比值见 [`docs/results/summary_v4_ratios.csv`](docs/results/summary_v4_ratios.csv)；曲线见 [`docs/results/comparison_curves.png`](docs/results/comparison_curves.png)（来自 r1_sdpa）与 [`docs/results/three_way_throughput.png`](docs/results/three_way_throughput.png)（6 个 v4 目录，`--three-way-explicit-max 2048`：explicit 只画到 2048，之后为虚线 O(T²) 预测）。图中点/标注为每 T 三轮均值、误差棒 min–max；本页表格与 CSV 为中位数。

原始证据包（274 489 B）：[`outputs/formal_v4_paired_evidence.zip`](outputs/formal_v4_paired_evidence.zip)，SHA256 `c5f676cf…0b1072`；内含 84 组 `metrics.json` / `history.json` / `samples.txt`、`gpu_telemetry.csv` 与两份 summary。`outputs/` 中只跟踪这个证据包；313 MiB 的 full 归档（含 `.pt` checkpoint）不入库，留在本机。

**两组独立对比图**（均取 r1 代表轮；linear/explicit 的 loss 轨迹三轮逐位相同、SDPA 相对差 ≤0.11%，r1 曲线可代表整体）：

- **SDPA 组**：[`comparison_curves.png`](docs/results/comparison_curves.png)（loss / 吞吐 / 显存三面板）与 `docs/results/loss_curves_T{128,256,512,1024,2048,4096,8192,16384}.png`（8 张逐 epoch 曲线，如 [`loss_curves_T4096.png`](docs/results/loss_curves_T4096.png)），图例与标题标为 `softmax SDPA vs linear`。
- **explicit 组**：[`comparison_curves_explicit.png`](docs/results/comparison_curves_explicit.png)（吞吐面板只到 T=2048）与 `docs/results/loss_curves_T{128,256,512,1024,2048,4096}_explicit.png`（6 张，如 [`loss_curves_T4096_explicit.png`](docs/results/loss_curves_T4096_explicit.png)），图例与标题标为 `softmax explicit vs linear`。

两组分开画而不是合并成一张：SDPA 与 explicit 是不同后端、且来自不同会话（`r*_sdpa` vs `r*_explicit`），explicit 显式物化 $T\times T$ 矩阵的成本比 SDPA 高一个量级；explicit T=4096 的吞吐在锁频下异常、按下方口径不采用，因此 **explicit 吞吐图止于 2048**。但 T=4096 的 **loss 轨迹有效**，保留在 explicit loss 图中——并非漏画。

| T | batch（块数 tr/val） | softmax SDPA | softmax explicit | linear | linear/SDPA（三轮） | linear/explicit |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16（128/16） | 299 014 | 279 896 | 193 735 | 0.650（0.634–0.664） | 0.71 |
| 256 | 16（128/16） | 342 485 | 293 321 | 221 776 | 0.647（0.639–0.666） | 0.73 |
| 512 | 16（128/16） | 373 936 | 217 131 | 308 059 | 0.824（0.823–0.827） | **1.42** |
| 1024 | 16（128/16） | 378 330 | 152 541 | 330 449 | 0.874（0.873–0.874） | **2.16** |
| 2048 | 8（128/16） | 351 875 | 94 265 | 330 181 | 0.938（0.938–0.939） | **3.50** |
| 4096 | 4（64/16） | 300 385 | 不采用（见下） | 329 031 | **1.095（1.087–1.096）** | — |
| 8192 | 2（32/8） | 243 108 | 未测（见下） | 328 569 | **1.351（1.351–1.352）** | — |
| 16384 | 1（16/4） | 174 967 | 未测（见下） | 326 795 | **1.868（1.865–1.868）** | — |

（单位 tokens/s，三轮中位数。linear 只取 `*_sdpa` 会话，与 SDPA 同会话、同热态配对；`*_explicit` 会话里的 linear 只用于 explicit 比值，不进入 linear/SDPA 比较。linear/explicit 是同一 explicit 会话内的比值。`linear_med` 是 SDPA 会话 linear；explicit 比值用 explicit 会话的 `linear_explicit_med`，`explicit_ratio_med` 是逐轮比值中位数。explicit T=128/256 的 r1 首次运行偏低（226 031、282 383），中位数落在 r2/r3（r1 偏低）；T=4096 的 explicit 在锁频下异常，整列不采用。三轮全部原始数值见 CSV。）

**交叉点（v4 的唯一口径）**

- 对 **softmax-SDPA**：T ≤ 2048 稳定落后（0.647–0.938）；**T=4096 三轮全部 >1（1.087 / 1.096 / 1.095，中位 1.095），是首次稳定反超**；在 2048（0.938）与 4096（1.095）之间插值，交叉点约在 **T≈2.7–2.9k**。8192 为 **1.351（1.351–1.352）**，16384 为 **1.868（1.865–1.868）**。
- 对 **softmax-explicit**（论文口径的 $O(T^2)$ 物化注意力）：**T=512 就已反超（1.42）**，T=1024 为 2.16，T=2048 为 3.50（同会话配对）。T=4096 的 explicit 不采用（原因见下），三方图在 2048 之后按 $O(T^2)$ 外推，仅作趋势示意。

**与 v3 的绝对值和口径**：v4 的绝对吞吐整体高于 v3——SDPA 在 T=256–2048 高 19–20%，T=4096 高 16%，8192 高 5.6%，16384 高 5.9%（T=128 因 v3 该点偏低而高 31%）。这来自 SM 锁 2550 MHz，**绝对值不可与 v3 混比**，只能在同一 v4 会话内做比值。v3 的 0.925（T=4096）、「交叉 4096–8192」「8192 首次反超」全部收回。

**显存**

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 2 249.3 | 3 016.9 | 2 341.2 |
| 2048 | 2 251.1 | 3 793.8 | 2 343.0 |
| 4096 | 2 253.1 | **6 102.4** | 2 345.0 |
| 8192 | 2 257.5 | — | 2 350.1 |
| 16384 | 2 264.1 | — | 2 357.1 |

（峰值 MiB，v4 三轮一致，与 v3 相同；linear 列取 `*_sdpa` 会话。）T ≥ 1024 后 SDPA 与 linear 的峰值都与 T 基本无关（11 473 维输出投影与优化器状态主导，batch 随 T 自适应使每步 token 数恒定），linear 稳定比 SDPA 高约 4%；explicit 随 T 平方增长，T=4096 时 6 102.4 MiB，已是 linear 的 2.6 倍。

**质量**（最佳验证 loss，三轮）

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 4.5539 | 4.5540 | 4.5431 |
| 2048 | 4.5501 | 4.5453 | 4.5258 |
| 4096 | 4.5985 | 4.5951 | 4.5994 |
| 8192 | 4.6854 | — | 4.7034 |
| 16384 | 4.8466 | — | 4.8339 |

三组差异很小：T ≥ 1024 的绝对差 ≤0.025（相对 ≤0.6%），T=256/512 最大约 0.06（≈1.2–1.3%），没有观察到一致的质量损失或收益。T ≥ 4096 后 loss 回升是每个 epoch 的块数减少（64/32/16 块）与样本更少所致，不影响同 T 的配对比较。linear 在每个 T 的所有运行中 `best_val_loss` **逐位相同**（T≤4096 为 6 次，8192/16384 为 3 次）；explicit 三轮逐位相同；SDPA 因 memory-efficient 反向在 CUDA 上非确定性，三轮相对差最大 **0.11%**（远低于 0.4% 容差）。

**可复现性与 GPU 遥测**：linear 的 loss 轨迹三轮逐位相同，SDPA 的差异只来自非确定性反向（`metrics.json` 的 `deterministic: true` 只是「已请求确定性算法」的配置标记，`warn_only=True`，不代表逐位可复现）。吞吐的轮间重复性（比值相对波动）：T=1024/2048/4096 分别为 0.05%/0.15%/0.83%，T=8192/16384 为 0.02%/0.15%，T=512 为 0.53%；T=128/256 约 4–5%（短序列固定开销占比大）。**实验期间没有 GPU 遥测**：`outputs/formal_v4_paired/gpu_telemetry.csv` 覆盖 23:37:37–23:43:34（最后一组已于 23:36:34 结束）：大部分为 210 MHz/7–8 W 空闲，但夹有 29 个 2370 MHz、28 个 mem 8001、最高约 20.9 W 的短时突发（来自其他进程）；不能逐秒证明 2550 MHz。锁定值在跑前验证，并由 T=256–2048 的 +19–20% 绝对吞吐和上述轮间重复性间接支持（详见运行命令的「GPU 锁频/解锁」）。

**两个数据质量问题（如实披露）**

1. **explicit r1 的 T=128/256 首次运行偏低**：r1 为 226 031 / 282 383，r2/r3 为 279 896/280 278 与 296 695/293 321。中位数因此只用 r2/r3，CSV 中保留全部三轮原始值。
2. **explicit T=4096 在锁频下异常**：三轮为 11 174.8 / 11 013.6 / 10 892.5 tok/s（几乎平坦），而解锁诊断（同一配置，单次）为 38 561 tok/s。该点与其他档的温度趋势不一致，**不采用**：不进入 explicit 序列、不进入任何比值，三方图只画到 T=2048，4096 之后按 $O(T^2)$ 预测。解锁诊断的原始输出已随 `outputs/` 清理，数值记录于此。

**T=4096 与 T≥8192 的显存边界（勿混淆）**：v4 explicit T=4096 的峰值**分配**为 6 102.4 MiB（设备总量 8 188 MiB），**未超 8 GB**；该点被剔除是因为锁频下吞吐异常（11 174.8 vs 解锁 38 561 tok/s），不是容量不足。`peak_memory_mib` 只记录 `torch.cuda.max_memory_allocated()`，不含 CUDA context 与桌面占用；4096 是否发生少量共享内存回退没有遥测，不能证实。真正的显存溢出是 T=8192（11 592.9 MiB，落共享内存），T=16384 OOM（见下）。另外，v3（Qoder 占用、未锁频、20 epoch）为 29 280 tok/s，v4 锁频（关闭程序、20 epoch）为 11 175，v4 解锁短诊断（32 步）为 38 561：显存压力更大的一组反而更慢，**不能推出“溢出提升速度”**；锁频是唯一与大幅掉速同时出现的条件，但原因未定论，显存压力/共享内存回退可能叠加。

**为什么 T ≥ 8192 不测 explicit**：explicit 显式物化 $T\times T$ 分数矩阵。v3 实测（同一硬件、同一模型）：T=8192、batch=2 峰值 **11 592.9 MiB**（溢出到系统内存，8.84 s/步，约为正常步时的 20 倍）；T=16384、batch=1 **直接 OOM**（申请 4 GiB 失败）。降到 batch=1 在 8192 虽可跑（5 810.5 MiB），但会破坏「同一 T 下三组同 batch」的控制变量，因此不测。该结论是显存容量结论，v4 未重测。

### 训练核基准与缓存/解码（v3 归档，`benchmark_v3.csv`）

`benchmark_v3.csv` 是 v3 期间用合成 token（词表 211，batch=8，BF16，10 步取中位数）采集的**核级**与推理基准，v4 没有重跑。它隔离了注意力核的开销，只作方向性参考，**不与 v4 端到端数值混比**；`docs/results/inference_cache.png` 与 `inference_decode.png` 均由该 CSV 生成。核级区间同时纳入 v3 早前一次独立基准（其原始 CSV 已随 v3 清理，区间为当时记录）；`benchmark_v3.csv` 保存最后一轮的逐点值。

| T | linear/SDPA 区间（6 次测量） | 判定 |
| --- | --- | --- |
| 1024 | 0.45–0.56 | 全部 <1 |
| 2048 | 0.66–0.92 | 全部 <1 |
| 4096 | **1.27–1.54** | **6/6 全部 >1** |

核级交叉点被两次基准、三种 chunk 一致夹在 2048 与 4096 之间，与 v4 端到端交叉（≈2.7–2.9k）方向一致。端到端因 11 473 维输出投影主导，交叉点被推后，且 v4 的 T=4096 只用 64 个训练块（每步 token 数恒定 16 384）。

**注意力缓存字节（确定性量，两次基准逐位相同，batch=4）**

| T | linear | softmax | 比值 |
| --- | --- | --- | --- |
| 1024 | 34 816 | 2 226 176 | 63.94× |
| 2048 | 34 816 | 4 323 328 | 124.18× |
| 4096 | 34 816 | 8 517 632 | **244.65×** |

linear 的状态缓存与 T 完全无关（只随 batch 线性增长，8 704 B/请求），softmax 的 KV cache 为 `2048×(T+63)` 字节、随 T 线性增长；T=4096 时相差 244.65 倍。

**解码吞吐（单次测量，仅取量级，batch=4）**

| T | linear cached | linear full | softmax cached | softmax full |
| --- | --- | --- | --- | --- |
| 1024 | 1 437 | 964 | 2 144 | 2 202 |
| 2048 | 1 227 | 963 | 1 625 | 865 |
| 4096 | 1 263 | 749 | 1 599 | 236 |

三点如实说明：(1) **linear cached 在本配置下没有超过 softmax cached**（比值 0.67–0.79），因为模型极小（`d_model=64`、2 层），linear 每步是多层小 kernel 的逐层状态更新，而 q_len=1 的 softmax 走融合 SDPA，解码完全 launch-bound；(2) linear 的缓存收益应表述为**相对全量前缀重算**，cached/full 在 T≥1024 稳定为 1.2–4.5×，T=4096、batch=4 时 linear cached（1 263）是 softmax full（236）的 5.35 倍，batch=8 为 7.63 倍；(3) 解码吞吐 run-to-run 偏差大（36 个生成点，中位 9.4%、最大 81%），只有缓存字节确定；T=1024、batch=4 的 softmax cached（2 144）甚至略慢于 full（2 202），「缓存必然更快」在短序列不成立。

### 版本沿革（哪一版是有效结果）

| 版本 | 范围与提交 | 问题 | 状态 |
| --- | --- | --- | --- |
| v1 | 40 句小语料，`fcff8ae` 及更早 | 验证集是重复串记忆，严重过拟合 | 弃置 |
| v2 | Tiny Shakespeare + 3 seed × 8 组（T≤1024），`df6fbe3`/`f4c80f2` | 只到 T≤1024，无 explicit/长序列；用 seed 噪声代替热噪声 | 归档 |
| v3 | 三方基线 + 8192/16384，`c3e69a3`/`2a55eab` | 未锁频、跨会话平均；T=4096 两次差约 30%（204 110 热态 / 276 372 冷态），0.925 是热/冷两次 linear 的平均 ÷ 冷态 SDPA（(204110+276372)/2 ÷ 259697 = 0.79/1.06 的均值） | 结论收回，仅作图/基准归档 |
| **v4** | **锁 SM 2550 / mem 8001，3 轮全量、同会话配对，`2a55eab`** | 无（遥测缺失与 explicit 4096 异常已披露） | **唯一标准** |

## 参考资料

- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020. <https://arxiv.org/abs/2006.16236>
- 大模型技术基础课程实验 lab8：本项目 baseline softmax 注意力的实现参考。 <https://selearning.nju.edu.cn/mod/assign/view.php?id=5982>
- 更多参考资料待补充（TODO）。

## 组员与分工

组员：lhl、dxz（共 2 人）。分工依据《实验方案.md》的四类模块（核心实现 / 集成训练 / 实验分析 / 文档仓库）与硬件条件：正式对照实验在 dxz 的 RTX 4060（8GB）上完成，lhl 负责实现、单测、CPU smoke 与文档复核。**模块 A/B/C 均已完成；实验 B/C 在 v4 冻结终止（不再重跑），模块 D（报告/文档）已交接给 lhl。**

![实验流程与分工示意图](docs/team-workflow.svg)

| 组员 | 主责模块 | 具体职责 | 当前状态 |
| --- | --- | --- | --- |
| lhl | 模块 A：核心实现 + 数值单测；模块 D：文档与报告 | 论文精读与公式整理；`src/attention.py` 线性注意力（非因果 + 因果 + padding 掩码）与缓存状态接口；数值一致性单元测试；最终报告、参考文献、图注核对与课程提交 | A 已完成（含 v4 GPU 验收记录）；D 进行中（2026-12-07 接收 v4 交接） |
| dxz | 模块 B：集成训练 + checkpoint；模块 C：对照实验 + 可视化 | `src/models.py` / `src/data.py` / `src/training.py` 集成与训练脚本；baseline 与 linear 模型统一接口；序列长度对照、计时/显存统计、曲线与样例输出；v4 锁频实验执行与数据冻结 | B、C 已完成并在 v4 终止；不再重跑实验 |

**协作规则**

- 直接在 main 分支开发，以小步提交同步；提交前运行对应测试并确认没有混入敏感信息。
- 模块 A 与 B/C 已按此顺序完成；当前由 lhl 推进模块 D（最终报告与课程提交），dxz 不再改动实验数据。
- 交叉复核：lhl 的注意力实现由 dxz 复核数值与因果正确性；dxz 的训练/实验代码由 lhl 复核接口与可复现性。
- 用 issue 记录待办、风险与实验决策，避免结论只存在于私聊。
- 所有对比实验保持同一设备（dxz 的 RTX 4060）、同一 seed、同一数据划分，避免跨设备数据混用。
- 实验产物统一命名，记录设备、PyTorch/CUDA 版本、随机种子、是否使用 `--max-batches`。

《实验方案.md》保留原始讨论文本，其中的 feature branch + PR 设想已由本节的 main 开发约定替代。
