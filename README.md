# linear-attention-lab

> Linear Attention 组件复现 —— 大模型技术基础课程大作业

## 项目名称

`linear-attention-lab`

## 方向

复现论文提出的 Transformer 组件：**Linear Attention（线性注意力）**。
模块 A（线性注意力核心与数值单测，含缓存推理状态接口）、模块 B（模型集成与训练）、模块 C（三方基线对照 + 序列长度扩展到 16 384 + 缓存/解码推理对照）均已完成。正式实验使用 Tiny Shakespeare 语料，在 RTX 4060 上完成 18 组三方基线（T=128–4096）+ 4 组长序列（T=8192/16384，各复跑一次）；**linear 相对 SDPA 的端到端交叉点落在 4096–8192 之间：T=4096 两次跨过 1（均值 0.93）不构成稳定反超，8192 首次稳定反超到 1.34×、16384 拉大到 1.83×**。结果见[实验报告](report-template.md)与 [`docs/results/`](docs/results/)。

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

# 正式对照实验（三方基线）：T = 128…4096，softmax 分别用 SDPA 与 explicit 后端
# 每个后端一个输出目录；linear 会被同一矩阵跑两次（两次 loss 逐位相同，可作一致性检查）
uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_v3_sdpa --seed 42 --corpus data/formal_corpus.txt \
  --lengths 128 256 512 1024 2048 4096 --epochs 20 --batch-size 16 --softmax-backend sdpa
uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_v3_explicit --seed 42 --corpus data/formal_corpus.txt \
  --lengths 128 256 512 1024 2048 4096 --epochs 20 --batch-size 16 --softmax-backend explicit

# 长序列（只做 linear 与 SDPA）：训练块数与 batch 按 repeats==1 / 16 384 token 每步自适应
uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_v3_sdpa --seed 42 --corpus data/formal_corpus.txt \
  --lengths 8192 16384 --epochs 20 --batch-size 16 --softmax-backend sdpa
# 复跑一次评估热漂移（写入独立目录，避免覆盖主结果）
uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_v3_long_r2 --seed 42 --corpus data/formal_corpus.txt \
  --lengths 8192 16384 --epochs 20 --batch-size 16 --softmax-backend sdpa

# 三方吞吐图：标注交叉点；explicit 超出实测范围的部分用虚线 O(T²) 预测
uv run --frozen --extra cu130 python experiment.py \
  --three-way-dirs outputs/formal_v3_sdpa outputs/formal_v3_explicit \
  --three-way-figure docs/results/three_way_throughput.png

# 只根据已有结果重画曲线（smoke 运行默认被排除）
uv run --frozen --extra cu130 python experiment.py --plot-only --output-dir outputs/formal_v3_sdpa

# 训练核与缓存推理基准（合成 token，单独隔离注意力核的开销）
uv run --frozen --extra cu130 python benchmark.py --device cuda \
  --lengths 1024 2048 4096 --decode-batches 1 4 8 --new-tokens 64 \
  --batch-size 8 --output outputs/benchmark_v3.csv

# 推理两张图：缓存字节 vs T、解码吞吐 vs T
uv run --frozen --extra cu130 python experiment.py \
  --inference-csv outputs/benchmark_v3.csv --inference-plot-dir docs/results --cache-batch 4
```

### RTX 4060 模型优化验收

```powershell
uv run --frozen --extra cu130 pytest -q
uv run --frozen --extra cu130 python benchmark.py --device cuda --output outputs/benchmark.csv
uv run --frozen --extra cu130 python experiment.py --device cuda --corpus data/formal_corpus.txt --output-dir outputs/optimized
```

正式实验的 `--corpus` 使用实际语料路径。基准使用合成 token，记录原线性核（块长 64）、新版线性核（块长 16、32、64）和 SDPA 的训练吞吐、GPU 前后向耗时及峰值显存。推理用同一模型权重比较全前缀和缓存，报告首 token 延迟、后续解码吞吐、峰值显存与注意力缓存字节数。

训练默认启用块长 32 的线性核和 SDPA softmax，CUDA 自动选择 BF16 混合精度并启用 fused AdamW。可用 `--precision fp32` 对比全精度，用 `--linear-kernel prefix --chunk-size 64` 和 `--softmax-backend explicit` 选择历史注意力实现。正常生成默认启用缓存，调用 `generate(..., use_cache=False)` 可对照全前缀。

`fcff8ae` 及更早的 GPU 结果基于 40 句小语料，已作废。当前结果来自 `c3e69a3`：三方基线（linear / softmax-SDPA / softmax-explicit）× 6 个序列长度（128–4096）共 18 组，另在 8192/16384 上补测 linear 与 SDPA 两组（每个长度各跑两次以评估热漂移）。`142` 项测试中新增 4 项三方图测试合计 `146 passed`，其中 10 项 CUDA 测试真实执行。曲线图与 CSV 见 [`docs/results/`](docs/results/)，原始输出目录为 `outputs/formal_v3_sdpa`、`outputs/formal_v3_explicit`、`outputs/formal_v3_long_r2`（已被 gitignore）。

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
| 随机种子 | 42（同一 T 下三组基线用同一 seed；8192/16384 各复跑一次以评估热漂移） |
| 超参数 | `d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`（沿用 lab8 默认值；长序列的 batch 按 `min(16, 16384 // T)` 自适应） |
| 序列长度 | `T ∈ {128, 256, 512, 1024, 2048, 4096}`（三组全做）；`T ∈ {8192, 16384}`（只做 linear 与 SDPA，原因见结果章节） |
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

### 正式对照实验结果（2026-12-07，RTX 4060 Laptop 8GB，torch 2.14.1+cu130 / CUDA 13.0，`c3e69a3`，未使用 `--max-batches`）

每组 20 epoch；吞吐取去掉第 1 个 epoch 的稳态值。**同一 T 下的比值一律用同一目录、相邻运行的两组数字相除**（不跨会话混算）。逐组明细见 [`docs/results/summary.csv`](docs/results/summary.csv)（SDPA 目录 16 行）、[`docs/results/summary_explicit.csv`](docs/results/summary_explicit.csv)（explicit 12 行）、[`docs/results/summary_long_r2.csv`](docs/results/summary_long_r2.csv)（长序列复跑 4 行），三份合计 32 组；曲线见 [`docs/results/comparison_curves.png`](docs/results/comparison_curves.png) 与 [`docs/results/three_way_throughput.png`](docs/results/three_way_throughput.png)（后者标注交叉点，T ≥ 8192 的点取主运行并在图注并列披露重复测量，explicit 超出实测范围的部分为虚线预测）。

| T | batch（块数 tr/val） | softmax SDPA | softmax explicit | linear（两次运行） | linear/SDPA | linear/explicit |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16（128/16） | 228 068 | 209 785 | 140 481 / 145 351 | 0.63 | 0.67 |
| 256 | 16（128/16） | 286 787 | 248 206 | 200 659 / 210 588 | 0.72 | 0.81 |
| 512 | 16（128/16） | 312 487 | 184 907 | 252 411 / 254 736 | 0.81 | **1.37** |
| 1024 | 16（128/16） | 316 108 | 128 936 | 273 709 / 274 685 | 0.87 | **2.12** |
| 2048 | 8（128/16） | 293 630 | 81 791 | 274 000 / 280 643 | 0.94 | **3.43** |
| 4096 | 4（64/16） | 259 697 | 29 280 | 204 110 / 276 372 | **0.79–1.06（均值 0.93）** | **6.97** |
| 8192 | 2（32/8） | 230 262 / 230 178 | 未测（见下） | 307 536 / 308 200 | **1.34** | — |
| 16384 | 1（16/4） | 167 640 / 162 763 | 未测（见下） | 306 189 / 282 375 | **1.78** | — |

（单位 tokens/s。linear 每行有两次独立运行：`formal_v3_sdpa` 与 `formal_v3_explicit` 各一次（T ≥ 8192 为 `formal_v3_long_r2`），数值轨迹逐位相同、差异只来自 GPU 热状态；**比值一律按两次运行的均值计算**，三方图同样取均值 + min–max 误差棒。T=4096 的两次分别为 204 110（紧跟 182 s、6.1 GiB 的 explicit 之后，降频态）与 276 372（冷态），所以该格写成区间。）

**交叉点（本轮的结论）**

- 对 **softmax-SDPA**：T ≤ 2048 稳定落后（0.63–0.94）；**T=4096 两次跨过 1（0.79 / 1.06，均值 0.93），不构成稳定反超**；**T=8192 首次稳定反超（1.34，两次 1.336/1.339）**；T=16384 拉大到 **1.78（1.73/1.83）**。即端到端交叉点落在 **4096–8192 之间**，之前用单次冷态值宣称的「4096 首次越线」收回。
- 对 **softmax-explicit**（论文口径的 $O(T^2)$ 物化注意力）：**T=512 就已反超（1.37）**，T=1024 为 2.12，T=2048 为 3.43，T=4096 为 6.97（均取 explicit 目录内的同会话配对值）。
- 稳定性：8192 两次比值 1.3356 / 1.3390（差 0.25%），16384 两次 1.8265 / 1.7349（差 5.0%，第二次更热、更慢）。**只有 8192/16384 两档的比值在两次运行中都 >1.3**，这是「稳定反超」的依据；4096 的两次分散在 1 的两侧。

**为什么 8192/16384 不测 explicit**：explicit 显式物化 $T\times T$ 分数矩阵。实测（同一硬件、同一模型）：T=8192、batch=2 时峰值 **11 592.9 MiB**（已溢出到系统内存，8.84 s/步，约为正常步时的 20 倍）；T=16384、batch=1 时**直接 OOM**（申请 4 GiB 失败）。降到 batch=1 在 8192 虽可跑（5 810.5 MiB），但会破坏「同一 T 下三组同 batch」的控制变量，因此不测。图中 explicit 在 4096 之后按 $O(T^2)$ 外推（29 279.8 ÷ 4 = 7 320 @8192、÷16 = 1 830 @16384），用虚线空心标记，仅作趋势示意，不参与任何结论数值。

**显存**

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 2 249.3 | 3 016.9 | 2 341.2 |
| 2048 | 2 251.1 | 3 793.8 | 2 343.0 |
| 4096 | 2 253.1 | **6 102.4** | 2 345.0 |
| 8192 | 2 256.2 | — | 2 348.7 |
| 16384 | 2 264.8 | — | 2 356.7 |

（峰值 MiB。）T ≥ 1024 后 SDPA 与 linear 的峰值都与 T 基本无关（词表 11 473 维的输出投影与优化器状态主导，batch 又随 T 自适应使每步 token 数恒定），linear 稳定比 SDPA 高 3.6%–4.2%；explicit 则随 T 平方增长，T=4096 时已是 linear 的 2.6 倍。

**质量**（最佳验证 loss，单次 seed=42）

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 4.5557 | 4.5540 | 4.5431 |
| 2048 | 4.5460 | 4.5453 | 4.5258 |
| 4096 | 4.5944 | 4.5951 | 4.5994 |
| 8192 | 4.6851 | — | 4.7034 |
| 16384 | 4.8474 | — | 4.8339 |

三组差异 ≤0.02（≈0.4%），没有观察到线性注意力的质量损失或收益；T ≥ 4096 后 loss 回升是每个 epoch 的块数减少（32/16 块）与 20 步内样本更少所致，不影响同 T 的配对比较。

### 训练核基准（合成 token，词表 211，隔离注意力核；`benchmark_v3.csv`）

正式实验里 11 473 维输出投影主导了耗时与显存，注意力核的差异被掩盖；基准用 211 词表的合成 token 单独测核（batch=8，BF16，10 步取中位数，两次独立基准 × chunk 16/32/64）：

| T | linear/SDPA 区间（6 次测量） | 判定 |
| --- | --- | --- |
| 1024 | 0.45–0.56 | 全部 <1 |
| 2048 | 0.66–0.92 | 全部 <1 |
| 4096 | **1.27–1.54** | **6/6 全部 >1** |

即**核级**交叉点被两次基准、三种 chunk 一致夹在 2048 与 4096 之间；端到端由于输出投影占主导，交叉被压缩到 4096–8192 之间，直到 8192/16384 才稳定拉开（1.34/1.83）。两者方向一致，间隔可解释：核级是 211 词表、batch=8（32 768 token/步），端到端是 11 473 词表、batch 自适应（16 384 token/步），属方向性证据、非同条件对照。

### 缓存与解码（`benchmark_v3.csv`，生成长度 64，贪心解码）

**注意力缓存字节（确定性量，两次基准逐位相同）**

| T | linear（batch=4） | softmax（batch=4） | 比值 |
| --- | --- | --- | --- |
| 1024 | 34 816 | 2 226 176 | 63.94× |
| 2048 | 34 816 | 4 323 328 | 124.18× |
| 4096 | 34 816 | 8 517 632 | **244.65×** |

linear 的状态缓存与 T 完全无关（只随 batch 线性增长：8 704 B/请求），softmax 的 KV cache 为 `2048×(T+63)` 字节、随 T 线性增长；T=4096 时相差 **244.65 倍**（batch=8 同为 244.65×）。见 [`docs/results/inference_cache.png`](docs/results/inference_cache.png)。

**解码吞吐（单次测量，仅取量级）**

| T | batch | linear cached | linear full | softmax cached | softmax full |
| --- | --- | --- | --- | --- | --- |
| 1024 | 4 | 1 437 | 964 | 2 144 | 2 202 |
| 2048 | 4 | 1 227 | 963 | 1 625 | 865 |
| 4096 | 4 | 1 263 | 749 | 1 599 | 236 |

（tokens/s，见 [`docs/results/inference_decode.png`](docs/results/inference_decode.png)。）如实说明三点：

1. **linear cached 在本配置下没有超过 softmax cached**（T=1024/2048/4096 分别为 1 437 vs 2 144、1 227 vs 1 625、1 263 vs 1 599，比值 0.67–0.79）。原因是模型极小（`d_model=64`、2 层）：linear 每步要跑多层小 kernel 的逐层状态更新，而 q_len=1 的 softmax 走融合 SDPA，解码完全 launch-bound。
2. linear 的缓存收益应表述为**相对全量前缀重算**：cached/full 在 T≥1024 稳定为 1.2–4.5×（两轮同向，逐点见 `benchmark_v3.csv`）；T=4096、batch=4 时 linear cached（1 263）是 softmax full（236）的 **5.35 倍**，batch=8 为 7.63 倍。
3. 解码吞吐的 run-to-run 偏差很大（36 个生成点，中位 9.4%、最大 81%），只有缓存字节是确定的；T=1024、batch=4 的 softmax cached（2 144）甚至略慢于 full（2 202），因此「缓存必然更快」在短序列不成立。

**可复现性**：linear 组三次运行（sdpa 目录 20:23、explicit 目录 20:56、独立复现）的 loss 轨迹**逐位相同**；softmax-SDPA 组同 seed 复跑 `best_val_loss` 相差 2.8e-3（8192）与 4.3e-3（16384），因为 SDPA 的 memory-efficient 反向在 CUDA 上非确定性（PyTorch 运行时告警）。`metrics.json` 的 `deterministic: true` 只是「已请求确定性算法」的配置标记（`warn_only=True`），不代表逐位可复现——**逐位复现只主张 linear 组**。

> 上一轮的 3-seed 结果（`docs/results/summary_multiseed.csv`，T ≤ 1024、softmax 只用 SDPA）保留作归档，其均值±标准差不再作为主结论；本轮改为「三方基线 + 长序列」的一次配对测量，噪声评估改用同一配置复跑（8192 两次差 0.25%、16384 差 5.0%）。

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
