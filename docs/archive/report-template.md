# Linear Attention 组件复现 —— 实验报告

> **归档稿**：推理基准已在 v4 扩展到 T=128–16384（`outputs/benchmark_v4.csv`），最新图表与表格见仓库根 README；本文保留 v3 时期的过程记录与 3 档推理表。
>
> 说明：以下数值均来自 2026-12-07 在 RTX 4060 上的 **v4** 正式运行（提交 `2a55eab`）：锁 SM 2550 MHz / mem 8001 MHz，3 轮完整配对（每轮 linear+SDPA 16 组、linear+explicit 12 组，共 84 组，同一会话内相邻运行）。逐组数据见 `docs/results/summary_v4.csv`（84 行），比值见 `docs/results/summary_v4_ratios.csv`，原始 `metrics.json` / `history.json` 在实验机的 `outputs/formal_v4_paired/r{1,2,3}_{sdpa,explicit}`（已 gitignore）。v1（`fcff8ae` 及更早）、v2（`df6fbe3`/`f4c80f2`）、v3（`c3e69a3`/`2a55eab`）的结果只用于版本沿革，不进入任何结论；核与推理基准 `outputs/benchmark_v3.csv` 是 v3 归档，v4 未重跑。未做过的实验不填写。

> 数据可用性：原始证据包 `outputs/formal_v4_paired_evidence.zip`（284 175 B，SHA256 `9f03e9e9…f51112`）内含 84 组 `metrics.json` / `history.json` / `samples.txt`、`gpu_telemetry.csv`、两份 summary 与 `benchmark_v4.csv`（96 行推理基准）；`outputs/` 中仅跟踪该证据包与 `benchmark_v4.csv`，313 MiB 的 full 归档（含 `.pt`）未入库。

## 1. 背景

- 研究问题：把标准 softmax 自注意力的平方级计算与显存开销，换成 Katharopoulos 等人提出的线性注意力后，在**相同模型、数据、超参数与随机种子**下，训练损失、训练吞吐和峰值显存随序列长度如何变化；在课程实验的规模（`d_model=64`、8GB 显卡）下，线性注意力在什么长度才真正占优；推理侧的状态缓存是否具有论文主张的常数大小。
- 主线论文：Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020.
- 复现目标与意义：课程大作业要求复现论文提出的 Transformer 组件。本项目不复现论文的全部实验，而是交付一个可运行、可测试、可对照、可复现的线性注意力组件：核有独立的数值单测，baseline 先与课程实验 lab8 对齐再换用优化后端，对照实验只改变注意力类型和序列长度。意义在于用可复现的实验客观检验"线性复杂度是否带来实际收益"，包括负面结果。

## 2. 方法

- 标准 softmax 注意力（baseline，两种后端）：$\mathrm{softmax}(QK^\top/\sqrt{d_k})V$，实现位于 `src/models.py` 的 `scaled_dot_product_attention` / `SoftmaxAttention`。掩码语义与 lab8 一致（布尔掩码 True 可见，被完全掩码的 query 输出严格为零），实现先与 lab8 在相同权重下核对（eval 模式输出误差为 0）。正式实验同时跑两种后端：**SDPA**（`efficient_attention`，不显式构造 $T\times T$ 矩阵，代表现代优化实现）与 **explicit**（lab8 同款的显式矩阵实现，代表论文口径的 $O(T^2)$ 物化注意力）。
- 线性注意力：$\phi(x)=\mathrm{ELU}(x)+1$，非因果形式为 $y_i=\phi(q_i)^\top\sum_j\phi(k_j)v_j^\top / \phi(q_i)^\top\sum_j\phi(k_j)$；因果形式把求和限制在 $j\le i$，实现为分块前缀累积和（默认块大小 32），分母用 `clamp_min(eps=1e-6)` 稳定化。实现位于 `src/attention.py`，输出与梯度对照显式构造 $\phi(q_i)^\top\phi(k_j)$ 的稠密参考实现做单测。另提供 `LinearAttentionState` + `linear_attention_step` 的递推接口，供缓存推理使用。
- 模型与数据：三种变体共用同一个 `TinyGPT` 骨架（`src/models.py`）：学习式 token embedding + 加性学习式绝对位置 embedding、2 层 pre-norm Transformer 块（`d_model=64`、`num_heads=4`、`d_ff=128`）、与 token embedding 绑定的输出头；注意力层为联合 QKV 投影 + 无 bias 输出投影。`dropout=0.1` 只施加在共同层（残差处与 FFN 内部），三种变体都不做注意力权重 dropout（lab8 的 softmax 有权重 dropout，这是与 lab8 的结构性偏离）。线性核不做 $1/\sqrt{d}$ 缩放。
- 语料：Tiny Shakespeare（`data/formal_corpus.txt`），来源 <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>，40 000 行（非空 32 777 行）、1 155 390 字节，下载后仅去除 2 行行尾空格；仓库 MIT、文本公有领域，下载日期 2026-12-07。word-level 分词（与 lab8 同一正则与小写化），词表 11 473 个 token。
- 对照设置：设备 RTX 4060 Laptop（8GB）；v4 在**管理员 PowerShell** 中用 `nvidia-smi -lgc "2550,2550"` 与 `nvidia-smi -lmc "8001,8001"` 锁定 SM/mem 时钟，跑前用 `nvidia-smi --query-gpu` 验证，全部实验后以 `-rgc` / `-rmc` 解锁。随机种子 42（同一 T 下三组基线共用同一 seed）；v4 完整重跑 3 轮（r1/r2/r3）评估轮间漂移。超参数沿用 lab8 默认值（`d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`），AdamW + 梯度裁剪 1.0，CUDA 上 BF16 autocast + fused AdamW。长序列的 batch 按 `min(16, 16384 // T)` 自适应（所以每一步的 token 数恒定 16 384），三组在同一 T 下用同一个 batch。
- 数据划分与块数：**句子级划分先于 repeat**。用 `torch.Generator().manual_seed(seed)` 生成随机排列，按 80/20 划为 26 222 句训练 / 6 555 句验证；每句编码为 `<bos> … <eos>`，两个划分各自切成定长 T 的块，块内无 padding。正式运行强制 `repeats == 1`；语料不足时**只减少块数、不重复文本**：T ≤ 2048 用 128/16 块，T=4096 用 64/16，T=8192 用 32/8，T=16384 用 16/4（训练流 262 327 token 的容量上限）。同一 T 下三组使用完全相同的数据块。
- 缓存推理：`generate(..., use_cache=True)` 默认启用。线性注意力维护每层每头的 $S_i\in\mathbb{R}^{d\times d_v}$ 与 $z_i\in\mathbb{R}^{d}$ 递推状态（每步 $O(1)$ 状态更新），softmax 使用标准 KV cache；`use_cache=False` 走全前缀重算，作为一致性对照。

## 3. 实验

- 实验环境：NVIDIA GeForce RTX 4060 Laptop GPU（8GB），驱动 621.47；Python 3.11.18；PyTorch `2.14.1+cu130`，CUDA 13.0；依赖由 `uv sync --frozen --extra cu130` 安装。v4 在运行前锁定 SM 2550 MHz / mem 8001 MHz（运行期间无遥测）。
- 评价指标：
  - loss：逐 epoch 的训练 / 验证交叉熵（只对有效 token 求均值），报告最终训练 loss 与最佳验证 loss。
  - 训练吞吐 tokens/s：训练步（前向 + 反向 + 优化器步）处理的输入 token 数除以耗时，CUDA 计时前后同步；报告去掉第 1 个 epoch（含 CUDA 内核预热）的稳态值。
  - 峰值显存：`torch.cuda.max_memory_allocated()`，每组运行前重置。
  - 缓存与解码：每请求的注意力缓存字节数（确定性量）、解码 tokens/s 与首 token 延迟（单次测量，仅取量级）。
  - 比值口径：**同一 T 下的比值一律用同一会话、同一 T 的相邻运行相除**（linear 与 SDPA 取 `*_sdpa` 会话；linear 与 explicit 取 `*_explicit` 会话），不跨会话混算。表中吞吐为三轮中位数。
- 实验分组与设置：
  - v4 共 84 组、3 轮。每轮 `r{k}_sdpa`：linear + softmax SDPA，T=128–16384（8 个长度 × 2 种注意力 = 16 组）；`r{k}_explicit`：linear + softmax explicit，T=128–4096（6 个长度 × 2 种注意力 = 12 组）。每组 20 epoch，未使用 `--smoke` / `--max-batches`。
  - 运行命令：

  ```bash
  # 管理员 PowerShell：先锁频
  nvidia-smi -lgc "2550,2550"
  nvidia-smi -lmc "8001,8001"
  nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv

  for r in 1 2 3; do
    uv run --frozen --extra cu130 python experiment.py \
      --output-dir outputs/formal_v4_paired/r${r}_sdpa --seed 42 --corpus data/formal_corpus.txt \
      --lengths 128 256 512 1024 2048 4096 8192 16384 \
      --epochs 20 --batch-size 16 --softmax-backend sdpa
    uv run --frozen --extra cu130 python experiment.py \
      --output-dir outputs/formal_v4_paired/r${r}_explicit --seed 42 --corpus data/formal_corpus.txt \
      --lengths 128 256 512 1024 2048 4096 \
      --epochs 20 --batch-size 16 --softmax-backend explicit
  done

  # 实验结束后解锁（管理员 PowerShell）
  nvidia-smi -rgc
  nvidia-smi -rmc

  # 三方吞吐图：linear 只取 SDPA 会话，explicit 只画到 2048
  uv run --frozen --extra cu130 python experiment.py \
    --three-way-dirs outputs/formal_v4_paired/r1_sdpa outputs/formal_v4_paired/r1_explicit \
      outputs/formal_v4_paired/r2_sdpa outputs/formal_v4_paired/r2_explicit \
      outputs/formal_v4_paired/r3_sdpa outputs/formal_v4_paired/r3_explicit \
    --three-way-figure docs/results/three_way_throughput.png --three-way-explicit-max 2048

  # 只重画曲线（docs/results 的曲线来自 r1_sdpa）
  uv run --frozen --extra cu130 python experiment.py --plot-only --output-dir outputs/formal_v4_paired/r1_sdpa

  # 推理两张图（v3 基准，v4 未重跑）
  uv run --frozen --extra cu130 python experiment.py --inference-csv outputs/benchmark_v3.csv \
    --inference-plot-dir docs/results --cache-batch 4
  ```

- 测试：`uv run --frozen --extra cu130 pytest -q` → **151 passed**，其中 10 项 CUDA 测试在 GPU 上真实执行；`pytest -q -m cuda -rs` → 10 passed。cached 与 full 生成逐 token 一致由 `tests/test_models.py` 的 `torch.equal` 断言覆盖；`repeats == 1` 与块数自适应由 `tests/test_experiment.py` 覆盖（含「小语料 + T=4096 必须报错」的反例）；v4 口径（explicit 目录的 linear 不进入 linear 序列、`--three-way-explicit-max` 裁剪）与 softmax 后端图例标签（`_softmax_label`）由新增测试覆盖。
- 遥测：`outputs/formal_v4_paired/gpu_telemetry.csv` 覆盖 23:37:37–23:43:34（最后一组已于 23:36:34 结束）：大部分为 210 MHz/7–8 W 空闲，但夹有 29 个 2370 MHz、28 个 mem 8001、最高约 20.9 W 的短时突发（来自其他进程），**实验期间无采样**。锁定值在跑前用 `nvidia-smi --query-gpu` 验证；不能逐秒证明运行中保持 2550 MHz，其有效性由 v4 的绝对吞吐（T=256–2048 比 v3 高约 19–20%）和轮间重复性间接支持。

## 4. 结果

### 4.1 端到端训练吞吐（tokens/s，稳态；v4 三轮中位数）

| T | batch（块数 tr/val） | softmax SDPA | softmax explicit | linear | linear/SDPA（三轮） | linear/explicit |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16（128/16） | 299 014 | 279 896 | 193 735 | 0.650（0.634–0.664） | 0.71 |
| 256 | 16（128/16） | 342 485 | 293 321 | 221 776 | 0.647（0.639–0.666） | 0.73 |
| 512 | 16（128/16） | 373 936 | 217 131 | 308 059 | 0.824（0.823–0.827） | **1.42** |
| 1024 | 16（128/16） | 378 330 | 152 541 | 330 449 | 0.874（0.873–0.874） | **2.16** |
| 2048 | 8（128/16） | 351 875 | 94 265 | 330 181 | 0.938（0.938–0.939） | **3.50** |
| 4096 | 4（64/16） | 300 385 | 不采用（见 4.5） | 329 031 | **1.095（1.087–1.096）** | — |
| 8192 | 2（32/8） | 243 108 | 未测（见 4.5） | 328 569 | **1.351（1.351–1.352）** | — |
| 16384 | 1（16/4） | 174 967 | 未测（见 4.5） | 326 795 | **1.868（1.865–1.868）** | — |

（单位 tokens/s。linear 只取 `*_sdpa` 会话，与 SDPA 同会话、同热态配对；`*_explicit` 会话里的 linear 只用于 explicit 比值，不进入 linear/SDPA 比较。`linear_med` 是 SDPA 会话 linear；explicit 比值用 explicit 会话的 `linear_explicit_med`，`explicit_ratio_med` 是逐轮比值中位数。explicit T=128/256 的 r1 首次运行偏低（226 031、282 383），中位数落在 r2/r3（r1 偏低）；T=4096 的 explicit 在锁频下异常，整列不采用。三轮原始数值见 `docs/results/summary_v4.csv`。三方图中的点/标注为每 T 三轮均值、误差棒 min–max；本表与 CSV 为中位数。）

**交叉点（v4 的唯一口径）**

- 对 **softmax-SDPA**：T ≤ 2048 稳定落后（0.647–0.938）；**T=4096 三轮全部 >1（1.087 / 1.096 / 1.095，中位 1.095），是首次稳定反超**；在 2048（0.938）与 4096（1.095）之间插值，交叉点约在 **T≈2.7–2.9k**。8192 为 **1.351（1.351–1.352）**，16384 为 **1.868（1.865–1.868）**。
- 对 **softmax-explicit**（论文口径的 $O(T^2)$ 物化注意力）：**T=512 就已反超（1.42）**，T=1024 为 2.16，T=2048 为 3.50（同会话配对）。T=4096 的 explicit 不采用（见 4.5），三方图在 2048 之后按 $O(T^2)$ 外推，仅作趋势示意。

**与 v3 的绝对值和口径**：v4 的绝对吞吐整体高于 v3——SDPA 在 T=256–2048 高 19–20%，T=4096 高 16%，8192 高 5.6%，16384 高 5.9%（T=128 因 v3 该点偏低而高 31%）。这来自 SM 锁 2550 MHz，**绝对值不可与 v3 混比**，只能在同一 v4 会话内做比值。v3 的 0.925（T=4096）、「交叉 4096–8192」「8192 首次反超」全部收回。

**两组独立对比图**（均取 r1 代表轮；linear/explicit 的 loss 轨迹三轮逐位相同、SDPA 相对差 ≤0.11%，r1 曲线可代表整体）：

- **SDPA 组**：`docs/results/comparison_curves.png`（loss / 吞吐 / 显存三面板）与 `docs/results/loss_curves_T{128,256,512,1024,2048,4096,8192,16384}.png`（8 张逐 epoch 曲线），图例与标题为 `softmax SDPA vs linear`。
- **explicit 组**：`docs/results/comparison_curves_explicit.png`（吞吐面板只到 T=2048）与 `docs/results/loss_curves_T{128,256,512,1024,2048,4096}_explicit.png`（6 张），图例与标题为 `softmax explicit vs linear`。

两组分开画而非合并：SDPA 与 explicit 是不同后端、且来自不同会话（`r*_sdpa` vs `r*_explicit`），explicit 显式物化 $T\times T$ 矩阵的吞吐比 SDPA 低一个量级；explicit T=4096 的吞吐在锁频下异常、按 4.5 不采用，因此 **explicit 吞吐图止于 2048**。但 T=4096 的 **loss 轨迹有效**，保留在 explicit loss 图中（`loss_curves_T4096_explicit.png`），并非漏画。

### 4.2 质量（最佳验证 loss，三轮）

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 4.5539 | 4.5540 | 4.5431 |
| 2048 | 4.5501 | 4.5453 | 4.5258 |
| 4096 | 4.5985 | 4.5951 | 4.5994 |
| 8192 | 4.6854 | — | 4.7034 |
| 16384 | 4.8466 | — | 4.8339 |

三组差异很小：T ≥ 1024 的绝对差 ≤0.025（相对 ≤0.6%），T=256/512 最大约 0.06（≈1.2–1.3%），没有观察到一致的质量损失或收益。T ≥ 4096 后 loss 回升是每个 epoch 的块数减少（64/32/16 块）与样本更少所致，不影响同 T 的配对比较。linear 在每个 T 的所有运行中 `best_val_loss` **逐位相同**（T≤4096 为 6 次，8192/16384 为 3 次）；explicit 三轮逐位相同；SDPA 因 memory-efficient 反向在 CUDA 上非确定性，三轮相对差最大 **0.11%**（远低于 0.4% 容差）。`metrics.json` 的 `deterministic: true` 只是「已请求确定性算法」的配置标记（`warn_only=True`），不代表逐位可复现。

### 4.3 峰值显存（MiB）

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 2 249.3 | 3 016.9 | 2 341.2 |
| 2048 | 2 251.1 | 3 793.8 | 2 343.0 |
| 4096 | 2 253.1 | **6 102.4** | 2 345.0 |
| 8192 | 2 257.5 | — | 2 350.1 |
| 16384 | 2 264.1 | — | 2 357.1 |

v4 三轮一致，与 v3 相同；linear 列取 `*_sdpa` 会话。T ≥ 1024 后 SDPA 与 linear 的峰值都与 T 基本无关（11 473 维输出投影与优化器状态主导，batch 随 T 自适应使每步 token 数恒定），linear 稳定比 SDPA 高约 4%；explicit 随 T 平方增长，T=4096 时 6 102.4 MiB，已是 linear 的 2.6 倍。

### 4.4 训练核基准（v3 归档，合成 token，词表 211，batch=8，BF16；两次基准 × chunk 16/32/64）

`outputs/benchmark_v3.csv` 是 v3 期间用合成 token（词表 211，batch=8，BF16，10 步取中位数，两次独立基准 × chunk 16/32/64）采集的核级与推理基准，v4 没有重跑；它隔离注意力核的开销，只作方向性参考，**不与 v4 端到端数值混比**。核级区间同时纳入两轮独立基准；该 CSV 保存最后一轮的逐点值（早前一轮原始 CSV 已随 v3 清理）。

| T | linear/SDPA（6 次测量） | 判定 |
| --- | --- | --- |
| 1024 | 0.45–0.56 | 全部 <1 |
| 2048 | 0.66–0.92 | 全部 <1 |
| 4096 | **1.27–1.54** | **6/6 全部 >1** |

核级交叉点被两次基准、三种 chunk 一致夹在 2048 与 4096 之间，与 v4 端到端交叉（≈2.7–2.9k）方向一致。端到端因 11 473 维输出投影主导，交叉点被推后，且 v4 的 T=4096 只用 64 个训练块（每步 token 数恒定 16 384）。

### 4.5 两个数据质量问题与 explicit 的适用边界

1. **explicit r1 的 T=128/256 首次运行偏低**：r1 为 226 031 / 282 383 tok/s，r2/r3 为 279 896/280 278 与 296 695/293 321。该偏低只出现在 r1 的前两档，中位数因此只用 r2/r3；CSV 保留全部三轮原始值。
2. **explicit T=4096 在锁频下异常**：三轮为 11 174.8 / 11 013.6 / 10 892.5 tok/s（几乎平坦），而解锁诊断（同一配置，单次）为 38 561 tok/s。该点与其他档的温度趋势不一致，**不采用**：不进入 explicit 序列、不进入任何比值；三方图只画到 T=2048，4096 之后按 $O(T^2)$ 预测。解锁诊断的原始输出已随 `outputs/` 清理，数值记录于此。
3. **T ≥ 8192 不测 explicit**：explicit 显式物化 $T\times T$ 分数矩阵。v3 实测（同一硬件、同一模型）：T=8192、batch=2 峰值 **11 592.9 MiB**（溢出到系统内存，8.84 s/步，约为正常步时的 20 倍）；T=16384、batch=1 **直接 OOM**（申请 4 GiB 失败）。降到 batch=1 在 8192 虽可跑（5 810.5 MiB），但会破坏「同一 T 下三组同 batch」的控制变量，故不测。该结论是显存容量结论，v4 未重测。

**T=4096 与 T≥8192 的显存边界（勿混淆）**：v4 explicit T=4096 的峰值**分配**为 6 102.4 MiB（设备总量 8 188 MiB），**未超 8 GB**；该点被剔除是因为锁频下吞吐异常，不是容量不足。`peak_memory_mib` 只记录 `torch.cuda.max_memory_allocated()`，不含 CUDA context 与桌面占用；4096 是否发生少量共享内存回退没有遥测，不能证实。真正的显存溢出是 T=8192（11 592.9 MiB，落共享内存），T=16384 OOM。另外，v3（Qoder 占用、未锁频、20 epoch）为 29 280 tok/s，v4 锁频（关闭程序、20 epoch）为 11 175，v4 解锁短诊断（32 步）为 38 561：显存压力更大的一组反而更慢，**不能推出“溢出提升速度”**；锁频是唯一与大幅掉速同时出现的条件，但原因未定论，显存压力/共享内存回退可能叠加。

### 4.6 缓存与解码（`benchmark_v3.csv`，v3 归档，生成长度 64，贪心解码）

注意力缓存字节（确定性量，两次基准逐位相同，batch=4）：

| T | linear | softmax | 比值 |
| --- | --- | --- | --- |
| 1024 | 34 816 | 2 226 176 | 63.94× |
| 2048 | 34 816 | 4 323 328 | 124.18× |
| 4096 | 34 816 | 8 517 632 | **244.65×** |

linear 的状态缓存与 T 完全无关（只随 batch 线性增长，8 704 B/请求），softmax 的 KV cache 为 `2048×(T+63)` 字节、随 T 线性增长；T=4096 时相差 244.65 倍（batch=8 同为 244.65×）。见 `docs/results/inference_cache.png`（由 `benchmark_v3.csv` 生成）。

解码吞吐（tokens/s，单次测量，batch=4）：

| T | linear cached | linear full | softmax cached | softmax full |
| --- | --- | --- | --- | --- |
| 1024 | 1 437 | 964 | 2 144 | 2 202 |
| 2048 | 1 227 | 963 | 1 625 | 865 |
| 4096 | 1 263 | 749 | 1 599 | 236 |

见 `docs/results/inference_decode.png`（同样来自 `benchmark_v3.csv`）。三点如实说明：(1) **linear cached 没有超过 softmax cached**（0.67–0.79×），因为模型极小（`d_model=64`、2 层），linear 每步是多层小 kernel 的逐层状态更新，而 q_len=1 的 softmax 走融合 SDPA，解码完全 launch-bound；(2) linear 的缓存收益应表述为**相对全量前缀重算**，cached/full 在 T≥1024 稳定为 1.2–4.5×，T=4096、batch=4 时 linear cached（1 263）是 softmax full（236）的 5.35 倍，batch=8 为 7.63 倍；(3) 解码吞吐 run-to-run 偏差大（36 个生成点，中位 9.4%、最大 81%），只有缓存字节确定；T=1024、batch=4 的 softmax cached（2 144）甚至略慢于 full（2 202），「缓存必然更快」在短序列不成立。

### 4.7 样例输出（v4 r1_sdpa，seed=42，贪心解码 16 token，遇 `<eos>` 停止）

| T | prompt | softmax（SDPA） | linear |
| --- | --- | --- | --- |
| 1024 | deep learning | `deep learning ' s son,` | `deep learning is is is is.` |
| 1024 | the transformer | `the of york:` | `the of york:` |
| 1024 | attention | `attention the king richard iii:` | `attention` |
| 16384 | deep learning | `deep learning ' s king edward edward edward edward edward edward edward edward edward edward edward edward edward`（13 个 edward） | `deep learning and will be.` |
| 16384 | the transformer | `the` | `the the way the other men - - - - - - - - - - -` |
| 16384 | attention | `attention it brook to king edward edward edward edward edward edward edward edward edward edward edward edward`（12 个 edward） | `attention strength` |

输出仍带明显重复与破折号串，说明 20 epoch × 16–128 步远不足以训练可用语言模型；样例只作训练收敛的旁证，不构成质量评测。

### 4.8 版本沿革（哪一版是有效结果）

| 版本 | 范围与提交 | 问题 | 状态 |
| --- | --- | --- | --- |
| v1 | 40 句小语料，`fcff8ae` 及更早 | 验证集是重复串记忆，严重过拟合 | 弃置 |
| v2 | Tiny Shakespeare + 3 seed × 8 组（T≤1024），`df6fbe3`/`f4c80f2` | 只到 T≤1024，无 explicit/长序列；用 seed 噪声代替热噪声 | 归档 |
| v3 | 三方基线 + 8192/16384，`c3e69a3`/`2a55eab` | 未锁频、跨会话平均；T=4096 两次差约 30%（204 110 热态 / 276 372 冷态），0.925 是热/冷两次 linear 的平均 ÷ 冷态 SDPA（(204110+276372)/2 ÷ 259697 = 0.79/1.06 的均值） | 结论收回，仅作图/基准归档 |
| **v4** | **锁 SM 2550 / mem 8001，3 轮全量、同会话配对，`2a55eab`** | 无（遥测缺失与 explicit 4096 异常已披露） | **唯一标准** |

## 5. 结论

- 主要结论：在本课程实验的规模下（`d_model=64`、$d_k=16$、8GB 显卡），**线性注意力的训练吞吐优势只在长序列出现**：相对 lab8 口径的 explicit softmax，T=512 就已反超（1.42×）并在 2048 达到 3.50×；相对现代 SDPA，T ≤ 2048 稳定落后（0.647–0.938），**T=4096 首次稳定反超（三轮 1.087/1.096/1.095，中位 1.095；插值交叉约 T≈2.7–2.9k）**，T=8192 为 1.351×、T=16384 为 1.868×。核级基准（211 词表隔离，v3 归档）把交叉点夹在 2048–4096 之间，与端到端方向一致。
- 复杂度—质量权衡分析：线性注意力把注意力从 $O(T^2 d)$ 降到 $O(T d^2)$。端到端交叉点偏后，是因为输出的 $d_{model}\times V$ 投影（$V=11\,473$）主导耗时，注意力核的占比随 T 增大才变得可观；SDPA 又已是访存友好的分块实现，抵消了 $O(T^2)$ 的一部分代价。质量上三种变体的最佳验证 loss 差异 ≤0.06（T ≥ 1024 相对 ≤0.6%），没有观察到一致的质量损失。推理侧与论文主张一致：线性注意力的状态大小与 T 无关（34 816 B，T=4096 时比 KV cache 小 244.65×），缓存相对全量重算稳定带来 1.2–4.5× 加速；但在极小模型下解码受 kernel launch 限制，linear cached 的绝对速度仍低于 softmax cached。
- 局限与后续工作：
  - 每个 T 只使用训练 token 流的**前缀**（`pack_blocks` 取流前缀）：T=128 仅 16 384 token，T=16384 为 262 144 token；同 T 下三组同块，配对比较成立，但**跨 T 的 loss 不可直接比较**，短 T 更易过拟合。后续可在全流上等距抽块。
  - 长序列的块数减少（64/32/16）是为了满足 `repeats == 1`，因此 T ≥ 4096 每 epoch 的样本数更少；吞吐与显存不受影响，但 loss 的可比性下降。
  - 虽然 v4 锁定了 SM/mem 时钟并跑了 3 轮，但**运行期间没有 GPU 遥测**，不能逐秒证明 2550 MHz；锁定由跑前查询、绝对吞吐与轮间重复性间接支持。若在共享 GPU 上重跑，应先确认没有其他任务并重新锁频。
  - **explicit T=4096 在锁频下异常**（11.2k vs 解锁诊断 38.6k tok/s，三轮平坦），已从所有结论与图中剔除；explicit 在 T ≥ 8192 因显存原因未测。explicit 的 2048 之后曲线是 $O(T^2)$ 预测，不是实测。
  - SDPA 的 memory-efficient 反向在 CUDA 上非确定性（PyTorch 告警），同 seed 复跑 `best_val_loss` 最大相对差 0.11%；**逐位可复现只对 linear / explicit 组成立**（linear 三轮两个会话逐位相同）。`metrics.json` 的 `deterministic: true` 只是配置标记（`warn_only=True`），不能当作可复现证据。
  - baseline 只覆盖 SDPA 与 lab8 式 explicit，未与 FlashAttention-2、Triton 定制 kernel 或 torch.compile 比较；若对 baseline 进一步优化，线性注意力的交叉点会继续右移。
  - 只测了一种特征映射（ELU+1）、一个语料、一个模型规模；$T=16384$ 已接近语料容量上限（16 块），再长需要更大语料。
  - 缓存推理只测生成长度 64、batch ∈ {1, 4, 8}；未测更长生成、并发请求与首 token 延迟的分布；解码吞吐单次测量噪声大（中位 9.4%、最大 81%）。
  - 核级基准与推理基准来自 v3 (`benchmark_v3.csv`)，v4 未重跑；它们与 v4 端到端结果不混比。

## 6. 参考资料

- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020. <https://arxiv.org/abs/2006.16236>（[PMLR 页面](https://proceedings.mlr.press/v119/katharopoulos20a.html)）
- Karpathy, *char-rnn*：Tiny Shakespeare 语料来源（MIT 仓库，文本公有领域）。 <https://github.com/karpathy/char-rnn>
- 大模型技术基础课程实验 lab8：本项目 baseline softmax 注意力、分词器与对齐验证的参考。 <https://selearning.nju.edu.cn/mod/assign/view.php?id=5982>
