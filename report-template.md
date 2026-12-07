# Linear Attention 组件复现 —— 实验报告

> 说明：以下数值均来自 2026-12-07 在 RTX 4060 上的正式运行（提交 `c3e69a3`，干净工作区）：三方基线（linear / softmax-SDPA / softmax-explicit）× T=128…4096 共 18 组，另在 T=8192/16384 补测 linear 与 SDPA（各复跑一次）。原始数据见 `docs/results/summary.csv`（逐组，16 行）、`docs/results/summary_multiseed.csv`（上一轮 3-seed 归档）、`outputs/benchmark_v3.csv`（核与推理基准）；每组 `metrics.json` / `history.json` 在实验机的 `outputs/formal_v3_*` 目录。`fcff8ae`、`df6fbe3` 及更早的结果已作废。未做过的实验不填写。

## 1. 背景

- 研究问题：把标准 softmax 自注意力的平方级计算与显存开销，换成 Katharopoulos 等人提出的线性注意力后，在**相同模型、数据、超参数与随机种子**下，训练损失、训练吞吐和峰值显存随序列长度如何变化；在课程实验的规模（`d_model=64`、8GB 显卡）下，线性注意力在什么长度才真正占优；推理侧的状态缓存是否具有论文主张的常数大小。
- 主线论文：Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020.
- 复现目标与意义：课程大作业要求复现论文提出的 Transformer 组件。本项目不复现论文的全部实验，而是交付一个可运行、可测试、可对照、可复现的线性注意力组件：核有独立的数值单测，baseline 先与课程实验 lab8 对齐再换用优化后端，对照实验只改变注意力类型和序列长度。意义在于用可复现的实验客观检验"线性复杂度是否带来实际收益"，包括负面结果。

## 2. 方法

- 标准 softmax 注意力（baseline，两种后端）：$\mathrm{softmax}(QK^\top/\sqrt{d_k})V$，实现位于 `src/models.py` 的 `scaled_dot_product_attention` / `SoftmaxAttention`。掩码语义与 lab8 一致（布尔掩码 True 可见，被完全掩码的 query 输出严格为零），实现先与 lab8 在相同权重下核对（eval 模式输出误差为 0）。正式实验同时跑两种后端：**SDPA**（`efficient_attention`，不显式构造 $T\times T$ 矩阵，代表现代优化实现）与 **explicit**（lab8 同款的显式矩阵实现，代表论文口径的 $O(T^2)$ 物化注意力）。
- 线性注意力：$\phi(x)=\mathrm{ELU}(x)+1$，非因果形式为 $y_i=\phi(q_i)^\top\sum_j\phi(k_j)v_j^\top / \phi(q_i)^\top\sum_j\phi(k_j)$；因果形式把求和限制在 $j\le i$，实现为分块前缀累积和（默认块大小 32），分母用 `clamp_min(eps=1e-6)` 稳定化。实现位于 `src/attention.py`，输出与梯度对照显式构造 $\phi(q_i)^\top\phi(k_j)$ 的稠密参考实现做单测。另提供 `LinearAttentionState` + `linear_attention_step` 的递推接口，供缓存推理使用。
- 模型与数据：三种变体共用同一个 `TinyGPT` 骨架（`src/models.py`）：学习式 token embedding + 加性学习式绝对位置 embedding、2 层 pre-norm Transformer 块（`d_model=64`、`num_heads=4`、`d_ff=128`）、与 token embedding 绑定的输出头；注意力层为联合 QKV 投影 + 无 bias 输出投影。`dropout=0.1` 只施加在共同层（残差处与 FFN 内部），三种变体都不做注意力权重 dropout（lab8 的 softmax 有权重 dropout，这是与 lab8 的结构性偏离）。线性核不做 $1/\sqrt{d}$ 缩放。
- 语料：Tiny Shakespeare（`data/formal_corpus.txt`），来源 <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>，40 000 行（非空 32 777 行）、1 155 390 字节，下载后仅去除 2 行行尾空格；仓库 MIT、文本公有领域，下载日期 2026-12-07。word-level 分词（与 lab8 同一正则与小写化），词表 11 473 个 token。
- 对照设置：设备 RTX 4060 Laptop（8GB）；随机种子 42（同一 T 下三组基线共用同一 seed；8192/16384 各复跑一次评估热漂移）；超参数沿用 lab8 默认值（`d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`），AdamW + 梯度裁剪 1.0，CUDA 上 BF16 autocast + fused AdamW。长序列的 batch 按 `min(16, 16384 // T)` 自适应（所以每一步的 token 数恒定 16 384），三组在同一 T 下用同一个 batch。
- 数据划分与块数：**句子级划分先于 repeat**。用 `torch.Generator().manual_seed(seed)` 生成随机排列，按 80/20 划为 26 222 句训练 / 6 555 句验证；每句编码为 `<bos> … <eos>`，两个划分各自切成定长 T 的块，块内无 padding。正式运行强制 `repeats == 1`；语料不足时**只减少块数、不重复文本**：T ≤ 2048 用 128/16 块，T=4096 用 64/16，T=8192 用 32/8，T=16384 用 16/4（训练流 262 327 token 的容量上限）。同一 T 下三组使用完全相同的数据块。
- 缓存推理：`generate(..., use_cache=True)` 默认启用。线性注意力维护每层每头的 $S_i\in\mathbb{R}^{d\times d_v}$ 与 $z_i\in\mathbb{R}^{d}$ 递推状态（每步 $O(1)$ 状态更新），softmax 使用标准 KV cache；`use_cache=False` 走全前缀重算，作为一致性对照。

## 3. 实验

- 实验环境：NVIDIA GeForce RTX 4060 Laptop GPU（8GB），驱动 621.47；Python 3.11.18；PyTorch `2.14.1+cu130`，CUDA 13.0；依赖由 `uv sync --frozen --extra cu130` 安装。正式实验在提交 `c3e69a3` 的干净工作区（`git_dirty=false`）上运行。
- 评价指标：
  - loss：逐 epoch 的训练 / 验证交叉熵（只对有效 token 求均值），报告最终训练 loss 与最佳验证 loss。
  - 训练吞吐 tokens/s：训练步（前向 + 反向 + 优化器步）处理的输入 token 数除以耗时，CUDA 计时前后同步；报告去掉第 1 个 epoch（含 CUDA 内核预热）的稳态值。
  - 峰值显存：`torch.cuda.max_memory_allocated()`，每组运行前重置。
  - 缓存与解码：每请求的注意力缓存字节数（确定性量）、解码 tokens/s 与首 token 延迟（单次测量，仅取量级）。
  - 比值口径：**同一 T 下的比值一律用同一目录、相邻运行的两组数字相除**，不跨会话混算。
- 实验分组与设置：
  - 三方基线（T=128, 256, 512, 1024, 2048, 4096）：`softmax SDPA`、`softmax explicit`、`linear`，每组 20 epoch。
  - 长序列（T=8192, 16384）：只做 `linear` 与 `softmax SDPA`（explicit 物化 $T\times T$ 会溢出，见 4.5），各复跑一次评估热漂移。
  - 正式实验未使用 `--smoke` / `--max-batches`。运行命令：

  ```bash
  # 三方基线
  uv run --frozen --extra cu130 python experiment.py --output-dir outputs/formal_v3_sdpa \
    --seed 42 --corpus data/formal_corpus.txt --lengths 128 256 512 1024 2048 4096 \
    --epochs 20 --batch-size 16 --softmax-backend sdpa
  uv run --frozen --extra cu130 python experiment.py --output-dir outputs/formal_v3_explicit \
    --seed 42 --corpus data/formal_corpus.txt --lengths 128 256 512 1024 2048 4096 \
    --epochs 20 --batch-size 16 --softmax-backend explicit
  # 长序列（主结果 + 复跑）
  uv run --frozen --extra cu130 python experiment.py --output-dir outputs/formal_v3_sdpa \
    --seed 42 --corpus data/formal_corpus.txt --lengths 8192 16384 --epochs 20 --batch-size 16 --softmax-backend sdpa
  uv run --frozen --extra cu130 python experiment.py --output-dir outputs/formal_v3_long_r2 \
    --seed 42 --corpus data/formal_corpus.txt --lengths 8192 16384 --epochs 20 --batch-size 16 --softmax-backend sdpa
  # 核与推理基准 + 三方图
  uv run --frozen --extra cu130 python benchmark.py --device cuda --lengths 1024 2048 4096 \
    --decode-batches 1 4 8 --new-tokens 64 --batch-size 8 --output outputs/benchmark_v3.csv
  uv run --frozen --extra cu130 python experiment.py --three-way-dirs outputs/formal_v3_sdpa outputs/formal_v3_explicit \
    --three-way-figure docs/results/three_way_throughput.png
  uv run --frozen --extra cu130 python experiment.py --inference-csv outputs/benchmark_v3.csv \
    --inference-plot-dir docs/results --cache-batch 4
  ```

- 测试：`uv run --frozen --extra cu130 pytest -q` → 146 passed，其中 10 项 CUDA 测试在 GPU 上真实执行；`pytest -q -m cuda -rs` → 10 passed。cached 与 full 生成逐 token 一致由 `tests/test_models.py` 的 `torch.equal` 断言覆盖；`repeats == 1` 与块数自适应由 `tests/test_experiment.py` 覆盖（含「小语料 + T=4096 必须报错」的反例）。

## 4. 结果

### 4.1 端到端训练吞吐（tokens/s，稳态；seed=42）

| T | batch（块数 tr/val） | softmax SDPA | softmax explicit | linear | linear/SDPA | linear/explicit |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16（128/16） | 228 068 | 209 785 | 140 481 / 145 351 | 0.63 | 0.67 |
| 256 | 16（128/16） | 286 787 | 248 206 | 200 659 / 210 588 | 0.72 | 0.81 |
| 512 | 16（128/16） | 312 487 | 184 907 | 252 411 / 254 736 | 0.81 | 1.37 |
| 1024 | 16（128/16） | 316 108 | 128 936 | 273 709 / 274 685 | 0.87 | 2.12 |
| 2048 | 8（128/16） | 293 630 | 81 791 | 274 000 / 280 643 | 0.94 | 3.43 |
| 4096 | 4（64/16） | 259 697 | 29 280 | 204 110 / 276 372 | 0.79–1.06（均值 0.93） | 6.97 |
| 8192 | 2（32/8） | 230 262 / 230 178 | 未测 | 307 536 / 308 200 | 1.34 | — |
| 16384 | 1（16/4） | 167 640 / 162 763 | 未测 | 306 189 / 282 375 | 1.78 | — |

（单位 tokens/s。linear 每行有两次独立运行：`formal_v3_sdpa` 与 `formal_v3_explicit` 各一次（T ≥ 8192 为 `formal_v3_long_r2`），数值轨迹逐位相同、差异只来自 GPU 热状态；**比值一律按两次运行的均值计算**，三方图同样取均值 + min–max 误差棒。T=4096 的两次分别为 204 110（紧跟 182 s、6.1 GiB 的 explicit 之后，降频态）与 276 372（冷态），所以该格写成区间；其余各档跨会话偏离 <5%。）

复跑一致性：T=8192 两次比值 1.3356 / 1.3390（差 0.25%），T=16384 两次 1.8265 / 1.7349（差 5.0%），四个比值全部 ≥1.33；**只有 8192/16384 两档的比值在两次运行中都 >1.3，这是「稳定反超」的依据**，4096 的两次分散在 1 的两侧（0.79 / 1.06）。

### 4.2 质量（最佳验证 loss，seed=42）

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 4.5557 | 4.5540 | 4.5431 |
| 2048 | 4.5460 | 4.5453 | 4.5258 |
| 4096 | 4.5944 | 4.5951 | 4.5994 |
| 8192 | 4.6851 | — | 4.7034 |
| 16384 | 4.8474 | — | 4.8339 |

三组差异 ≤0.02（≈0.4%），没有观察到线性注意力的质量损失或收益。T ≥ 4096 后 loss 回升，源于每个 epoch 的块数降到 64/32/16（样本更少），不影响同 T 的配对比较。

### 4.3 峰值显存（MiB）

| T | softmax SDPA | softmax explicit | linear |
| --- | --- | --- | --- |
| 1024 | 2 249.3 | 3 016.9 | 2 341.2 |
| 2048 | 2 251.1 | 3 793.8 | 2 343.0 |
| 4096 | 2 253.1 | **6 102.4** | 2 345.0 |
| 8192 | 2 256.2 | — | 2 348.7 |
| 16384 | 2 264.8 | — | 2 356.7 |

T ≥ 1024 后 SDPA 与 linear 的峰值都与 T 基本无关（11 473 维输出投影与优化器状态主导，batch 随 T 自适应使每步 token 数恒定 16 384），linear 稳定比 SDPA 高 3.6%–4.2%；explicit 随 T 平方增长，T=4096 时已是 linear 的 2.6 倍。

### 4.4 训练核基准（合成 token，词表 211，batch=8，BF16；两次基准 × chunk 16/32/64）

| T | linear/SDPA（6 次测量） | 判定 |
| --- | --- | --- |
| 1024 | 0.45–0.56 | 全部 <1 |
| 2048 | 0.66–0.92 | 全部 <1 |
| 4096 | **1.27–1.54** | **6/6 全部 >1** |

核级交叉点被两次独立基准、三种 chunk 一致夹在 2048 与 4096 之间；端到端因输出投影占主导，交叉被压缩到 4096–8192 之间，直到 8192/16384 才稳定拉开（1.34/1.83）。两者方向一致，间隔可解释：核级是 211 词表、batch=8（32 768 token/步），端到端是 11 473 词表、batch 自适应（16 384 token/步），属方向性证据、非同条件对照。

### 4.5 为什么 T ≥ 8192 不测 explicit

explicit 显式物化 $T\times T$ 分数矩阵。实测（同一硬件、同一模型）：T=8192、batch=2 峰值 **11 592.9 MiB**（溢出到系统内存，8.84 s/步，约为正常步时的 20 倍）；T=16384、batch=1 **直接 OOM**（申请 4 GiB 失败）。降到 batch=1 在 8192 虽可跑（5 810.5 MiB），但会破坏「同一 T 下三组同 batch」的控制变量，故不测。三方图中 explicit 在 4096 之后按 $O(T^2)$ 外推（29 279.8 ÷ 4 = 7 320 @8192、÷16 = 1 830 @16384），以虚线空心标记呈现，仅作趋势示意，不参与任何结论数值。

### 4.6 缓存与解码（`benchmark_v3.csv`，生成长度 64，贪心解码）

注意力缓存字节（确定性量，两次基准逐位相同，batch=4）：

| T | linear | softmax | 比值 |
| --- | --- | --- | --- |
| 1024 | 34 816 | 2 226 176 | 63.94× |
| 2048 | 34 816 | 4 323 328 | 124.18× |
| 4096 | 34 816 | 8 517 632 | **244.65×** |

linear 的状态缓存与 T 完全无关（只随 batch 线性增长，8 704 B/请求），softmax 的 KV cache 为 `2048×(T+63)` 字节、随 T 线性增长；T=4096 时相差 244.65 倍（batch=8 同为 244.65×）。见 `docs/results/inference_cache.png`。

解码吞吐（tokens/s，单次测量，batch=4）：

| T | linear cached | linear full | softmax cached | softmax full |
| --- | --- | --- | --- | --- |
| 1024 | 1 437 | 964 | 2 144 | 2 202 |
| 2048 | 1 227 | 963 | 1 625 | 865 |
| 4096 | 1 263 | 749 | 1 599 | 236 |

见 `docs/results/inference_decode.png`。三点如实说明：(1) **linear cached 没有超过 softmax cached**（0.67–0.79×），因为模型极小（`d_model=64`、2 层），linear 每步是多层小 kernel 的逐层状态更新，而 q_len=1 的 softmax 走融合 SDPA，解码完全 launch-bound；(2) linear 的缓存收益应表述为**相对全量前缀重算**，cached/full 在 T≥1024 稳定为 1.2–4.5×，T=4096、batch=4 时 linear cached（1 263）是 softmax full（236）的 5.35 倍，batch=8 为 7.63 倍；(3) 解码吞吐 run-to-run 偏差大（36 个生成点，中位 9.4%、最大 81%），只有缓存字节确定；T=1024、batch=4 的 softmax cached（2 144）甚至略慢于 full（2 202），「缓存必然更快」在短序列不成立。

### 4.7 样例输出（seed=42，贪心解码 16 token，遇 `<eos>` 停止）

| T | prompt | softmax（SDPA） | linear |
| --- | --- | --- | --- |
| 1024 | deep learning | `deep learning ' s son,` | `deep learning is is is is.` |
| 1024 | the transformer | `the of york:` | `the of york:` |
| 16384 | deep learning | `deep learning,` | `deep learning and will be.` |
| 16384 | the transformer | `the the world of of york:` | `the the way the other men - - - - - - - - - - -` |
| 16384 | attention | `attention -` | `attention strength` |

输出仍带明显重复与破折号串，说明 20 epoch × 16–128 步远不足以训练可用语言模型；样例只作训练收敛的旁证，不构成质量评测。

## 5. 结论

- 主要结论：在本课程实验的规模下（`d_model=64`、$d_k=16$、8GB 显卡），**线性注意力的训练吞吐优势只在长序列出现**：相对 lab8 口径的 explicit softmax，T=512 就已反超（1.37×）并在 4096 达到 6.97×；相对现代 SDPA，T ≤ 2048 稳定落后（0.63–0.94），**T=4096 两次跨过 1（0.79 / 1.06，均值 0.93），不构成稳定反超**，**T=8192 首次稳定反超（1.34，两次 1.336/1.339）**、T=16384 拉大到 **1.78（1.73/1.83）**，即端到端交叉点落在 **4096–8192 之间**，之前用单次冷态值宣称的「4096 首次越线」收回。核级基准（211 词表隔离）把交叉点夹在 2048–4096 之间，与端到端方向一致。
- 复杂度—质量权衡分析：线性注意力把注意力从 $O(T^2 d)$ 降到 $O(T d^2)$。端到端交叉点偏后，是因为输出的 $d_{model}\times V$ 投影（$V=11\,473$）主导耗时，注意力核的占比随 T 增大才变得可观；SDPA 又已是访存友好的分块实现，抵消了 $O(T^2)$ 的一部分代价。质量上三种变体的最佳验证 loss 差异 ≤0.4%，没有观察到质量损失。推理侧与论文主张一致：线性注意力的状态大小与 T 无关（34 816 B，T=4096 时比 KV cache 小 244.65×），缓存相对全量重算稳定带来 1.2–4.5× 加速；但在极小模型下解码受 kernel launch 限制，linear cached 的绝对速度仍低于 softmax cached。
- 局限与后续工作：
  - 每个 T 只使用训练 token 流的**前缀**（`pack_blocks` 取流前缀）：T=128 仅 16 384 token，T=16384 为 262 144 token；同 T 下三组同块，配对比较成立，但**跨 T 的 loss 不可直接比较**，短 T 更易过拟合。后续可在全流上等距抽块。
  - 长序列的块数减少（64/32/16）是为了满足 `repeats == 1`，因此 T ≥ 4096 每 epoch 的样本数更少；吞吐与显存不受影响，但 loss 的可比性下降。
  - 端到端吞吐受 GPU 热状态影响：T=4096 的 linear 两次测量相差 26%（比值 0.79–1.06，均值 0.93），因此单次结果的「首次越线」只能算趋势、不构成稳定反超；8192 的两次复跑差 0.25%，是更可信的锚点。未做更严格的多次交错测量与固定时钟。
  - SDPA 的 memory-efficient 反向在 CUDA 上非确定性（PyTorch 告警），同 seed 复跑 `best_val_loss` 相差 2.8e-3/4.3e-3；**逐位可复现只对 linear 组成立**（三次运行轨迹相同）。`metrics.json` 的 `deterministic: true` 只是配置标记（`warn_only=True`），不能当作可复现证据。
  - baseline 只覆盖 SDPA 与 lab8 式 explicit，未与 FlashAttention-2、Triton 定制 kernel 或 torch.compile 比较；若对 baseline 进一步优化，线性注意力的交叉点会继续右移。
  - 只测了一种特征映射（ELU+1）、一个语料、一个模型规模；$T=16384$ 已接近语料容量上限（16 块），再长需要更大语料。
  - 缓存推理只测生成长度 64、batch ∈ {1, 4, 8}；未测更长生成、并发请求与首 token 延迟的分布；解码吞吐单次测量噪声大（中位 9.4%、最大 81%）。
  - explicit 的 $O(T^2)$ 外推只是趋势示意（$1/T^2$ 缩放），未经实测；若硬件显存更大，应实测而非外推。

## 6. 参考资料

- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020. <https://arxiv.org/abs/2006.16236>（[PMLR 页面](https://proceedings.mlr.press/v119/katharopoulos20a.html)）
- Karpathy, *char-rnn*：Tiny Shakespeare 语料来源（MIT 仓库，文本公有领域）。 <https://github.com/karpathy/char-rnn>
- 大模型技术基础课程实验 lab8：本项目 baseline softmax 注意力、分词器与对齐验证的参考。 <https://selearning.nju.edu.cn/mod/assign/view.php?id=5982>
