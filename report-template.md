# Linear Attention 组件复现 —— 实验报告

> 说明：以下数值均来自 2026-12-07 在 RTX 4060 上的正式运行（提交 `df6fbe3`，干净工作区），共 3 个随机种子 × 8 组 = 24 组；原始数据见 `docs/results/summary_multiseed.csv`（均值±标准差）与 `docs/results/summary.csv`（seed=42 逐组），各组 `metrics.json` / `history.json` 在实验机的 `outputs/formal_v2_s{42,43,44}/` 目录。`fcff8ae` 及更早基于 40 句小语料的结果已作废。未做过的实验不填写。

## 1. 背景

- 研究问题：把标准 softmax 自注意力的平方级计算与显存开销，换成 Katharopoulos 等人提出的线性注意力后，在**相同模型、数据、超参数与随机种子**下，训练损失、训练吞吐和峰值显存随序列长度如何变化；在课程实验的规模（`d_model=64`、8GB 显卡）下，线性注意力是否真的占优。
- 主线论文：Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020.
- 复现目标与意义：课程大作业要求复现论文提出的 Transformer 组件。本项目不复现论文的全部实验，而是交付一个可运行、可测试、可对照、可复现的线性注意力组件：核有独立的数值单测，baseline 先与课程实验 lab8 对齐再换用优化后端，对照实验只改变注意力类型和序列长度。意义在于用可复现的实验客观检验"线性复杂度是否带来实际收益"，包括负面结果。

## 2. 方法

- 标准 softmax 注意力（baseline）：$\mathrm{softmax}(QK^\top/\sqrt{d_k})V$，实现位于 `src/models.py` 的 `scaled_dot_product_attention` / `SoftmaxAttention`。掩码语义与 lab8 一致（布尔掩码 True 可见，被完全掩码的 query 输出严格为零），实现先与 lab8 在相同权重下核对（eval 模式输出误差为 0）。正式实验使用 **SDPA 后端**（`efficient_attention`，不显式构造 $T\times T$ 矩阵），可用 `--softmax-backend explicit` 切回 lab8 的显式实现。
- 线性注意力：$\phi(x)=\mathrm{ELU}(x)+1$，非因果形式为 $y_i=\phi(q_i)^\top\sum_j\phi(k_j)v_j^\top / \phi(q_i)^\top\sum_j\phi(k_j)$；因果形式把求和限制在 $j\le i$，实现为分块前缀累积和（默认块大小 32），分母用 `clamp_min(eps=1e-6)` 稳定化。实现位于 `src/attention.py`，输出与梯度对照显式构造 $\phi(q_i)^\top\phi(k_j)$ 的稠密参考实现做单测。另提供 `LinearAttentionState` + `linear_attention_step` 的递推接口，供缓存推理使用。
- 模型与数据：两种注意力共用同一个 `TinyGPT` 骨架（`src/models.py`）：学习式 token embedding + 加性学习式绝对位置 embedding、2 层 pre-norm Transformer 块（`d_model=64`、`num_heads=4`、`d_ff=128`）、与 token embedding 绑定的输出头；注意力层为联合 QKV 投影 + 无 bias 输出投影。`dropout=0.1` 只施加在共同层（残差处与 FFN 内部），两种模型都不做注意力权重 dropout（lab8 的 softmax 有权重 dropout，这是与 lab8 的结构性偏离）。线性核不做 $1/\sqrt{d}$ 缩放。
- 语料：Tiny Shakespeare（`data/formal_corpus.txt`），来源 <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>，40 000 行（非空 32 777 行）、1 155 390 字节，下载后仅去除 2 行行尾空格；仓库 MIT、文本公有领域，下载日期 2026-12-07。word-level 分词（与 lab8 同一正则与小写化），词表 11 473 个 token。
- 对照设置：设备 RTX 4060 Laptop（8GB）；随机种子 42 / 43 / 44，每个 seed 跑一次全矩阵；超参数沿用 lab8 默认值（`d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`），AdamW + 梯度裁剪 1.0，CUDA 上 BF16 autocast + fused AdamW。
- 数据划分：**句子级划分先于 repeat**。用 `torch.Generator().manual_seed(seed)` 生成随机排列，按 80/20 划为 26 222 句训练 / 6 555 句验证；每句编码为 `<bos> … <eos>`，两个划分各自切成定长 T 的块（训练 128 块，验证 16 块），块内无 padding。正式运行强制 `repeats == 1`（语料不足直接报错），因此验证块中不含为凑块数而重复的文本。同一 T 下两种注意力使用完全相同的数据块。
- 缓存推理：`generate(..., use_cache=True)` 默认启用。线性注意力维护每层每头的 $S_i\in\mathbb{R}^{d\times d_v}$ 与 $z_i\in\mathbb{R}^{d}$ 递推状态（每步 $O(1)$ 状态更新），softmax 使用标准 KV cache；`use_cache=False` 走全前缀重算，作为一致性对照。

## 3. 实验

- 实验环境：NVIDIA GeForce RTX 4060 Laptop GPU（8GB），驱动 621.47；Python 3.11.18；PyTorch `2.14.1+cu130`，CUDA 13.0；依赖由 `uv sync --frozen --extra cu130` 安装。正式实验在提交 `df6fbe3` 的干净工作区（`git_dirty=false`）上运行。
- 评价指标：
  - loss：逐 epoch 的训练 / 验证交叉熵（只对有效 token 求均值），报告最终训练 loss 与最佳验证 loss。
  - 训练吞吐 tokens/s：训练步（前向 + 反向 + 优化器步）处理的输入 token 数除以耗时，CUDA 计时前后同步；报告去掉第 1 个 epoch（含 CUDA 内核预热）的稳态值。
  - 峰值显存：`torch.cuda.max_memory_allocated()`，每组运行前重置。
  - 报告中的数值统一为 **3 个 seed 的均值 ± 样本标准差**（`summary_multiseed.csv`）。
- 实验分组与设置：两组（softmax baseline / linear attention），每组固定同一 seed 与超参数，仅替换注意力模块；序列长度扫描点 `T ∈ {128, 256, 512, 1024}`，每个 seed 8 组、每组 20 epoch × 8 步 = 160 步；正式实验未使用 `--smoke` / `--max-batches`。运行命令：

  ```bash
  for s in 42 43 44; do
    uv run --frozen --extra cu130 python experiment.py \
      --output-dir outputs/formal_v2_s$s --seed $s --corpus data/formal_corpus.txt \
      --lengths 128 256 512 1024 --epochs 20 --batch-size 16
  done
  uv run --frozen --extra cu130 python experiment.py \
    --multiseed-dirs outputs/formal_v2_s42 outputs/formal_v2_s43 outputs/formal_v2_s44 \
    --multiseed-csv docs/results/summary_multiseed.csv
  uv run --frozen --extra cu130 python benchmark.py --device cuda --output outputs/benchmark.csv
  ```

- 测试：`uv run --frozen --extra cu130 pytest -q` → 138 passed，其中 10 项 CUDA 测试在 GPU 上真实执行；`pytest -q -m cuda -rs` → 10 passed。cached 与 full 生成逐 token 一致由 `tests/test_models.py` 的 `torch.equal` 断言覆盖。

## 4. 结果

### 4.1 训练对照（24 组，均值 ± 样本标准差）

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

峰值显存与 seed 无关，三个 seed 完全相同，故标准差为 0。

### 4.2 训练核与缓存推理基准（合成 token，词表 211，batch=16，BF16）

正式实验的耗时与显存由 11 473 维输出投影主导，注意力核的差异被掩盖；基准用 211 词表的合成 token 隔离核本身的开销（10 步取中位数，`benchmark.py`）：

| T | 实现 | 训练 tokens/s | 峰值 MiB | 前向 ms | 反向 ms |
| --- | --- | --- | --- | --- | --- |
| 128 | softmax SDPA | 260 830 | 31.9 | 3.6 | 5.1 |
| 128 | linear chunked (32) | 114 675 | 44.8 | 7.2 | 8.9 |
| 512 | softmax SDPA | 1 757 125 | 75.7 | 1.6 | 2.9 |
| 512 | linear chunked (32) | 860 596 | 130.1 | 3.3 | 6.4 |
| 1024 | softmax SDPA | 2 252 028 | 129.9 | 2.2 | 5.2 |
| 1024 | linear chunked (32) | 1 211 245 | 238.1 | 4.7 | 9.1 |

缓存推理（`generate`，生成长度 64）：

| T | batch | 注意力 | 首 token 延迟 ms（cached / full） | 解码 tokens/s（cached / full） | 注意力缓存字节 |
| --- | --- | --- | --- | --- | --- |
| 128 | 4 | linear | 5.7 / 2.6 | 1 213 / 832 | 34 816 |
| 128 | 4 | softmax | 2.9 / 2.4 | 1 775 / 1 565 | 391 168 |
| 1024 | 4 | linear | 2.6 / 2.3 | 1 905 / 1 561 | 34 816 |
| 1024 | 4 | softmax | 1.4 / 1.6 | 3 244 / 3 054 | 2 226 176 |

### 4.3 样例输出

用正式实验 seed=42、T=1024 的权重贪心解码（`outputs/formal_v2_s42/<attention>_T1024/samples.txt`，最多 16 个新 token，遇 `<eos>` 停止）：

| prompt | softmax | linear |
| --- | --- | --- |
| deep learning | `deep learning ' s son,` | `deep learning is is is is.` |
| the transformer | `the of york:` | `the of york:` |
| attention | `attention the king richard iii:` | `attention`（第一个新 token 即 `<eos>`，样例中只回显 prompt） |

两组都只学到局部 n-gram 与人物名等表面结构，说明 20 epoch × 8 步远不足以训练出可用的语言模型；这些样例只能作为训练确实收敛的旁证，不构成质量评测。

### 4.4 关键观察

1. **吞吐**：四个长度上 softmax（SDPA）都比 linear 快——T=128 快 1.58 倍、256 快 1.69 倍、512 快 1.24 倍、1024 快 1.14 倍。差距随 T 缩小但**没有出现反转**；隔离核的基准里也是同样方向（T=1024 时 2.25M vs 1.21M tokens/s）。
2. **显存**：linear 的峰值显存比 softmax 高约 3.6%–4.2%，与旧小语料时期"linear 长序列省显存"的结论相反。原因是 SDPA 后端不显式构造 $T\times T$ 矩阵，而 11 473 维输出投影（logits 及梯度）成为峰值显存主项（T=1024 时两组都在 2.2–2.3 GiB）。
3. **质量**：最佳验证 loss 两组几乎相同（差值 0.001–0.030，小于 seed 间标准差 0.017–0.058），linear 略低；最终训练 loss 也是 linear 略低。既没有观察到线性注意力的质量损失，也没有观察到收益。
4. **缓存推理**：缓存相对全前缀重算带来 1.06×（softmax）到 1.22×（linear）的解码加速；线性注意力的缓存大小与序列长度无关（34 KiB），T=1024、batch=4 时比 softmax 的 KV cache（2.2 MiB）小约 64 倍。但**绝对解码速度 softmax 仍然更快**（3 244 vs 1 905 tokens/s）；缓存的第一 token 延迟在部分配置下反而略高（linear T=128、batch=4 时 5.7 vs 2.6 ms），与状态初始化/投影开销有关。
5. **过拟合**：T=128 时验证 loss 从最佳 4.989 回升到 5.15，因为每个 epoch 只处理 16 384 个 token、反复看同一批块；T=1024 时最佳与最终几乎相同。

## 5. 结论

- 主要结论：在本课程实验的规模下（`d_model=64`、4 头、2 层、8GB 显卡、$T\le 1024$），线性注意力**没有**带来训练吞吐或显存上的优势：SDPA baseline 在四个长度上都更快，线性注意力的峰值显存略高。质量上两者持平（最佳验证 loss 差异小于 seed 噪声）。线性注意力的可验证优势出现在**推理缓存**：状态大小与序列长度无关，T=1024 时比 KV cache 小约 64 倍，缓存带来 1.22× 的解码加速。
- 复杂度—质量权衡分析：线性注意力把注意力部分从 $O(T^2 d)$ 降到 $O(T d^2)$，但本实验 $d_k=16$ 很小、$T\le 1024$，且 SDPA 已把 softmax 的注意力计算做成访存友好的分块实现；同时模型总开销被 $d_{model}\times V$ 的输出投影主导（$V=11\,473$），因此注意力核的理论优势无法体现在端到端吞吐与显存上。这与论文的实验规模（更长序列、更大 $d_k$、按序列逐 token 推理）差距明显，属于规模不匹配而非实现错误。推理侧结论与论文主张一致：线性注意力的状态是常数大小，随序列长度增长的优势在长上下文下会继续放大。
- 局限与后续工作：
  - 每个 T 只使用训练 token 流的**前 128×T 个 token**（`pack_blocks` 取流前缀）：T=128 时训练样本仅 16 384 个 token，T=1024 时 131 072 个。同一 T 下两种注意力用完全相同的块，配对比较成立；但**跨 T 的 loss 不可直接比较**，且短 T 更容易过拟合。后续可改为在整个 token 流上等距抽取块。
  - 峰值显存与吞吐被词表规模的输出投影主导，注意力核的差异被掩盖；基准用小词表隔离核，但基准与正式实验的规模不同，不能直接互相换算。
  - baseline 是 SDPA（`efficient_attention`）；未与 FlashAttention-2 或显式 softmax 之外的实现比较，也未做 `--softmax-backend explicit` 的正式对照矩阵。
  - SDPA 的 memory-efficient 反向在 CUDA 上非确定性（PyTorch 运行时警告），同 seed 重跑会有微小数值差异；这也是采用 3 seed 均值±标准差而非单次结果的原因。
  - 只有 3 个 seed、1 种特征映射（ELU+1）、1 个语料、1 个模型规模；未做特征映射变体与更长序列（$T\ge 2048$）的对照。
  - 缓存推理只测到生成长度 64、batch ∈ {1, 4}；未测更长生成、更大 batch 与多请求场景。
  - 生成样例的 prompt 与语料主题相关（"deep learning" 等并非莎士比亚文本），样例质量仅作训练是否收敛的旁证，不构成质量评测。

## 6. 参考资料

- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020. <https://arxiv.org/abs/2006.16236>（[PMLR 页面](https://proceedings.mlr.press/v119/katharopoulos20a.html)）
- Karpathy, *char-rnn*：Tiny Shakespeare 语料来源（MIT 仓库，文本公有领域）。 <https://github.com/karpathy/char-rnn>
- 大模型技术基础课程实验 lab8：本项目 baseline softmax 注意力、分词器与对齐验证的参考。 <https://selearning.nju.edu.cn/mod/assign/view.php?id=5982>
