# Linear Attention 组件复现 —— 实验报告

> 说明：以下数值均来自 2026-12-07 在 RTX 4060 上的正式运行，原始数据见 `docs/results/summary.csv`，各组 `metrics.json` / `history.json` 在实验机的 `outputs/experiment/` 目录。未做过的实验不填写。

## 1. 背景

- 研究问题：把标准 softmax 自注意力的平方级计算与显存开销，换成 Katharopoulos 等人提出的线性注意力后，在**相同模型、数据、超参数与随机种子**下，训练损失、训练吞吐和峰值显存随序列长度如何变化；在课程实验的规模下，线性注意力是否真的占优。
- 主线论文：Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020.
- 复现目标与意义：课程大作业要求复现论文提出的 Transformer 组件。本项目不复现论文的全部实验，而是交付一个可运行、可测试、可对照、可复现的线性注意力组件：核有独立的数值单测，baseline 与课程实验 lab8 对齐，对照实验只改变注意力类型和序列长度。意义在于用小规模、可复现的实验客观检验"线性复杂度是否带来实际收益"，包括负面结果。

## 2. 方法

- 标准 softmax 注意力（baseline）：$\mathrm{softmax}(QK^\top/\sqrt{d_k})V$，实现位于 `src/models.py` 的 `scaled_dot_product_attention` / `SoftmaxAttention`，与 lab8 同款（布尔掩码 True 可见，被完全掩码的 query 输出严格为零）。已与 lab8 在相同权重下核对，eval 模式输出误差为 0。
- 线性注意力：$\phi(x)=\mathrm{ELU}(x)+1$，非因果形式为 $y_i=\phi(q_i)^\top\sum_j\phi(k_j)v_j^\top / \phi(q_i)^\top\sum_j\phi(k_j)$；因果形式把求和限制在 $j\le i$，实现为分块（块大小 64）前缀累积和，分母用 `clamp_min(eps=1e-6)` 稳定化。实现位于 `src/attention.py`，输出与梯度对照显式构造 $\phi(q_i)^\top\phi(k_j)$ 的稠密参考实现做单测。
- 模型与数据：两种注意力共用同一个 `TinyGPT` 骨架（`src/models.py`）：学习式 token embedding + 加性学习式绝对位置 embedding、2 层 pre-norm Transformer 块（`d_model=64`、`num_heads=4`、`d_ff=128`）、与 token embedding 绑定的输出头；注意力层为联合 QKV 投影 + 无 bias 输出投影。`dropout=0.1` 只施加在两种模型共同的层（残差处与 FFN 内部），两种模型都不做注意力权重 dropout（lab8 的 softmax 有权重 dropout，这是与 lab8 的唯一结构偏离）。线性注意力核不做 $1/\sqrt{d}$ 缩放。语料为 lab8 的 `tiny_corpus.txt`（40 句），词表 211 个 token。
- 对照设置：设备为 RTX 4060 Laptop（8GB）；随机种子 42；超参数沿用 lab8 默认值（`d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`），优化器 AdamW + 梯度裁剪 1.0。
- 数据划分：**句子级划分先于 repeat**。用 `torch.Generator().manual_seed(42)` 生成随机排列，按 80/20 划为 32 句训练 / 8 句验证；每句编码为 `<bos> … <eos>`，两个划分各自把句子流重复若干次后切成定长 T 的块（训练 128 块 = 8 个 batch × 16，验证 16 块），块内无 padding。验证句子不会进入训练块。同一 T 下两种注意力使用完全相同的数据块。

## 3. 实验

- 实验环境：NVIDIA GeForce RTX 4060 Laptop GPU（8GB），驱动 621.47；Python 3.11.18；PyTorch `2.14.1+cu130`，CUDA 13.0；依赖由 `uv sync --frozen --extra cu130` 安装。正式实验在提交 `fcff8ae` 的干净工作区上运行，确定性算法已开启。
- 评价指标：
  - loss：逐 epoch 的训练 / 验证交叉熵（只对有效 token 求均值），报告最终训练 loss 与最佳验证 loss。
  - 训练吞吐 tokens/s：训练步（前向 + 反向 + 优化器步）处理的输入 token 数除以耗时，CUDA 计时前后同步；报告去掉第 1 个 epoch（含 CUDA 内核预热）的稳态值。
  - 峰值显存：`torch.cuda.max_memory_allocated()`，每组运行前重置。
- 实验分组与设置：两组（softmax baseline / linear attention），每组固定同一 seed 与超参数，仅替换注意力模块；序列长度扫描点 `T ∈ {128, 256, 512, 1024}`，共 8 组，每组 20 epoch × 8 步 = 160 步。正式实验未使用 `--smoke` / `--max-batches`。运行命令：

  ```bash
  uv run --frozen --extra cu130 python experiment.py --output-dir outputs/experiment --seed 42 --lengths 128 256 512 1024 --epochs 20 --batch-size 16
  ```

- 测试：`uv run --frozen --extra cu130 pytest -q` → 125 passed，其中模块 A 的 6 项 CUDA 测试在 GPU 上真实执行。

## 4. 结果

- 定量结果（完整数据见 `docs/results/summary.csv`）：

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

- 可视化曲线：`docs/results/comparison_curves.png`（按序列长度的最终 loss、吞吐、峰值显存三联图）；`docs/results/loss_curves_T{128,256,512,1024}.png`（各长度下两种注意力的逐 epoch 训练 / 验证 loss）。
- 样例输出（贪心解码，训练 20 epoch 后，T=1024 的两组；完整文件在 `outputs/experiment/<attention>_T1024/samples.txt`）：

  | prompt | softmax | linear |
  | --- | --- | --- |
  | deep learning | deep learning query asks what information a token needs. | deep learning gpt. |
  | the transformer | the transformer processes many tokens in parallel. | the transformer processes many tokens in parallel. |
  | attention | attention lets each token gather information from other tokens. | attention lets each token gather information from other tokens. |

- 关键观察：
  1. **吞吐**：T=128、256、512 时 linear 分别只有 softmax 的 57%、44%、78%；T=1024 时 linear 约为 softmax 的 1.6 倍。交叉点在本实验的取值之间（512 与 1024 之间）。
  2. **显存**：T=128 时 linear 的峰值显存比 softmax 略高（65.6 vs 55.7 MiB）；T ≥ 256 后 linear 更低，T=1024 时为 softmax 的 22%（375 vs 1677 MiB）。
  3. **质量**：两种注意力的最佳验证 loss 几乎相同（差值不超过 0.01），都出现在第 2–3 个 epoch；此后两者都过拟合，训练 loss 降到 0.02–0.15，验证 loss 升到 7–8，验证准确率停在约 0.26。linear 的最终训练 loss 高于 softmax（T=1024 时 0.153 vs 0.065）。
  4. 两组在相同 seed 下的初始参数逐张量相同，第 1 个 epoch 的训练 loss 也几乎相同（例如 T=1024 时 4.7697 vs 4.7743），说明对照只改变了注意力类型。

## 5. 结论

- 主要结论：在本实验的模型规模与 8GB 显卡上，线性注意力的收益集中在长序列的显存上（T=1024 时约为 softmax 的 22%），吞吐只有在 T=1024 时才占优；在 T ≤ 512 时它比 lab8 同款的显式 softmax 更慢，T=128 时显存也略高。两种注意力的验证损失没有可分辨的差异。
- 复杂度—质量权衡分析：线性注意力把注意力的计算量从 $O(T^2 d)$ 降到 $O(T d^2)$，但 $d=16$ 很小，只有在 T 远大于 $d$ 时计算量的节省才能抵消分块累积和特征映射带来的常数开销，这解释了吞吐交叉点出现在 512–1024 之间。显存方面，softmax 需要保存 $O(T^2)$ 的注意力矩阵，线性注意力保存的是 $O(T d^2)$ 的前缀中间量，所以长序列下显存差距明显。质量方面，本实验的语料只有 40 句，模型在 2–3 个 epoch 内就记住训练集，验证 loss 的差异被过拟合淹没，无法据此判断线性注意力的泛化代价；论文中报告的质量差距需要更大的语料才能检验。
- 局限与后续工作：
  - 语料极小（40 句），验证集只有 8 句且靠 repeat 填充，loss 与准确率不能代表泛化能力；需要在更大的数据集上重复质量对照。
  - baseline 是 lab8 同款的显式 softmax（会显式生成 $T\times T$ 注意力矩阵），没有与 FlashAttention / `F.scaled_dot_product_attention` 等优化实现比较；对优化后的 baseline，线性注意力的吞吐与显存优势大概率会进一步缩小，本项目的速度结论不能外推。
  - 线性注意力的因果实现使用原生 autograd，训练时仍保存各块的前缀中间量，没有实现论文的定制反向内核，显存不是理论下界。
  - 每个 epoch 的步数在所有长度下相同（8 步），因此长序列的每个 epoch 处理更多 token；跨长度的 loss 对比受此影响，同长度下两种注意力的配对对比不受影响。
  - 生成接口每步重新计算完整前缀，没有利用线性注意力的循环形式做缓存推理；未做推理速度对照。
  - 只测了一个特征映射（ELU+1）和一个 seed，没有做特征映射变体对照。
  - 训练与验证的划分由 seed=42 决定，词表在全部 40 句上构建。

## 6. 参考资料

- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020. <https://arxiv.org/abs/2006.16236>（[PMLR 页面](https://proceedings.mlr.press/v119/katharopoulos20a.html)）
- 大模型技术基础课程实验 lab8：本项目 baseline softmax 注意力、分词器与语料的实现参考。 <https://selearning.nju.edu.cn/mod/assign/view.php?id=5982>
