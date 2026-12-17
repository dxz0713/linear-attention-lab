# linear-attention-lab

> Linear Attention 组件复现 —— 2026《大模型技术基础》课程大作业

## 组员名单与分工

| 姓名   | 学号        | 负责模块                                             | 具体工作                                                                                                                             |
| ------ | ----------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 代星竹 | `241870210` | 模块 B（模型集成与训练）、模块 C（对照实验与可视化） | `TinyGPT` 骨架与数据管道、softmax（SDPA / explicit）与 linear 统一接口、缓存推理集成、RTX 4060 对照实验与多划分稳定性核验、图表生成 |
| 林宏力 | `241870242` | 模块 A（核心实现与单测）、模块 D（文档与仓库整理）   | 论文公式整理、`src/attention.py` 线性注意力（非因果 / 因果 / padding 掩码）与递推状态接口、数值一致性与梯度单测、README 与仓库整理 |

## 核心结论

- **训练吞吐**：Linear 相对融合 SDPA 在 `T ≤ 2048` 时落后，从 **`T=4096` 起反超（约 1.1×）**，`T=16384` 时达 **1.87×**；相对论文口径的显式 softmax，从 `T=512` 起即反超，`T=2048` 时达 3.50×。
- **推理缓存**：Linear 递推状态恒为 34.8 KB，`T=16384` 时比 SDPA KV cache **小 967×**；但在这个小模型上，缓存解码仍是 SDPA 更快（1 771 vs 1 108 tok/s）。
- **模型质量**：5 个数据划分 × 3 个训练 seed（150 组）的核验显示，两者最佳验证 loss 均值差 ≤ 0.017，与划分间波动同量级，未见一致的质量损失。

---

## 一、选题背景

标准自注意力的计算与显存开销随序列长度呈平方增长（$O(T^2)$），限制了长上下文场景的效率。Katharopoulos 等人在 *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*（ICML 2020）中提出基于非负特征映射的线性注意力，将训练复杂度降至 $O(T d^2)$，并使自回归推理具备每步 $O(1)$ 状态更新的 RNN 递推形式。

本项目围绕“复现论文提出的 Transformer 组件”展开，在**同一模型骨架、数据划分、超参数与随机种子**下，系统对比线性注意力与标准 softmax 注意力（现代优化 **SDPA** 与显式矩阵 **explicit** 双后端）在长序列训练吞吐、峰值显存、验证损失、多划分统计稳定性及缓存解码上的实际表现与权衡。

---

## 二、方法与系统设计

### 1. 注意力机制实现

- **Baseline（标准 Softmax 注意力，[`src/models.py`](src/models.py)）**：

$$
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

  与课程实验 lab8 保持布局 `(N, H, T, d_k)`、$\sqrt{d_k}$ 缩放、布尔掩码语义（`True` 可见，全屏蔽 query 输出严格为零）、联合 QKV 投影及无 bias 输出投影一致（相同权重下 eval 输出误差为 0）。实验同时提供两种后端：**`explicit`**（显式物化 $T \times T$ 矩阵，对应论文 $O(T^2)$ 口径）与 **`sdpa`**（PyTorch `efficient_attention`，代表现代融合优化实现）。为保证对照对称，所有变体均不做注意力权重 dropout，`dropout=0.1` 统一施加在残差连接与 FFN 内部。

- **Linear Attention（[`src/attention.py`](src/attention.py)）**：采用论文 §3.2–3.3 的特征映射 $\phi(x) = \mathrm{ELU}(x) + 1$（负半轴直接取 $\exp(x)$ 避免消减误差），分母经 `clamp_min(eps=1e-6)` 稳定化，不做 $1/\sqrt{d}$ 缩放。因果训练采用分块前缀累积和（默认 `chunk_size=32`），自回归推理通过 `LinearAttentionState` 与 `linear_attention_step` 维护常数大小递推状态 $(S_i, z_i)$：

$$
S_i = S_{i-1} + m_i \phi(k_i)v_i^\top,\qquad z_i = z_{i-1} + m_i \phi(k_i),\qquad y_i = \frac{\phi(q_i)^\top S_i}{\max\!\left(\phi(q_i)^\top z_i,\,\varepsilon\right)}
$$

  模块 A 的详细接口、dtype 精度处理、padding 隔离与单测验证记录见 [`docs/linear-attention.md`](docs/linear-attention.md)。

### 2. 模型骨架与核心代码结构

三种注意力共享同一 `TinyGPT` 骨架（2 层 pre-norm Transformer，`d_model=64`、`num_heads=4`、`d_ff=128`，权重绑定输出头）及缓存生成接口 `generate(..., use_cache=True)`（贪心解码下 cached 与 full 逐 token 一致，由单测 `torch.equal` 断言覆盖）。

| 路径                                                                                       | 作用                                                                                     |
| ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| [`src/attention.py`](src/attention.py)                                                     | 线性注意力核心（非因果、因果分块扫描、递推状态接口）                                     |
| [`src/models.py`](src/models.py)                                                           | `TinyGPT` 骨架、softmax（SDPA / explicit）与 linear 接入、缓存生成                       |
| [`src/data.py`](src/data.py) / [`src/training.py`](src/training.py)                        | 分词、句子级 80/20 划分与无重复定长块打包、训练循环与计时/显存统计                       |
| [`src/experiment.py`](src/experiment.py)                                                   | 序列长度对照实验矩阵、多 seed 汇总统计与绘图逻辑                                         |
| [`train.py`](train.py) / [`experiment.py`](experiment.py) / [`benchmark.py`](benchmark.py) | 单次训练、批量对照实验与推理基准入口                                                     |
| [`tests/`](tests/)                                                                         | 153 项单元测试（含 10 项 CUDA 测试），覆盖数值一致性、梯度、因果性、padding 与数据防泄漏 |

---

## 三、环境依赖与运行命令

- **环境要求**：Python `>= 3.11`，使用 `uv` 管理依赖（[`pyproject.toml`](pyproject.toml) + [`uv.lock`](uv.lock)，含 `torch`、`numpy`、`matplotlib`、`pytest`）。正式实验环境为 NVIDIA GeForce RTX 4060 Laptop（8GB）、Python 3.11.18、PyTorch `2.14.1+cu130` / CUDA 13.0；同一份 `uv.lock` 同时提供 `cu130`（GPU）与 `cpu` 两套互斥 extra。

### 快速安装、单测与最小复现

```bash
# 1. 安装依赖（按硬件二选一：GPU 用 cu130，无独显用 cpu）
uv sync --frozen --extra cu130
# uv sync --frozen --extra cpu

# 2. 检查 CUDA（GPU 环境）并运行单元测试（共 153 项，含 10 项 CUDA 条件测试）
uv run --frozen --extra cu130 python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run --frozen --extra cu130 pytest -q

# 3. 最小冒烟复现与单次训练
uv run --frozen --extra cu130 python experiment.py --smoke --lengths 128 --max-batches 2 --epochs 2 --device cuda --output-dir outputs/repro_check
uv run --frozen --extra cu130 python train.py --attention linear --max-length 256
```

> 无独显环境可将上述命令中的 `--extra cu130` 替换为 `--extra cpu`、`--device cuda` 替换为 `--device cpu`（CPU 下 143 项通过，10 项 CUDA 测试自动跳过）。

### 正式对照实验命令

```bash
# 端到端训练对照（默认开启 BF16 + fused AdamW + chunk_size=32）
uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_sdpa --seed 42 --corpus data/formal_corpus.txt \
  --lengths 128 256 512 1024 2048 4096 8192 16384 --epochs 20 --batch-size 16 --softmax-backend sdpa

uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_explicit --seed 42 --corpus data/formal_corpus.txt \
  --lengths 128 256 512 1024 2048 4096 --epochs 20 --batch-size 16 --softmax-backend explicit

# 推理缓存与解码吞吐基准（v5 统一预热：warmup=3, repeats=7）
uv run --frozen --extra cu130 python benchmark.py --device cuda --precision bf16 --generate-only \
  --lengths 128 1024 4096 8192 16384 --decode-batches 1 4 \
  --new-tokens 64 --warmup 3 --repeats 7 --output outputs/benchmark_v5_uniform_warmup.csv
uv run --frozen --extra cu130 python experiment.py \
  --inference-csv outputs/benchmark_v5_uniform_warmup.csv \
  --inference-plot-dir docs/results/v5_uniform_warmup --cache-batch 4
```

<details>
<summary>展开：多划分稳定性与 v5 推理补测完整复现脚本（Windows PowerShell）</summary>

训练完整矩阵耗时数小时，核验时可直接查阅归档数据，无需重跑：

```powershell
# 固定句子级数据划分（split_seed=42），只改变训练随机种子（多划分实验将 split-seed 遍历 42..46）
foreach ($seed in 42, 43, 44) {
    uv run --frozen --extra cu130 python experiment.py `
        --output-dir "outputs/stability_v2/train_seed$seed" --seed $seed --split-seed 42 `
        --device cuda --precision bf16 --no-save-checkpoints `
        --corpus data/formal_corpus.txt --lengths 1024 2048 4096 8192 16384 `
        --epochs 20 --batch-size 16 --softmax-backend sdpa --chunk-size 32 --linear-kernel chunked
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}

# 汇总各 seed 的均值与样本标准差
uv run --frozen --extra cu130 python experiment.py `
    --multiseed-dirs outputs/stability_v2/train_seed42 outputs/stability_v2/train_seed43 outputs/stability_v2/train_seed44 `
    --multiseed-csv outputs/stability_v2/summary_multiseed.csv
if ($LASTEXITCODE -ne 0) { throw 'Multi-seed summary failed' }

# 长序列 batch=4 的 softmax full 单独补测并合并为统一预热表（40 行）
uv run --frozen --extra cu130 python benchmark.py `
    --device cuda --precision bf16 --generate-only `
    --lengths 16384 --decode-batches 4 --attentions softmax --modes full `
    --new-tokens 64 --warmup 3 --repeats 7 --output outputs/benchmark_v5_tail_w3.csv
if ($LASTEXITCODE -ne 0) { throw 'Inference tail benchmark failed' }

$prior = @(Import-Csv outputs/benchmark_v5_complete.csv)
$tail = @(Import-Csv outputs/benchmark_v5_tail_w3.csv)
$base = @($prior | Where-Object {
    -not ($_.length -eq '16384' -and $_.batch_size -eq '4' -and
        $_.attention -eq 'softmax' -and $_.implementation -eq 'full')
})
@($base) + @($tail) | Export-Csv outputs/benchmark_v5_uniform_warmup.csv -NoTypeInformation -Encoding utf8
```

</details>

---

## 四、实验结果

### 实验设置

正式端到端训练实验在 RTX 4060 Laptop（锁频 SM 2550 MHz / mem 8001 MHz）上完成，使用 Tiny Shakespeare 语料（[`data/formal_corpus.txt`](data/formal_corpus.txt)，40 000 行，word-level 词表 11 473），按句子级 80/20 划分后再切无 padding 定长块并强制 `repeats == 1`（长序列仅减少块数、不重复文本）。训练超参为 `lr=3e-3`、`epochs=20`、batch 按 `min(16, 16384 // T)` 自适应以保持每步 token 数恒定（16 384）；稳态吞吐取去掉第 1 epoch 预热后的均值。

### 1. 端到端训练吞吐、显存与验证损失（三方配对，三轮中位数）

在固定划分（`seed=42`）下完整重复 3 轮同会话配对（共 84 组），比值均为同一会话、同一 $T$ 相邻运行的三轮中位数：

**训练吞吐（tokens/s）与加速比：**

| T     | batch（块数 tr/val） | softmax SDPA | softmax explicit    | linear  | linear / SDPA（三轮范围） | linear / explicit |
| ----- | -------------------- | ------------ | ------------------- | ------- | ------------------------- | ----------------- |
| 128   | 16（128/16）         | 299 014      | 279 896             | 193 735 | 0.650（0.634–0.664）      | 0.71              |
| 256   | 16（128/16）         | 342 485      | 293 321             | 221 776 | 0.647（0.639–0.666）      | 0.73              |
| 512   | 16（128/16）         | 373 936      | 217 131             | 308 059 | 0.824（0.823–0.827）      | **1.42**          |
| 1024  | 16（128/16）         | 378 330      | 152 541             | 330 449 | 0.874（0.873–0.874）      | **2.16**          |
| 2048  | 8（128/16）          | 351 875      | 94 265              | 330 181 | 0.938（0.938–0.939）      | **3.50**          |
| 4096  | 4（64/16）           | 300 385      | 不采用（见第 4 节） | 329 031 | **1.095（1.087–1.096）**  | —                 |
| 8192  | 2（32/8）            | 243 108      | 未测（显存溢出）    | 328 569 | **1.351（1.351–1.352）**  | —                 |
| 16384 | 1（16/4）            | 174 967      | 未测（OOM）         | 326 795 | **1.868（1.865–1.868）**  | —                 |

**峰值显存（MiB）与最佳验证 Loss：**

| T     | SDPA 显存 | explicit 显存 | linear 显存 | SDPA Loss | explicit Loss | linear Loss |
| ----- | --------- | ------------- | ----------- | --------- | ------------- | ----------- |
| 128   | 303.5     | 315.1         | 314.5       | 5.0339    | 5.0384        | 5.0297      |
| 256   | 582.8     | 630.4         | 604.6       | 4.8294    | 4.8505        | 4.7935      |
| 512   | 1 136.9   | 1 329.4       | 1 184.2     | 4.6935    | 4.7076        | 4.6479      |
| 1024  | 2 249.3   | 3 016.9       | 2 341.2     | 4.5539    | 4.5540        | 4.5431      |
| 2048  | 2 251.1   | 3 793.8       | 2 343.0     | 4.5501    | 4.5453        | 4.5258      |
| 4096  | 2 253.1   | **6 102.4**   | 2 345.0     | 4.5985    | 4.5951        | 4.5994      |
| 8192  | 2 257.5   | —             | 2 350.1     | 4.6854    | —             | 4.7034      |
| 16384 | 2 264.1   | —             | 2 357.1     | 4.8466    | —             | 4.8339      |

- **吞吐交叉点**：相对 **softmax-SDPA**，linear 在 $T \le 2048$ 落后，在 **$T = 4096$ 首次稳定反超（1.095×，插值交叉约 $T \approx 2.7\text{–}2.9\text{k}$）**，$T = 8192$ 达 **1.351×**，$T = 16384$ 达 **1.868×**；相对论文口径 **softmax-explicit**，**$T = 512$ 即反超（1.42×）**，$T = 2048$ 达 **3.50×**。
- **显存与质量**：$T \ge 1024$ 后 SDPA 与 linear 峰值显存基本恒定（约 2 250 / 2 345 MiB），而 explicit 随 $T$ 平方增长并在 $T=4096$ 达 **6 102.4 MiB**（linear 的 2.6×）。同 $T$ 下三种注意力的最佳验证 loss 差 $\le 0.06$（$T \ge 1024$ 相对差 $\le 0.6\%$），未见一致质量损失；linear 与 explicit 三轮 loss 逐位相同，SDPA 因 CUDA 反向非确定性最大相对差 0.11%。

![三方端到端训练吞吐对比](docs/results/three_way_throughput.png)

> **图 1（三方端到端训练吞吐，log-log）**：综合 3 轮配对（6 个会话）绘制；explicit 实测止于 $T=2048$，虚线为 $O(T^2)$ 预测（非实测）；垂线标出对 SDPA 首次反超点 $T=4096$。图中点标为三轮均值（1.09× / 1.867×）、误差棒为 min–max，上表为三轮中位数（1.095 / 1.868）。

![softmax SDPA vs linear 三面板对比曲线](docs/results/comparison_curves.png)

> **图 2（SDPA vs linear）**：从左至右为最终交叉熵、训练吞吐与峰值显存。explicit 组对比图与各长度 loss 曲线见 [`docs/results/`](docs/results/)。

### 2. 统计稳定性：多划分 × 多 seed

为排除单一划分与单一随机种子带来的偶然性，在 `T=1024–16384` 上对 linear 与 SDPA 做了 5 个句子级划分（`split_seed=42–46`）× 3 个训练 seed（`42/43/44`）共 150 组训练，并对 `best_val_loss` 做平衡双因素随机效应方差分解，把划分波动与训练随机性分开报告：

|     T | SDPA 均值 | Linear 均值 | Linear − SDPA | 划分 SD（SDPA / Linear） | 训练 seed SD（SDPA / Linear） |
| ----: | --------: | ----------: | ------------: | -----------------------: | ----------------------------: |
|  1024 |    4.5421 |      4.5286 |       −0.0135 |          0.0178 / 0.0201 |               0.0024 / 0.0009 |
|  2048 |    4.5556 |      4.5388 |       −0.0168 |          0.0136 / 0.0130 |               0.0092 / 0.0068 |
|  4096 |    4.5901 |      4.5910 |       +0.0009 |          0.0134 / 0.0135 |               0.0053 / 0.0000 |
|  8192 |    4.6724 |      4.6730 |       +0.0006 |          0.0071 / 0.0131 |               0.0031 / 0.0104 |
| 16384 |    4.8146 |      4.8030 |       −0.0117 |          0.0122 / 0.0089 |               0.0122 / 0.0175 |

- 划分波动与训练 seed 波动同量级或更大（注：SD 为扣除残差均方后的方差分量平方根，负估计按 0 报告；含交互/残差项的完整结果见归档内 `outputs/stability_v3/split_variance_summary.csv`），说明只用单一划分会低估结果的不确定性。
- `T=1024/2048/16384` 下 Linear loss 略低，且 5 个划分方向一致；`T=4096/8192` 差异极小、方向不一致。因此结论是**两者质量接近**，不宣称任何一方普遍更优。
- 固定划分下 3 个 seed 的吞吐比（T=1024→16384）为 0.87× / 0.94× / 1.09× / 1.37× / 1.87×，与主对照一致；`T ≥ 8192` 时两者最终验证 loss 均高于最佳值，存在过拟合迹象。

<details>
<summary>展开：固定划分 3-seed 吞吐与 loss 明细（均值 ± 样本标准差）</summary>

|     T | SDPA 稳态吞吐 (tokens/s) | Linear 稳态吞吐 (tokens/s) | Linear / SDPA | SDPA 最佳验证 Loss | Linear 最佳验证 Loss |
| ----: | -----------------------: | -------------------------: | ------------: | -----------------: | -------------------: |
|  1024 |          379 077 ± 3 470 |            331 077 ± 4 436 |         0.87× |    4.5536 ± 0.0023 |      4.5416 ± 0.0030 |
|  2048 |          351 478 ± 1 479 |              329 501 ± 451 |         0.94× |    4.5419 ± 0.0108 |      4.5289 ± 0.0045 |
|  4096 |          300 535 ± 1 022 |            326 132 ± 5 177 |     **1.09×** |    4.6004 ± 0.0142 |      4.6019 ± 0.0025 |
|  8192 |          240 393 ± 4 110 |              328 203 ± 741 |     **1.37×** |    4.6781 ± 0.0079 |      4.6854 ± 0.0159 |
| 16384 |             174 730 ± 37 |              326 643 ± 288 |     **1.87×** |    4.8233 ± 0.0185 |      4.8125 ± 0.0216 |

完整汇总见归档内 `outputs/stability_v2/summary_multiseed.csv`。

</details>

### 3. 缓存推理与解码吞吐（v5 统一预热，7 次测量中位数）

推理基准覆盖 `T={128, 1024, 4096, 8192, 16384}` × decode batch `{1, 4}` × `{linear, softmax}` × `{cached, full}`（共 40 组，无 OOM）。每组生成 64 token，统一预热 3 次并重复测量 7 次，报告解码吞吐中位数（完整结果见归档内 `outputs/benchmark_v5_uniform_warmup.csv`）。下表与图 3–4 展示 `batch=4` 结果：

|     T | Linear cache (B) | SDPA KV cache (B) |    缓存比值 | Linear cached / full (tok/s) | SDPA cached / full (tok/s) |
| ----: | ---------------: | ----------------: | ----------: | ---------------------------: | -------------------------: |
|   128 |           34 816 |           391 168 |      11.24× |                1 908 / 1 450 |              2 924 / 2 776 |
|  1024 |           34 816 |         2 226 176 |      63.94× |                1 926 / 1 574 |              3 095 / 3 063 |
|  4096 |           34 816 |         8 517 632 |     244.65× |                  1 942 / 860 |                3 395 / 268 |
|  8192 |           34 816 |        16 906 240 |     485.59× |                    988 / 402 |                 3 320 / 66 |
| 16384 |           34 816 |        33 683 456 | **967.47×** |                  1 108 / 181 |               1 771 / 2.23 |

![v5 注意力缓存字节对比](docs/results/v5_uniform_warmup/inference_cache.png)

![v5 统一预热后的重复测量解码吞吐对比](docs/results/v5_uniform_warmup/inference_decode.png)

> **图 3–4（v5 统一预热缓存字节与解码吞吐，batch=4）**：Linear 递推状态大小与上下文长度无关（恒定 34 816 B），在 `T=16384` 时比 SDPA KV cache 小 **967.47×**；启用缓存后两者解码均远快于全前缀重算（`T=16384`：Linear 1 108 vs 181 tok/s，SDPA 1 771 vs 2.23 tok/s）。但在该极小模型（`d_model=64`、2 层）上受 kernel launch 开销与融合 SDPA 优势影响，SDPA cached 在所有所列长度仍快于 Linear cached。

<details>
<summary>展开：历史 v4 单次推理基准（T=128–16384 全 8 长度，batch=4，供趋势对照）</summary>

v4 单次测量（`warmup=1, repeats=1`，未锁频，共 96 组，收录于归档内 `outputs/benchmark_v4.csv`）保留用于历史趋势对照，不与 v5 重复测量中位数混为同一统计口径：

|     T | linear 缓存 (B) | softmax KV 缓存 (B) |    缓存比值 | linear cached / full (tok/s) | softmax cached / full (tok/s) |
| ----: | --------------: | ------------------: | ----------: | ---------------------------: | ----------------------------: |
|   128 |          34 816 |             391 168 |      11.24× |                  1 509 / 859 |                 1 490 / 1 772 |
|   256 |          34 816 |             653 312 |      18.76× |                2 011 / 1 483 |                 2 973 / 2 943 |
|   512 |          34 816 |           1 177 600 |      33.82× |                2 041 / 1 513 |                 3 289 / 2 931 |
|  1024 |          34 816 |           2 226 176 |      63.94× |                2 041 / 1 633 |                 3 389 / 3 041 |
|  2048 |          34 816 |           4 323 328 |     124.18× |                2 136 / 1 430 |                   3 265 / 887 |
|  4096 |          34 816 |           8 517 632 |     244.65× |                  2 056 / 799 |                   3 234 / 248 |
|  8192 |          34 816 |          16 906 240 |     485.59× |                  2 065 / 408 |                    3 433 / 46 |
| 16384 |          34 816 |          33 683 456 | **967.47×** |                  2 181 / 185 |                     2 138 / 2 |

![v4 注意力缓存字节对比](docs/results/inference_cache.png)

![v4 解码吞吐对比](docs/results/inference_decode.png)

</details>

### 4. 核心分析、边界说明与数据归档

- **交叉点偏后的原因**：11 473 维输出投影（$d_{\text{model}} \times V$）主导了短序列端到端耗时，且 SDPA 为访存友好的融合分块实现；只有在长序列（$T \ge 4096$）下注意力 $O(T)$ 与 $O(T^2)$ 的复杂度差距才成为主导项。
- **explicit 的数据边界**：explicit $T=4096$ 在锁频下出现异常掉速（11.0k vs 解锁诊断 38.6k tok/s），已从图、比值与结论中剔除（其 loss 轨迹有效）；$T=8192$ 峰值 11 592.9 MiB 溢出至系统内存，$T=16384$ 直接 OOM，故 $T \ge 8192$ 未测 explicit。
- **局限**：仅测试单一特征映射（ELU+1）、单一语料、单一小模型和单一 GPU；方差估计只基于 5 个划分 × 3 个 seed，属描述性估计，不是显著性检验。跨 $T$ 的 loss 因训练块数不同（128→16），不宜横向比较。
- **数据归档**：84 组主对照汇总见 [`summary_v4.csv`](docs/results/summary_v4.csv) / [`summary_v4_ratios.csv`](docs/results/summary_v4_ratios.csv)；稳定性实验、推理基准的逐次指标与日志见 [`outputs/output_data.zip`](outputs/output_data.zip)（不含权重，解压到仓库根目录即可还原）；方案与交接等过程文档见 [`docs/archive/`](docs/archive/)。

<details>
<summary>展开：运行溯源记录</summary>

- 多划分实验中 `split_seed=42` 复用固定划分实验的 30 组运行（`metrics.json` 记录 `git_commit=0517b28, git_dirty=true`，未提交改动仅为新增独立的 `split_seed` 参数）；`split_seed=43–46` 的 120 组运行于干净提交 `9de5551`（只新增 `--no-save-checkpoints`）。
- 归档中的 `stability_v1` 是早期探索数据（数据划分随训练 seed 变化），未并入上述统计。
- CUDA SDPA 反向存在微小非确定性；训练吞吐的跨划分差异混有运行时 GPU 状态，不作为划分方差解读。

</details>

---

## 五、参考资料与开源许可证

- **主线论文**：Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. Proceedings of the 37th International Conference on Machine Learning (ICML 2020), PMLR Vol. 119, pp. 5156–5165, 2020. [PMLR](https://proceedings.mlr.press/v119/katharopoulos20a.html) | [PDF](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf) | [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)（arXiv DOI：`10.48550/arXiv.2006.16236`）
- **课程参考**：南京大学《大模型技术基础》课程实验 lab8（baseline softmax 注意力与分词器对齐参考）。[https://selearning.nju.edu.cn/mod/assign/view.php?id=5982](https://selearning.nju.edu.cn/mod/assign/view.php?id=5982)
- **开源语料与依赖许可证**：
  - Tiny Shakespeare 语料：[`karpathy/char-rnn`](https://github.com/karpathy/char-rnn)（仓库为 MIT License，莎士比亚文本属公有领域）
  - 框架与工具：PyTorch（BSD-3-Clause）、NumPy（BSD-3-Clause）、Matplotlib（PSF-based）、pytest（MIT）
