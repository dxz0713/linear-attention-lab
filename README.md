# linear-attention-lab

> Linear Attention 组件复现 —— 2026《大模型技术基础》课程大作业

## 核心结论

- **固定划分后的训练吞吐交叉点**：在 RTX 4060 Laptop 上固定句子级数据划分（`split_seed=42`），只改变训练 seed（42/43/44）。Linear 在 `T=1024/2048` 的稳态吞吐分别为 SDPA 的约 `0.87×/0.94×`；从 `T=4096` 起反超，在 `T=4096/8192/16384` 达约 `1.09×/1.37×/1.87×`。这是当前 TinyGPT、语料和硬件条件下的测量结果。
- **长序列缓存更省空间，但不必然解码更快**：`T=16384, batch=4` 时，Linear 状态约 `34.8 KB`，SDPA KV cache 约 `33.7 MB`（约 `967×`）；统一预热后的 7 次测量中，缓存解码吞吐约为 Linear `1108 tok/s`、SDPA `1771 tok/s`。此模型上融合 SDPA 速度仍占优。
- **验证质量总体接近，长序列存在过拟合迹象**：3 seed 的最佳验证 loss 均值差距较小；在最长序列下两种方法的最终验证 loss 均高于各自最佳值，需结合完整曲线解读，不能仅凭训练 loss 判断泛化。

## 组员名单与分工

| 姓名   | 学号          | 负责模块                                             | 具体工作                                                                                                                             |
| ------ | ------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 代星竹 | `241870210` | 模块 B（模型集成与训练）、模块 C（对照实验与可视化） | `TinyGPT` 骨架与数据管道、softmax（SDPA / explicit）与 linear 统一接口、缓存推理集成、RTX 4060 对照实验执行与图表生成              |
| 林宏力 | `241870242` | 模块 A（核心实现与单测）、模块 D（文档与仓库整理）   | 论文公式整理、`src/attention.py` 线性注意力（非因果 / 因果 / padding 掩码）与递推状态接口、数值一致性与梯度单测、README 与引用整理 |

可以按 Git 作者查看分工对应的提交与文件记录（`DXZ` 对应代星竹，`lhl2006` 对应林宏力）；在仓库根目录运行：

```powershell
git log --format="%h %an %s" --no-merges
git log --stat --author="DXZ" --no-merges
git log --stat --author="lhl2006" --no-merges
```

### 干净环境最小复现与核验

```powershell
git log --format="%h %an %s" -10
uv sync --frozen --extra cu130
uv run --frozen --extra cu130 python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
uv run --frozen --extra cu130 pytest -q
uv run --frozen --extra cu130 python experiment.py --smoke --lengths 128 --max-batches 2 --epochs 2 --device cuda --output-dir outputs/repro_check
```


---

## 一、选题背景

标准自注意力的计算与显存开销随序列长度呈平方增长（$O(T^2)$），限制了长上下文场景的效率。Katharopoulos 等人在 *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*（ICML 2020）中提出基于非负特征映射的线性注意力，将训练复杂度降至 $O(T d^2)$，并使自回归推理具备每步 $O(1)$ 状态更新的 RNN 递推形式。

本项目围绕“复现论文提出的 Transformer 组件”展开，在**同一模型骨架、数据划分、超参数与随机种子**下，系统对比线性注意力与标准 softmax 注意力（现代优化 **SDPA** 与显式矩阵 **explicit** 双后端）在长序列训练吞吐、峰值显存、验证损失及缓存解码上的实际表现与权衡。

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

| 路径                                                                                          | 作用                                                                                     |
| --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| [`src/attention.py`](src/attention.py)                                                       | 线性注意力核心（非因果、因果分块扫描、递推状态接口）                                     |
| [`src/models.py`](src/models.py)                                                             | `TinyGPT` 骨架、softmax（SDPA / explicit）与 linear 接入、缓存生成                     |
| [`src/data.py`](src/data.py) / [`src/training.py`](src/training.py)                         | 分词、句子级 80/20 划分与无重复定长块打包、训练循环与计时/显存统计                       |
| [`src/experiment.py`](src/experiment.py)                                                     | 序列长度对照实验矩阵、汇总统计与绘图逻辑                                                 |
| [`train.py`](train.py) / [`experiment.py`](experiment.py) / [`benchmark.py`](benchmark.py) | 单次训练、批量对照实验与推理基准入口                                                     |
| [`tests/`](tests/)                                                                           | 151 项单元测试（含 10 项 CUDA 测试），覆盖数值一致性、梯度、因果性、padding 与数据防泄漏 |

---

## 三、环境依赖与运行命令

- **环境要求**：Python `>= 3.11`，使用 `uv` 管理依赖（`pyproject.toml` + `uv.lock`，含 `torch`、`numpy`、`matplotlib`、`pytest`）。正式实验环境为 NVIDIA GeForce RTX 4060 Laptop（8GB）、Python 3.11.18、PyTorch `2.14.1+cu130` / CUDA 13.0；同一份 `uv.lock` 同时提供 `cu130`（GPU）与 `cpu` 两套互斥 extra。

```bash
# 1. 安装依赖（按硬件二选一：GPU 用 cu130，无独显用 cpu）
uv sync --frozen --extra cu130
# uv sync --frozen --extra cpu

# 2. 运行单元测试（GPU 环境应执行 CUDA 条件测试）
uv run --frozen --extra cu130 pytest -q

# 3. 单次训练与快速冒烟检查
uv run --frozen --extra cu130 python train.py --attention linear --max-length 256
uv run --frozen --extra cu130 python experiment.py --smoke --max-batches 2 --epochs 2 --output-dir outputs/smoke

# 4. 正式对照实验（单轮示例；默认开启 BF16 + fused AdamW + chunk_size=32）
uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_sdpa --seed 42 --corpus data/formal_corpus.txt \
  --lengths 128 256 512 1024 2048 4096 8192 16384 --epochs 20 --batch-size 16 --softmax-backend sdpa

uv run --frozen --extra cu130 python experiment.py \
  --output-dir outputs/formal_explicit --seed 42 --corpus data/formal_corpus.txt \
  --lengths 128 256 512 1024 2048 4096 --epochs 20 --batch-size 16 --softmax-backend explicit

# 5. 历史推理缓存与解码基准（T=128–16384，batch=4 出图，CSV 含 batch 1/4/8）
uv run --frozen --extra cu130 python benchmark.py --device cuda --generate-only \
  --lengths 128 256 512 1024 2048 4096 8192 16384 --decode-batches 1 4 8 \
  --new-tokens 64 --batch-size 8 --warmup 1 --repeats 1 --output outputs/benchmark_v4.csv
uv run --frozen --extra cu130 python experiment.py \
  --inference-csv outputs/benchmark_v4.csv --inference-plot-dir docs/results --cache-batch 4
```

以下为补充统计实验的 PowerShell 命令。可直接在 Windows PowerShell 中运行；训练约需数小时，已完成时无需重跑。

```powershell
# 固定句子级数据划分（split seed=42），只改变训练随机种子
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

# 重复推理基准：warmup=3、repeats=7
uv run --frozen --extra cu130 python benchmark.py `
    --device cuda --precision bf16 --generate-only `
    --lengths 128 1024 4096 8192 16384 --decode-batches 1 4 `
    --new-tokens 64 --warmup 3 --repeats 7 --output outputs/benchmark_v5.csv
if ($LASTEXITCODE -ne 0) { throw 'Inference benchmark failed' }

# 长序列 batch=4 的 softmax full 单独补测，使用相同的预热与重复次数
uv run --frozen --extra cu130 python benchmark.py `
    --device cuda --precision bf16 --generate-only `
    --lengths 16384 --decode-batches 4 --attentions softmax --modes full `
    --new-tokens 64 --warmup 3 --repeats 7 --output outputs/benchmark_v5_tail_w3.csv
if ($LASTEXITCODE -ne 0) { throw 'Inference tail benchmark failed' }

# 用统一预热的尾项替换旧合并表中的同一项，避免重复组合
$prior = @(Import-Csv outputs/benchmark_v5_complete.csv)
$tail = @(Import-Csv outputs/benchmark_v5_tail_w3.csv)
if ($prior.Count -ne 40) { throw "Expected 40 prior rows, got $($prior.Count)" }
if ($tail.Count -ne 1) { throw "Expected 1 tail row, got $($tail.Count)" }
if ($tail[0].length -ne '16384' -or $tail[0].batch_size -ne '4' -or
    $tail[0].attention -ne 'softmax' -or $tail[0].implementation -ne 'full') {
    throw 'Tail row does not match the requested benchmark case'
}
$base = @($prior | Where-Object {
    -not ($_.length -eq '16384' -and $_.batch_size -eq '4' -and
        $_.attention -eq 'softmax' -and $_.implementation -eq 'full')
})
if ($base.Count -ne 39) { throw "Expected 39 non-tail rows, got $($base.Count)" }
@($base) + @($tail) | Export-Csv outputs/benchmark_v5_uniform_warmup.csv -NoTypeInformation -Encoding utf8
$complete = @(Import-Csv outputs/benchmark_v5_uniform_warmup.csv)
if ($complete.Count -ne 40) { throw "Expected 40 combined rows, got $($complete.Count)" }

# 重新生成推理图（会更新 docs/results 中对应图片）
uv run --frozen --extra cu130 python experiment.py `
    --inference-csv outputs/benchmark_v5_uniform_warmup.csv `
    --inference-plot-dir docs/results/v5_uniform_warmup --cache-batch 4
if ($LASTEXITCODE -ne 0) { throw 'Inference plot generation failed' }
```

---

## 四、实验结果

### 实验设置

正式端到端训练实验在 RTX 4060 Laptop（锁频 SM 2550 MHz / mem 8001 MHz）上完成，使用 Tiny Shakespeare 语料（[`data/formal_corpus.txt`](data/formal_corpus.txt)，40 000 行，word-level 词表 11 473），按 `seed=42` 先做句子级 80/20 划分再切无 padding 定长块并强制 `repeats == 1`（长序列仅减少块数、不重复文本）。训练超参为 `lr=3e-3`、`epochs=20`、batch 按 `min(16, 16384 // T)` 自适应以保持每步 token 数恒定（16 384）；完整重复 3 轮同会话配对（共 84 组），吞吐取去掉第 1 epoch 预热后的稳态值，比值均为同一会话、同一 $T$ 相邻运行的三轮中位数。

### 1. 端到端训练吞吐、显存与验证损失（三轮中位数）

**训练吞吐（tokens/s）与加速比：**

| T     | batch（块数 tr/val） | softmax SDPA | softmax explicit | linear  | linear / SDPA（三轮范围）       | linear / explicit |
| ----- | -------------------- | ------------ | ---------------- | ------- | ------------------------------- | ----------------- |
| 128   | 16（128/16）         | 299 014      | 279 896          | 193 735 | 0.650（0.634–0.664）           | 0.71              |
| 256   | 16（128/16）         | 342 485      | 293 321          | 221 776 | 0.647（0.639–0.666）           | 0.73              |
| 512   | 16（128/16）         | 373 936      | 217 131          | 308 059 | 0.824（0.823–0.827）           | **1.42**    |
| 1024  | 16（128/16）         | 378 330      | 152 541          | 330 449 | 0.874（0.873–0.874）           | **2.16**    |
| 2048  | 8（128/16）          | 351 875      | 94 265           | 330 181 | 0.938（0.938–0.939）           | **3.50**    |
| 4096  | 4（64/16）           | 300 385      | 不采用（见第 3 节） | 329 031 | **1.095（1.087–1.096）** | —                |
| 8192  | 2（32/8）            | 243 108      | 未测（显存溢出） | 328 569 | **1.351（1.351–1.352）** | —                |
| 16384 | 1（16/4）            | 174 967      | 未测（OOM）      | 326 795 | **1.868（1.865–1.868）** | —                |

**峰值显存（MiB）与最佳验证 Loss：**

| T     | SDPA 显存 | explicit 显存     | linear 显存 | SDPA Loss | explicit Loss | linear Loss |
| ----- | --------- | ----------------- | ----------- | --------- | ------------- | ----------- |
| 128   | 303.5     | 315.1             | 314.5       | 5.0339    | 5.0384        | 5.0297      |
| 256   | 582.8     | 630.4             | 604.6       | 4.8294    | 4.8505        | 4.7935      |
| 512   | 1 136.9   | 1 329.4           | 1 184.2     | 4.6935    | 4.7076        | 4.6479      |
| 1024  | 2 249.3   | 3 016.9           | 2 341.2     | 4.5539    | 4.5540        | 4.5431      |
| 2048  | 2 251.1   | 3 793.8           | 2 343.0     | 4.5501    | 4.5453        | 4.5258      |
| 4096  | 2 253.1   | **6 102.4** | 2 345.0     | 4.5985    | 4.5951        | 4.5994      |
| 8192  | 2 257.5   | —                | 2 350.1     | 4.6854    | —            | 4.7034      |
| 16384 | 2 264.1   | —                | 2 357.1     | 4.8466    | —            | 4.8339      |

- **吞吐交叉点**：相对 **softmax-SDPA**，linear 在 $T \le 2048$ 落后，在 **$T = 4096$ 首次稳定反超（1.095×，插值交叉约 $T \approx 2.7\text{–}2.9\text{k}$）**，$T = 8192$ 达 **1.351×**，$T = 16384$ 达 **1.868×**；相对论文口径 **softmax-explicit**，**$T = 512$ 即反超（1.42×）**，$T = 2048$ 达 **3.50×**。
- **显存与质量**：$T \ge 1024$ 后 SDPA 与 linear 峰值显存基本恒定（约 2 250 / 2 345 MiB），而 explicit 随 $T$ 平方增长并在 $T=4096$ 达 **6 102.4 MiB**（linear 的 2.6×）。同 $T$ 下三种注意力的最佳验证 loss 差 $\le 0.06$（$T \ge 1024$ 相对差 $\le 0.6\%$），未见一致质量损失；linear 与 explicit 三轮 loss 逐位相同，SDPA 因 CUDA 反向非确定性最大相对差 0.11%。

![三方端到端训练吞吐对比](docs/results/three_way_throughput.png)

> **图 1（三方端到端训练吞吐，log-log）**：综合 3 轮配对（6 个会话）绘制；explicit 实测止于 $T=2048$，虚线为 $O(T^2)$ 预测（非实测）；垂线标出对 SDPA 首次反超点 $T=4096$。图中点标为三轮均值（1.09× / 1.867×）、误差棒为 min–max，上表为三轮中位数（1.095 / 1.868）。

![softmax SDPA vs linear 三面板对比曲线](docs/results/comparison_curves.png)

> **图 2（SDPA vs linear 三面板，`r1_sdpa`）**：从左至右为最终交叉熵、训练吞吐与峰值显存。explicit 组三面板图与各长度逐 epoch loss 曲线见 [`docs/results/`](docs/results/)（含 [`comparison_curves_explicit.png`](docs/results/comparison_curves_explicit.png) 与 [`loss_curves_T4096.png`](docs/results/loss_curves_T4096.png) 等）。

### 2. 缓存推理与解码吞吐

推理基准使用 `benchmark.py --generate-only` 覆盖 **T=128–16384（8 个长度）** × decode batch `{1, 4, 8}` × `{linear, softmax}` × `{cached, full}`，共 96 组（无 OOM），完整结果收录于[输出数据归档](outputs/output_data.zip)的 `outputs/benchmark_v4.csv`。每组生成长度 64 token、`warmup=1`、`repeats=1`（GPU 未锁频；缓存字节为确定性量，解码吞吐为单次测量，主要观察跨 $T$ 趋势与量级）。下表与图 3–4 展示 `batch=4` 的结果：

| T | linear 缓存 (B) | softmax KV 缓存 (B) | 缓存比值 | linear cached / full (tok/s) | softmax cached / full (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 34 816 | 391 168 | 11.24× | 1 509 / 859 | 1 490 / 1 772 |
| 256 | 34 816 | 653 312 | 18.76× | 2 011 / 1 483 | 2 973 / 2 943 |
| 512 | 34 816 | 1 177 600 | 33.82× | 2 041 / 1 513 | 3 289 / 2 931 |
| 1024 | 34 816 | 2 226 176 | 63.94× | 2 041 / 1 633 | 3 389 / 3 041 |
| 2048 | 34 816 | 4 323 328 | 124.18× | 2 136 / 1 430 | 3 265 / 887 |
| 4096 | 34 816 | 8 517 632 | 244.65× | 2 056 / 799 | 3 234 / 248 |
| 8192 | 34 816 | 16 906 240 | 485.59× | 2 065 / 408 | 3 433 / 46 |
| 16384 | 34 816 | 33 683 456 | **967.47×** | 2 181 / 185 | 2 138 / 2 |

![注意力缓存字节对比](docs/results/inference_cache.png)

![解码吞吐对比](docs/results/inference_decode.png)

> **图 3–4（缓存字节与解码吞吐，batch=4，T=128–16384）**：linear 状态缓存与 $T$ 无关（恒定 34 816 B）；$T=16384$ 时 softmax KV cache 增长至 33 683 456 B，比值达 **967.47×**。启用缓存后解码显著快于全前缀重算（$T=16384$：linear 2 181 vs 185 tok/s，softmax 2 138 vs 2 tok/s）。在主体区间（$T=256\text{–}8192$），因模型极小（`d_model=64`、2 层）受 kernel launch 开销主导，linear cached 绝对速度仍低于走融合 SDPA 的 softmax cached（约 0.60–0.68×）；$T=128$ 与 $T=16384$ 的轻微反超（1 509 vs 1 490、2 181 vs 2 138）以及 $T=128$ 处 softmax full 略快于 cached，均属未锁频单次测量波动（同为 $T=16384$、batch=8 时仍为 2 091 vs 3 418 tok/s）。

### 3. 核心分析与边界说明

- **交叉点偏后的原因**：11 473 维输出投影（$d_{\text{model}} \times V$）主导了短序列端到端耗时，且 SDPA 为访存友好的融合分块实现；只有在长序列（$T \ge 4096$）下注意力 $O(T)$ 与 $O(T^2)$ 的复杂度差距才成为主导项。
- **explicit 的数据边界**：explicit $T=4096$ 在锁频下出现异常掉速（11.0k vs 解锁诊断 38.6k tok/s），已从图、比值与结论中剔除（其 loss 轨迹有效）；$T=8192$ 峰值 11 592.9 MiB 溢出至系统内存，$T=16384$ 直接 OOM，故 $T \ge 8192$ 未测 explicit。
- **实验局限与复现记录**：正式实验期间无连续 GPU 遥测采样（锁定状态由跑前查询与低轮间波动间接支持）；仍只测试单特征映射（ELU+1）、单语料和单模型规模。跨 $T$ 的 loss 因训练块数变化（128→64→32→16）不可直接横向比较。新增的多划分实验为 5 个划分 × 3 个训练 seed；因子水平仍少，结果用于描述本实验波动，不构成普适性能保证。
- **固定划分的多 seed 稳定性实验**：使用句子级 `split_seed=42`，训练 seed 为 `42/43/44`；每个 seed 对 `T=1024–16384` 的 linear 与 SDPA 各训练一次（共 30 组）。下表为稳态吞吐和最佳验证 loss 的均值 ± 样本标准差，完整数据收录于[输出数据归档](outputs/output_data.zip)的 `outputs/stability_v2/summary_multiseed.csv`。所有运行记录了相同划分 seed；归档中的 v1 结果使用随训练 seed 改变的数据划分，仅作探索性历史数据，不与 v2 合并。

| T | SDPA 稳态吞吐 (tokens/s) | Linear 稳态吞吐 (tokens/s) | Linear / SDPA | SDPA 最佳验证 Loss | Linear 最佳验证 Loss |
|---:|---:|---:|---:|---:|---:|
| 1024 | 379 077 ± 3 470 | 331 077 ± 4 436 | 0.87× | 4.5536 ± 0.0023 | 4.5416 ± 0.0030 |
| 2048 | 351 478 ± 1 479 | 329 501 ± 451 | 0.94× | 4.5419 ± 0.0108 | 4.5289 ± 0.0045 |
| 4096 | 300 535 ± 1 022 | 326 132 ± 5 177 | 1.09× | 4.6004 ± 0.0142 | 4.6019 ± 0.0025 |
| 8192 | 240 393 ± 4 110 | 328 203 ± 741 | 1.37× | 4.6781 ± 0.0079 | 4.6854 ± 0.0159 |
| 16384 | 174 730 ± 37 | 326 643 ± 288 | 1.87× | 4.8233 ± 0.0185 | 4.8125 ± 0.0216 |

固定划分后，三 seed 结果仍支持 `T=4096` 是本设置下的训练吞吐交叉区间。`T=1024/2048` 时融合 SDPA 更快；长序列 Linear 吞吐优势逐步扩大。最佳验证 loss 的两方法均值差距在各长度都小于 `0.014`。在 `T=8192/16384`，两者最终验证 loss 均高于各自最佳值，长序列训练出现过拟合迹象。需要注意 CUDA SDPA 反向的非确定性提示，以及只有三个训练 seed 的统计限制。

实验运行时，固定划分功能尚在工作区修改中；运行 `metrics.json` 如实记录 `git_commit=0517b28` 且 `git_dirty=true`。该改动只增加并记录独立的 split seed，不改模型或训练算法；对应实现已纳入当前源码，后续提交哈希可用于精确复核。

#### 多划分 × 多训练 seed 稳定性分析

为估计数据划分变化带来的波动，扩展为 5 个句子级划分（`split_seed=42–46`），每个划分分别使用相同的 3 个训练 seed（`42/43/44`），每个组合运行 linear 与 SDPA、5 种序列长度，共 150 组。`split_seed=42` 复用 v2 已完成的 30 组（记录为 `git_commit=0517b28, git_dirty=true`）；`split_seed=43–46` 新增 120 组，均记录在干净提交 `9de5551` 上。该提交新增的仅是不保存检查点的 CLI 选项，数据划分和训练实现不变。新实验不保存模型权重，但保留逐次 metrics、history、图表与样例。

下表针对 `best_val_loss` 使用平衡的双因素随机效应方差分解（5 个划分 × 3 个训练 seed）。`划分 SD` 和 `训练 seed SD` 是分别扣除残差均方后的方差分量平方根；残差项包含划分与训练 seed 的交互及剩余波动。负的方差分量估计按 0 报告，因此 0 不代表该来源绝无波动。均值为 15 次运行的总体均值。详细汇总及逐次记录见[输出数据归档](outputs/output_data.zip)内的 `outputs/stability_v3/split_variance_summary.csv` 和 `outputs/stability_v3/`。

| 注意力 | T | Best val loss 均值 | 划分 SD | 训练 seed SD | 交互/残差 SD |
|---|---:|---:|---:|---:|---:|
| SDPA | 1024 | 4.5421 | 0.0178 | 0.0024 | 0.0062 |
| SDPA | 2048 | 4.5556 | 0.0136 | 0.0092 | 0.0118 |
| SDPA | 4096 | 4.5901 | 0.0134 | 0.0053 | 0.0072 |
| SDPA | 8192 | 4.6724 | 0.0071 | 0.0031 | 0.0100 |
| SDPA | 16384 | 4.8146 | 0.0122 | 0.0122 | 0.0169 |
| Linear | 1024 | 4.5286 | 0.0201 | 0.0009 | 0.0041 |
| Linear | 2048 | 4.5388 | 0.0130 | 0.0068 | 0.0044 |
| Linear | 4096 | 4.5910 | 0.0135 | 0.0000 | 0.0038 |
| Linear | 8192 | 4.6730 | 0.0131 | 0.0104 | 0.0064 |
| Linear | 16384 | 4.8030 | 0.0089 | 0.0175 | 0.0069 |

在这批结果中，划分相关的波动与训练 seed 波动同量级或更大，尤其在 `T=1024/4096`；但不同长度、注意力下并非一概如此。跨划分比较 Linear−SDPA 的最佳验证 loss，`T=1024/2048/16384` 的方向在五个划分中一致，`T=4096/8192` 的差异很小且方向不一致。因此更稳妥的结论仍是两方法在验证质量上接近，不能据单一划分或极小 loss 差异宣称普遍优劣。

这些方差分量是小样本设计下的描述性估计（只有 5 个划分和 3 个训练 seed），并且依赖随机效应模型假设；不应解读为精确的总体参数或显著性检验。训练 seed 在各划分间复用，使划分与训练 seed 构成交叉设计；残差项包括二者的交互。训练吞吐的跨划分差异还会混入运行时 GPU 状态，故不把它当作语料划分导致的性能方差。

### 4. 重复推理基准（7 次测量的中位数）

补充基准覆盖 `T={128,1024,4096,8192,16384}`、decode batch `{1,4}`、两种注意力与 cached/full 模式，共 40 组。每组生成 64 token，预热 3 次并重复测量 7 次，报告解码吞吐中位数。最终统一预热数据收录于[输出数据归档](outputs/output_data.zip)的 `outputs/benchmark_v5_uniform_warmup.csv`；`T=16384, batch=4, softmax, full` 单独重测后为 `2.23 tok/s`。其余 39 行沿用原 v5 基准，补测行来自提交 `0517b28`；基准与模型实现自原始运行提交 `d72fb03` 起未改变。

| T | Linear cache (B) | SDPA KV cache (B) | 缓存比值 | Linear cached / full (tok/s) | SDPA cached / full (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 128 | 34 816 | 391 168 | 11.24× | 1 908 / 1 450 | 2 924 / 2 776 |
| 1024 | 34 816 | 2 226 176 | 63.94× | 1 926 / 1 574 | 3 095 / 3 063 |
| 4096 | 34 816 | 8 517 632 | 244.65× | 1 942 / 860 | 3 395 / 268 |
| 8192 | 34 816 | 16 906 240 | 485.59× | 988 / 402 | 3 320 / 66 |
| 16384 | 34 816 | 33 683 456 | 967.47× | 1 108 / 181 | 1 771 / 2.23 |

Linear 缓存大小不随上下文长度变化；在 `T=16384` 时约比 SDPA KV cache 小 `967×`。但解码吞吐并未因此全面领先：这组小模型上，SDPA cached 在所有所列长度都快于 Linear cached。该结果说明递推状态节省缓存空间的优势明确，而实际速度仍受 PyTorch 融合 SDPA 与模型规模等因素影响。v4 的单次数据保留用于历史比较，不与 v5 的重复测量中位数混为同一统计口径。

统一预热后的 v5 缓存字节和解码吞吐曲线见图 5–6：

![v5 注意力缓存字节对比](docs/results/v5_uniform_warmup/inference_cache.png)

![v5 统一预热后的重复测量解码吞吐对比](docs/results/v5_uniform_warmup/inference_decode.png)

- **完整数据与证据归档**：84 组原始配对训练汇总见 [`docs/results/summary_v4.csv`](docs/results/summary_v4.csv) 与 [`summary_v4_ratios.csv`](docs/results/summary_v4_ratios.csv)。历史推理基准、v1/v2 多 seed 汇总及逐次运行的指标、训练历史与图表、统一预热推理结果、v4 原始指标与遥测证据包，均收录于[输出数据归档](outputs/output_data.zip)，并保留原有 `outputs/` 相对路径。归档不包含模型检查点（`.pt`），以将单个 ZIP 控制在 GitHub 文件大小限制以内；需要权重时可通过复现实验重新生成。解压到仓库根目录即可还原报告数据与逐次运行记录；`outputs/` 中只有此归档纳入 Git，其余内容均忽略。

---

## 五、参考资料与开源许可证

- **主线论文**：Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. Proceedings of the 37th International Conference on Machine Learning (ICML 2020), PMLR Vol. 119, pp. 5156–5165, 2020. [PMLR](https://proceedings.mlr.press/v119/katharopoulos20a.html) | [PDF](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf) | [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)（arXiv DOI：`10.48550/arXiv.2006.16236`）
- **课程参考**：南京大学《大模型技术基础》课程实验 lab8（baseline softmax 注意力与分词器对齐参考）。[https://selearning.nju.edu.cn/mod/assign/view.php?id=5982](https://selearning.nju.edu.cn/mod/assign/view.php?id=5982)
- **开源语料与依赖许可证**：
  - Tiny Shakespeare 语料：[`karpathy/char-rnn`](https://github.com/karpathy/char-rnn)（仓库为 MIT License，莎士比亚文本属公有领域）
  - 框架与工具：PyTorch（BSD-3-Clause）、NumPy（BSD-3-Clause）、Matplotlib（PSF-based）、pytest（MIT）
