# 后续优化任务清单

> 本文件记录正式对照实验完成后确认的两项改进，以及配套的多 seed 与汇总修复。
> 每项任务标注责任人与验收闸门。状态以 `- [ ]` / `- [x]` 追踪，完成一项勾一项。
> **当前状态（2026-12-07）：模块 A/B/C 全部完成并在 v4 冻结（GPU 锁 SM 2550 MHz / mem 8001 MHz，3 轮 84 组，`docs/results/summary_v4.csv`）。本清单不再新增实验；任务 2a 由 lhl 交付 `e52edcd`、dxz 复验，2b 已集成；任务一/三/四/五均已做完，其中任务五的 v3 结果只保留作图与基准归档，结论以 v4 为准。**
> 代码提交 `df6fbe3`（语料与断言）→ `c3e69a3`（自适应块数/batch + 推理作图）→ `2a55eab`（v3 三方与长序列）→ 本轮 v4 文档与代码收尾；`origin/main` = `e52edcd`（lhl 的 perf 提交）。v4 两个收尾提交完成时本地领先 8 个提交（含本轮 v4 两个提交）；追加本次 docs/fix 后领先 9 个，尚未推送。

## 决策依据

正式实验（提交 `fcff8ae`）发现两点可改进：

1. **语料规模**：`tiny_corpus.txt` 仅 40 句，句子级 80/20 划分后验证集只有 8 句；`pack_blocks` 把这 8 句重复约百次填满 16 块，验证 loss 测的是重复串记忆度，不是泛化能力。
2. **缓存推理缺失**：论文标题是 *Transformers are RNNs*，核心主张是线性注意力可写成每步 $O(1)$ 的状态递推；但当前 `generate` 每步重算完整前缀，恰好把这一优势抹掉，训练吞吐对比因此无法反映推理侧的真实差异。

关于语料的澄清：与 lab8 同语料**只是为了验证 softmax 实现正确**（阶段②已完成，eval 模式输出误差 0.0），不是正式实验的语料上限。实验的自变量是注意力类型，softmax 是对照组；两者使用同一份新语料、同一划分、同一超参，对照即成立。

## 任务一：更换更大语料

**责任人**：dxz（模块 B 数据管道 + 模块 C 对照实验）
**涉及文件**：`src/data.py`、`experiment.py`、`README.md`、`report-template.md`、`docs/results/`

TODO：

- [x] 选定并下载公开语料。推荐 Tiny Shakespeare（word-level，约 4 万行）：
  <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>
- [x] 记录语料 URL、行数、文件大小、许可证、下载日期，写入 README 数据章节；下载失败即报告，不编造来源
- [x] 确认句子数 ≥ 5000，保证按当前 token 流切 128 / 16 块时 `repeats == 1`（32 777 句，词表 11 473）
- [x] 词表在新语料全部句子上重建，记录 `vocab_size`；特殊 token 顺序不变
- [x] 句子级 80/20 划分（seed=42）保持，且先于任何 repeat 执行
- [x] 给 `pack_blocks` 加断言：正式实验 `repeats == 1`（smoke 模式可例外）
- [x] baseline 与 linear 使用同一份新语料、同一划分、同一 seed
- [x] 训练 128 块 / 验证 16 块 / $T \in \{128, 256, 512, 1024\}$ / `batch_size=16` / `epochs=20` 保持不变
- [x] 重跑全矩阵并覆盖 `docs/results/` 的旧图表与 `summary.csv`；报告注明「旧 tiny_corpus 结果作废」
- [x] 保留 `data/tiny_corpus.txt`，供 smoke 与 lab8 对齐复验使用，不删除
- [x] 下载完成后先向 dxz 报告 URL / 行数 / 许可证，确认后再继续

验收闸门：正式实验 `repeats == 1` 的断言生效，验证块内无重复文本；两组实验数据完全一致。

## 任务二：stateful 缓存推理

拆成两段，按接口契约并行开发：**递推核归 lhl，集成与实验归 dxz**。

### 任务 2a：递推接口与数值单测

**责任人**：lhl（模块 A）
**涉及文件**：`src/attention.py`、`tests/test_attention.py`
**环境**：`uv sync --frozen --extra cpu`，所有命令带 `--extra cpu`；本机无独显，不做 CUDA 测试

TODO：

- [x] 在 `src/attention.py` 新增 stateful 接口，不改动现有 `linear_attention` / `LinearAttention` 签名（`e52edcd`）
- [x] 特征映射、eps 位置、归一化分母与现有 `_causal_attention` 严格一致，不引入新超参
- [x] 数值一致性：逐步 `step` 拼出的输出与 `linear_attention(..., causal=True)` 全序列输出逐元素一致（float32 `atol=1e-5`，bfloat16 沿用现有口径）
- [x] 状态可加性：分两段喂入与一次喂入结果一致
- [x] 现有 80 项 CPU 测试全部通过，无回归；新测试写入 `tests/test_attention.py`（v4 全量已增至 150 passed / 10 CUDA）
- [x] 完成后报告接口签名、验证命令与通过数、精度口径，并给出 commit hash（`e52edcd`，由 lhl 交付）
- [x] 若需修改现有 `attention.py` 缺陷，先报告再动手；不得放宽原测试来让 `step` 通过（复查未发现需修改的缺陷）

### 任务 2b：generate 集成与推理对照

**责任人**：dxz（模块 B + C）
**涉及文件**：`src/models.py`、`tests/test_models.py`、`src/experiment.py`、`docs/results/`
**环境**：`uv sync --frozen --extra cu130`，所有命令带 `--extra cu130`

TODO：

- [x] `generate` 增加 `use_cache` 开关，默认 `True`；`False` 时走全前缀重算（`e52edcd`）
- [x] softmax baseline 配标准 KV cache
- [x] 硬闸门：同一 prompt、同一权重下，贪心解码 cached 与 full 输出逐 token 相同，写测试断言
- [x] lhl 接口未就绪前先做任务一与任务四；接口到位后再集成，不自行实现递推
- [x] 推理对照：生成长度 $T_{\text{gen}} \in \{64, 128, 256, 512\}$（显存不足可缩减并说明）（`benchmark.py` 取 64，batch ∈ {1, 4}）
- [x] 记录两种注意力的推理吞吐 tokens/s 与峰值显存，画图存 `docs/results/inference_*.png`（`inference_cache.png`、`inference_decode.png`，数值见报告 4.6）
- [x] 如实呈现结果；若缓存后 linear 无优势，照实写，不编造结论

验收闸门：cached 与 full 生成逐 token 一致；推理对照曲线与数据文件齐全。

## 任务五：三方基线与长序列（第三轮，v3；已由 v4 取代）

> v3 的三方图与 `outputs/benchmark_v3.csv` 保留归档，但「交叉 4096–8192」「8192 首次反超」等结论已收回；v4 以锁频与同会话配对重跑，结果见 `summary_v4.csv`。

**责任人**：dxz（模块 B/C）
**涉及文件**：`src/data.py`、`src/experiment.py`、`experiment.py`、`tests/test_experiment.py`、`README.md`、`report-template.md`、`docs/results/`
**动机**：上一轮 T≤1024 时 linear 全程慢于 SDPA，交叉点被输出投影掩盖；需要在更大 T 上让 $O(T)$ 与 $O(T^2)$ 的差别显形，并把「对论文口径」与「对现代实现」两条基线分开。

TODO：

- [x] 三方基线：linear / softmax-SDPA / softmax-explicit，T=128…4096，输出目录分开（`outputs/formal_v3_sdpa`、`outputs/formal_v3_explicit`）
- [x] `metrics.json` 记录 `precision`、`softmax_backend`、`chunk_size`、`linear_kernel`、`batch_size(_requested/_adapted)`、`train_blocks`/`val_blocks`
- [x] 长序列支持：`adaptive_block_count`（repeats==1 前提下只减块数：4096→64/16、8192→32/8、16384→16/4）与 `adaptive_batch_size`（16 384 token/步：2048→8、4096→4、8192→2、16384→1）
- [x] T=8192/16384 只测 linear 与 SDPA，各复跑一次评估热漂移（比值 1.336/1.339 与 1.827/1.735）
- [x] 三方吞吐图 `docs/results/three_way_throughput.png`：log-log、标注交叉点、explicit 超出实测范围用虚线 $O(T^2)$ 预测并注明「非实测」
- [x] 说明不测 explicit 的长序列理由：T=8192/batch2 峰值 11 592.9 MiB 溢出、8.84 s/步；T=16384/batch1 OOM
- [x] 推理侧强化：`benchmark_v3.csv` 覆盖 T=1024/2048/4096 × decode batch {1,4,8}，缓存字节与解码吞吐两张图
- [x] 结论口径：同会话比值（不跨目录混算）、端到端 6% 余量需限定、逐位可复现只主张 linear 组
- [x] 文档：README 与报告的结果/结论章节按 v3 数据整段重写

验收闸门：`repeats == 1` 断言未关闭且块数自适应生效；三方数据齐全；T=16384 在 8GB 卡跑通；两张推理图与三方图入库；`pytest -q` 全绿。

### 共享接口契约

两份实现按同一签名开发，签名不得擅自修改：

```python
@dataclass(frozen=True)
class LinearAttentionState:
    S: Tensor  # (N, H, D, Dv)，累积 Σφ(k)vᵀ
    z: Tensor  # (N, H, D)，累积 Σφ(k)

def init_linear_attention_state(
    batch_size, num_heads, feature_dim, value_dim, *, device, dtype
) -> LinearAttentionState: ...

def linear_attention_step(
    q, k, v, state, *, eps=1e-6
) -> tuple[Tensor, LinearAttentionState]:
    # q, k: (N, H, 1, D)   v: (N, H, 1, Dv)   返回 output (N, H, 1, Dv)
```

递推公式：

$$S_i = S_{i-1} + \phi(k_i) v_i^\top,\quad z_i = z_{i-1} + \phi(k_i),\quad y_i = \frac{\phi(q_i)^\top S_i}{\max(\phi(q_i)^\top z_i, \varepsilon)}$$

## 任务三：多 seed 重复实验

**责任人**：dxz（模块 C）
**涉及文件**：`experiment.py`、`docs/results/`、`report-template.md`

TODO：

- [x] `seed \in \{42, 43, 44\}` 各跑一次全矩阵，共 24 组
- [x] 每个 seed 使用独立 `--output-dir`（`formal_v2_s42` / `_s43` / `_s44`），禁止互相覆盖
- [x] 新增 `summary_multiseed.csv`：记录 `best_val_loss`、`steady_state_tokens_per_second`、`peak_memory_mib` 的均值±标准差
- [x] 不破坏现有 `summary.csv` 的列结构；新统计写入新文件
- [x] 报告中的数值统一用「均值±标准差」呈现，不再使用单次结果

## 任务四：smoke 汇总过滤

**责任人**：dxz（模块 C）
**涉及文件**：`src/experiment.py`、`tests/test_experiment.py`

TODO：

- [x] `discover_results` 增加 `include_smoke: bool = False`，默认跳过 `smoke=true` 的运行
- [x] 保留显式传参能力，不影响需要包含 smoke 的调用
- [x] 新增单测：smoke 与非 smoke 混放时，默认只返回非 smoke

## 协作边界

| 文件 | 责任人 | 说明 |
| --- | --- | --- |
| `src/attention.py` | lhl | 模块 A 唯一入口；dxz 不修改 |
| `tests/test_attention.py` | lhl | 数值单测；dxz 不修改 |
| `src/models.py` | dxz | 集成 `use_cache`，调用 lhl 接口 |
| `src/data.py` | dxz | 数据管道与语料切换 |
| `src/experiment.py` | dxz | 实验矩阵、汇总与绘图 |
| `README.md` / `report-template.md` | dxz | 实验结果与文档收尾 |

两人文件所有权互斥，可并行开发。提交均在本地进行；由 dxz 统一推送到 `origin/main`，其他人不要执行 push。

## 全量完成标准（v4 冻结后的实际状态）

- [x] `uv run --frozen --extra cu130 pytest -q` 全量通过：**150 passed**，含 10 项 CUDA 测试真实执行
- [x] cached 与 full `generate` 输出一致（任务 2b 闸门，`tests/test_models.py` 的 `torch.equal` 断言）
- [x] 正式实验 `repeats == 1`（任务一闸门）
- [x] 多 seed 已被 v4 的「3 轮同 seed + 同会话配对」取代；`summary_multiseed.csv` 随 v2 归档删除
- [x] v4 共 84 组：`docs/results/summary_v4.csv`（84 行）与 `summary_v4_ratios.csv`；三方图交叉点 4096、explicit 只画到 2048
- [x] README 与 `report-template.md` 以 v4 为唯一标准重写，版本沿革与遥测/explicit 局限如实记录
- [x] `git diff --check` 通过、`git status --short` 为空（提交后）
- [x] 只做本地 commit；push 前单独取得 dxz 明确授权（当前未推送）
