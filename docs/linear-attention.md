# 模块 A：方法、接口与交接

状态：2026-12-06，lhl 已完成核心实现与 CPU 数值验证。下一阶段由 dxz 接入模型、实现 baseline 和训练，再进行 GPU 对照实验。

## 论文依据与公式

主线为 Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020，[论文与引用信息](https://proceedings.mlr.press/v119/katharopoulos20a.html)、[论文 PDF](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf)。对应 §3.2 式 (5)、(7) 和 §3.3 式 (9)–(12)。

定义列向量特征映射 $\phi(x)=\mathrm{ELU}(x)+1$。非因果注意力先聚合所有有效 key/value：

$$
S=\sum_j m_j\phi(k_j)v_j^\top,\qquad z=\sum_j m_j\phi(k_j),
\qquad y_i=\frac{\phi(q_i)^\top S}{\max(\phi(q_i)^\top z,\epsilon)}.
$$

$m_j\in\{0,1\}$ 为 key 有效位置掩码。分母是归一化所必需的，省略它会改变模型。

因果版本只允许 $j\le i$，包含当前位置：

$$
S_i=S_{i-1}+m_i\phi(k_i)v_i^\top,\qquad
z_i=z_{i-1}+m_i\phi(k_i),\qquad
y_i=\frac{\phi(q_i)^\top S_i}{\max(\phi(q_i)^\top z_i,\epsilon)}.
$$

初始 $S_0,z_0$ 为零。整段实现并行计算块内三角核矩阵，并在块级汇总上做前缀扫描。缓存解码每步更新 $S,z$ 后计算当前输出。query 无效或可见前缀无有效 key 时输出为零。

该核与 softmax 使用不同的相似度。单测对照显式构造 $A_{ij}=\phi(q_i)^\top\phi(k_j)$ 的二次复杂度实现，验证重排计算、掩码及其梯度；训练后的 loss、吞吐和显存才与 softmax baseline 比较。

## 接口

实现位置：`src/attention.py`。

```python
import torch
from src.attention import LinearAttention, linear_attention

q = torch.randn(2, 4, 128, 16)  # N, H, T, D
k = torch.randn_like(q)
v = torch.randn_like(q)
valid = torch.arange(128)[None, :] < torch.tensor([100, 128])[:, None]

y = linear_attention(q, k, v, causal=True,
                     key_mask=valid, query_mask=valid)
kernel = LinearAttention(causal=True)  # 同一计算的 nn.Module 包装，无训练参数
y = kernel(q, k, v, key_mask=valid, query_mask=valid)
```

| 参数或返回值 | 约定 |
| --- | --- |
| Q / K / V | `(N,H,Tq,D)` / `(N,H,Tk,D)` / `(N,H,Tk,Dv)`；同设备、同 dtype，允许非连续张量 |
| 返回值 | `(N,H,Tq,Dv)`，保持输入 dtype |
| `causal` | 默认 False；为 True 时要求 Tq=Tk，按同起点的自注意力前缀对齐 |
| `key_mask` | `(N,Tk)`，布尔 True 为有效 key/value；False 不计入分子和分母 |
| `query_mask` | `(N,Tq)`，布尔 True 为有效 query；False 输出为零 |
| `eps` | 默认 `1e-6`；使用分母下界 `clamp_min`，值必须为累积 dtype 中可表示的有限正规正数 |
| `chunk_size` | 默认 32，控制因果计算的块大小 |

掩码只允许上述二维形状，不自动广播。自注意力 padding 应给两个 mask 传入同一个有效位置掩码；只传 key mask 不会屏蔽相应 query。若外部 API 使用 True 表示 padding，接入时需要取反。

支持 float16、bfloat16、float32、float64。半精度先提升到 float32，归约与乘法关闭 autocast；float64 保持双精度。负半轴直接计算 `exp(x)`，避免 `ELU(x)+1` 在较大负数处的消减误差。先清除被掩码输入，再做特征映射与外积，因此 padding 中的 NaN/Inf 不会污染有效输出或梯度；有效位置须为有限值。

## 集成边界

- 模型层负责联合 QKV 投影、多头拆分与合并，以及无 bias 的输出投影；当前注意力核没有参数。
- 不额外应用 softmax 的 `1/sqrt(D)` 缩放。不要把 softmax 或 attention 权重 dropout 直接插入本核；如需 dropout，可在两种模型的共同层上统一应用并记录位置。
- 仅支持 padding 与标准因果掩码。不接受任意 `(Tq,Tk)` 成对掩码；任意掩码通常无法复用上述聚合。
- `LinearAttention.prefill` 返回整段输出及末尾的 `LinearAttentionState`，后续 token 由 `linear_attention_step` 消费。状态形状为 `S: (N,H,D,Dv)`、`z: (N,H,D)`，低精度输入使用 FP32 状态。可用 `init_linear_attention_state` 从零状态开始。
- 位置编码由模型层统一选择。为控制变量，可先让两组都使用相同的加性位置编码；若采用 RoPE，应另行明确特征映射前后的处理并测试，不在核心中隐式旋转特征。
- 数据来源、划分和 token 化由模块 B 确定；保持同一划分、seed=42，防止 repeat 后再划分造成训练/验证泄漏。

## 复杂度与限制

设特征维 D、value 维 Dv 固定，非因果和因果计算量均为 $O(NHTDD_v)$，未构造完整的 $T\times T$ 注意力矩阵。非因果额外聚合状态为 $O(NHDD_v)$，另需保存输入、特征与输出。

块大小记为 $C$。块内矩阵占用 $O(NHTC)$，块级前缀状态占用 $O(NH\lceil T/C\rceil (DD_v + D))$。训练由 PyTorch autograd 反传。缓存解码每层保存 $O(NH(DD_v + D))$ 的注意力状态。RTX 4060 的实测按 [README 验收命令](../README.md#rtx-4060-模型优化验收)运行。

## 验证记录

2026-12-06 本机 CPU 环境：Python 3.15.2、PyTorch 2.15.0+cpu、uv 0.13.6；未使用 CUDA。依赖来自仓库现有 `uv.lock`，未改动锁文件。

```powershell
uv sync --frozen --extra cpu
uv run --frozen --extra cpu pytest -q
uv run --frozen --extra cpu python train.py --help
```

单测覆盖：

- 非因果与因果输出及 Q/K/V 梯度，对照独立的稠密核实现；分块大小 1、3、64，包括跨块梯度。
- 双精度有限差分 `gradcheck`；修改未来 Q/K/V 不影响前缀，前缀对未来输入的梯度严格为零。
- 左/右 padding、中间空洞、query/key 分开屏蔽、全 padding 样本、空有效前缀、padding 中 NaN/Inf 的前向与梯度隔离。
- 单 token、自身可见、非因果交叉注意力、不同 value 维度、非连续输入。
- 四种浮点 dtype、CPU autocast、极端特征、分母下界的输出和梯度、非法形状与配置的报错。
- T=128、256、512、1024，H=4、D=Dv=16 的 CPU 前后向有限值 smoke；此项不构成训练性能或模型质量实验。
- 多随机种子、float32、T=129、默认块大小 64，检查两个块边界附近 padding 的全序列输出与 Q/K/V 梯度。
- 真实联合 QKV 投影、多头拆分与合并、无 bias 输出投影的接入；对照稠密核的参数梯度和一次 SGD 更新。
- 计划中最大核形状 `(16,4,1024,16)` 的非因果/因果 CPU 前后向，输出与梯度均为有限值。

交接复查结果：`80 passed, 6 skipped`。6 项为新增的 CUDA 条件测试，当前 CPU 环境不能执行，已明确跳过。`git diff --check` 通过。训练入口的 `--help` 已通过检查。

GPU、真实训练数据、loss 曲线、tokens/s 与峰值显存均尚未验证，不填写实验结果。`train.py` 当前仍为参数解析骨架。

### GPU 验收记录（dxz，2026-12-07）

环境：NVIDIA GeForce RTX 4060 Laptop GPU（8GB），驱动 621.47；Python 3.11.18；PyTorch 2.14.1+cu130，CUDA 13.0。依赖来自仓库现有 `uv.lock`（`uv sync --frozen --extra cu130`），未改动锁文件。

```powershell
uv run --frozen --extra cu130 python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
uv run --frozen --extra cu130 pytest -q -m cuda -rs
uv run --frozen --extra cu130 pytest -q -rs
```

结果：`pytest -q -m cuda -rs` 为 `6 passed, 80 deselected`，6 项 CUDA 条件测试（float32 / float16 / bfloat16 × 非因果 / 因果，对照 float64 稠密核的输出与梯度）在 GPU 上真实执行而非跳过；全量 `86 passed`，与上文 CPU 记录的 `80 passed, 6 skipped` 合计一致。逐行复核 `src/attention.py` 未发现缺陷，实现与测试均未修改。模块 A 验收通过，后续模块 B / C 基于此版本接入。

## 交接验收

模块 A 的 CPU 正确性与投影层接入检查已通过，可以交给 dxz 继续模块 B。函数签名、布尔掩码含义及归一化约定以本文与 `src/attention.py` 为准；无需 CUDA 扩展或额外库。

dxz 在 RTX 4060 上拉取 main 后，先安装仓库锁定的 GPU 依赖并检查 CUDA 可用性：

```powershell
uv sync --frozen --extra cu130
uv run --frozen --extra cu130 python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
```

CUDA 可用性检查通过后，运行：

```powershell
uv run --frozen --extra cu130 pytest -q -m cuda -rs
uv run --frozen --extra cu130 pytest -q -rs
```

GPU 条件测试直接在 CUDA 上执行，覆盖 float32、float16、bfloat16，非因果与跨块因果计算、padding、autocast，以及对照 float64 稠密核的输出与梯度。支持这些 dtype 的设备应执行全部 6 项 CUDA 测试；若 CUDA 测试全部跳过，GPU 尚未验收，不能将 CPU 测试通过当作 GPU 验证。

正式模型还需由模块 B 验证：统一 baseline/linear 接口、loss 中忽略 padding、位置编码、数据划分、checkpoint 与生成接口。这里的投影测试只证明注意力核可以接入可训练参数，未验证完整 TinyGPT 或正式训练收敛。

### v4 复验记录（dxz，2026-12-07）

v4 正式实验（锁 SM 2550 MHz / mem 8001 MHz，3 轮共 84 组）在同一 RTX 4060 上完成。环境与上文一致：Python 3.11.18、PyTorch 2.14.1+cu130、CUDA 13.0，依赖来自 `uv.lock`（`uv sync --frozen --extra cu130`），未改动锁文件。

```powershell
uv run --frozen --extra cu130 pytest -q -m cuda -rs
uv run --frozen --extra cu130 pytest -q
```

结果：`pytest -q -m cuda -rs` 为 **10 passed**；全量 **150 passed**。CUDA 测试从模块 A 交付时的 6 项增至 10 项，新增 4 项覆盖 `LinearAttentionState` / `linear_attention_step` 的递推与缓存生成；全部在 GPU 上真实执行，无跳过。`src/attention.py` 自 lhl 交付的 `e52edcd` 后未再修改；递推接口的数值一致性与状态可加性由 `tests/test_attention.py` 覆盖，cached 与 full `generate` 逐 token 一致由 `tests/test_models.py` 的 `torch.equal` 断言覆盖。模块 A 在 v4 口径下复验通过。
