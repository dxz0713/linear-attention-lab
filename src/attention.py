"""归一化线性注意力，参见 Katharopoulos et al. (ICML 2020), §3.2–3.3。

输入布局为 (batch, heads, sequence, features)。掩码 True 表示有效位置。
本模块只计算注意力，不包含 QKV 投影、位置编码或 dropout。
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = [
    "LinearAttention",
    "LinearAttentionState",
    "elu_feature_map",
    "init_linear_attention_state",
    "linear_attention",
    "linear_attention_step",
]

DEFAULT_CHUNK_SIZE = 32
LINEAR_KERNELS = ("chunked", "prefix")


@dataclass(frozen=True)
class LinearAttentionState:
    """每个样本和注意力头的前缀状态，序列长度不影响存储大小。"""

    S: Tensor
    z: Tensor


def _accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def init_linear_attention_state(
    batch_size: int,
    num_heads: int,
    feature_dim: int,
    value_dim: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> LinearAttentionState:
    shape = (batch_size, num_heads, feature_dim)
    options = {"device": device, "dtype": _accumulation_dtype(dtype)}
    return LinearAttentionState(torch.zeros((*shape, value_dim), **options), torch.zeros(shape, **options))


def elu_feature_map(x: Tensor) -> Tensor:
    """计算 φ(x) = ELU(x) + 1；负半轴用 exp 避免减一再加一的消减误差。

    半精度输入先提升到 float32，float64 输入保持原精度。
    """
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("feature map input must be a real floating-point tensor")
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    # clamp 防止 torch.where 未选中的 exp 分支在大正数处溢出。
    return torch.where(x >= 0, x + 1, x.clamp(max=0).exp())


def _validate_options(eps: float, chunk_size: int) -> None:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be a finite positive number")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be a positive integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")


def _validate_mask(mask: Tensor | None, tensor: Tensor, name: str) -> None:
    if mask is None:
        return
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must be boolean (True means valid)")
    if mask.shape != (tensor.shape[0], tensor.shape[2]):
        raise ValueError(f"{name} must have shape (batch, sequence)")
    if mask.device != tensor.device:
        raise ValueError(f"{name} must be on the same device as q, k, v")


def _validate_inputs(
    q: Tensor, k: Tensor, v: Tensor, causal: bool,
    key_mask: Tensor | None, query_mask: Tensor | None,
) -> None:
    if not isinstance(causal, bool):
        raise TypeError("causal must be boolean")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.ndim != 4 or any(size == 0 for size in tensor.shape):
            raise ValueError(f"{name} must have nonempty shape (batch, heads, sequence, features)")
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError(f"{name} must be a real floating-point tensor")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, v must be on the same device")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError("q, k, v must have the same dtype")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
        raise ValueError("q, k, v must have the same batch and head dimensions")
    if q.shape[-1] != k.shape[-1] or k.shape[2] != v.shape[2]:
        raise ValueError("q/k features and k/v sequence lengths must match")
    if causal and q.shape[2] != k.shape[2]:
        raise ValueError("causal attention requires aligned q/k sequence lengths")
    _validate_mask(key_mask, k, "key_mask")
    _validate_mask(query_mask, q, "query_mask")


def _causal_attention(
    q: Tensor, k: Tensor, v: Tensor, eps: float, chunk_size: int, *, return_state: bool = False,
) -> tuple[Tensor, LinearAttentionState | None]:
    """并行计算块内三角矩阵与来自前面块的贡献。"""
    batch, heads, length, _ = q.shape
    block_size = min(chunk_size, length)
    block_count = (length + block_size - 1) // block_size
    tail = block_count * block_size - length
    if tail:
        q = F.pad(q, (0, 0, 0, tail))
        k = F.pad(k, (0, 0, 0, tail))
        v = F.pad(v, (0, 0, 0, tail))

    q = q.reshape(batch, heads, block_count, block_size, -1)
    k = k.reshape(batch, heads, block_count, block_size, -1)
    v = v.reshape(batch, heads, block_count, block_size, -1)
    key_rows = k.transpose(-2, -1)
    local = (q @ key_rows).tril()
    numerator = local @ v
    denominator = local.sum(dim=-1, keepdim=True)
    state = None
    if block_count > 1:
        # 只扫描块末尾的状态。第一个块的历史为空，其余块使用上一块的前缀。
        kv_prefix = (key_rows @ v).cumsum(dim=2)
        key_prefix = k.sum(dim=3, keepdim=True).transpose(-2, -1).cumsum(dim=2)
        later_queries = q[:, :, 1:]
        numerator = torch.cat(
            (numerator[:, :, :1], numerator[:, :, 1:] + later_queries @ kv_prefix[:, :, :-1]), dim=2
        )
        denominator = torch.cat(
            (denominator[:, :, :1], denominator[:, :, 1:] + later_queries @ key_prefix[:, :, :-1]), dim=2
        )
        if return_state:
            state = LinearAttentionState(kv_prefix[:, :, -1].clone(), key_prefix[:, :, -1, :, 0].clone())
    elif return_state:
        state = LinearAttentionState((key_rows @ v).squeeze(2), k.sum(dim=3).squeeze(2))

    out = numerator / denominator.clamp_min(eps)
    return out.flatten(2, 3)[:, :, :length], state


def _mapped_inputs(
    q: Tensor, k: Tensor, v: Tensor, key_mask: Tensor | None, query_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    # 清理输入中的 padding，保证屏蔽位置的 NaN/Inf 不参与特征映射或反向传播。
    if query_mask is not None:
        invalid_queries = ~query_mask[:, None, :, None]
        q = q.masked_fill(invalid_queries, 0)
    if key_mask is not None:
        invalid_keys = ~key_mask[:, None, :, None]
        k = k.masked_fill(invalid_keys, 0)
        v = v.masked_fill(invalid_keys, 0)
    q, k = elu_feature_map(q), elu_feature_map(k)
    if key_mask is not None:
        k = k.masked_fill(invalid_keys, 0)
    if query_mask is not None:
        q = q.masked_fill(invalid_queries, 0)
    return q, k, v.to(q.dtype)


def _prefix_attention(q: Tensor, k: Tensor, v: Tensor, eps: float, chunk_size: int) -> Tensor:
    """原训练实现，供相同精度下的性能对照。"""
    kv_state = k.new_zeros((*k.shape[:2], k.size(-1), v.size(-1)))
    k_state = k.new_zeros((*k.shape[:2], k.size(-1)))
    outputs = []
    for qc, kc, vc in zip(q.split(chunk_size, 2), k.split(chunk_size, 2), v.split(chunk_size, 2)):
        kv_prefix = (kc.unsqueeze(-1) * vc.unsqueeze(-2)).cumsum(dim=2) + kv_state.unsqueeze(2)
        key_prefix = kc.cumsum(dim=2) + k_state.unsqueeze(2)
        numerator = (qc.unsqueeze(-2) @ kv_prefix).squeeze(-2)
        denominator = (qc * key_prefix).sum(dim=-1, keepdim=True)
        outputs.append(numerator / denominator.clamp_min(eps))
        kv_state, k_state = kv_prefix[:, :, -1], key_prefix[:, :, -1]
    return torch.cat(outputs, dim=2)


def _validate_eps(eps: float, dtype: torch.dtype) -> None:
    limits = torch.finfo(_accumulation_dtype(dtype))
    if not limits.tiny <= eps <= limits.max:
        raise ValueError("eps must be a normal finite value in the accumulation dtype")


def linear_attention_step(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    state: LinearAttentionState,
    *,
    eps: float = 1e-6,
    key_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
) -> tuple[Tensor, LinearAttentionState]:
    """写入一个 token 的贡献，再用更新后的状态计算当前输出。"""
    _validate_inputs(q, k, v, True, key_mask, query_mask)
    _validate_options(eps, 1)
    _validate_eps(eps, q.dtype)
    if q.size(2) != 1:
        raise ValueError("linear_attention_step requires exactly one token")
    output_dtype = q.dtype
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v = _mapped_inputs(q, k, v, key_mask, query_mask)
        key = k.squeeze(2)
        # baddbmm 在同一算子里完成秩一更新与已有状态的累加。
        batch, heads, _, dim = k.shape
        value_dim = v.size(-1)
        S = torch.baddbmm(
            state.S.reshape(batch * heads, dim, value_dim),
            k.reshape(batch * heads, dim, 1),
            v.reshape(batch * heads, 1, value_dim),
        ).view(batch, heads, dim, value_dim)
        z = state.z + key
        out = (q @ S) / (q * z.unsqueeze(2)).sum(dim=-1, keepdim=True).clamp_min(eps)
    return out.to(output_dtype), LinearAttentionState(S, z)


def linear_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = False,
    key_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
    eps: float = 1e-6,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    implementation: str = "chunked",
) -> Tensor:
    """计算 φ(Q)(φ(K)^T V) / [φ(Q) sum(φ(K))]，支持因果前缀。

    Args:
        q: (N, H, Tq, D)。
        k: (N, H, Tk, D)。
        v: (N, H, Tk, Dv)，允许 Dv 与 D 不同。
        causal: 仅允许 j <= i，包含当前位置；要求 Tq == Tk。
        key_mask: (N, Tk) 布尔张量，True 表示 key/value 有效。
        query_mask: (N, Tq) 布尔张量，False 对应输出严格为零。
            自注意力的 padding 通常给两个参数传入同一个有效位置掩码。
        eps: 用 clamp_min 限制分母；没有可见 key 的行输出为零。
        chunk_size: 因果前缀计算的分块大小，不改变注意力的可见范围。

    Returns:
        (N, H, Tq, Dv)，dtype 与输入相同。半精度在 float32 中累积，
        不应用 softmax 的 1/sqrt(D) 缩放，不接受任意成对注意力掩码。

    Notes:
        因果模式只保存块内注意力与块级前缀。固定块长时，注意力中间量随 T 线性增长。
        输入的有效位置必须为有限数值；被掩码位置的 NaN/Inf 会被清除。
    """
    _validate_options(eps, chunk_size)
    _validate_inputs(q, k, v, causal, key_mask, query_mask)
    if implementation not in LINEAR_KERNELS:
        raise ValueError(f"linear implementation must be one of {LINEAR_KERNELS}")
    output_dtype = q.dtype
    _validate_eps(eps, q.dtype)

    # 即使调用方开启 autocast，归约和矩阵乘法也使用至少 float32。
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v = _mapped_inputs(q, k, v, key_mask, query_mask)
        if causal:
            if implementation == "prefix":
                out = _prefix_attention(q, k, v, eps, chunk_size)
            else:
                out, _ = _causal_attention(q, k, v, eps, chunk_size)
        else:
            kv = k.transpose(-2, -1) @ v
            numerator = q @ kv
            denominator = (q * k.sum(dim=2, keepdim=True)).sum(dim=-1, keepdim=True)
            out = numerator / denominator.clamp_min(eps)
    return out.to(output_dtype)


class LinearAttention(nn.Module):
    """线性注意力核的无参数模块包装，投影与 dropout 由模型层负责。"""

    def __init__(
        self, *, causal: bool = False, eps: float = 1e-6, chunk_size: int = DEFAULT_CHUNK_SIZE,
        implementation: str = "chunked",
    ):
        super().__init__()
        _validate_options(eps, chunk_size)
        if not isinstance(causal, bool):
            raise TypeError("causal must be boolean")
        if implementation not in LINEAR_KERNELS:
            raise ValueError(f"linear implementation must be one of {LINEAR_KERNELS}")
        self.causal = causal
        self.eps = eps
        self.chunk_size = chunk_size
        self.implementation = implementation

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, *,
        key_mask: Tensor | None = None, query_mask: Tensor | None = None,
    ) -> Tensor:
        return linear_attention(
            q, k, v, causal=self.causal, key_mask=key_mask,
            query_mask=query_mask, eps=self.eps, chunk_size=self.chunk_size, implementation=self.implementation,
        )

    def prefill(
        self, q: Tensor, k: Tensor, v: Tensor, *, mask: Tensor | None = None,
    ) -> tuple[Tensor, LinearAttentionState]:
        """并行计算整段因果输出，同时返回解码所需的最终状态。"""
        _validate_inputs(q, k, v, True, mask, mask)
        _validate_eps(self.eps, q.dtype)
        output_dtype = q.dtype
        with torch.autocast(device_type=q.device.type, enabled=False):
            q, k, v = _mapped_inputs(q, k, v, mask, mask)
            out, state = _causal_attention(q, k, v, self.eps, self.chunk_size, return_state=True)
        assert state is not None
        return out.to(output_dtype), state

    def extra_repr(self) -> str:
        return f"causal={self.causal}, eps={self.eps}, chunk_size={self.chunk_size}"
