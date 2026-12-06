"""归一化线性注意力，参见 Katharopoulos et al. (ICML 2020), §3.2–3.3。

输入布局为 (batch, heads, sequence, features)。掩码 True 表示有效位置。
本模块只计算注意力，不包含 QKV 投影、位置编码或 dropout。
"""

import math

import torch
from torch import Tensor, nn

__all__ = ["elu_feature_map", "linear_attention", "LinearAttention"]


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
    q: Tensor, k: Tensor, v: Tensor, eps: float, chunk_size: int,
) -> Tensor:
    """分块前缀扫描，避免一次构造整个 (N,H,T,D,Dv) 外积张量。"""
    kv_state = k.new_zeros((*k.shape[:2], k.shape[-1], v.shape[-1]))
    k_state = k.new_zeros((*k.shape[:2], k.shape[-1]))
    outputs = []
    for start in range(0, q.shape[2], chunk_size):
        stop = start + chunk_size
        qc, kc, vc = q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop]
        kv_prefix = (kc.unsqueeze(-1) * vc.unsqueeze(-2)).cumsum(dim=2)
        kv_prefix = kv_prefix + kv_state.unsqueeze(2)
        k_prefix = kc.cumsum(dim=2) + k_state.unsqueeze(2)
        numerator = (qc.unsqueeze(-2) @ kv_prefix).squeeze(-2)
        denominator = (qc * k_prefix).sum(dim=-1, keepdim=True)
        outputs.append(numerator / denominator.clamp_min(eps))
        # 不做原地更新或 detach，跨块梯度必须传回之前的 K/V。
        kv_state = kv_prefix[:, :, -1]
        k_state = k_prefix[:, :, -1]
    return torch.cat(outputs, dim=2)


def linear_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    causal: bool = False,
    key_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
    eps: float = 1e-6,
    chunk_size: int = 64,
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
        不构造 Tq×Tk 的注意力矩阵。因果模式使用原生 autograd，训练时
        仍需保留 O(N H T D Dv) 前缀中间量；没有实现论文的定制反向内核。
        输入的有效位置必须为有限数值；被掩码位置的 NaN/Inf 会被清除。
    """
    _validate_options(eps, chunk_size)
    _validate_inputs(q, k, v, causal, key_mask, query_mask)
    output_dtype = q.dtype
    accumulation_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    limits = torch.finfo(accumulation_dtype)
    if not limits.tiny <= eps <= limits.max:
        raise ValueError("eps must be a normal finite value in the accumulation dtype")
    # 在特征映射与外积之前屏蔽 padding，避免 0 * NaN 污染有效 token。
    if query_mask is not None:
        q = q.masked_fill(~query_mask[:, None, :, None], 0)
    if key_mask is not None:
        invalid_keys = ~key_mask[:, None, :, None]
        k = k.masked_fill(invalid_keys, 0)
        v = v.masked_fill(invalid_keys, 0)

    # 即使调用方开启 autocast，归约和矩阵乘法也使用至少 float32。
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k = elu_feature_map(q), elu_feature_map(k)
        v = v.to(q.dtype)
        if key_mask is not None:
            k = k.masked_fill(invalid_keys, 0)
        if query_mask is not None:
            q = q.masked_fill(~query_mask[:, None, :, None], 0)
        if causal:
            out = _causal_attention(q, k, v, eps, chunk_size)
        else:
            kv = k.transpose(-2, -1) @ v
            numerator = q @ kv
            denominator = (q * k.sum(dim=2, keepdim=True)).sum(dim=-1, keepdim=True)
            out = numerator / denominator.clamp_min(eps)
    return out.to(output_dtype)


class LinearAttention(nn.Module):
    """线性注意力核的无参数模块包装，投影与 dropout 由模型层负责。"""

    def __init__(self, *, causal: bool = False, eps: float = 1e-6, chunk_size: int = 64):
        super().__init__()
        _validate_options(eps, chunk_size)
        if not isinstance(causal, bool):
            raise TypeError("causal must be boolean")
        self.causal = causal
        self.eps = eps
        self.chunk_size = chunk_size

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, *,
        key_mask: Tensor | None = None, query_mask: Tensor | None = None,
    ) -> Tensor:
        return linear_attention(
            q, k, v, causal=self.causal, key_mask=key_mask,
            query_mask=query_mask, eps=self.eps, chunk_size=self.chunk_size,
        )

    def extra_repr(self) -> str:
        return f"causal={self.causal}, eps={self.eps}, chunk_size={self.chunk_size}"
