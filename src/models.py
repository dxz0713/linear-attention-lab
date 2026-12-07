"""TinyGPT 模型骨架与两种可替换的注意力核（softmax baseline / linear attention）。

控制变量约定（baseline 与 linear 只有注意力核不同）：
  - 学习式 token embedding + 学习式绝对位置 embedding（加性，对齐 lab8 ``TokenPositionEmbedding``）。
  - 注意力子层：联合 QKV 投影 ``nn.Linear(d_model, 3*d_model)``（带 bias）、多头拆分/合并、
    无 bias 的 ``out_proj``（对齐 lab8 ``MultiHeadSelfAttention``）。
  - dropout=0.1 只施加在两种模型共同的层上（pre-norm 结构）：注意力子层输出投影之后、
    FFN 子层输出之后各一处残差 dropout，FFN 内部 GELU 之后一处 dropout。
  - 两种模型都**不做**注意力权重 dropout。lab8 的 softmax 实现对注意力权重做了 dropout；
    线性注意力没有显式注意力权重，为保证两种模型结构对称，此处 baseline 同样不做权重 dropout，
    这是对 lab8 baseline 的一处有意偏离。
  - softmax baseline 使用 ``scores = QK^T / sqrt(d_k)``（lab8 同款）；线性注意力**不**做
    1/sqrt(d) 缩放（见 ``src/attention.py`` 的接口约定），缩放差异是核的一部分，由模型层统一管理。
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import LinearAttention
from .data import gpt_inputs_and_labels

__all__ = [
    "ATTENTION_NAMES",
    "MultiHeadSelfAttention",
    "SoftmaxAttention",
    "TinyGPT",
    "TokenPositionEmbedding",
    "TransformerBlock",
    "build_model",
    "init_transformer_weights",
    "scaled_dot_product_attention",
]

ATTENTION_NAMES = ("softmax", "linear")


def init_transformer_weights(module: nn.Module) -> None:
    """lab8 式初始化：Linear/Embedding ~ N(0, 0.02)，bias 置零，LayerNorm 置 1/0。"""

    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class TokenPositionEmbedding(nn.Module):
    """学习式 token embedding + 学习式绝对位置 embedding（加性）。"""

    def __init__(self, vocab_size: int, d_model: int, max_length: int, pad_id: int):
        super().__init__()
        if vocab_size <= 0 or d_model <= 0 or max_length <= 0:
            raise ValueError("vocab_size, d_model and max_length must be positive")
        if not 0 <= pad_id < vocab_size:
            raise ValueError("pad_id out of range")

        self.max_length = max_length
        self.token = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position = nn.Embedding(max_length, d_model)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be (N, T)")
        if input_ids.size(-1) > self.max_length:
            raise ValueError("sequence length exceeds max_length")

        positions = torch.arange(input_ids.size(-1), device=input_ids.device)
        return self.token(input_ids) + self.position(positions)


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    causal: bool = False,
    key_mask: Tensor | None = None,
    query_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """lab8 同款 ``softmax(QK^T / sqrt(d)) V``；布尔掩码 True 表示可见。

    Args:
        query: (N, H, Tq, D)。
        key: (N, H, Tk, D)。
        value: (N, H, Tk, Dv)。
        causal: True 时只允许 j <= i（要求 Tq == Tk）。
        key_mask: (N, Tk) 布尔，True 表示 key/value 有效。
        query_mask: (N, Tq) 布尔，False 对应的 query 行被完全掩码。

    Returns:
        ``(output, weights)``，形状分别为 (N, H, Tq, Dv) 与 (N, H, Tq, Tk)。
        被完全掩码的 query 行输出与权重严格为零（不是 NaN）。
    """

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key and value must be 4-D (N, H, T, d)")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query/key depth mismatch")
    if key.shape[:-2] != value.shape[:-2] or key.shape[-2] != value.shape[-2]:
        raise ValueError("key/value batch, head or sequence mismatch")
    if query.shape[:2] != key.shape[:2]:
        raise ValueError("query/key batch or head mismatch")
    if causal and query.shape[-2] != key.shape[-2]:
        raise ValueError("causal attention requires aligned query/key sequence lengths")

    batch, tq, tk = query.shape[0], query.shape[2], key.shape[2]
    visible = torch.ones(tq, tk, dtype=torch.bool, device=query.device).tril() if causal else None
    if key_mask is not None:
        _validate_mask(key_mask, "key_mask", batch, tk, query.device)
        # padding 的 key 对所有 query 不可见。
        visible = _and(visible, key_mask[:, None, None, :])
    if query_mask is not None:
        _validate_mask(query_mask, "query_mask", batch, tq, query.device)
        # padding 的 query 整行不可见，使其输出严格为零。
        visible = _and(visible, query_mask[:, None, :, None])

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    has_key = None
    if visible is not None:
        scores = scores.masked_fill(~visible, float("-inf"))
        # 完全掩码的 query 行输出严格为零，而不是 NaN；无 padding 时因果行至少看见自身。
        if key_mask is not None or query_mask is not None:
            has_key = visible.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~has_key, 0.0)

    weights = F.softmax(scores, dim=-1)
    if has_key is not None:
        weights = weights * has_key
    return torch.matmul(weights, value), weights


def _validate_mask(mask: Tensor, name: str, batch: int, length: int, device: torch.device) -> None:
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must be boolean (True means valid)")
    if mask.shape != (batch, length):
        raise ValueError(f"{name} must have shape (batch, {length})")
    if mask.device != device:
        raise ValueError(f"{name} must be on the same device as query")


def _and(current: Tensor | None, other: Tensor) -> Tensor:
    if current is None:
        return other
    return current & other


class SoftmaxAttention(nn.Module):
    """无参数的 softmax 注意力核，接口与 ``src.attention.LinearAttention`` 一致。"""

    def __init__(self, causal: bool = False):
        super().__init__()
        if not isinstance(causal, bool):
            raise TypeError("causal must be boolean")
        self.causal = causal

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        key_mask: Tensor | None = None,
        query_mask: Tensor | None = None,
    ) -> Tensor:
        output, _ = scaled_dot_product_attention(
            q, k, v, causal=self.causal, key_mask=key_mask, query_mask=query_mask
        )
        return output

    def extra_repr(self) -> str:
        return f"causal={self.causal}"


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力：联合 QKV 投影、多头拆分/合并、无 bias 输出投影。

    ``attention`` 只决定内部的核：``"softmax"`` 使用 :class:`SoftmaxAttention`，
    ``"linear"`` 使用 ``src.attention.LinearAttention``，二者均 ``causal=True`` 且无参数。
    对外接口统一为 ``forward(x, attention_mask)``；``attention_mask`` 为 (N, T) 布尔有效掩码，
    同时作为 ``key_mask`` 与 ``query_mask`` 传给核，因此 padding 的 query 输出严格为零。
    """

    def __init__(self, d_model: int, num_heads: int, attention: str = "softmax"):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model and num_heads must be positive and divisible")
        if attention not in ATTENTION_NAMES:
            raise ValueError(f"attention must be one of {ATTENTION_NAMES}, got {attention!r}")

        self.d_model = d_model
        self.num_heads = num_heads
        self.attention = attention
        self.head_dim = d_model // num_heads
        # 联合 QKV 投影（带 bias），与 lab8 一致。
        self.qkv = nn.Linear(d_model, 3 * d_model)
        # 无 bias：被完全掩码（padding）的 query 输出严格为零。
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.kernel: nn.Module = (
            LinearAttention(causal=True) if attention == "linear" else SoftmaxAttention(causal=True)
        )

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if x.ndim != 3:
            raise ValueError("x must be (N, T, d_model)")
        batch, seq_len, _ = x.shape
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != (batch, seq_len):
                raise ValueError("attention_mask must be (N, T)")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be boolean")

        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each: (N, H, T, head_dim)
        context = self.kernel(q, k, v, key_mask=attention_mask, query_mask=attention_mask)
        merged = context.transpose(1, 2).reshape(batch, seq_len, self.d_model)
        return self.out_proj(merged)

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, num_heads={self.num_heads}, attention={self.attention!r}"


class TransformerBlock(nn.Module):
    """pre-norm Transformer 块（因果语言模型）。

    结构：norm1 → attention → 残差 + dropout → 乘 mask（padding 保持为零）→ norm2 →
    FFN（GELU, d_ff, dropout）→ 残差 + dropout → 乘 mask。
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attention: str = "softmax",
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive")

        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, num_heads, attention=attention)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        x = x + self.dropout1(self.attention(self.norm1(x), attention_mask))
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)  # 保持 padding 位置为零

        x = x + self.dropout2(self.feed_forward(self.norm2(x)))
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)
        return x


class TinyGPT(nn.Module):
    """因果 Transformer 解码器，训练目标是预测下一个 token。

    ``attention`` 取 ``"softmax"``（baseline）或 ``"linear"``（线性注意力）。两种模型的
    可训练参数集合完全相同（核无参数），因此同一 seed 下初始参数逐张量相同。
    """

    def __init__(
        self,
        attention: str = "softmax",
        vocab_size: int = 1,
        pad_id: int = 0,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 128,
        max_length: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if attention not in ATTENTION_NAMES:
            raise ValueError(f"attention must be one of {ATTENTION_NAMES}, got {attention!r}")
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError("num_layers must be a positive integer")

        self.attention = attention
        self.pad_id = pad_id
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.max_length = max_length
        self.dropout_rate = dropout
        self.embedding = TokenPositionEmbedding(vocab_size, d_model, max_length, pad_id)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, attention=attention, dropout=dropout)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.token.weight  # 权重绑定

        self.apply(init_transformer_weights)
        with torch.no_grad():
            self.embedding.token.weight[pad_id].zero_()

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """返回 logits，形状 (N, T, vocab_size)。"""

        if input_ids.ndim != 2:
            raise ValueError("input_ids must be (N, T)")
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.lm_head(self.final_norm(x))

    def loss(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """下一个 token 预测的交叉熵，对有效 token 求均值（``ignore_index=-100``）。

        标签来源：``labels = input_ids 右移一位``，其中 pad 位置置 -100。显式传入
        ``attention_mask``（(N, T) 布尔，True 表示该位置的 token 有效）时：
          - 输入侧用 ``attention_mask[:, :-1]`` 屏蔽无效位置的输入；
          - 若某个位置的**下一个 token** 被掩掉（``attention_mask[:, 1:]`` 为 False），
            该位置的 label 也置为 -100，不计入 loss——与「loss 忽略 padding」一致，
            padding 及被掩掉的 token 既不作为输入，也不作为预测目标。
        若所有 label 都被忽略，抛出 ValueError。
        """

        inputs, labels, valid = gpt_inputs_and_labels(input_ids, self.pad_id)
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same shape as input_ids")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be boolean")
            valid = valid & attention_mask[:, :-1]
            labels = labels.masked_fill(~attention_mask[:, 1:], -100)
        if not (labels != -100).any():
            raise ValueError("input_ids contain no valid next-token target")
        logits = self.forward(inputs, valid)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int,
        do_sample: bool = False,
        eos_id: int | None = None,
    ) -> Tensor:
        """自回归生成，返回 ``prompt_ids`` 与新 token 拼接后的 (N, T') 张量。

        无缓存：每一步都对完整前缀（截断到最近 ``max_length`` 个 token）重新前向。
        ``do_sample=False`` 为贪心解码，结果确定；``eos_id`` 不为 None 且某个样本已生成
        ``<eos>`` 时该样本停止扩展。
        """

        if prompt_ids.ndim != 2 or prompt_ids.size(-1) == 0:
            raise ValueError("prompt_ids must be (N, T) with T > 0")
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")

        was_training = self.training
        self.eval()
        try:
            sequence = prompt_ids.clone()
            finished = torch.zeros(prompt_ids.size(0), dtype=torch.bool, device=prompt_ids.device)
            for _ in range(max_new_tokens):
                context = sequence[:, -self.max_length :]
                logits = self.forward(context)[:, -1, :]
                if do_sample:
                    next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                else:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                next_token = torch.where(
                    finished[:, None], torch.full_like(next_token, self.pad_id), next_token
                )
                sequence = torch.cat((sequence, next_token), dim=-1)
                if eos_id is not None:
                    finished = finished | (next_token.squeeze(-1) == eos_id)
                    if bool(finished.all()):
                        break
        finally:
            self.train(was_training)
        return sequence


def build_model(attention: str, **kwargs) -> TinyGPT:
    """按注意力类型构造 :class:`TinyGPT`，其余关键字参数原样透传。"""

    return TinyGPT(attention=attention, **kwargs)
