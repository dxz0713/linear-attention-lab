"""linear-attention-lab 的线性注意力核心接口。"""

from .attention import LinearAttention, elu_feature_map, linear_attention

__all__ = ["LinearAttention", "elu_feature_map", "linear_attention"]
