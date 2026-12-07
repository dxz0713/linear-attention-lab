"""用独立的 O(T²) 核注意力参考实现检查前向、梯度和可见性。"""

import copy

import pytest
import torch
from torch.nn import functional as F

from src.attention import (
    LinearAttention, elu_feature_map, init_linear_attention_state, linear_attention, linear_attention_step,
)


def make_inputs(tq=7, tk=None, dtype=torch.float64):
    generator = torch.Generator().manual_seed(42)
    tk = tq if tk is None else tk
    return tuple(
        torch.randn(shape, generator=generator, dtype=dtype)
        for shape in ((2, 3, tq, 4), (2, 3, tk, 4), (2, 3, tk, 5))
    )


def dense_reference(q, k, v, *, causal=False, key_mask=None, query_mask=None, eps=1e-6):
    # 只用于小规模正确性测试：显式构造核矩阵，再逐行归一化。
    scores = (F.elu(q) + 1) @ (F.elu(k) + 1).transpose(-2, -1)
    if causal:
        visible = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~visible, 0)
    if key_mask is not None:
        scores = scores.masked_fill(~key_mask[:, None, None, :], 0)
    weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(eps)
    result = weights @ v
    if query_mask is not None:
        result = result.masked_fill(~query_mask[:, None, :, None], 0)
    return result


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 3, 64])
@pytest.mark.parametrize("masked", [False, True])
def test_output_and_gradients_match_dense_kernel(causal, chunk_size, masked):
    q, k, v = (x.requires_grad_() for x in make_inputs())
    # 覆盖左/右 padding、中间空洞、全 padding 样本和 query/key 独立掩码。
    key_mask = torch.tensor([[False, False, True, True, False, True, False], [False] * 7])
    query_mask = torch.tensor([[True, False, True, True, True, False, False], [True] * 7])
    masks = dict(key_mask=key_mask, query_mask=query_mask) if masked else {}
    actual = linear_attention(q, k, v, causal=causal, chunk_size=chunk_size, **masks)
    expected = dense_reference(q, k, v, causal=causal, **masks)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    upstream = torch.randn(actual.shape, generator=torch.Generator().manual_seed(9), dtype=q.dtype)
    actual_grads = torch.autograd.grad(actual, (q, k, v), upstream)
    expected_grads = torch.autograd.grad(expected, (q, k, v), upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-10)
    if masked:
        assert torch.count_nonzero(actual[1]) == 0
        assert torch.count_nonzero(actual_grads[1][1]) == 0
        assert torch.count_nonzero(actual_grads[2][1]) == 0


@pytest.mark.parametrize("causal", [False, True])
def test_finite_difference_gradcheck(causal):
    generator = torch.Generator().manual_seed(42)
    inputs = tuple(
        torch.randn(1, 1, 3, 2, generator=generator, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    )
    assert torch.autograd.gradcheck(
        lambda q, k, v: linear_attention(q, k, v, causal=causal, chunk_size=2), inputs
    )


def test_causal_future_changes_cannot_affect_prefix_or_its_gradients():
    q, k, v = (x.requires_grad_() for x in make_inputs())
    out = linear_attention(q, k, v, causal=True, chunk_size=3)
    changed = [x.detach().clone() for x in (q, k, v)]
    for x in changed:
        x[:, :, 4:] = x[:, :, 4:] * -10 + 100
    other = linear_attention(*changed, causal=True, chunk_size=3)
    torch.testing.assert_close(out[:, :, :4], other[:, :, :4], rtol=0, atol=0)
    for grad in torch.autograd.grad(out[:, :, :4].sum(), (q, k, v)):
        assert torch.count_nonzero(grad[:, :, 4:]) == 0
    # 第一项必须包含自身；防止把因果掩码误写成严格下三角。
    torch.testing.assert_close(out[:, :, 0], v[:, :, 0], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("causal", [False, True])
def test_padding_nonfinite_values_are_ignored(causal):
    inputs = make_inputs()
    key_mask = torch.tensor([[True, False, True, False, True, False, False], [False] * 7])
    query_mask = torch.tensor([[False, True, True, True, True, False, False], [False] * 7])
    expected = dense_reference(*inputs, causal=causal, key_mask=key_mask, query_mask=query_mask)
    q, k, v = (x.clone().requires_grad_() for x in inputs)
    # 使用独立叶子，确保被屏蔽的 NaN/Inf 也不能污染反向。
    with torch.no_grad():
        q.masked_fill_(~query_mask[:, None, :, None], float("nan"))
        k.masked_fill_(~key_mask[:, None, :, None], float("inf"))
        v.masked_fill_(~key_mask[:, None, :, None], float("nan"))
    actual = linear_attention(q, k, v, causal=causal, key_mask=key_mask, query_mask=query_mask, chunk_size=3)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    grads = torch.autograd.grad(actual.square().sum(), (q, k, v))
    assert all(torch.isfinite(grad).all() for grad in grads)
    for grad, mask in zip(grads, (query_mask, key_mask, key_mask)):
        assert torch.count_nonzero(grad.masked_select(~mask[:, None, :, None])) == 0


def test_noncausal_cross_attention_and_noncontiguous_inputs():
    inputs = tuple(x.transpose(0, 1) for x in make_inputs(tq=3, tk=9))
    assert all(not x.is_contiguous() for x in inputs)
    actual = linear_attention(*inputs)
    assert actual.shape == (3, 2, 3, 5)
    torch.testing.assert_close(actual, dense_reference(*inputs), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_supported_dtypes_and_autocast(causal, dtype):
    inputs = tuple(x.requires_grad_() for x in make_inputs(dtype=dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = linear_attention(*inputs, causal=causal, chunk_size=3)
    assert actual.dtype == dtype
    expected = dense_reference(*(x.double() for x in inputs), causal=causal).to(dtype)
    tolerance = {torch.float16: 2e-3, torch.bfloat16: 2e-2, torch.float32: 2e-6, torch.float64: 1e-10}[dtype]
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(actual.float().square().mean(), inputs))


def test_feature_map_matches_elu_and_preserves_small_negative_features():
    x = torch.tensor([-100.0, -20.0, -2.0, 0.0, 2.0, 100.0], requires_grad=True)
    phi = elu_feature_map(x)
    torch.testing.assert_close(phi, F.elu(x) + 1, atol=1e-7, rtol=1e-6)
    assert phi[1] > 0  # float32 中直接 ELU(-20)+1 会被消减成零。
    grad, = torch.autograd.grad(phi.sum(), x)
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad, torch.where(x >= 0, 1, x.clamp(max=0).exp()))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("level", [-100.0, -20.0, 100.0])
def test_extreme_features_and_denominator_floor(causal, level):
    inputs = tuple(torch.full((1, 1, 5, 2), level, requires_grad=True) for _ in range(3))
    actual = linear_attention(*inputs, causal=causal, chunk_size=2)
    assert torch.isfinite(actual).all()
    grads = torch.autograd.grad(actual.sum(), inputs)
    assert all(torch.isfinite(grad).all() for grad in grads)


@pytest.mark.parametrize("causal", [False, True])
def test_eps_clamp_matches_reference_and_its_gradients(causal):
    q, k, v = (x.requires_grad_() for x in make_inputs())
    # 大 eps 强制全部分母进入 clamp 分支，检查该分支的数值与梯度。
    actual = linear_attention(q, k, v, causal=causal, eps=1e4, chunk_size=3)
    expected = dense_reference(q, k, v, causal=causal, eps=1e4)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    actual_grads = torch.autograd.grad(actual.sum(), (q, k, v))
    expected_grads = torch.autograd.grad(expected.sum(), (q, k, v))
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("length", [1, 128, 256, 512, 1024])
def test_planned_lengths_forward_backward_and_last_prefix(length):
    generator = torch.Generator().manual_seed(42)
    inputs = tuple(
        torch.randn(1, 4, length, 16, generator=generator, requires_grad=True)
        for _ in range(3)
    )
    actual = linear_attention(*inputs, causal=True)
    # 最后一个因果 query 的可见集合与非因果最后一项相同。
    full = linear_attention(*(x.detach() for x in inputs))
    torch.testing.assert_close(actual[:, :, -1], full[:, :, -1], rtol=1e-5, atol=1e-6)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(actual.square().mean(), inputs))


def test_module_wrapper():
    inputs = make_inputs()
    mask = torch.tensor([[True] * 5 + [False] * 2, [True] * 7])
    module = LinearAttention(causal=True, chunk_size=3)
    assert list(module.parameters()) == []
    actual = module(*inputs, key_mask=mask, query_mask=mask)
    expected = dense_reference(*inputs, causal=True, key_mask=mask, query_mask=mask)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("options, error", [
    ({"eps": 0}, ValueError), ({"eps": -1}, ValueError),
    ({"eps": float("nan")}, ValueError), ({"eps": float("inf")}, ValueError),
    ({"eps": True}, TypeError), ({"chunk_size": 0}, ValueError),
    ({"chunk_size": 1.5}, TypeError), ({"chunk_size": True}, TypeError),
    ({"causal": "yes"}, TypeError),
])
def test_invalid_options(options, error):
    with pytest.raises(error):
        linear_attention(*make_inputs(), **options)
    with pytest.raises(error):
        LinearAttention(**options)


@pytest.mark.parametrize("case", ["rank", "empty", "batch", "heads", "features", "length", "dtype", "integer"])
def test_invalid_qkv(case):
    q, k, v = make_inputs()
    if case == "rank":
        q = q[0]
    elif case == "empty":
        q = q[:, :, :0]
    elif case == "batch":
        k = k[:1]
    elif case == "heads":
        v = v[:, :1]
    elif case == "features":
        k = k[..., :3]
    elif case == "length":
        v = v[:, :, :4]
    elif case == "dtype":
        k = k.float()
    elif case == "integer":
        q, k, v = (x.long() for x in (q, k, v))
    with pytest.raises((ValueError, TypeError)):
        linear_attention(q, k, v)


def test_causal_rejects_unaligned_sequences():
    with pytest.raises(ValueError, match="aligned"):
        linear_attention(*make_inputs(tq=3, tk=7), causal=True)


@pytest.mark.parametrize("name", ["key_mask", "query_mask"])
@pytest.mark.parametrize("mask, error", [
    (torch.ones(2, 7), TypeError),
    (torch.ones(2, 1, 7, dtype=torch.bool), ValueError),
    (torch.ones(2, 6, dtype=torch.bool), ValueError),
    (torch.ones(2, 7, dtype=torch.bool, device="meta"), ValueError),
])
def test_invalid_masks(name, mask, error):
    with pytest.raises(error):
        linear_attention(*make_inputs(), **{name: mask})


def test_mismatched_qkv_devices():
    q, k, v = make_inputs()
    with pytest.raises(ValueError, match="same device"):
        linear_attention(q, k.to("meta"), v)


@pytest.mark.parametrize("eps", [1e-100, 1e100])
def test_eps_must_be_representable_in_accumulation_dtype(eps):
    with pytest.raises(ValueError, match="accumulation dtype"):
        linear_attention(*make_inputs(dtype=torch.float32), eps=eps)
    # 同一 eps 在 float64 中可表示，不应被全局硬编码为无效。
    assert torch.isfinite(linear_attention(*make_inputs(), eps=eps)).all()


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("seed", [0, 13, 42])
def test_float32_outputs_and_gradients_across_default_chunk_boundaries(causal, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = tuple(
        torch.randn(shape, generator=generator, requires_grad=True)
        for shape in ((2, 4, 129, 16), (2, 4, 129, 16), (2, 4, 129, 11))
    )
    mask = torch.rand(2, 129, generator=generator) > 0.25
    # 在默认块边界两侧插入 padding，并保留一个全空前缀。
    mask[0, :5] = False
    mask[:, 63:66] = False
    actual = linear_attention(*inputs, causal=causal, key_mask=mask, query_mask=mask)
    reference_inputs = tuple(x.detach().double().requires_grad_() for x in inputs)
    expected = dense_reference(*reference_inputs, causal=causal, key_mask=mask, query_mask=mask)
    torch.testing.assert_close(actual.double(), expected, rtol=2e-5, atol=2e-6)
    upstream = torch.randn(actual.shape, generator=generator)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, reference_inputs, upstream.double())
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad.double(), expected_grad, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("causal", [False, True])
def test_qkv_projection_and_optimizer_step_match_dense_reference(causal):
    # 仅做核的集成验收，不替代模块 B 的正式模型实现。
    with torch.random.fork_rng():
        torch.manual_seed(42)
        actual_layers = torch.nn.ModuleList([
            torch.nn.Linear(64, 3 * 64),
            torch.nn.Linear(64, 64, bias=False),
        ])
    reference_layers = copy.deepcopy(actual_layers)
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 129, 64, generator=generator)
    target = torch.randn(x.shape, generator=generator)
    valid = torch.arange(129)[None, :] < torch.tensor([90, 129])[:, None]

    def forward(layers, attention):
        # 联合 QKV 投影 -> 多头非连续视图 -> 核 -> 合并多头 -> 输出投影。
        q, k, v = layers[0](x).reshape(2, 129, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
        y = attention(q, k, v, causal=causal, key_mask=valid, query_mask=valid)
        return layers[1](y.transpose(1, 2).reshape(2, 129, 64))

    actual = forward(actual_layers, linear_attention)
    expected = forward(reference_layers, dense_reference)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert torch.count_nonzero(actual[0, 90:]) == 0
    actual_loss = (actual - target).square().masked_fill(~valid[:, :, None], 0).sum() / valid.sum()
    expected_loss = (expected - target).square().masked_fill(~valid[:, :, None], 0).sum() / valid.sum()
    actual_loss.backward()
    expected_loss.backward()
    for a, b in zip(actual_layers.parameters(), reference_layers.parameters()):
        assert a.grad is not None and torch.isfinite(a.grad).all()
        assert torch.count_nonzero(a.grad) > 0
        torch.testing.assert_close(a.grad, b.grad, rtol=3e-5, atol=3e-6)
    torch.optim.SGD(actual_layers.parameters(), lr=3e-3).step()
    torch.optim.SGD(reference_layers.parameters(), lr=3e-3).step()
    for a, b in zip(actual_layers.parameters(), reference_layers.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("causal", [False, True])
def test_maximum_planned_attention_shape(causal):
    # README 中 batch_size=16, H=4, T=1024, D=64/4 的真实核形状。
    generator = torch.Generator().manual_seed(42)
    inputs = tuple(
        torch.randn(16, 4, 1024, 16, generator=generator, requires_grad=True)
        for _ in range(3)
    )
    out = linear_attention(*inputs, causal=causal)
    assert out.shape == inputs[0].shape and torch.isfinite(out).all()
    for grad in torch.autograd.grad(out.square().mean(), inputs):
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA-enabled PyTorch and GPU")
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_outputs_and_gradients_match_dense_reference(causal, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("GPU does not support bfloat16")
    generator = torch.Generator().manual_seed(42)
    inputs = tuple(
        torch.randn(2, 4, 65, 16, generator=generator).to(device="cuda", dtype=dtype).requires_grad_()
        for _ in range(3)
    )
    key_mask = (torch.rand(2, 65, generator=generator) > 0.25).cuda()
    key_mask[0, :4] = False
    query_mask = key_mask.clone()
    query_mask[1, 7] = False
    with torch.autocast("cuda", dtype=dtype if dtype != torch.float32 else torch.float16):
        actual = linear_attention(*inputs, causal=causal, key_mask=key_mask, query_mask=query_mask)
    assert actual.is_cuda and actual.dtype == dtype
    reference_inputs = tuple(x.detach().double().requires_grad_() for x in inputs)
    expected = dense_reference(*reference_inputs, causal=causal, key_mask=key_mask, query_mask=query_mask)
    tolerance = {torch.float32: 3e-5, torch.float16: 3e-3, torch.bfloat16: 3e-2}[dtype]
    torch.testing.assert_close(actual.double(), expected, rtol=tolerance, atol=tolerance)
    upstream = torch.randn(actual.shape, generator=generator).to(device="cuda", dtype=dtype)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, reference_inputs, upstream.double())
    for a, b in zip(actual_grads, expected_grads):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a.double(), b, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("length,split", [(1, 0), (69, 36)])
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)])
def test_prefill_and_steps_match_whole_sequence(length, split, dtype, atol):
    q, k, v = make_inputs(tq=length, dtype=dtype)
    mask = torch.arange(length).unsqueeze(0).repeat(q.size(0), 1).remainder(5).ne(0)
    mask[0, 0] = True
    kernel = LinearAttention(causal=True)
    output, expected_state = kernel.prefill(q, k, v, mask=mask)
    state = init_linear_attention_state(2, 3, 4, 5, device=q.device, dtype=q.dtype)
    pieces = []
    if split:
        prefix, state = kernel.prefill(q[:, :, :split], k[:, :, :split], v[:, :, :split], mask=mask[:, :split])
        pieces.append(prefix)
    for position in range(split, length):
        token = slice(position, position + 1)
        result, state = linear_attention_step(
            q[:, :, token], k[:, :, token], v[:, :, token], state,
            key_mask=mask[:, token], query_mask=mask[:, token],
        )
        pieces.append(result)
    torch.testing.assert_close(torch.cat(pieces, dim=2), output, rtol=atol, atol=atol)
    assert state.S.dtype == state.z.dtype == torch.float32
    torch.testing.assert_close(state.S, expected_state.S, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state.z, expected_state.z, rtol=1e-5, atol=1e-5)
    assert expected_state.S.untyped_storage().nbytes() == expected_state.S.numel() * expected_state.S.element_size()
