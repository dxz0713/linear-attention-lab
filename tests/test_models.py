"""模型集成测试：两种注意力核共用同一骨架、softmax 核对照参考实现、padding 隔离与生成。"""

import math

import pytest
import torch
from torch.nn import functional as F

import src.attention
from src.attention import linear_attention
from src.data import gpt_inputs_and_labels
from src.models import (
    MultiHeadSelfAttention,
    SoftmaxAttention,
    TinyGPT,
    build_model,
    scaled_dot_product_attention,
)

ATTENTIONS = ("softmax", "linear")
SMALL = dict(
    vocab_size=37, pad_id=0, d_model=16, num_heads=2, num_layers=2, d_ff=32,
    max_length=24, dropout=0.1,
)


def small_model(attention: str, seed: int = 0, **overrides) -> TinyGPT:
    """同 seed 下构建的小模型；两种 attention 的参数完全相同。"""

    torch.manual_seed(seed)
    return build_model(attention, **{**SMALL, **overrides})


def random_ids(batch: int = 3, length: int = 12, seed: int = 1) -> torch.Tensor:
    """无 padding 的随机 token 块，不含 pad_id=0。"""

    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, SMALL["vocab_size"], (batch, length), generator=generator)


def right_padded(ids: torch.Tensor, pad_lengths: tuple[int, ...], pad_id: int = 0) -> torch.Tensor:
    """为每个样本在右侧追加不同长度的 padding。"""

    width = ids.size(1) + max(pad_lengths)
    padded = torch.full((ids.size(0), width), pad_id, dtype=ids.dtype)
    for row, extra in enumerate(pad_lengths):
        padded[row, : ids.size(1)] = ids[row]
        padded[row, ids.size(1) : ids.size(1) + extra] = pad_id
    return padded


@pytest.mark.parametrize("attention", ATTENTIONS)
def test_models_share_the_same_interface(attention):
    model = small_model(attention).eval()
    ids = random_ids()
    with torch.no_grad():
        logits = model(ids)
        loss = model.loss(ids)
    assert logits.shape == (*ids.shape, SMALL["vocab_size"])
    assert logits.dtype == torch.float32
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert isinstance(model.blocks[0].attention.kernel, torch.nn.Module)
    assert model.lm_head.bias is None
    assert model.blocks[0].attention.out_proj.bias is None
    assert model.blocks[0].attention.qkv.bias is not None
    assert model.lm_head.weight is model.embedding.token.weight


def test_same_seed_gives_identical_initial_parameters_for_both_models():
    softmax = small_model("softmax", seed=42)
    linear = small_model("linear", seed=42)
    assert list(softmax.state_dict()) == list(linear.state_dict())
    for name, tensor in softmax.state_dict().items():
        assert torch.equal(tensor, linear.state_dict()[name]), name
    assert sum(p.numel() for p in softmax.parameters()) == sum(p.numel() for p in linear.parameters())


def test_softmax_attention_matches_explicit_reference():
    generator = torch.Generator().manual_seed(3)
    q = torch.randn(2, 3, 6, 4, generator=generator, dtype=torch.float64)
    k = torch.randn(2, 3, 6, 4, generator=generator, dtype=torch.float64)
    v = torch.randn(2, 3, 6, 5, generator=generator, dtype=torch.float64)
    # 左 padding、中间空洞、全掩码行（最后一条样本的 query 0 看不到任何 key）。
    key_mask = torch.tensor(
        [[False, True, True, True, True, True], [True, True, False, True, True, True]]
    )
    query_mask = torch.tensor([[True, True, True, False, True, True], [False, False, True, True, True, True]])

    for causal in (False, True):
        output, weights = scaled_dot_product_attention(
            q, k, v, causal=causal, key_mask=key_mask, query_mask=query_mask
        )
        expected_out, expected_weights = explicit_softmax_reference(
            q, k, v, causal, key_mask, query_mask
        )
        torch.testing.assert_close(output, expected_out, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(weights, expected_weights, rtol=1e-12, atol=1e-12)
        has_key = (weights != 0).any(-1)
        torch.testing.assert_close(weights[has_key].sum(-1), torch.ones(int(has_key.sum()), dtype=q.dtype))
        assert torch.count_nonzero(output[~has_key]) == 0
        assert torch.count_nonzero(weights[~has_key]) == 0
        module_out = SoftmaxAttention(causal=causal)(q, k, v, key_mask=key_mask, query_mask=query_mask)
        torch.testing.assert_close(module_out, output, rtol=0, atol=0)
        sdpa_out = SoftmaxAttention(causal=causal, backend="sdpa")(q, k, v, key_mask=key_mask, query_mask=query_mask)
        torch.testing.assert_close(sdpa_out, output, rtol=1e-12, atol=1e-12)


def explicit_softmax_reference(q, k, v, causal, key_mask, query_mask):
    """逐行显式计算 softmax(QK^T / sqrt(d)) V，不使用 masked_fill。"""

    batch, heads, tq, _ = q.shape
    tk = k.shape[2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    out = torch.zeros(batch, heads, tq, v.shape[-1], dtype=q.dtype)
    weights = torch.zeros(batch, heads, tq, tk, dtype=q.dtype)
    for n in range(batch):
        for h in range(heads):
            for i in range(tq):
                visible = torch.ones(tk, dtype=torch.bool)
                if causal:
                    visible &= torch.arange(tk) <= i
                if key_mask is not None:
                    visible &= key_mask[n]
                if query_mask is not None and not query_mask[n, i]:
                    visible[:] = False
                if not visible.any():
                    continue
                row = scores[n, h, i, visible]
                weight = torch.exp(row - row.max())
                weight = weight / weight.sum()
                weights[n, h, i, visible] = weight
                out[n, h, i] = weight @ v[n, h, visible]
    return out, weights


def test_softmax_attention_without_masks_matches_plain_formula():
    generator = torch.Generator().manual_seed(5)
    q, k, v = (torch.randn(2, 2, 5, 4, generator=generator, dtype=torch.float64) for _ in range(3))
    output, weights = scaled_dot_product_attention(q, k, v)
    expected = torch.softmax(q @ k.transpose(-2, -1) / 2.0, dim=-1) @ v
    torch.testing.assert_close(output, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, 5, dtype=q.dtype))


def test_linear_model_calls_the_shared_kernel(monkeypatch):
    calls = []
    original = src.attention.linear_attention

    def counting_kernel(*args, **kwargs):
        calls.append(kwargs.get("causal"))
        return original(*args, **kwargs)

    monkeypatch.setattr(src.attention, "linear_attention", counting_kernel)
    linear = small_model("linear").eval()
    softmax = small_model("softmax").eval()
    ids = random_ids()
    with torch.no_grad():
        linear(ids)
        assert calls == [True] * SMALL["num_layers"]
        softmax(ids)
        assert calls == [True] * SMALL["num_layers"]
    # 线性核不应用 softmax 的 1/sqrt(d) 缩放：对照未缩放的稠密核。
    torch.manual_seed(11)
    q, k, v = (torch.randn(1, 1, 4, 3, dtype=torch.float64) for _ in range(3))
    phi = lambda x: F.elu(x) + 1
    kernel = (phi(q) @ phi(k).transpose(-2, -1)).tril()
    expected = (kernel / kernel.sum(-1, keepdim=True)) @ v
    torch.testing.assert_close(linear_attention(q, k, v, causal=True), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("attention", ATTENTIONS)
def test_padding_does_not_change_valid_logits(attention):
    model = small_model(attention).eval()
    plain = random_ids(batch=2, length=10, seed=7)
    padded = right_padded(plain, pad_lengths=(0, 4))
    with torch.no_grad():
        logits_plain = model(plain)
        logits_padded = model(padded, padded.ne(0))
        logits_auto = model(padded)
    torch.testing.assert_close(logits_padded[0, :10], logits_plain[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits_padded[1, :10], logits_plain[1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits_auto, logits_padded, rtol=0, atol=0)
    assert torch.isfinite(logits_padded).all()


@pytest.mark.parametrize("attention", ATTENTIONS)
def test_loss_ignores_padding_and_padding_embedding_gradient_is_zero(attention):
    model = small_model(attention).eval()  # 关闭 dropout，手工前向才能逐位对照
    plain = random_ids(batch=2, length=10, seed=9)
    padded = right_padded(plain, pad_lengths=(3, 6))
    mask = padded.ne(0)

    loss = model.loss(padded, mask)
    inputs, labels, valid = gpt_inputs_and_labels(padded, 0)
    assert torch.equal(valid, mask[:, :-1])
    assert (labels[~mask[:, 1:]] == -100).all()
    logits = model(inputs, valid)
    expected = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    torch.testing.assert_close(loss, model.loss(plain), rtol=1e-5, atol=1e-6)

    model.zero_grad()
    embedded = model.embedding(inputs)
    embedded.retain_grad()
    x = embedded
    for block in model.blocks:
        x = block(x, valid)
    logits = model.lm_head(model.final_norm(x))
    F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100).backward()
    # padding 位置的嵌入梯度严格为零，有效位置的梯度非零。
    assert torch.count_nonzero(embedded.grad[~valid]) == 0
    assert torch.count_nonzero(embedded.grad[valid]) > 0
    assert torch.equal(model.embedding.token.weight[0], torch.zeros(SMALL["d_model"]))


@pytest.mark.parametrize("attention", ATTENTIONS)
def test_generate_is_greedy_deterministic(attention):
    model = small_model(attention)
    model.train()
    prompt = random_ids(batch=2, length=6, seed=13)
    first = model.generate(prompt, max_new_tokens=7)
    second = model.generate(prompt, max_new_tokens=7)
    assert first.shape == (2, 6 + 7)
    assert torch.equal(first, second)
    assert torch.equal(first[:, :6], prompt)
    assert first.dtype == torch.long
    assert model.training  # generate 不改变原有的 train/eval 状态
    # 截断到 max_length 的上下文窗口：长提示词也不会越界。
    long_prompt = random_ids(batch=1, length=SMALL["max_length"] + 4, seed=17)
    assert model.generate(long_prompt, 3).shape == (1, SMALL["max_length"] + 7)
    sampled_a = model.generate(prompt, 5, do_sample=True)
    sampled_b = model.generate(prompt, 5, do_sample=True)
    assert sampled_a.shape == sampled_b.shape == (2, 11)


@pytest.mark.parametrize("attention", ATTENTIONS)
def test_explicit_attention_mask_drops_masked_targets_from_loss(attention):
    """显式 attention_mask：被掩掉的下一个 token 不作为预测目标（label 置 -100）。"""

    model = small_model(attention).eval()
    ids = random_ids(batch=2, length=12, seed=23)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, 4] = False  # 位置 3 的目标被掩掉；位置 4 的输入被掩掉
    mask[1, 7:] = False

    inputs, labels, valid = gpt_inputs_and_labels(ids, 0)
    expected_labels = labels.masked_fill(~mask[:, 1:], -100)
    assert expected_labels[0, 3] == -100 and labels[0, 3] != -100
    assert (expected_labels[1, 6:] == -100).all()
    expected_valid = valid & mask[:, :-1]
    logits = model(inputs, expected_valid)
    expected = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), expected_labels.reshape(-1), ignore_index=-100
    )
    torch.testing.assert_close(model.loss(ids, mask), expected, rtol=0, atol=0)
    # 修改被掩掉的目标 token 不改变 loss；修改有效目标会改变。
    changed = ids.clone()
    changed[0, 4] = (changed[0, 4] + 1) % SMALL["vocab_size"]
    changed[1, 9] = (changed[1, 9] + 1) % SMALL["vocab_size"] + 1
    torch.testing.assert_close(model.loss(changed, mask), expected, rtol=1e-5, atol=1e-6)
    changed[0, 5] = (changed[0, 5] + 1) % SMALL["vocab_size"] + 1
    assert not torch.isclose(model.loss(changed, mask), expected)
    with pytest.raises(ValueError):
        model.loss(ids, torch.zeros_like(mask))


def test_generate_stops_expanding_after_eos():
    model = small_model("softmax")
    prompt = random_ids(batch=1, length=4, seed=21)

    class ForcedEOS(TinyGPT):
        def forward(self, input_ids, attention_mask=None):
            logits = super().forward(input_ids, attention_mask)
            logits[:, -1, :] = 0
            logits[:, -1, 6] = 10.0  # 恒预测 <eos>（id=6）
            return logits

    forced = ForcedEOS(**{**SMALL, "attention": "softmax"})
    forced.load_state_dict(model.state_dict())
    out = forced.generate(prompt, 5, eos_id=6)
    assert out.shape == (1, 5)
    assert out[0, -1] == 6


@pytest.mark.parametrize("attention", ATTENTIONS)
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=[
        pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ]),
])
def test_cached_logits_and_generation_match_rolling_reference(attention, device):
    model = small_model(attention, max_length=40).to(device).eval()
    ids = random_ids(batch=3, length=46).to(device)
    ids[0, 1:4] = 0
    ids[1, :35] = 0
    ids[2, 32:37] = 0
    caches = [None] * model.num_layers
    with torch.inference_mode():
        for end in range(35, ids.size(1) + 1):
            context = ids[:, max(0, end - model.max_length):end]
            position = 0 if end == 35 or end > model.max_length else end - 1
            logits = model._cached_logits(context[:, position:], context.ne(0), caches, position, model.max_length)
            torch.testing.assert_close(logits, model(context)[:, -1], atol=1e-6, rtol=1e-5)

        prompt = ids[:, :35]
        cached = model.generate(prompt, 10)
        reference = model.generate(prompt, 10, use_cache=False)
        assert torch.equal(cached, reference)
        eos_id = int(reference[0, 35])
        assert torch.equal(
            model.generate(prompt, 10, eos_id=eos_id),
            model.generate(prompt, 10, eos_id=eos_id, use_cache=False),
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("attention", ATTENTIONS)
def test_cuda_bf16_training_and_cached_logits(attention):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("GPU does not support bfloat16")
    model = small_model(attention, max_length=66).cuda()
    ids = random_ids(batch=2, length=65).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), fused=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids[:, :-1].contiguous(), padding_free=True)
        loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1))
    assert logits.dtype == torch.bfloat16 and loss.dtype == torch.float32
    loss.backward()
    optimizer.step()
    assert torch.isfinite(model.embedding.token.weight).all()

    caches = [None] * model.num_layers
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.eval()
        mask = ids.ne(0)
        model._cached_logits(ids[:, :-1], mask[:, :-1], caches, 0, model.max_length, unpadded_prompt=True)
        actual = model._cached_logits(ids[:, -1:], mask, caches, ids.size(1) - 1, model.max_length)
        expected = model(ids, padding_free=True)[:, -1]
        torch.testing.assert_close(actual.float(), expected.float(), atol=5e-3, rtol=3e-2)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        small_model("dropout")
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(16, 3)
    model = small_model("softmax")
    with pytest.raises(ValueError):
        model(random_ids(), torch.ones(3, 12, dtype=torch.bool)[:, :3])
    with pytest.raises(TypeError):
        model(random_ids(), torch.ones(3, 12))
    with pytest.raises(ValueError):
        model.loss(torch.zeros(2, 1, dtype=torch.long))
