"""训练与评估循环、吞吐/显存统计、checkpoint 与产物输出。

计量约定（对照实验共用）：
  - 计时使用 ``time.perf_counter``，CUDA 设备在起止点都调用 ``torch.cuda.synchronize()``。
  - 吞吐 = 训练步处理的模型输入 token 数 / 秒；输入 token 数 = ``inputs.numel()``，
    即 N × (T - 1)（右移一位后送入模型的 token 数，含有效与被忽略的位置；本项目块内无
    padding，因此全部有效）。计时区间从设备同步后开始，到下一次同步结束，区间内包含：
    块索引选取 ``blocks[indices]``、``.to(device)`` 数据搬运、右移、前向、反向、梯度裁剪、
    优化器步，以及设备上的指标累加。块顺序的打乱（``randperm``）在计时区间之外完成。
  - 计时区间内没有 CUDA 主机同步：统计量在设备上累加，不调用 ``.item()``；
    PyTorch 的 AdamW 对 CPU ``state_steps`` 的 ``.item()`` 不触发同步。
  - 第一个 epoch 包含 CUDA 内核的预热开销，因此除全程加权平均 ``mean_tokens_per_second``
    外，还记录去掉第 1 个 epoch 的稳态值 ``steady_state_tokens_per_second``（只有 1 个 epoch 时为 None）。
  - 训练 loss 为各 batch loss 的平均，accuracy 为有效 token 上的整体准确率；验证 loss 按
    有效 token 加权。
  - 峰值显存：CUDA 上用 ``torch.cuda.reset_peak_memory_stats()`` / ``max_memory_allocated()``，
    返回字节；CPU 上为 None。
"""

from __future__ import annotations

import argparse
import platform
import random
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import DEFAULT_CHUNK_SIZE, LINEAR_KERNELS
from .data import Vocabulary, gpt_inputs_and_labels
from .models import SOFTMAX_BACKENDS, TinyGPT, build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (必须在选择 Agg 后端之后导入)

__all__ = [
    "PeakMemoryTracker",
    "choose_device",
    "ensure_run_dir_writable",
    "evaluate",
    "git_commit",
    "git_dirty",
    "run_name",
    "save_checkpoint",
    "save_curves",
    "save_samples",
    "seed_everything",
    "train_epoch",
    "train_model",
    "weighted_tokens_per_second",
]

# 与 README 一致的默认超参数。
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 3e-3
DEFAULT_D_MODEL = 64
DEFAULT_NUM_HEADS = 4
DEFAULT_NUM_LAYERS = 2
DEFAULT_D_FF = 128
DEFAULT_DROPOUT = 0.1
MAX_GRAD_NORM = 1.0  # 与 lab8 训练步一致
DEFAULT_CORPUS = "data/tiny_corpus.txt"
# train.py 与 experiment.py 共用的生成样例提示词（相同 prompt 才能横向比较）。
SAMPLE_PROMPTS = ("deep learning", "the transformer", "attention")


def run_name(
    attention: str,
    max_length: int,
    *,
    smoke: bool = False,
    max_batches: int | None = None,
) -> str:
    """单次运行的目录名：``<attention>_T<T>[_smoke][_mb<n>]``。

    smoke 与正式运行即使 T 相同也落在不同目录；使用了 ``--max-batches`` 时追加 ``_mb<n>``。
    """

    name = f"{attention}_T{max_length}"
    if smoke:
        name += "_smoke"
    if max_batches is not None:
        name += f"_mb{max_batches}"
    return name


class RunDirectoryExistsError(RuntimeError):
    """目标运行目录已有 metrics.json 且未显式允许覆盖。"""


def ensure_run_dir_writable(run_dir: str | Path, overwrite: bool = False) -> Path:
    """返回可写的运行目录；若已存在 ``metrics.json`` 且未 ``--overwrite`` 则报错，防止结果被覆盖。"""

    run_dir = Path(run_dir)
    marker = run_dir / "metrics.json"
    if marker.exists() and not overwrite:
        raise RunDirectoryExistsError(
            f"refusing to overwrite existing run: {marker} (pass --overwrite to allow)"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def git_commit() -> str | None:
    """当前 HEAD 的短 commit 哈希；不在 git 仓库或 git 不可用时返回 None。"""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def git_dirty() -> bool | None:
    """工作区是否有未提交改动（``git status --porcelain`` 非空为 True）；取不到时返回 None。"""

    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(result.stdout.strip())


def weighted_tokens_per_second(history: Sequence[dict[str, Any]], *, skip_epochs: int = 0) -> float | None:
    """按 token 数加权的平均吞吐（tokens/s）；跳过前 ``skip_epochs`` 个 epoch，无 epoch 时返回 None。"""

    rows = history[skip_epochs:]
    if not rows:
        return None
    seconds = sum(float(row["epoch_seconds"]) for row in rows)
    if seconds <= 0:
        return None
    return sum(float(row["tokens"]) for row in rows) / seconds


def seed_everything(seed: int) -> None:
    """固定 random / torch / cuda 的随机种子，并尽力开启确定性计算。

    设置 ``torch.backends.cudnn.deterministic=True`` 与
    ``torch.use_deterministic_algorithms(True, warn_only=True)``（只告警、不抛错，以兼容没有
    确定性实现的算子）。GPU 上仍可能有微小非确定性（例如未设置 ``CUBLAS_WORKSPACE_CONFIG``
    时 cuBLAS 的 GEMM 在不同流/并发下可能有浮点差异），因此逐位复现只在 CPU 上保证。
    """

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def choose_device(name: str = "auto") -> torch.device:
    """``auto`` 优先 CUDA，其次 CPU；``cpu``/``cuda`` 则直接使用。"""

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    if name not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device: {name!r}")
    return torch.device(name)


def add_model_options(parser: argparse.ArgumentParser) -> None:
    """单次训练与对照实验共用的模型选项。"""
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto",
                        help="auto 在支持 BF16 的 CUDA 设备上启用混合精度")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="线性注意力块长")
    parser.add_argument("--linear-kernel", choices=LINEAR_KERNELS, default="chunked")
    parser.add_argument("--softmax-backend", choices=SOFTMAX_BACKENDS, default="sdpa")


def resolve_precision(precision: str, device: torch.device) -> str:
    supports_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if precision == "auto":
        return "bf16" if supports_bf16 else "fp32"
    if precision == "bf16" and device.type == "cuda" and not supports_bf16:
        raise ValueError("CUDA device does not support bfloat16")
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be auto, fp32 or bf16")
    return precision


class PeakMemoryTracker:
    """峰值显存记录器：CUDA 返回字节，CPU 返回 None。"""

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self._peak_bytes: int | None = None

    def reset(self) -> None:
        """开始一段新的测量（清空峰值统计）。"""

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._peak_bytes = None

    def peak_bytes(self) -> int | None:
        """返回自上次 reset 以来的峰值显存（字节）；CPU 设备返回 None。"""

        if self.device.type != "cuda":
            return None
        self._peak_bytes = int(torch.cuda.max_memory_allocated(self.device))
        return self._peak_bytes

    def __enter__(self) -> "PeakMemoryTracker":
        self.reset()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.peak_bytes()


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _block_permutations(num_blocks: int, batch_size: int, generator: torch.Generator | None) -> list[Tensor]:
    """按固定 batch_size 把（可选打乱后的）块下标切成批。"""

    if generator is None:
        order = torch.arange(num_blocks)
    else:
        order = torch.randperm(num_blocks, generator=generator)
    return [order[start : start + batch_size] for start in range(0, num_blocks, batch_size)]


def train_epoch(
    model: nn.Module,
    blocks: Tensor,
    optimizer: torch.optim.Optimizer,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_batches: int | None = None,
    max_grad_norm: float = MAX_GRAD_NORM,
    generator: torch.Generator | None = None,
    precision: str = "fp32",
    padding_free: bool = False,
) -> dict[str, float | int]:
    """训练一个 epoch，返回汇总指标。

    每个 batch：右移得到输入/标签 → 前向 → 交叉熵（忽略 padding）→ 反向 → 梯度裁剪 → 优化器步。
    返回 dict：``loss``（各 batch loss 的平均）、``accuracy``（有效 token 准确率）、``grad_norm``、
    ``tokens``（``inputs.numel()`` 之和）、``elapsed_seconds``、``tokens_per_second``、``steps``。
    ``generator`` 不为 None 时用它打乱块顺序（确定性）；``max_batches`` 限制本 epoch 的步数。
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    pad_id = getattr(model, "pad_id")
    device = next(model.parameters()).device
    batches = _block_permutations(blocks.size(0), batch_size, generator)
    if max_batches is not None:
        if max_batches <= 0:
            raise ValueError("max_batches must be positive")
        batches = batches[:max_batches]
    if not batches:
        raise RuntimeError("no training batches")

    model.train()
    # 统计量在设备上累加，计时区间内不出现 .item() 之类的主机同步。
    loss_sum = torch.zeros((), device=device)
    grad_norm_sum = torch.zeros((), device=device)
    correct_sum = torch.zeros((), device=device)
    target_sum = torch.zeros((), device=device)
    tokens = 0
    _synchronize(device)
    start = time.perf_counter()
    for indices in batches:
        input_ids = blocks[indices].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            if padding_free:
                inputs, labels = input_ids[:, :-1].contiguous(), input_ids[:, 1:].contiguous()
                logits = model(inputs, padding_free=True)
            else:
                inputs, labels, valid = gpt_inputs_and_labels(input_ids, pad_id)
                logits = model(inputs, valid)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        target_mask = labels != -100
        loss_sum += loss.detach()
        grad_norm_sum += grad_norm.detach()
        correct_sum += ((logits.detach().argmax(dim=-1) == labels) & target_mask).sum()
        target_sum += target_mask.sum()
        tokens += int(inputs.numel())
    _synchronize(device)
    elapsed = time.perf_counter() - start

    steps = len(batches)
    return {
        "loss": float(loss_sum.item()) / steps,
        "accuracy": float(correct_sum.item()) / float(target_sum.item()),
        "grad_norm": float(grad_norm_sum.item()) / steps,
        "tokens": tokens,
        "elapsed_seconds": elapsed,
        "tokens_per_second": tokens / elapsed if elapsed > 0 else float("inf"),
        "steps": steps,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    blocks: Tensor,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_batches: int | None = None,
    precision: str = "fp32",
    padding_free: bool = False,
) -> dict[str, float | int]:
    """在验证块上计算 loss / accuracy（按有效 token 加权平均，不打乱顺序）。"""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    pad_id = getattr(model, "pad_id")
    device = next(model.parameters()).device
    batches = _block_permutations(blocks.size(0), batch_size, None)
    if max_batches is not None:
        if max_batches <= 0:
            raise ValueError("max_batches must be positive")
        batches = batches[:max_batches]
    if not batches:
        raise RuntimeError("no evaluation batches")

    was_training = model.training
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    valid_tokens = torch.zeros_like(correct)
    for indices in batches:
        input_ids = blocks[indices].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            if padding_free:
                inputs, labels = input_ids[:, :-1].contiguous(), input_ids[:, 1:].contiguous()
                logits = model(inputs, padding_free=True)
            else:
                inputs, labels, valid = gpt_inputs_and_labels(input_ids, pad_id)
                logits = model(inputs, valid)
            loss_sum += F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        mask = labels != -100
        correct += ((logits.argmax(dim=-1) == labels) & mask).sum()
        valid_tokens += mask.sum()
    model.train(was_training)
    token_count = int(valid_tokens)
    if token_count == 0:
        raise RuntimeError("evaluation blocks contain no valid target")
    return {
        "loss": float(loss_sum) / token_count,
        "accuracy": int(correct) / token_count,
        "tokens": token_count,
        "steps": len(batches),
    }


def train_model(
    attention: str,
    vocab_size: int,
    pad_id: int,
    train_blocks: Tensor,
    val_blocks: Tensor,
    *,
    max_length: int,
    device: torch.device | str = "cpu",
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    d_model: int = DEFAULT_D_MODEL,
    num_heads: int = DEFAULT_NUM_HEADS,
    num_layers: int = DEFAULT_NUM_LAYERS,
    d_ff: int = DEFAULT_D_FF,
    dropout: float = DEFAULT_DROPOUT,
    seed: int = DEFAULT_SEED,
    max_batches: int | None = None,
    max_grad_norm: float = MAX_GRAD_NORM,
    log: Callable[[str], None] | None = print,
    precision: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    linear_kernel: str = "chunked",
    softmax_backend: str = "sdpa",
) -> tuple[TinyGPT, list[dict[str, float | int]], dict[str, Any]]:
    """完整训练流程：固定 seed → 建模 → AdamW → 逐 epoch 训练与验证。

    每个 epoch 用 ``torch.Generator().manual_seed(seed + epoch)`` 打乱训练块，保证可复现。
    返回 ``(model, history, summary)``：history 为逐 epoch 指标，summary 为整次运行的汇总指标。
    """

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    device = torch.device(device)
    precision = resolve_precision(precision, device)
    seed_everything(seed)
    model = build_model(
        attention,
        vocab_size=vocab_size,
        pad_id=pad_id,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        max_length=max_length,
        dropout=dropout,
        chunk_size=chunk_size,
        linear_kernel=linear_kernel,
        softmax_backend=softmax_backend,
    ).to(device)
    fused_optimizer = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=fused_optimizer)
    train_padding_free = bool(train_blocks.ne(pad_id).all())
    val_padding_free = bool(val_blocks.ne(pad_id).all())
    emit = log if log is not None else (lambda message: None)

    history: list[dict[str, float | int]] = []
    tracker = PeakMemoryTracker(device)
    tracker.reset()
    run_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        generator = torch.Generator().manual_seed(seed + epoch)
        stats = train_epoch(
            model,
            train_blocks,
            optimizer,
            batch_size=batch_size,
            max_batches=max_batches,
            max_grad_norm=max_grad_norm,
            generator=generator,
            precision=precision,
            padding_free=train_padding_free,
        )
        val = evaluate(model, val_blocks, batch_size=batch_size,
                       precision=precision, padding_free=val_padding_free)
        row = {
            "epoch": epoch,
            "train_loss": stats["loss"],
            "train_accuracy": stats["accuracy"],
            "train_grad_norm": stats["grad_norm"],
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "tokens": stats["tokens"],
            "epoch_seconds": stats["elapsed_seconds"],
            "tokens_per_second": stats["tokens_per_second"],
            "steps": stats["steps"],
        }
        history.append(row)
        emit(
            f"epoch {epoch:03d}/{epochs}: train_loss={row['train_loss']:.4f}, "
            f"train_acc={row['train_accuracy']:.3f}, val_loss={row['val_loss']:.4f}, "
            f"val_acc={row['val_accuracy']:.3f}, {row['tokens_per_second']:.0f} tokens/s"
        )
    total_seconds = time.perf_counter() - run_start
    peak_bytes = tracker.peak_bytes()

    mean_tps = weighted_tokens_per_second(history)
    summary: dict[str, Any] = {
        "attention": attention,
        "max_length": max_length,
        "seed": seed,
        "max_batches": max_batches,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "d_model": d_model,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "d_ff": d_ff,
        "dropout": dropout,
        "precision": precision,
        "chunk_size": chunk_size,
        "linear_kernel": linear_kernel if attention == "linear" else None,
        "softmax_backend": softmax_backend if attention == "softmax" else None,
        "fused_optimizer": fused_optimizer,
        "max_grad_norm": max_grad_norm,
        "vocab_size": vocab_size,
        "train_blocks": int(train_blocks.size(0)),
        "val_blocks": int(val_blocks.size(0)),
        "steps": int(sum(int(row["steps"]) for row in history)),
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_loss": float(history[-1]["val_loss"]),
        "best_val_loss": float(min(float(row["val_loss"]) for row in history)),
        "final_train_accuracy": float(history[-1]["train_accuracy"]),
        "final_val_accuracy": float(history[-1]["val_accuracy"]),
        "mean_tokens_per_second": mean_tps,
        "steady_state_tokens_per_second": weighted_tokens_per_second(history, skip_epochs=1),
        "total_train_seconds": sum(float(row["epoch_seconds"]) for row in history),
        "elapsed_seconds": total_seconds,
        "peak_memory_bytes": peak_bytes,
        "peak_memory_mib": None if peak_bytes is None else peak_bytes / 2**20,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    return model, history, summary


def save_checkpoint(
    path: str | Path, model: TinyGPT, vocab_itos: Sequence[str], args: Any
) -> None:
    """保存模型权重、词表、模型配置与命令行参数。"""

    args_dict = dict(vars(args)) if hasattr(args, "__dict__") else dict(args)
    torch.save(
        {
            "model": model.state_dict(),
            "attention": model.attention,
            "config": {
                "attention": model.attention,
                "vocab_size": model.vocab_size,
                "pad_id": model.pad_id,
                "d_model": model.d_model,
                "num_heads": model.num_heads,
                "num_layers": model.num_layers,
                "d_ff": model.d_ff,
                "max_length": model.max_length,
                "dropout": model.dropout_rate,
                "chunk_size": model.chunk_size,
                "linear_kernel": model.linear_kernel,
                "softmax_backend": model.softmax_backend,
            },
            "vocab": list(vocab_itos),
            "args": args_dict,
        },
        Path(path),
    )


def save_curves(history: list[dict[str, float | int]], path: str | Path) -> None:
    """绘制逐 epoch 的 loss / accuracy / 吞吐曲线并保存为 PNG（Agg 后端）。"""

    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], marker="s", label="val")
    axes[0].set(xlabel="epoch", ylabel="cross entropy", title="Loss")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], marker="o", label="train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], marker="s", label="val")
    axes[1].set(xlabel="epoch", ylabel="token accuracy", title="Next-token accuracy")
    throughput = [row["tokens_per_second"] for row in history]
    axes[2].plot(epochs, throughput, marker="o", color="tab:green", label="train")
    axes[2].set(xlabel="epoch", ylabel="tokens/s", title="Training throughput")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(Path(path), dpi=160)
    plt.close(figure)


@torch.no_grad()
def save_samples(
    model: TinyGPT,
    vocab: Vocabulary,
    prompts: Sequence[str],
    path: str | Path,
    *,
    device: torch.device | str | None = None,
    max_new_tokens: int = 16,
) -> None:
    """对若干提示词做贪心生成，把提示词与生成结果写入文本文件。"""

    device = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    lines: list[str] = []
    for prompt in prompts:
        ids = [vocab.bos_id, *vocab.encode(prompt)]
        prompt_ids = torch.tensor([ids], dtype=torch.long, device=device)
        generated = model.generate(
            prompt_ids, max_new_tokens=max_new_tokens, do_sample=False, eos_id=vocab.eos_id
        )
        lines.append(f"prompt: {prompt}")
        lines.append(f"greedy output: {vocab.decode(generated[0].tolist())}")
        lines.append("")
    Path(path).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
