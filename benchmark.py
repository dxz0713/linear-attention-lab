"""使用合成 token 比较训练实现和缓存解码，适用于 RTX 4060。"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from src.models import TinyGPT
from src.training import PeakMemoryTracker, choose_device, git_commit, resolve_precision


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_training(
    model: TinyGPT, ids: torch.Tensor, targets: torch.Tensor, precision: str, warmup: int, steps: int,
) -> dict:
    device = ids.device
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, fused=device.type == "cuda")

    def step(events: tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event] | None = None) -> None:
        optimizer.zero_grad(set_to_none=True)
        if events is not None:
            events[0].record()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            logits = model(ids, padding_free=True)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if events is not None:
            events[1].record()
        loss.backward()
        if events is not None:
            events[2].record()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    for _ in range(warmup):
        step()
    optimizer.zero_grad(set_to_none=True)
    synchronize(device)
    memory = PeakMemoryTracker(device)
    memory.reset()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    synchronize(device)
    elapsed = time.perf_counter() - start
    peak = memory.peak_bytes()
    row = {"train_tokens_per_second": ids.numel() * steps / elapsed, "peak_memory_bytes": peak}
    if device.type == "cuda":
        forward_ms, backward_ms = [], []
        with torch.cuda.device(device):
            events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
            for _ in range(steps):
                step(events)
                events[2].synchronize()
                forward_ms.append(events[0].elapsed_time(events[1]))
                backward_ms.append(events[1].elapsed_time(events[2]))
        row.update(train_forward_ms=statistics.median(forward_ms), train_backward_ms=statistics.median(backward_ms))
    if model.attention == "softmax":
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                model(ids, padding_free=True)
        row["sdpa_backend"] = ",".join(sorted(
            event.key.removeprefix("aten::_scaled_dot_product_")
            for event in profile.key_averages() if event.key.startswith("aten::_scaled_dot_product_")
        ))
    return row


@torch.inference_mode()
def benchmark_generation(
    model: TinyGPT, prompt: torch.Tensor, new_tokens: int, use_cache: bool, precision: str,
    warmup: int, repeats: int,
) -> dict:
    device = prompt.device
    model.eval()
    first_token_ms, decode_seconds = [], []
    peak = None
    for run in range(warmup + repeats):
        memory = PeakMemoryTracker(device)
        synchronize(device)
        memory.reset()
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            stream = model._generate_steps(prompt, new_tokens, use_cache=use_cache)
            next(stream)
            synchronize(device)
            first = time.perf_counter()
            for _ in stream:
                pass
            synchronize(device)
        finish = time.perf_counter()
        if run >= warmup:
            first_token_ms.append((first - start) * 1000)
            decode_seconds.append(finish - first)
            run_peak = memory.peak_bytes()
            if run_peak is not None:
                peak = max(peak or 0, run_peak)

    cache_bytes = 0
    if use_cache:
        head_dim = model.d_model // model.num_heads
        groups = prompt.size(0) * model.num_layers * model.num_heads
        if model.attention == "linear":
            cache_bytes = groups * (head_dim * head_dim + head_dim) * 4
        else:
            capacity = min(model.max_length, prompt.size(1) + new_tokens - 1)
            cache_bytes = groups * 2 * capacity * head_dim * (2 if precision == "bf16" else 4)
    return {
        "first_token_ms": statistics.median(first_token_ms),
        "decode_tokens_per_second": prompt.size(0) * (new_tokens - 1) / statistics.median(decode_seconds),
        "peak_memory_bytes": peak,
        "attention_cache_bytes": cache_bytes,
    }


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 512, 1024])
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--decode-batches", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--generate-only", action="store_true",
                        help="只跑生成基准（cached/full × decode batches），跳过训练核对比")
    parser.add_argument("--attentions", nargs="+", choices=("linear", "softmax"),
                        default=["linear", "softmax"], help="只跑指定注意力（默认两种）")
    parser.add_argument("--modes", nargs="+", choices=("cached", "full"),
                        default=["cached", "full"], help="只跑指定解码模式（cached 先跑）")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.csv"))
    args = parser.parse_args(argv)
    counts = [*args.lengths, *args.chunk_sizes, args.batch_size, *args.decode_batches, args.steps, args.repeats]
    if min(counts) < 1 or args.warmup < 1 or args.new_tokens < 2:
        parser.error("长度、块大小、批量大小、步数、预热和重复次数须为正数，生成长度至少为 2")

    device = choose_device(args.device)
    precision = resolve_precision(args.precision, device)
    options = {"device": str(device), "precision": precision, "torch_version": torch.__version__,
               "cuda_version": torch.version.cuda, "git_commit": git_commit(),
               "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
    rows = []
    vocab_size = 211
    tokens = torch.Generator(device=device).manual_seed(42)

    def dump() -> None:
        """每完成一行就落盘，长序列 OOM 或中断时保留已完成的结果。"""
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with args.output.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    comparisons = [("linear", "prefix", 64), *[("linear", "chunked", c) for c in args.chunk_sizes],
                   ("softmax", "sdpa", None)]
    for length in args.lengths:
        print(f"{device} ({precision}), length={length}", flush=True)
        if not args.generate_only:
            ids = torch.randint(1, vocab_size, (args.batch_size, length), device=device, generator=tokens)
            targets = torch.randint(1, vocab_size, ids.shape, device=device, generator=tokens)
            for attention, implementation, chunk_size in comparisons:
                torch.manual_seed(42)
                kwargs = {} if chunk_size is None else {"chunk_size": chunk_size, "linear_kernel": implementation}
                model = TinyGPT(attention=attention, vocab_size=vocab_size, max_length=length, **kwargs).to(device)
                metrics = benchmark_training(model, ids, targets, precision, args.warmup, args.steps)
                rows.append({**options, "mode": "train", "attention": attention, "implementation": implementation,
                             "length": length, "batch_size": args.batch_size, "chunk_size": chunk_size, **metrics})
                dump()
                del model
            del ids, targets

        for batch in args.decode_batches:
            prompt = torch.randint(1, vocab_size, (batch, length), device=device, generator=tokens)
            for attention in args.attentions:
                torch.manual_seed(42)
                model = TinyGPT(attention=attention, vocab_size=vocab_size, max_length=length + args.new_tokens)
                model.to(device)
                for mode in args.modes:
                    try:
                        metrics = benchmark_generation(
                            model, prompt, args.new_tokens, mode == "cached", precision,
                            args.warmup, args.repeats,
                        )
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        metrics = {"first_token_ms": None, "decode_tokens_per_second": None,
                                   "peak_memory_bytes": None, "attention_cache_bytes": None,
                                   "error": "oom"}
                    rows.append({**options, "mode": "generate", "attention": attention,
                                 "implementation": mode, "length": length,
                                 "batch_size": batch, "new_tokens": args.new_tokens, **metrics})
                    dump()
                del model

    dump()
    print(f"{device} ({precision}): {len(rows)} rows → {args.output}")
    return rows


if __name__ == "__main__":
    main()
