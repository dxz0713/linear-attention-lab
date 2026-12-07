"""对照实验：序列长度 × 注意力类型的运行矩阵、结果汇总与可视化。

实验设计（README 已锁定，本模块只执行，不改动）：
  - 序列长度 ``T ∈ {128, 256, 512, 1024}`` × 注意力 ``{softmax, linear}``，共 8 组；
    只变长度与注意力类型，其余超参数固定（d_model=64、num_heads=4、num_layers=2、d_ff=128、
    dropout=0.1、lr=3e-3、batch_size=16、epochs=20、seed=42）。
  - 每组调用模块 B 的 ``train_model``（同一数据管道、同一骨架、同一 seed），不复制训练逻辑；
    同一长度下两种注意力共用同一个 ``build_dataset`` 结果。
  - 指标：逐 epoch 与最终 train/val loss、训练吞吐 tokens/s（全程加权平均 ``mean_tokens_per_second``
    与去掉第 1 个 epoch 的稳态值 ``steady_state_tokens_per_second``）、峰值显存（CPU 为 null）。

结果如实呈现：本模块与图表标题不预设任何一种注意力更优。
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import torch
from matplotlib.ticker import MaxNLocator

from .data import build_dataset
from .training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CORPUS,
    DEFAULT_D_FF,
    DEFAULT_D_MODEL,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_NUM_HEADS,
    DEFAULT_NUM_LAYERS,
    DEFAULT_SEED,
    SAMPLE_PROMPTS,
    RunDirectoryExistsError,
    choose_device,
    ensure_run_dir_writable,
    run_name,
    save_checkpoint,
    save_curves,
    save_samples,
    train_model,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (必须在选择 Agg 后端之后导入)

__all__ = [
    "ATTENTIONS",
    "DEFAULT_HYPERPARAMS",
    "DEFAULT_LENGTHS",
    "INFERENCE_CACHE_FIGURE",
    "INFERENCE_DECODE_FIGURE",
    "REQUIRED_METRIC_FIELDS",
    "SUMMARY_COLUMNS",
    "TOKENS_PER_STEP",
    "adaptive_batch_size",
    "discover_results",
    "load_benchmark_rows",
    "load_results",
    "plot_comparison_curves",
    "plot_inference_cache",
    "plot_inference_decode",
    "plot_loss_curves",
    "plot_results",
    "run_directory",
    "run_experiment",
    "validate_lengths",
    "write_multiseed_summary",
    "write_summary",
]

ATTENTIONS = ("softmax", "linear")
DEFAULT_LENGTHS = (128, 256, 512, 1024)
# 自适应 batch 的目标：每个优化步最多处理这么多 token。长序列（2048/4096）下按此上限
# 缩小 batch（2048→8、4096→4），保证三组基线用完全相同的 batch，且显存不溢出。
TOKENS_PER_STEP = 16384
DEFAULT_HYPERPARAMS: dict[str, Any] = dict(
    d_model=DEFAULT_D_MODEL, num_heads=DEFAULT_NUM_HEADS, num_layers=DEFAULT_NUM_LAYERS,
    d_ff=DEFAULT_D_FF, dropout=DEFAULT_DROPOUT, lr=DEFAULT_LR,
)
SUMMARY_FILE = "summary.json"
COMPARISON_FIGURE = "comparison_curves.png"

# 每组运行的 metrics.json 必须包含的字段（逐字段由测试检查）。
REQUIRED_METRIC_FIELDS = (
    "attention", "max_length", "seed", "smoke", "max_batches", "epochs", "batch_size",
    "device", "device_name", "torch_version", "cuda_version", "python_version",
    "git_commit", "git_dirty", "timestamp", "final_train_loss", "final_val_loss", "best_val_loss",
    "mean_tokens_per_second", "steady_state_tokens_per_second", "peak_memory_bytes",
    "peak_memory_mib", "steps", "deterministic",
)
# summary.csv 的列（即关键指标）。
SUMMARY_COLUMNS = (
    "attention", "max_length", "seed", "smoke", "max_batches", "epochs", "batch_size",
    "device", "device_name", "torch_version", "cuda_version", "python_version",
    "git_commit", "git_dirty", "timestamp", "final_train_loss", "final_val_loss", "best_val_loss",
    "mean_tokens_per_second", "steady_state_tokens_per_second", "peak_memory_bytes",
    "peak_memory_mib", "steps", "deterministic", "d_model", "num_heads", "num_layers",
    "d_ff", "dropout", "lr", "vocab_size", "train_blocks", "val_blocks", "elapsed_seconds",
    "precision", "chunk_size", "linear_kernel", "softmax_backend", "fused_optimizer",
)

ATTENTION_STYLE = {
    "softmax": dict(color="tab:blue", marker="o"),
    "linear": dict(color="tab:orange", marker="s"),
}
LINE_STYLE = {"train": "-", "val": "--", "mean": "-", "steady": "--"}


def validate_lengths(lengths: Sequence[int]) -> tuple[int, ...]:
    """长度必须 ≥ 2（T=1 无法构造下一个 token 目标）且不重复；保持给定顺序。"""

    values = tuple(int(length) for length in lengths)
    if not values:
        raise ValueError("--lengths must contain at least one sequence length")
    if any(length < 2 for length in values):
        raise ValueError("--lengths must all be >= 2 (T=1 cannot build a next-token target)")
    if len(set(values)) != len(values):
        raise ValueError("--lengths must not contain duplicates")
    return values


def adaptive_batch_size(requested: int, max_length: int) -> int:
    """按 ``TOKENS_PER_STEP`` 上限缩小 batch：``min(requested, max(1, TOKENS_PER_STEP // T))``。

    128–1024 保持请求值（默认 16）；2048 → 8；4096 → 4。同一 T 下三种基线使用同一个
    batch，因此比较仍然只改变注意力实现。
    """

    if max_length <= 0:
        raise ValueError("max_length must be positive")
    return max(1, min(int(requested), TOKENS_PER_STEP // max(1, int(max_length))))


def run_directory(
    output_dir: str | Path,
    attention: str,
    max_length: int,
    *,
    smoke: bool = False,
    max_batches: int | None = None,
) -> Path:
    """单组运行的目录：``<output-dir>/<attention>_T<T>[_smoke][_mb<n>]``（与 train.py 一致）。"""

    return Path(output_dir) / run_name(attention, max_length, smoke=smoke, max_batches=max_batches)


def run_experiment(
    output_dir: str | Path,
    *,
    lengths: Sequence[int] = DEFAULT_LENGTHS,
    seed: int = DEFAULT_SEED,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_batches: int | None = None,
    smoke: bool = False,
    device: str | torch.device = "auto",
    overwrite: bool = False,
    corpus: str | Path = DEFAULT_CORPUS,
    save_checkpoints: bool = True,
    log: Callable[[str], None] | None = print,
    hyperparams: Mapping[str, Any] | None = None,
    train_blocks: int | None = None,
    val_blocks: int | None = None,
    adapt_batch_size: bool = True,
) -> list[dict[str, Any]]:
    """按「长度 → 注意力」顺序运行完整矩阵，返回每组运行的 metrics（按运行顺序）。

    运行前先检查全部目标目录：任一目录已有 ``metrics.json`` 且未 ``overwrite`` 时，
    在开始任何训练之前报错，不会留下部分完成的矩阵。

    ``adapt_batch_size=True`` 时每个 T 的 batch 按 :func:`adaptive_batch_size` 缩小
    （2048→8、4096→4），实际值记录在 ``batch_size``，请求值记录在
    ``batch_size_requested``；``train_blocks`` / ``val_blocks`` 只改基准块数，
    实际块数仍受 ``repeats == 1`` 约束并记录在 ``train_blocks`` / ``val_blocks``。
    """

    lengths = validate_lengths(lengths)
    hyper = {**DEFAULT_HYPERPARAMS, **dict(hyperparams or {})}
    emit = log if log is not None else (lambda message: None)
    planned = [
        (attention, length, run_directory(output_dir, attention, length, smoke=smoke,
                                          max_batches=max_batches))
        for length in lengths
        for attention in ATTENTIONS
    ]
    blocked = [str(run_dir) for _, _, run_dir in planned if (run_dir / "metrics.json").exists()]
    if blocked and not overwrite:
        raise RunDirectoryExistsError(
            "refusing to overwrite existing runs: " + ", ".join(blocked) + " (pass --overwrite to allow)"
        )
    resolved_device = choose_device(str(device))
    emit(
        f"experiment: lengths={list(lengths)}; attentions={list(ATTENTIONS)}; device={resolved_device}; "
        f"seed={seed}; epochs={epochs}; batch_size={batch_size}; max_batches={max_batches}; smoke={smoke}"
    )

    results: list[dict[str, Any]] = []
    for length in lengths:
        batch = adaptive_batch_size(batch_size, length) if adapt_batch_size else int(batch_size)
        # 同一长度下两种注意力共用同一份数据块（同一 seed 的同一划分）。
        # 正式运行要求 repeats == 1：验证块里不能再出现为凑块数而重复的文本；
        # 长 T 下块数按可用 token 自动减少（4096 → 训练 64 块），断言不关闭。
        dataset = build_dataset(
            corpus, length, seed=seed, smoke=smoke, require_unique_blocks=not smoke,
            train_blocks=train_blocks, val_blocks=val_blocks,
        )
        if batch != batch_size:
            emit(f"    batch_size adapted: {batch_size} -> {batch} for T={length} "
                 f"(<= {TOKENS_PER_STEP} tokens per step)")
        emit(f"    dataset: train_blocks={dataset.train_blocks.size(0)}, "
             f"val_blocks={dataset.val_blocks.size(0)}, "
             f"repeats={dataset.train_repeats}/{dataset.val_repeats}")
        for attention in ATTENTIONS:
            run_dir = ensure_run_dir_writable(
                run_directory(output_dir, attention, length, smoke=smoke, max_batches=max_batches),
                overwrite=overwrite,
            )
            emit(f"--- {attention} T={length} -> {run_dir}")
            model, history, metrics = train_model(
                attention,
                vocab_size=len(dataset.vocab),
                pad_id=dataset.vocab.pad_id,
                train_blocks=dataset.train_blocks,
                val_blocks=dataset.val_blocks,
                max_length=length,
                device=resolved_device,
                epochs=epochs,
                batch_size=batch,
                seed=seed,
                max_batches=max_batches,
                log=emit,
                **hyper,
            )
            metrics = {
                **metrics,
                "smoke": bool(smoke),
                "corpus": str(corpus),
                "train_sentences": len(dataset.train_sentences),
                "val_sentences": len(dataset.val_sentences),
                "train_repeats": dataset.train_repeats,
                "val_repeats": dataset.val_repeats,
                "batch_size_requested": int(batch_size),
                "batch_size_adapted": bool(batch != batch_size),
                "output_dir": str(run_dir),
            }
            missing = set(REQUIRED_METRIC_FIELDS) - set(metrics)
            if missing:
                raise RuntimeError(f"metrics missing required fields: {sorted(missing)}")
            (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            save_curves(history, run_dir / "training_curves.png")
            save_samples(model, dataset.vocab, SAMPLE_PROMPTS, run_dir / "samples.txt",
                         device=resolved_device)
            if save_checkpoints:
                save_checkpoint(
                    run_dir / "checkpoint.pt", model, dataset.vocab.itos,
                    {
                        "attention": attention, "max_length": length, "seed": seed, "epochs": epochs,
                        "batch_size": batch_size, "max_batches": max_batches, "smoke": smoke, **hyper,
                    },
                )
            results.append(metrics)
            del model
    # 汇总覆盖 output_dir 下所有已有 metrics.json 的运行（含本次刚跑完的），这样分批重跑
    # （例如先全矩阵、再 `--lengths 8 --overwrite`）后 summary 仍包含其余长度。
    # 默认排除 smoke 运行：冒烟结果不参与正式汇总与曲线。
    all_results = discover_results(output_dir, include_smoke=smoke)
    write_summary(all_results, output_dir)
    plot_results(all_results, output_dir)
    return results


def discover_results(
    output_dir: str | Path,
    *,
    lengths: Sequence[int] | None = None,
    include_smoke: bool = False,
) -> list[dict[str, Any]]:
    """扫描 ``output_dir`` 下所有带 ``metrics.json`` 的运行目录，按 (T, softmax, linear) 排序返回。

    ``lengths`` 不为 None 时只保留这些序列长度。``include_smoke=False``（默认）跳过
    ``smoke=True`` 的冒烟运行，避免它们混进正式汇总与曲线；显式传 True 可全部返回。
    一个运行都没有时抛出 FileNotFoundError。
    """

    output_dir = Path(output_dir)
    wanted = None if lengths is None else set(int(length) for length in lengths)
    results = []
    for metrics_path in sorted(output_dir.glob("*/metrics.json")):
        try:
            row = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as error:
            print(f"warning: skipping unreadable {metrics_path}: {error}")
            continue
        if not {"attention", "max_length"} <= set(row) or row["attention"] not in ATTENTIONS:
            print(f"warning: skipping {metrics_path}: not an experiment run record")
            continue
        if wanted is not None and int(row["max_length"]) not in wanted:
            continue
        if bool(row.get("smoke")) and not include_smoke:
            continue
        # 以实际所在目录为准，保证 loss_curves 能找到同目录的 history.json。
        row["output_dir"] = str(metrics_path.parent)
        results.append(row)
    if not results:
        raise FileNotFoundError(
            f"no run with metrics.json found under {output_dir}"
            + (f" for lengths {sorted(wanted)}" if wanted is not None else "")
            + ("" if include_smoke else " (smoke runs are excluded by default)")
            + " (run the experiment first)"
        )
    return _ordered(results)


def load_results(
    output_dir: str | Path,
    *,
    lengths: Sequence[int] | None = None,
    include_smoke: bool = False,
) -> list[dict[str, Any]]:
    """读取 ``output_dir`` 下已有的运行记录（用于 ``--plot-only``）：自动发现，``lengths`` 只做过滤。"""

    return discover_results(output_dir, lengths=lengths, include_smoke=include_smoke)


def write_multiseed_summary(
    output_dirs: Sequence[str | Path],
    path: str | Path,
    *,
    include_smoke: bool = False,
) -> Path:
    """把多个 seed 的独立实验目录汇总成 ``(注意力, T)`` 的均值 ± 标准差表。

    每个 ``output_dirs[i]`` 是一次完整矩阵运行的输出目录（通常对应一个 seed）。统计量用样本标准差
    （``ddof=1``，n=3 时除以 2）；只有 1 个 seed 时标准差留空。各 run 的 epochs / batch_size /
    max_batches 必须一致，否则抛出 ValueError，避免把 smoke 与正式运行混在一起统计。
    """

    rows: list[dict[str, Any]] = []
    for output_dir in output_dirs:
        rows.extend(discover_results(output_dir, include_smoke=include_smoke))
    if not rows:
        raise ValueError("no runs found in the given output directories")
    for field in ("epochs", "batch_size", "max_batches"):
        values = {row.get(field) for row in rows}
        if len(values) != 1:
            raise ValueError(f"cannot aggregate runs with different {field}: {sorted(map(str, values))}")

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["attention"], int(row["max_length"])), []).append(row)

    def stats(values: Sequence[float]) -> tuple[float | None, float | None]:
        numbers = [float(value) for value in values if _usable(value)]
        if not numbers:
            return None, None
        mean = statistics.fmean(numbers)
        return mean, (statistics.stdev(numbers) if len(numbers) > 1 else None)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "attention", "max_length", "n_seeds", "seeds",
        "final_train_loss_mean", "final_train_loss_std",
        "final_val_loss_mean", "final_val_loss_std",
        "best_val_loss_mean", "best_val_loss_std",
        "steady_state_tokens_per_second_mean", "steady_state_tokens_per_second_std",
        "peak_memory_mib_mean", "peak_memory_mib_std",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for (attention, length) in sorted(grouped, key=lambda key: (key[1], ATTENTIONS.index(key[0]))):
            runs = sorted(grouped[(attention, length)], key=lambda row: int(row["seed"]))
            record: dict[str, Any] = {
                "attention": attention,
                "max_length": length,
                "n_seeds": len(runs),
                "seeds": " ".join(str(row["seed"]) for row in runs),
            }
            for field in ("final_train_loss", "final_val_loss", "best_val_loss",
                          "steady_state_tokens_per_second", "peak_memory_mib"):
                mean, std = stats([row.get(field) for row in runs])
                record[f"{field}_mean"] = _csv_value(mean)
                record[f"{field}_std"] = _csv_value(std)
            writer.writerow(record)
    return path


def _csv_value(value: Any) -> Any:
    """None 写成空单元格；NaN 也写成空，避免 CSV 中出现 ``nan``。"""

    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def _uniform(values: Sequence[Any]) -> Any:
    """所有值一致时返回该值（统一成 bool/int），否则返回 None。"""

    distinct = set(values)
    if len(distinct) != 1:
        return None
    return next(iter(distinct))


def _ordered(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """按 (序列长度, ATTENTIONS 中的顺序) 排序，使 CSV 行顺序与图例顺序稳定。"""

    return sorted(
        (dict(row) for row in results),
        key=lambda row: (int(row["max_length"]), ATTENTIONS.index(row["attention"])),
    )


def write_summary(
    results: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    lengths: Sequence[int] | None = None,
    smoke: bool | None = None,
    max_batches: int | None = None,
) -> Path:
    """写 ``summary.json`` 与 ``summary.csv``（每行一组，列为关键指标），返回 CSV 路径。

    ``smoke`` / ``max_batches`` / ``seed`` 未显式给出时从运行记录推断：全部一致则写该值，混合则写 null。
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = _ordered(results)
    seed = _uniform([row.get("seed") for row in ordered])
    if smoke is None:
        smoke = _uniform([row.get("smoke") for row in ordered])
    if max_batches is None:
        max_batches = _uniform([row.get("max_batches") for row in ordered])
    (output_dir / SUMMARY_FILE).write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "lengths": list(lengths) if lengths is not None
                else sorted({int(r["max_length"]) for r in ordered}),
                "attentions": list(ATTENTIONS),
                "seed": seed,
                "smoke": smoke,
                "max_batches": max_batches,
                "runs": ordered,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore", restval="")
        writer.writeheader()
        for row in ordered:
            writer.writerow({column: _csv_value(row.get(column)) for column in SUMMARY_COLUMNS})
    return csv_path


# ---------------------------------------------------------------- 可视化


def _usable(value: Any) -> bool:
    """null / NaN 的点在图中跳过，而不是崩溃。"""

    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _series(results: Sequence[Mapping[str, Any]], attention: str, field: str) -> list[tuple[int, float]]:
    """某一注意力在 ``field`` 上的 (长度, 数值) 列表，已跳过 null/NaN。"""

    return [
        (int(row["max_length"]), float(row[field]))
        for row in _ordered(results)
        if row["attention"] == attention and _usable(row.get(field))
    ]


def _skipped_note(results: Sequence[Mapping[str, Any]], field: str) -> str:
    count = sum(1 for row in results if not _usable(row.get(field)))
    return f"{count} run(s) with null {field} skipped" if count else ""


def plot_results(results: Sequence[Mapping[str, Any]], output_dir: str | Path) -> Path:
    """画 ``comparison_curves.png`` 与每个长度的 ``loss_curves_T<T>.png``，返回主图路径。"""

    output_dir = Path(output_dir)
    ordered = _ordered(results)
    path = plot_comparison_curves(ordered, output_dir / COMPARISON_FIGURE)
    for length in dict.fromkeys(int(row["max_length"]) for row in ordered):
        plot_loss_curves(
            [row for row in ordered if int(row["max_length"]) == length],
            output_dir / f"loss_curves_T{length}.png",
            base_dir=output_dir,
        )
    return path


def plot_comparison_curves(results: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """三个面板（x 轴为序列长度 T）：最终 train/val loss、tokens/s（全程平均与稳态）、峰值显存 MiB。

    每条曲线按注意力类型区分（颜色/标记），实线为 train 或全程平均，虚线为 val 或稳态值。
    null/NaN 的点被跳过，并在图注中注明。
    """

    lengths = sorted({int(row["max_length"]) for row in results})
    position = {length: index for index, length in enumerate(lengths)}
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    for attention in ATTENTIONS:
        color, marker = ATTENTION_STYLE[attention]["color"], ATTENTION_STYLE[attention]["marker"]
        for split in ("train", "val"):
            points = _series(results, attention, f"final_{split}_loss")
            axes[0].plot([position[t] for t, _ in points], [y for _, y in points], marker=marker, color=color,
                         linestyle=LINE_STYLE[split], label=f"{attention} {split}")
        for field, label, line in (
            ("mean_tokens_per_second", "mean (all epochs)", "mean"),
            ("steady_state_tokens_per_second", "steady state (epoch >= 2)", "steady"),
        ):
            points = _series(results, attention, field)
            axes[1].plot([position[t] for t, _ in points], [y for _, y in points], marker=marker, color=color,
                         linestyle=LINE_STYLE[line], label=f"{attention} {label}")
        points = _series(results, attention, "peak_memory_mib")
        axes[2].plot([position[t] for t, _ in points], [y for _, y in points], marker=marker, color=color,
                     label=attention)

    axes[0].set(title="Final cross-entropy by sequence length", ylabel="cross-entropy (lower is better)")
    axes[1].set(title="Training throughput by sequence length", ylabel="tokens/s (higher is better)")
    axes[2].set(title="Peak memory allocated by sequence length", ylabel="MiB (lower is better)")
    for axis in axes:
        axis.set_xticks(range(len(lengths)))
        axis.set_xticklabels([str(length) for length in lengths])
        axis.set_xlabel("sequence length T (equal spacing, not to scale)")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    notes = [note for note in (
        _skipped_note(results, "peak_memory_mib"),
        _skipped_note(results, "steady_state_tokens_per_second"),
    ) if note]
    if not any(_usable(row.get("peak_memory_mib")) for row in results):
        notes.append("peak memory unavailable on this device (CPU reports null)")
    if notes:
        axes[2].text(0.02, 0.02, "\n".join(notes), ha="left", va="bottom", transform=axes[2].transAxes,
                     fontsize=8, color="tab:gray")
    figure.suptitle(
        "softmax vs linear attention — same corpus split, seed and hyperparameters; "
        "each T pairs the two attention types"
    )
    # 口径说明放进图注：吞吐的定义、稳态值的含义、x 轴等距而非按比例。
    figure.text(
        0.5, 0.005,
        "Throughput = inputs.numel() (= batch × (T − 1)) / synchronized train-step seconds (indexing, copy, "
        "forward, backward, clip, optimizer step);\n"
        "steady state = token-weighted mean over epochs ≥ 2 (epoch 1 includes CUDA warm-up). "
        "Peak memory = torch.cuda.max_memory_allocated() (null on CPU). x axis equally spaced, not to scale.",
        ha="center", va="bottom", fontsize=8, color="tab:gray", linespacing=1.4,
    )
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    figure.savefig(Path(path), dpi=160)
    plt.close(figure)
    return Path(path)


def plot_loss_curves(
    results: Sequence[Mapping[str, Any]], path: str | Path, *, base_dir: str | Path | None = None
) -> Path:
    """某一序列长度下两种注意力的逐 epoch train/val loss（读取各组运行目录内的 history.json）。

    ``base_dir`` 不为 None 时，若 metrics 中记录的 ``output_dir`` 已不可达（例如从别的目录运行
    ``--plot-only``），回退到 ``base_dir/<运行目录名>/history.json``。
    """

    if not results:
        raise ValueError("no runs to plot")
    length = int(results[0]["max_length"])
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for attention in ATTENTIONS:
        rows = [row for row in results if row["attention"] == attention]
        if not rows:
            continue
        history_path = Path(rows[0]["output_dir"]) / "history.json"
        if not history_path.is_file() and base_dir is not None:
            history_path = Path(base_dir) / Path(rows[0]["output_dir"]).name / "history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        epochs = [int(row["epoch"]) for row in history]
        color, marker = ATTENTION_STYLE[attention]["color"], ATTENTION_STYLE[attention]["marker"]
        for split in ("train", "val"):
            axis.plot(epochs, [float(row[f"{split}_loss"]) for row in history], marker=marker, markersize=4,
                      color=color, linestyle=LINE_STYLE[split], label=f"{attention} {split}")
    axis.set(title=f"Cross-entropy per epoch at T={length}", xlabel="epoch", ylabel="cross-entropy")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(Path(path), dpi=160)
    plt.close(figure)
    return Path(path)


# ---------------------------------------------------------------- 推理基准作图

_BENCHMARK_NUMERIC = (
    "length", "batch_size", "new_tokens", "first_token_ms", "decode_tokens_per_second",
    "peak_memory_bytes", "attention_cache_bytes", "train_tokens_per_second",
    "train_forward_ms", "train_backward_ms", "chunk_size",
)
INFERENCE_CACHE_FIGURE = "inference_cache.png"
INFERENCE_DECODE_FIGURE = "inference_decode.png"


def load_benchmark_rows(path: str | Path) -> list[dict[str, Any]]:
    """读取 ``benchmark.py`` 写出的 CSV，把已知数值列转成 float/int；空值保持 None。"""

    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = dict(row)
            for key in _BENCHMARK_NUMERIC:
                if key in parsed:
                    value = parsed[key]
                    if value in ("", None):
                        parsed[key] = None
                    else:
                        parsed[key] = float(value)
            rows.append(parsed)
    if not rows:
        raise ValueError(f"benchmark csv is empty: {path}")
    return rows


def _pick_decode_batch(rows: Sequence[Mapping[str, Any]], batch: int | None) -> int:
    """选择作图用的 decode batch：显式给定优先，否则用 4（报告锚点），没有就用最大的可用值。"""

    available = sorted({int(row["batch_size"]) for row in rows
                        if row.get("mode") == "generate" and _usable(row.get("batch_size"))})
    if not available:
        raise ValueError("benchmark csv has no generate rows")
    if batch is not None:
        if batch not in available:
            raise ValueError(f"batch {batch} not in benchmark csv; available: {available}")
        return batch
    return 4 if 4 in available else available[-1]


def _generate_series(
    rows: Sequence[Mapping[str, Any]], attention: str, implementation: str,
    field: str, batch: int,
) -> list[tuple[int, float]]:
    points = [
        (int(row["length"]), float(row[field]))
        for row in rows
        if row.get("mode") == "generate" and row.get("attention") == attention
        and row.get("implementation") == implementation and int(row["batch_size"]) == batch
        and _usable(row.get(field))
    ]
    return sorted(points)


def plot_inference_cache(
    rows: Sequence[Mapping[str, Any]], path: str | Path, *, batch: int | None = None
) -> Path:
    """缓存大小随序列长度变化：linear 状态缓存 vs softmax KV cache（纵轴对数刻度）。

    每条线对应一种注意力在 ``implementation == "cached"`` 下的 ``attention_cache_bytes``。
    缓存按 batch 线性增长，因此只画一个 batch（默认 4），并在图注中说明。
    """

    chosen = _pick_decode_batch(rows, batch)
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    for attention in ("linear", "softmax"):
        points = _generate_series(rows, attention, "cached", "attention_cache_bytes", chosen)
        if not points:
            continue
        color, marker = ATTENTION_STYLE[attention]["color"], ATTENTION_STYLE[attention]["marker"]
        axis.plot([t for t, _ in points], [y for _, y in points], marker=marker, color=color,
                  label=f"{attention} cached")
    axis.set_yscale("log")
    axis.set(title="Attention cache size vs. sequence length (cached decode)",
             xlabel="sequence length T", ylabel="attention_cache_bytes (log scale)")
    axis.grid(alpha=0.3, which="both")
    axis.legend()
    ratio = _cache_ratio(rows, chosen)
    note = f"batch = {chosen}; cache scales linearly with batch. "
    if ratio is not None:
        note += f"At the longest T, softmax / linear = {ratio:.0f}x."
    figure.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8, color="tab:gray")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(Path(path), dpi=160)
    plt.close(figure)
    return Path(path)


def _cache_ratio(rows: Sequence[Mapping[str, Any]], batch: int) -> float | None:
    """最长 T 下 softmax 与 linear 的注意力缓存字节数之比。"""

    lengths = sorted({int(row["length"]) for row in rows if row.get("mode") == "generate"})
    if not lengths:
        return None
    longest = lengths[-1]
    values = {}
    for attention in ("linear", "softmax"):
        points = dict(_generate_series(rows, attention, "cached", "attention_cache_bytes", batch))
        if longest not in points or points[longest] <= 0:
            return None
        values[attention] = points[longest]
    return values["softmax"] / values["linear"]


def plot_inference_decode(
    rows: Sequence[Mapping[str, Any]], path: str | Path, *, batch: int | None = None
) -> Path:
    """解码吞吐随序列长度变化：linear/softmax × cached/full 共四条线。"""

    chosen = _pick_decode_batch(rows, batch)
    figure, axis = plt.subplots(figsize=(7.6, 4.8))
    styles = {
        ("linear", "cached"): dict(color=ATTENTION_STYLE["linear"]["color"], linestyle="-",
                                   marker=ATTENTION_STYLE["linear"]["marker"]),
        ("linear", "full"): dict(color=ATTENTION_STYLE["linear"]["color"], linestyle="--",
                                 marker=ATTENTION_STYLE["linear"]["marker"]),
        ("softmax", "cached"): dict(color=ATTENTION_STYLE["softmax"]["color"], linestyle="-",
                                    marker=ATTENTION_STYLE["softmax"]["marker"]),
        ("softmax", "full"): dict(color=ATTENTION_STYLE["softmax"]["color"], linestyle="--",
                                  marker=ATTENTION_STYLE["softmax"]["marker"]),
    }
    for (attention, implementation), style in styles.items():
        points = _generate_series(rows, attention, implementation, "decode_tokens_per_second", chosen)
        if not points:
            continue
        axis.plot([t for t, _ in points], [y for _, y in points],
                  label=f"{attention} {'cached' if implementation == 'cached' else 'full prefix'}",
                  **style)
    axis.set(title=f"Decode throughput vs. sequence length (batch = {chosen})",
             xlabel="sequence length T", ylabel="decode tokens/s (higher is better)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.text(0.5, 0.01,
                "new_tokens = 64 per run, greedy decode; cached = stateful linear cache / KV cache, "
                "full = recompute the whole prefix every step.",
                ha="center", va="bottom", fontsize=8, color="tab:gray")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(Path(path), dpi=160)
    plt.close(figure)
    return Path(path)
