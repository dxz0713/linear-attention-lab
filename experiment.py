"""对照实验命令行入口：序列长度 × 注意力类型的运行矩阵、汇总与可视化。

示例：
    uv run --frozen --extra cu130 python experiment.py --output-dir outputs/experiment --seed 42 \
        --lengths 128 256 512 1024 --epochs 20
    uv run --frozen --extra cu130 python experiment.py --smoke --max-batches 2 --epochs 2
    uv run --frozen --extra cu130 python experiment.py --plot-only

每组运行写入 ``<output-dir>/<attention>_T<T>[_smoke][_mb<n>]/``（history.json、metrics.json、
training_curves.png、samples.txt、checkpoint.pt）；矩阵跑完后写 ``summary.json``、``summary.csv``、
``comparison_curves.png`` 与 ``loss_curves_T<T>.png``。已有 metrics.json 的运行默认拒绝覆盖，需 ``--overwrite``。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.experiment import (
    DEFAULT_HYPERPARAMS,
    DEFAULT_LENGTHS,
    INFERENCE_CACHE_FIGURE,
    INFERENCE_DECODE_FIGURE,
    THREE_WAY_FIGURE,
    load_benchmark_rows,
    load_results,
    plot_inference_cache,
    plot_inference_decode,
    plot_results,
    plot_three_way_throughput,
    run_experiment,
    validate_lengths,
    write_multiseed_summary,
    write_summary,
)
from src.training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CORPUS,
    DEFAULT_EPOCHS,
    DEFAULT_SEED,
    RunDirectoryExistsError,
    add_model_options,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数；``argv=None`` 时读取 ``sys.argv``。"""

    parser = argparse.ArgumentParser(
        description="Linear Attention 复现 - 对照实验（序列长度 × 注意力类型）"
    )
    parser.add_argument("--output-dir", type=str, default="outputs/experiment", help="输出根目录")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="训练随机种子（初始化与每轮块顺序；所有组相同）")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="句子级数据划分 seed（默认与 --seed 相同）")
    # --plot-only 用 --lengths 过滤已有结果，因此默认 None（不筛选）；正式运行在 main 中回退到 DEFAULT_LENGTHS。
    parser.add_argument("--lengths", type=int, nargs="+", default=None,
                        help="序列长度 T 列表（默认 128 256 512 1024；每个长度跑 softmax 与 linear 各一次）")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-batches", type=int, default=None, help="每个 epoch 最多训练的 batch 数")
    parser.add_argument("--smoke", action="store_true", help="只用语料前 8 句并缩小块数")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--overwrite", action="store_true",
                        help="允许覆盖已存在 metrics.json 的运行目录（默认拒绝）")
    parser.add_argument("--no-save-checkpoints", dest="save_checkpoints", action="store_false",
                        help="不保存 checkpoint.pt（仍保存指标、训练历史与图表）")
    parser.add_argument("--plot-only", action="store_true",
                        help="不训练，只根据已有 metrics.json / history.json 重画汇总与曲线")
    parser.add_argument("--corpus", type=str, default=DEFAULT_CORPUS, help="语料文件路径")
    parser.add_argument("--multiseed-dirs", type=str, nargs="+", default=None,
                        help="只做多 seed 汇总：给出每个 seed 的实验输出目录，"
                             "写 summary_multiseed.csv（均值±标准差）")
    parser.add_argument("--multiseed-csv", type=str, default=None,
                        help="summary_multiseed.csv 的输出路径（默认 <第一个目录>/summary_multiseed.csv）")
    parser.add_argument("--train-blocks", type=int, default=None,
                        help="训练块数基准（默认 128；长 T 下会自动减少以满足 repeats == 1）")
    parser.add_argument("--val-blocks", type=int, default=None,
                        help="验证块数基准（默认 16；长 T 下同样自动减少）")
    parser.add_argument("--no-adapt-batch-size", dest="adapt_batch_size", action="store_false",
                        help="关闭按 T 缩小 batch（默认开启：2048→8、4096→4，保证 16 384 token/步）")
    parser.add_argument("--inference-csv", type=str, default=None,
                        help="只根据 benchmark CSV 画推理缓存/解码两张图（不训练）")
    parser.add_argument("--inference-plot-dir", type=str, default="docs/results",
                        help="推理图的输出目录（默认 docs/results）")
    parser.add_argument("--cache-batch", type=int, default=None,
                        help="推理作图使用的 decode batch（默认 4；不存在时取最大的可用值）")
    parser.add_argument("--three-way-dirs", type=str, nargs="+", default=None,
                        help="只画三方吞吐图（linear / softmax SDPA / softmax explicit）："
                             "给出一个或多个已有实验输出目录，不训练")
    parser.add_argument("--three-way-figure", type=str, default=f"docs/results/{THREE_WAY_FIGURE}",
                        help=f"三方吞吐图的输出路径（默认 docs/results/{THREE_WAY_FIGURE}）")
    parser.add_argument("--three-way-explicit-max", type=int, default=None,
                        help="只保留 <= 该长度的 explicit 实测点，之后按 O(T²) 外推"
                             "（v4 用 2048：T=4096 的 explicit 在锁频下异常，不采用）")
    # 固定超参数（README 锁定的默认值）；暴露为参数只为 smoke / 测试用小模型。
    parser.add_argument("--d-model", type=int, default=DEFAULT_HYPERPARAMS["d_model"])
    parser.add_argument("--num-heads", type=int, default=DEFAULT_HYPERPARAMS["num_heads"])
    parser.add_argument("--num-layers", type=int, default=DEFAULT_HYPERPARAMS["num_layers"])
    parser.add_argument("--d-ff", type=int, default=DEFAULT_HYPERPARAMS["d_ff"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_HYPERPARAMS["dropout"])
    parser.add_argument("--lr", type=float, default=DEFAULT_HYPERPARAMS["lr"])
    add_model_options(parser)
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.lengths is not None:
        validate_lengths(args.lengths)
    for name in ("epochs", "batch_size", "d_model", "num_heads", "num_layers", "d_ff", "chunk_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("train_blocks", "val_blocks"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("--max-batches must be positive")
    if args.three_way_explicit_max is not None and args.three_way_explicit_max < 2:
        raise ValueError("--three-way-explicit-max must be >= 2")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if args.lr <= 0:
        raise ValueError("--lr must be positive")
    if args.d_model % args.num_heads != 0:
        raise ValueError("--d-model must be divisible by --num-heads")


def hyperparams(args: argparse.Namespace) -> dict:
    return {
        "d_model": args.d_model, "num_heads": args.num_heads, "num_layers": args.num_layers,
        "d_ff": args.d_ff, "dropout": args.dropout, "lr": args.lr,
        "precision": args.precision, "chunk_size": args.chunk_size,
        "linear_kernel": args.linear_kernel, "softmax_backend": args.softmax_backend,
    }


def main(argv: list[str] | None = None) -> list[dict]:
    """运行对照矩阵（或仅重画图 / 仅做多 seed 汇总），返回每组运行的 metrics 列表；可被测试直接调用。"""

    args = parse_args(argv)
    validate_args(args)
    if args.multiseed_dirs:
        path = Path(args.multiseed_csv or (Path(args.multiseed_dirs[0]) / "summary_multiseed.csv"))
        written = write_multiseed_summary(args.multiseed_dirs, path)
        print(f"multiseed summary -> {written}")
        return []
    if args.inference_csv:
        rows = load_benchmark_rows(args.inference_csv)
        plot_dir = Path(args.inference_plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        cache_path = plot_inference_cache(rows, plot_dir / INFERENCE_CACHE_FIGURE, batch=args.cache_batch)
        decode_path = plot_inference_decode(rows, plot_dir / INFERENCE_DECODE_FIGURE, batch=args.cache_batch)
        print(f"inference figures -> {cache_path}, {decode_path}")
        return []
    if args.three_way_dirs:
        figure_path = Path(args.three_way_figure)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        summary = plot_three_way_throughput(
            args.three_way_dirs, figure_path,
            explicit_max_length=args.three_way_explicit_max,
        )
        print(f"three-way throughput figure -> {figure_path}")
        print(f"measured points: {summary['measured']}")
        print(f"predicted explicit: {[(t, round(v, 1)) for t, v in summary['predicted']]}")
        print(f"crossover: {summary['crossover']}")
        return []
    if args.plot_only:
        # 自动发现 output_dir 下所有带 metrics.json 的运行；--lengths 只做过滤；smoke 默认排除。
        results = load_results(args.output_dir, lengths=args.lengths)
        write_summary(results, args.output_dir)
        plot_results(results, args.output_dir)
        print(f"replotted {len(results)} run(s) in {args.output_dir}")
        return results

    results = run_experiment(
        args.output_dir,
        lengths=args.lengths or DEFAULT_LENGTHS,
        seed=args.seed,
        split_seed=args.split_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        smoke=args.smoke,
        device=args.device,
        overwrite=args.overwrite,
        corpus=args.corpus,
        save_checkpoints=args.save_checkpoints,
        hyperparams=hyperparams(args),
        train_blocks=args.train_blocks,
        val_blocks=args.val_blocks,
        adapt_batch_size=args.adapt_batch_size,
    )
    csv_path = Path(args.output_dir) / "summary.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    print(f"\nsummary ({csv_path}):")
    header = ("attention,T,final_train_loss,final_val_loss,best_val_loss,"
              "tokens/s(mean),tokens/s(steady),peak_MiB,steps")
    print(header)
    for row in rows:
        print(",".join([
            row["attention"], row["max_length"],
            _fmt(row["final_train_loss"], ".4f"), _fmt(row["final_val_loss"], ".4f"),
            _fmt(row["best_val_loss"], ".4f"), _fmt(row["mean_tokens_per_second"], ".0f"),
            _fmt(row["steady_state_tokens_per_second"], ".0f"), _fmt(row["peak_memory_mib"], ".1f"),
            row["steps"],
        ]))
    return results


def _fmt(value: str, spec: str) -> str:
    """CSV 单元格转数字格式；空单元格（null）保持为空。"""

    return f"{float(value):{spec}}" if value not in ("", None) else ""


if __name__ == "__main__":
    try:
        main()
    except (RunDirectoryExistsError, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}") from error
