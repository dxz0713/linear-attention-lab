"""命令行训练入口：构建数据、训练 TinyGPT（softmax baseline 或 linear attention）并输出产物。

示例：
    uv run --frozen --extra cu130 python train.py --attention softmax
    uv run --frozen --extra cu130 python train.py --attention linear --max-length 256
    uv run --frozen --extra cu130 python train.py --smoke --max-batches 2 --epochs 2 --attention linear

产物写入 ``<output-dir>/<attention>_T<max_length>[_smoke][_mb<n>]/``（smoke 与正式运行、
使用 ``--max-batches`` 的运行互不覆盖；若目录已有 ``metrics.json``，默认拒绝覆盖，需 ``--overwrite``）：
``history.json``、``metrics.json``、``training_curves.png``、``samples.txt``、``checkpoint.pt``。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import build_dataset
from src.training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_D_FF,
    DEFAULT_D_MODEL,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_NUM_HEADS,
    DEFAULT_NUM_LAYERS,
    DEFAULT_SEED,
    SAMPLE_PROMPTS,
    add_model_options,
    choose_device,
    ensure_run_dir_writable,
    run_name,
    save_checkpoint,
    save_curves,
    save_samples,
    train_model,
)

DEFAULT_MAX_LENGTH = 128
DEFAULT_CORPUS = "data/tiny_corpus.txt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数；``argv=None`` 时读取 ``sys.argv``。"""

    parser = argparse.ArgumentParser(
        description="Linear Attention 复现 - 训练入口（softmax baseline / linear attention）"
    )
    parser.add_argument("--attention", choices=["softmax", "linear"], default="softmax",
                        help="注意力核：softmax（baseline）或 linear")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="块长度 T")
    parser.add_argument("--output-dir", type=str, default="outputs", help="输出根目录")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    parser.add_argument("--smoke", action="store_true", help="只用语料前 8 句并缩小块数，快速检查流程")
    parser.add_argument("--max-batches", type=int, default=None, help="每个 epoch 最多训练的 batch 数")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--num-heads", type=int, default=DEFAULT_NUM_HEADS)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--d-ff", type=int, default=DEFAULT_D_FF)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--corpus", type=str, default=DEFAULT_CORPUS, help="语料文件路径")
    parser.add_argument("--overwrite", action="store_true",
                        help="允许覆盖已存在 metrics.json 的运行目录（默认拒绝）")
    add_model_options(parser)
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.max_length < 2:
        raise ValueError("--max-length must be >= 2 (T=1 cannot build a next-token target)")
    positive_ints = ("max_length", "epochs", "batch_size", "d_model", "num_heads", "num_layers", "d_ff", "chunk_size")
    for name in positive_ints:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("--max-batches must be positive")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if args.lr <= 0:
        raise ValueError("--lr must be positive")
    if args.d_model % args.num_heads != 0:
        raise ValueError("--d-model must be divisible by --num-heads")


def output_directory(args: argparse.Namespace) -> Path:
    """``<output-dir>/<attention>_T<T>[_smoke][_mb<n>]``。"""

    return Path(args.output_dir) / run_name(
        args.attention, args.max_length, smoke=args.smoke, max_batches=args.max_batches
    )


def main(argv: list[str] | None = None):
    """运行一次完整训练，返回 ``(model, history, summary)``；可被测试直接调用。"""

    args = parse_args(argv)
    validate_args(args)
    out_dir = ensure_run_dir_writable(output_directory(args), overwrite=args.overwrite)
    device = choose_device(args.device)
    dataset = build_dataset(args.corpus, args.max_length, seed=args.seed, smoke=args.smoke)
    print(
        f"device={device}; attention={args.attention}; vocabulary={len(dataset.vocab)}; "
        f"train_sentences={len(dataset.train_sentences)}; val_sentences={len(dataset.val_sentences)}; "
        f"train_blocks={tuple(dataset.train_blocks.shape)}; val_blocks={tuple(dataset.val_blocks.shape)}"
    )
    model, history, summary = train_model(
        args.attention,
        vocab_size=len(dataset.vocab),
        pad_id=dataset.vocab.pad_id,
        train_blocks=dataset.train_blocks,
        val_blocks=dataset.val_blocks,
        max_length=args.max_length,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        seed=args.seed,
        max_batches=args.max_batches,
        precision=args.precision,
        chunk_size=args.chunk_size,
        linear_kernel=args.linear_kernel,
        softmax_backend=args.softmax_backend,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        **summary,
        "smoke": bool(args.smoke),
        "corpus": args.corpus,
        "train_sentences": len(dataset.train_sentences),
        "val_sentences": len(dataset.val_sentences),
        "output_dir": str(out_dir),
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_curves(history, out_dir / "training_curves.png")
    save_samples(model, dataset.vocab, SAMPLE_PROMPTS, out_dir / "samples.txt", device=device)
    save_checkpoint(out_dir / "checkpoint.pt", model, dataset.vocab.itos, args)
    print(
        f"final_train_loss={metrics['final_train_loss']:.4f}; "
        f"final_val_loss={metrics['final_val_loss']:.4f}; "
        f"mean_tokens_per_second={metrics['mean_tokens_per_second']:.0f}; "
        f"peak_memory_bytes={metrics['peak_memory_bytes']}"
    )
    print(f"saved history.json, metrics.json, training_curves.png, samples.txt, checkpoint.pt to {out_dir}")
    return model, history, metrics


if __name__ == "__main__":
    main()
