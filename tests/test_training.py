"""数据划分、防泄漏、可复现性与训练入口的端到端测试（CPU、小尺寸）。"""

import json
import math
from pathlib import Path

import pytest
import torch

import train
from src.data import (
    SMOKE_SENTENCES,
    TRAIN_BLOCKS,
    VAL_BLOCKS,
    build_dataset,
    encode_sentences,
    gpt_inputs_and_labels,
    load_corpus,
    pack_blocks,
    split_sentences,
)
from src.models import build_model
from src.training import (
    PeakMemoryTracker,
    RunDirectoryExistsError,
    choose_device,
    ensure_run_dir_writable,
    run_name,
    seed_everything,
    train_model,
)

CORPUS = Path(__file__).resolve().parents[1] / "data" / "tiny_corpus.txt"
METRIC_FIELDS = {
    "attention", "max_length", "seed", "smoke", "max_batches", "epochs", "batch_size",
    "device", "torch_version", "cuda_version", "python_version", "final_train_loss",
    "final_val_loss", "mean_tokens_per_second", "peak_memory_bytes", "steps",
}
HISTORY_FIELDS = {"train_loss", "train_accuracy", "val_loss", "val_accuracy", "tokens_per_second"}
TINY = dict(d_model=16, num_heads=2, num_layers=1, d_ff=32, dropout=0.1, lr=3e-3, epochs=2, batch_size=8)


def test_split_is_deterministic_disjoint_and_covers_the_corpus():
    sentences = load_corpus(CORPUS)
    assert len(sentences) == 40
    train_sentences, val_sentences = split_sentences(sentences, seed=42)
    again_train, again_val = split_sentences(sentences, seed=42)
    assert train_sentences == again_train and val_sentences == again_val
    assert (len(train_sentences), len(val_sentences)) == (32, 8)
    assert not set(train_sentences) & set(val_sentences)
    assert sorted(train_sentences + val_sentences) == sorted(sentences)
    other_train, other_val = split_sentences(sentences, seed=1)
    assert sorted(other_train + other_val) == sorted(sentences)
    assert set(other_val) != set(val_sentences)


def test_block_shapes_counts_and_determinism():
    dataset = build_dataset(CORPUS, max_length=48, seed=42)
    assert dataset.train_blocks.shape == (TRAIN_BLOCKS, 48)
    assert dataset.val_blocks.shape == (VAL_BLOCKS, 48)
    assert dataset.train_blocks.dtype == dataset.val_blocks.dtype == torch.long
    pad_id = dataset.vocab.pad_id
    assert not (dataset.train_blocks == pad_id).any()
    assert not (dataset.val_blocks == pad_id).any()
    again = build_dataset(CORPUS, max_length=48, seed=42)
    assert torch.equal(dataset.train_blocks, again.train_blocks)
    assert torch.equal(dataset.val_blocks, again.val_blocks)


def test_no_validation_sentence_leaks_into_training_blocks():
    dataset = build_dataset(CORPUS, max_length=64, seed=42)
    train_stream = dataset.train_blocks.flatten().tolist()
    val_stream = dataset.val_blocks.flatten().tolist()
    for sentence in dataset.val_sentences:
        encoded = encode_sentences([sentence], dataset.vocab)[0]
        assert not contains_subsequence(train_stream, encoded), sentence
        assert contains_subsequence(val_stream, encoded)
    for sentence in dataset.train_sentences:
        encoded = encode_sentences([sentence], dataset.vocab)[0]
        assert contains_subsequence(train_stream, encoded)
        assert not contains_subsequence(val_stream, encoded)


def contains_subsequence(stream: list[int], pattern: list[int]) -> bool:
    """暴力检查 pattern 是否作为连续子序列出现在 stream 中。"""

    width = len(pattern)
    return any(stream[start : start + width] == pattern for start in range(len(stream) - width + 1))


def test_smoke_mode_uses_first_eight_sentences_and_fewer_blocks():
    sentences = load_corpus(CORPUS)
    dataset = build_dataset(CORPUS, max_length=32, seed=42, smoke=True)
    used = set(dataset.train_sentences) | set(dataset.val_sentences)
    assert used <= set(sentences[:SMOKE_SENTENCES])
    assert len(dataset.train_sentences) + len(dataset.val_sentences) == SMOKE_SENTENCES
    assert dataset.train_blocks.shape[0] < TRAIN_BLOCKS
    assert dataset.val_blocks.shape[0] < VAL_BLOCKS
    # 词表仍基于全部 40 句构建，与正式实验保持同一个分词器。
    assert len(dataset.vocab) == len(build_dataset(CORPUS, 32).vocab)


def test_pack_blocks_repeats_truncates_and_has_no_padding():
    ids = [[7, 1, 2, 6], [7, 3, 6]]
    blocks = pack_blocks(ids, block_length=5, num_blocks=2)
    stream = [7, 1, 2, 6, 7, 3, 6]
    assert blocks.tolist() == [stream[:5], (stream * 2)[5:10]]
    assert blocks.dtype == torch.long
    with pytest.raises(ValueError):
        pack_blocks([], 4, 1)
    with pytest.raises(ValueError):
        pack_blocks(ids, 0, 1)


def test_gpt_inputs_and_labels_matches_lab8_shift():
    ids = torch.tensor([[5, 1, 2, 6], [5, 3, 0, 0]])
    inputs, labels, valid = gpt_inputs_and_labels(ids, pad_id=0)
    assert inputs.tolist() == [[5, 1, 2], [5, 3, 0]]
    assert labels.tolist() == [[1, 2, 6], [3, -100, -100]]
    assert valid.tolist() == [[True, True, True], [True, True, False]]


def test_seed_everything_makes_cpu_random_draws_reproducible():
    seed_everything(123)
    first = torch.rand(4)
    seed_everything(123)
    assert torch.equal(first, torch.rand(4))
    assert torch.backends.cudnn.deterministic is True
    assert choose_device("cpu") == torch.device("cpu")


def test_same_seed_training_is_bitwise_reproducible_on_cpu():
    dataset = build_dataset(CORPUS, max_length=16, seed=42, smoke=True)
    runs = []
    for _ in range(2):
        model, history, summary = train_model(
            "softmax", len(dataset.vocab), dataset.vocab.pad_id,
            dataset.train_blocks, dataset.val_blocks,
            max_length=16, device="cpu", seed=7, max_batches=2, log=None, **TINY,
        )
        runs.append((model, history, summary))
    (model_a, history_a, summary_a), (model_b, history_b, _) = runs
    quality_fields = (
        "epoch", "train_loss", "train_accuracy", "train_grad_norm",
        "val_loss", "val_accuracy", "tokens", "steps",
    )
    # 计时相关字段（elapsed_seconds / tokens_per_second）逐次不同，不参与逐位比较。
    assert [{k: row[k] for k in quality_fields} for row in history_a] == [
        {k: row[k] for k in quality_fields} for row in history_b
    ]
    assert history_a[0]["train_loss"] == history_b[0]["train_loss"]
    assert history_a[-1]["train_loss"] < history_a[0]["train_loss"]
    for name, tensor in model_a.state_dict().items():
        assert torch.equal(tensor, model_b.state_dict()[name]), name
    assert summary_a["peak_memory_bytes"] is None
    assert summary_a["peak_memory_mib"] is None
    assert summary_a["steps"] == TINY["epochs"] * 2
    assert HISTORY_FIELDS <= set(history_a[0])
    # 稳态吞吐 = epoch >= 2 的 token 加权平均；全程平均 = 所有 epoch。
    steady_tokens = history_a[1]["tokens"]
    assert summary_a["steady_state_tokens_per_second"] == pytest.approx(
        steady_tokens / history_a[1]["epoch_seconds"]
    )
    assert summary_a["mean_tokens_per_second"] == pytest.approx(
        sum(row["tokens"] for row in history_a) / sum(row["epoch_seconds"] for row in history_a)
    )
    assert summary_a["best_val_loss"] == min(row["val_loss"] for row in history_a)
    assert summary_a["deterministic"] is True
    assert "git_commit" in summary_a and "timestamp" in summary_a
    assert summary_a["timestamp"].startswith("20") and "T" in summary_a["timestamp"]
    # 只有 1 个 epoch 时没有稳态值。
    single = train_model(
        "softmax", len(dataset.vocab), dataset.vocab.pad_id,
        dataset.train_blocks, dataset.val_blocks,
        max_length=16, device="cpu", seed=7, max_batches=1, log=None,
        **{**TINY, "epochs": 1},
    )[2]
    assert single["steady_state_tokens_per_second"] is None


def test_run_name_and_overwrite_protection(tmp_path):
    assert run_name("softmax", 128) == "softmax_T128"
    assert run_name("linear", 256, smoke=True) == "linear_T256_smoke"
    assert run_name("linear", 256, max_batches=3) == "linear_T256_mb3"
    assert run_name("linear", 256, smoke=True, max_batches=3) == "linear_T256_smoke_mb3"
    run_dir = tmp_path / "softmax_T128"
    assert ensure_run_dir_writable(run_dir) == run_dir and run_dir.is_dir()
    (run_dir / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RunDirectoryExistsError, match="--overwrite"):
        ensure_run_dir_writable(run_dir)
    assert ensure_run_dir_writable(run_dir, overwrite=True) == run_dir


def test_untrained_models_of_both_kinds_start_near_log_vocab_loss():
    dataset = build_dataset(CORPUS, max_length=32, seed=42, smoke=True)
    log_vocab = math.log(len(dataset.vocab))
    for attention in ("softmax", "linear"):
        torch.manual_seed(42)
        model = build_model(
            attention, vocab_size=len(dataset.vocab), pad_id=dataset.vocab.pad_id,
            d_model=32, num_heads=2, num_layers=2, d_ff=64, max_length=32, dropout=0.1,
        )
        with torch.no_grad():
            loss = model.loss(dataset.val_blocks)
        assert torch.isfinite(loss)
        assert abs(float(loss) - log_vocab) < 0.25, (attention, float(loss))


@pytest.mark.parametrize("attention", ["softmax", "linear"])
def test_train_main_produces_all_artifacts(attention, tmp_path, capsys):
    model, history, metrics = train.main([
        "--attention", attention, "--smoke", "--max-batches", "2", "--epochs", "1",
        "--device", "cpu", "--output-dir", str(tmp_path),
    ])
    out_dir = tmp_path / f"{attention}_T128_smoke_mb2"
    assert not (tmp_path / f"{attention}_T128").exists()  # smoke 不占用正式运行目录
    for name in ("history.json", "metrics.json", "training_curves.png", "samples.txt", "checkpoint.pt"):
        assert (out_dir / name).is_file() and (out_dir / name).stat().st_size > 0, name
    saved_history = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
    saved_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_history == history and saved_metrics == metrics
    assert len(history) == 1 and HISTORY_FIELDS <= set(history[0])
    assert METRIC_FIELDS <= set(metrics)
    assert history[0]["tokens_per_second"] > 0 and metrics["mean_tokens_per_second"] > 0
    assert metrics["peak_memory_bytes"] is None  # CPU
    assert metrics["device"] == "cpu" and metrics["smoke"] is True
    assert metrics["attention"] == attention and metrics["max_batches"] == 2
    assert metrics["steps"] == 2  # smoke 训练集 32 块 / batch 16 = 2 步
    assert metrics["final_val_loss"] == history[0]["val_loss"]
    assert metrics["cuda_version"] == torch.version.cuda
    checkpoint = torch.load(out_dir / "checkpoint.pt", weights_only=False)
    assert checkpoint["attention"] == attention
    assert checkpoint["model"]["lm_head.weight"].shape[0] == len(checkpoint["vocab"])
    assert 0 < metrics["final_val_loss"] < math.log(len(checkpoint["vocab"])) + 0.5
    assert "epoch 001/1" in capsys.readouterr().out
    # 已有 metrics.json 时默认拒绝覆盖；--overwrite 才允许重跑。
    argv = [
        "--attention", attention, "--smoke", "--max-batches", "2", "--epochs", "1",
        "--device", "cpu", "--output-dir", str(tmp_path),
    ]
    with pytest.raises(RunDirectoryExistsError, match="metrics.json"):
        train.main(argv)
    train.main([*argv, "--overwrite"])
    assert (out_dir / "metrics.json").is_file()


def test_train_rejects_max_length_below_two():
    with pytest.raises(ValueError, match="max-length"):
        train.main(["--max-length", "1", "--device", "cpu", "--output-dir", "unused"])
    for args in (["--epochs", "0"], ["--max-batches", "0"], ["--dropout", "1.0"]):
        with pytest.raises(ValueError):
            train.main([*args, "--device", "cpu", "--output-dir", "unused"])


def test_peak_memory_tracker_on_cpu_returns_none():
    with PeakMemoryTracker("cpu") as tracker:
        torch.zeros(4)
    assert tracker.peak_bytes() is None
