"""对照实验矩阵的端到端测试（CPU、小尺寸）：字段完整、汇总、曲线、覆盖保护与稳态吞吐口径。"""

import csv
import json
from pathlib import Path

import pytest
import torch

import experiment
from src.data import build_dataset
from src.experiment import (
    ATTENTIONS,
    REQUIRED_METRIC_FIELDS,
    SUMMARY_COLUMNS,
    discover_results,
    load_results,
    plot_comparison_curves,
    run_directory,
    validate_lengths,
    write_multiseed_summary,
)
from src.training import RunDirectoryExistsError

SMALL_MODEL = ["--d-model", "16", "--num-heads", "2", "--num-layers", "1", "--d-ff", "32"]
LENGTHS = [8, 16]
ROOT = Path(__file__).resolve().parents[1]
# 正式实验语料（Tiny Shakespeare）：token 流足够长，可在 repeats == 1 下填满 128 块。
FORMAL_CORPUS = ROOT / "data" / "formal_corpus.txt"
# 小语料（lab8 的 40 句）：只用于 smoke 与 repeats == 1 的失败路径。
TINY_CORPUS = ROOT / "data" / "tiny_corpus.txt"


def run_matrix(output_dir: Path, *extra: str, lengths=LENGTHS) -> list[dict]:
    return experiment.main([
        "--output-dir", str(output_dir), "--lengths", *[str(length) for length in lengths],
        "--epochs", "2", "--max-batches", "1", "--device", "cpu",
        "--corpus", str(FORMAL_CORPUS), *SMALL_MODEL, *extra,
    ])


def test_full_matrix_records_everything(tmp_path):
    results = run_matrix(tmp_path)
    assert len(results) == len(ATTENTIONS) * len(LENGTHS) == 4  # 2 个长度 × 2 种注意力
    assert [(row["max_length"], row["attention"]) for row in results] == [
        (8, "softmax"), (8, "linear"), (16, "softmax"), (16, "linear"),
    ]
    for row in results:
        assert set(REQUIRED_METRIC_FIELDS) <= set(row), sorted(set(REQUIRED_METRIC_FIELDS) - set(row))
        assert row["smoke"] is False and row["max_batches"] == 1 and row["epochs"] == 2
        assert row["seed"] == 42 and row["batch_size"] == 16 and row["device"] == "cpu"
        assert row["device_name"] == "CPU" and row["torch_version"] == torch.__version__
        assert row["deterministic"] is True
        assert isinstance(row["git_commit"], (str, type(None)))
        assert "git_dirty" in row and "git_dirty" in SUMMARY_COLUMNS
        assert isinstance(row["git_dirty"], (bool, type(None)))
        assert isinstance(row["timestamp"], str) and row["timestamp"][4] == "-"
        # 语料换成 1 万词级别后初始 loss 约 ln(vocab_size) ≈ 9.35，这里只检查数值有限且在合理区间内。
        assert 0 < row["final_val_loss"] < 20 and row["best_val_loss"] <= row["final_val_loss"]
        assert row["peak_memory_bytes"] is None and row["peak_memory_mib"] is None
        assert row["train_repeats"] == 1 and row["val_repeats"] == 1
        assert row["corpus"].endswith("formal_corpus.txt")
        assert row["steps"] == 2 and row["mean_tokens_per_second"] > 0
        assert row["d_model"] == 16 and row["num_layers"] == 1
        # 每组运行的产物齐全；smoke 未开启，目录名带 _mb1。
        run_dir = tmp_path / f"{row['attention']}_T{row['max_length']}_mb1"
        assert Path(row["output_dir"]) == run_dir
        for name in ("metrics.json", "history.json", "training_curves.png", "samples.txt", "checkpoint.pt"):
            assert (run_dir / name).is_file() and (run_dir / name).stat().st_size > 0, name
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        assert len(history) == 2 and history[-1]["val_loss"] == row["final_val_loss"]
        samples = (run_dir / "samples.txt").read_text(encoding="utf-8")
        assert samples.count("prompt: deep learning") == 1


def test_summary_csv_and_figures(tmp_path):
    results = run_matrix(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["lengths"] == LENGTHS and summary["attentions"] == list(ATTENTIONS)
    assert len(summary["runs"]) == 4
    with (tmp_path / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert list(rows[0]) == list(SUMMARY_COLUMNS)
    assert [(int(row["max_length"]), row["attention"]) for row in rows] == [
        (8, "softmax"), (8, "linear"), (16, "softmax"), (16, "linear"),
    ]
    assert rows[0]["peak_memory_bytes"] == "" and rows[0]["peak_memory_mib"] == ""  # null → 空单元格
    assert float(rows[0]["final_val_loss"]) == results[0]["final_val_loss"]
    for name in ("comparison_curves.png", "loss_curves_T8.png", "loss_curves_T16.png"):
        assert (tmp_path / name).is_file() and (tmp_path / name).stat().st_size > 0, name
    assert not (tmp_path / "loss_curves_T128.png").exists()


def test_steady_state_throughput_matches_hand_computation(tmp_path):
    results = run_matrix(tmp_path)
    for row in results:
        history = json.loads((Path(row["output_dir"]) / "history.json").read_text(encoding="utf-8"))
        steady_tokens = sum(epoch["tokens"] for epoch in history[1:])
        steady_seconds = sum(epoch["epoch_seconds"] for epoch in history[1:])
        steady = steady_tokens / steady_seconds
        assert row["steady_state_tokens_per_second"] == pytest.approx(steady, rel=1e-12)
        mean = sum(epoch["tokens"] for epoch in history) / sum(epoch["epoch_seconds"] for epoch in history)
        assert row["mean_tokens_per_second"] == pytest.approx(mean, rel=1e-12)
        # max-batches=1 → 每个 epoch 只有 1 步：tokens = 16 × (T - 1)。
        assert history[0]["tokens"] == 16 * (row["max_length"] - 1) and history[0]["steps"] == 1


def test_refuses_to_overwrite_without_flag_and_allows_with_it(tmp_path):
    run_matrix(tmp_path)
    metrics_path = tmp_path / "softmax_T8_mb1" / "metrics.json"
    before = metrics_path.read_text(encoding="utf-8")
    with pytest.raises(RunDirectoryExistsError, match="softmax_T8_mb1"):
        run_matrix(tmp_path)
    assert metrics_path.read_text(encoding="utf-8") == before
    run_matrix(tmp_path, "--overwrite")
    assert metrics_path.is_file()
    # 缺少任一组 metrics.json 时拒绝整体重跑，并且不会先跑完前几组再失败。
    (tmp_path / "linear_T16_mb1" / "metrics.json").unlink()
    with pytest.raises(RunDirectoryExistsError, match="softmax_T8_mb1"):
        run_matrix(tmp_path)
    assert not (tmp_path / "linear_T16_mb1" / "metrics.json").exists()


def test_plot_only_discovers_all_existing_runs(tmp_path):
    run_matrix(tmp_path)
    for name in ("comparison_curves.png", "loss_curves_T8.png", "summary.csv"):
        (tmp_path / name).unlink()
    # 不再要求重复 --smoke / --max-batches：自动发现 output_dir 下所有运行。
    results = experiment.main(["--output-dir", str(tmp_path), "--device", "cpu", "--plot-only"])
    assert [(row["max_length"], row["attention"]) for row in results] == [
        (8, "softmax"), (8, "linear"), (16, "softmax"), (16, "linear"),
    ]
    for name in ("comparison_curves.png", "loss_curves_T8.png", "loss_curves_T16.png", "summary.csv"):
        assert (tmp_path / name).is_file()
    # --lengths 只做过滤。
    filtered = experiment.main(["--output-dir", str(tmp_path), "--lengths", "8", "--plot-only"])
    assert [row["max_length"] for row in filtered] == [8, 8]
    assert (tmp_path / "loss_curves_T16.png").is_file()  # 上一次重画的图仍保留
    # 一个运行都没有时给出清晰报错。
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no run with metrics.json"):
        experiment.main(["--output-dir", str(empty), "--plot-only"])
    with pytest.raises(FileNotFoundError, match="lengths \\[32\\]"):
        experiment.main(["--output-dir", str(tmp_path), "--lengths", "32", "--plot-only"])


def test_partial_rerun_keeps_the_whole_matrix_in_summary(tmp_path):
    run_matrix(tmp_path)
    before = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert sorted(before["lengths"]) == [8, 16] and before["smoke"] is False and before["max_batches"] == 1
    # 只重跑 T=8 的两组，summary 仍包含 T=16 的两组。
    rerun = run_matrix(tmp_path, "--overwrite", lengths=[8])
    assert len(rerun) == 2
    with (tmp_path / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(int(row["max_length"]), row["attention"]) for row in rows] == [
        (8, "softmax"), (8, "linear"), (16, "softmax"), (16, "linear"),
    ]
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert sorted(summary["lengths"]) == [8, 16]
    assert (tmp_path / "loss_curves_T16.png").is_file()
    # 重跑后的 metrics.json 时间戳/内容更新，而 T=16 的保持原样。
    assert summary["runs"][0]["output_dir"] == str(tmp_path / "softmax_T8_mb1")


def test_smoke_and_max_batches_directory_names(tmp_path):
    experiment.main([
        "--output-dir", str(tmp_path), "--lengths", "8", "--epochs", "1", "--device", "cpu",
        "--smoke", *SMALL_MODEL,
    ])
    assert run_directory(tmp_path, "softmax", 8, smoke=True) == tmp_path / "softmax_T8_smoke"
    assert (tmp_path / "softmax_T8_smoke" / "metrics.json").is_file()
    assert not (tmp_path / "softmax_T8").exists()
    assert (tmp_path / "loss_curves_T8.png").is_file()
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["smoke"] is True and summary["max_batches"] is None
    with pytest.raises(RunDirectoryExistsError):
        experiment.main([
            "--output-dir", str(tmp_path), "--lengths", "8", "--epochs", "1", "--device", "cpu",
            "--smoke", *SMALL_MODEL,
        ])


def test_null_points_are_skipped_instead_of_crashing(tmp_path):
    rows = [
        {"attention": attention, "max_length": length, "final_train_loss": 5.0, "final_val_loss": 5.1,
         "mean_tokens_per_second": 1000.0, "steady_state_tokens_per_second": None if length == 8 else 1200.0,
         "peak_memory_mib": None}
        for length in (8, 16, 32) for attention in ATTENTIONS
    ]
    path = plot_comparison_curves(rows, tmp_path / "comparison_curves.png")
    assert path.is_file() and path.stat().st_size > 0
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path, lengths=[8])


def test_length_validation():
    assert validate_lengths([16, 8]) == (16, 8)
    for bad in ([1], [8, 8], []):
        with pytest.raises(ValueError):
            validate_lengths(bad)
    with pytest.raises(ValueError, match="lengths"):
        experiment.main(["--output-dir", "unused", "--lengths", "1", "--device", "cpu"])
    with pytest.raises(ValueError, match="divisible"):
        experiment.main(["--output-dir", "unused", "--d-model", "18", "--num-heads", "4", "--device", "cpu"])


def test_formal_runs_require_repeats_one(tmp_path):
    # 正式实验：小语料凑不满 128 个块，必须报错而不是悄悄重复文本。
    with pytest.raises(ValueError, match="repeats == 1"):
        build_dataset(TINY_CORPUS, 32, require_unique_blocks=True)
    dataset = build_dataset(FORMAL_CORPUS, 32, require_unique_blocks=True)
    assert dataset.train_repeats == 1 and dataset.val_repeats == 1
    assert dataset.train_blocks.shape == (128, 32) and dataset.val_blocks.shape == (16, 32)
    # smoke 模式允许重复（小语料只用于冒烟）。
    smoke = build_dataset(TINY_CORPUS, 32, smoke=True)
    assert smoke.train_repeats > 1
    # 走 CLI 时同样在开始训练前就失败，不会留下半成品目录。
    with pytest.raises(ValueError, match="repeats == 1"):
        experiment.main([
            "--output-dir", str(tmp_path), "--corpus", str(TINY_CORPUS), "--lengths", "8",
            "--epochs", "1", "--device", "cpu", *SMALL_MODEL,
        ])
    assert not list(tmp_path.glob("*/metrics.json"))


def test_discover_results_excludes_smoke_by_default(tmp_path):
    run_matrix(tmp_path)  # 4 个正式运行
    experiment.main([
        "--output-dir", str(tmp_path), "--lengths", "8", "--epochs", "1", "--device", "cpu",
        "--smoke", *SMALL_MODEL,
    ])  # 2 个冒烟运行，与正式运行混放在同一目录
    everything = discover_results(tmp_path, include_smoke=True)
    formal = discover_results(tmp_path)
    assert len(everything) == 6
    assert len(formal) == 4
    assert all(not row["smoke"] for row in formal)
    assert any(row["smoke"] for row in everything)
    # 只按 smoke 过滤长度时，仍然能用显式参数拿到它们。
    smoke_only = [row for row in everything if row["smoke"]]
    assert {row["max_length"] for row in smoke_only} == {8}
    # --plot-only 默认也不把 smoke 混进汇总。
    experiment.main(["--output-dir", str(tmp_path), "--device", "cpu", "--plot-only"])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["runs"]) == 4 and summary["smoke"] is False


def test_multiseed_summary_reports_mean_and_std(tmp_path):
    seeds = (42, 43, 44)
    values = {"best_val_loss": (4.0, 5.0, 6.0), "steady_state_tokens_per_second": (100.0, 200.0, 300.0)}
    for index, seed in enumerate(seeds):
        for attention in ATTENTIONS:
            run_dir = tmp_path / f"s{seed}" / f"{attention}_T64"
            run_dir.mkdir(parents=True)
            (run_dir / "metrics.json").write_text(json.dumps({
                "attention": attention, "max_length": 64, "seed": seed, "smoke": False,
                "max_batches": None, "epochs": 20, "batch_size": 16,
                "final_train_loss": 1.0, "final_val_loss": 9.0,
                "best_val_loss": values["best_val_loss"][index],
                "steady_state_tokens_per_second": values["steady_state_tokens_per_second"][index],
                "peak_memory_mib": None,
            }), encoding="utf-8")
    path = write_multiseed_summary([tmp_path / f"s{seed}" for seed in seeds], tmp_path / "ms.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2  # 两种注意力 × 1 个长度
    softmax = rows[0]
    assert softmax["attention"] == "softmax" and softmax["n_seeds"] == "3"
    assert softmax["seeds"] == "42 43 44"
    assert float(softmax["best_val_loss_mean"]) == pytest.approx(5.0)
    assert float(softmax["best_val_loss_std"]) == pytest.approx(1.0)  # 样本标准差（ddof=1）
    assert float(softmax["steady_state_tokens_per_second_mean"]) == pytest.approx(200.0)
    assert softmax["peak_memory_mib_mean"] == "" and softmax["peak_memory_mib_std"] == ""
    # 混入不同 epochs 的运行要拒绝，避免把 smoke 与正式运行统计在一起。
    mixed = json.loads((tmp_path / "s42" / "softmax_T64" / "metrics.json").read_text(encoding="utf-8"))
    mixed["epochs"] = 2
    (tmp_path / "s42" / "softmax_T64" / "metrics.json").write_text(json.dumps(mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="different epochs"):
        write_multiseed_summary([tmp_path / f"s{seed}" for seed in seeds], tmp_path / "ms2.csv")
