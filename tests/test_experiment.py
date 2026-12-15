"""对照实验矩阵的端到端测试（CPU、小尺寸）：字段完整、汇总、曲线、覆盖保护与稳态吞吐口径。"""

import csv
import json
from pathlib import Path

import pytest
import torch

import experiment
from src.data import adaptive_block_count, build_dataset
from src.experiment import (
    ATTENTIONS,
    INFERENCE_CACHE_FIGURE,
    INFERENCE_DECODE_FIGURE,
    PREDICTED_EXPLICIT_LABEL,
    REQUIRED_METRIC_FIELDS,
    SUMMARY_COLUMNS,
    THREE_WAY_FIGURE,
    _softmax_label,
    adaptive_batch_size,
    discover_results,
    find_throughput_crossover,
    load_benchmark_rows,
    load_results,
    plot_comparison_curves,
    plot_inference_cache,
    plot_inference_decode,
    plot_three_way_throughput,
    predict_quadratic,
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


# ---------------------------------------------------------------- 三方吞吐图（CPU、合成 metrics）


def write_throughput_run(
    directory: Path, attention: str, length: int, tps: float, backend: str | None = None
) -> Path:
    """在 ``directory/<attention>_T<T>`` 写一个最小 metrics.json，供三方吞吐图复用。"""

    run_dir = run_directory(directory, attention, length)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "attention": attention,
        "max_length": length,
        "smoke": False,
        "seed": 42,
        "steady_state_tokens_per_second": tps,
    }
    if backend is not None:
        payload["softmax_backend"] = backend
    (run_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


def test_find_throughput_crossover_first_crossing():
    linear = [(1024, 10.0), (2048, 20.0), (4096, 40.0), (8192, 50.0)]
    softmax = [(1024, 20.0), (2048, 30.0), (4096, 30.0), (8192, 60.0)]
    # 2048 仍然落后（20 < 30），4096 首次反超（40 > 30）。
    assert find_throughput_crossover(linear, softmax) == 4096


def test_find_throughput_crossover_without_crossing():
    linear = [(1024, 1.0), (2048, 2.0), (4096, 3.0)]
    softmax = [(1024, 9.0), (2048, 9.0), (4096, 9.0)]
    assert find_throughput_crossover(linear, softmax) is None
    # 长度不齐：只有两边都实测的 T 才参与比较，只有一边的点不算交叉。
    ragged_linear = [(1024, 1.0), (8192, 99.0)]
    ragged_softmax = [(1024, 9.0), (2048, 9.0), (4096, 9.0)]
    assert find_throughput_crossover(ragged_linear, ragged_softmax) is None
    assert find_throughput_crossover(ragged_linear, [(1024, 9.0), (8192, 9.0)]) == 8192
    assert find_throughput_crossover([], [(1024, 9.0)]) is None


def test_predict_quadratic_scales_with_t_squared():
    points = [(2048, 6400.0), (4096, 3200.0)]
    predicted = predict_quadratic(points, [4096, 8192, 16384])
    assert [length for length, _ in predicted] == [8192, 16384]  # 不外推 <= 最后实测点的 T
    assert predicted[0][1] == pytest.approx(3200.0 / 4)   # T 翻倍 → ÷ 4
    assert predicted[1][1] == pytest.approx(3200.0 / 16)  # T 翻四倍 → ÷ 16
    with pytest.raises(ValueError, match="at least one measured point"):
        predict_quadratic([], [1024])


def test_plot_three_way_throughput_from_synthetic_runs(tmp_path):
    measured = tmp_path / "measured"
    explicit_dir = tmp_path / "explicit"
    for length, linear_tps, softmax_tps in ((1024, 140.0, 220.0), (2048, 270.0, 280.0), (4096, 300.0, 240.0)):
        write_throughput_run(measured, "linear", length, linear_tps)
        write_throughput_run(measured, "softmax", length, softmax_tps, backend="sdpa")
    for length, explicit_tps in ((1024, 200.0), (4096, 60.0)):
        write_throughput_run(explicit_dir, "softmax", length, explicit_tps, backend="explicit")
    # 长 T 只有 linear/SDPA 实测（explicit 在该规模上超出显存）。
    write_throughput_run(measured, "linear", 8192, 310.0)
    write_throughput_run(measured, "softmax", 8192, 230.0, backend="sdpa")
    write_throughput_run(measured, "linear", 16384, 305.0)
    write_throughput_run(measured, "softmax", 16384, 165.0, backend="sdpa")

    figure_path = tmp_path / THREE_WAY_FIGURE
    summary = plot_three_way_throughput([measured, explicit_dir], figure_path)

    assert figure_path.is_file() and figure_path.stat().st_size > 0
    # 三条实测线各有点，且都在图例里。
    assert summary["measured"] == {"linear": 5, "softmax_sdpa": 5, "softmax_explicit": 2}
    assert summary["labels"][:3] == ["linear", "softmax SDPA", "softmax explicit"]
    # 2048 仍落后（270 < 280），4096 首次反超（300 > 240）。
    assert summary["crossover"] == 4096
    # explicit 从 T=4096 的 60 按 O(T²) 外推到全局最长 T=16384：÷4、÷16。
    assert [length for length, _ in summary["predicted"]] == [8192, 16384]
    assert summary["predicted"][0][1] == pytest.approx(60.0 / 4)
    assert summary["predicted"][1][1] == pytest.approx(60.0 / 16)
    assert PREDICTED_EXPLICIT_LABEL in summary["labels"]

    # 没有 explicit 数据时不画虚线，也不该报错。
    no_explicit = plot_three_way_throughput([measured], tmp_path / "no_explicit.png")
    assert no_explicit["predicted"] == [] and len(no_explicit["labels"]) == 2
    assert no_explicit["crossover"] == 4096

    # CLI 入口：只画图，不训练（返回空列表即未产生运行）。
    cli_figure = tmp_path / "cli.png"
    assert experiment.main([
        "--three-way-dirs", str(measured), str(explicit_dir),
        "--three-way-figure", str(cli_figure),
    ]) == []
    assert cli_figure.is_file() and cli_figure.stat().st_size > 0


def test_plot_three_way_throughput_aggregates_repeats_with_error_bars(tmp_path):
    # 两个目录给了同一 (linear, 1024) 的两次独立运行：点取均值、误差棒取 min–max。
    first = tmp_path / "repeat_a"
    second = tmp_path / "repeat_b"
    write_throughput_run(first, "linear", 1024, 100.0)
    write_throughput_run(first, "softmax", 1024, 200.0, backend="sdpa")
    write_throughput_run(second, "linear", 1024, 140.0)
    write_throughput_run(second, "softmax", 1024, 200.0, backend="sdpa")

    summary = plot_three_way_throughput([first, second], tmp_path / "repeats.png")

    assert summary["runs_per_point"]["linear"][1024] == 2
    assert summary["runs_per_point"]["softmax_sdpa"][1024] == 2
    assert summary["series"]["linear"] == [(1024, pytest.approx(120.0))]  # (100 + 140) / 2
    # yerr = [mean - min, max - mean] = [20, 20]
    assert summary["yerr"]["linear"][1024] == (pytest.approx(20.0), pytest.approx(20.0))
    # 只有一次运行的那条序列不该出现误差棒。
    assert 1024 not in summary["yerr"]["softmax_sdpa"] or summary["yerr"]["softmax_sdpa"][1024] == (
        pytest.approx(0.0), pytest.approx(0.0))
    assert (tmp_path / "repeats.png").is_file() and (tmp_path / "repeats.png").stat().st_size > 0


def test_plot_three_way_throughput_without_repeats_has_no_error_bars(tmp_path):
    single = tmp_path / "single"
    write_throughput_run(single, "linear", 1024, 100.0)
    write_throughput_run(single, "softmax", 1024, 200.0, backend="sdpa")

    summary = plot_three_way_throughput([single], tmp_path / "single.png")

    assert summary["runs_per_point"]["linear"] == {1024: 1}
    assert summary["yerr"]["linear"] == {}  # 单次运行不画误差棒
    assert summary["yerr"]["softmax_sdpa"] == {}
    assert summary["crossover"] is None  # 100 < 200，未交叉


def test_three_way_uses_only_sdpa_session_linear_and_first_crossing_at_4096(tmp_path):
    # v4 口径：linear 只取 SDPA 会话（同会话、同热态配对）。explicit 目录中同配置的
    # linear（热态、偏慢）只能用于 explicit 比值，绝不能平均进 linear 与 SDPA 的比较。
    sdpa_dir = tmp_path / "sdpa"
    explicit_dir = tmp_path / "explicit"
    write_throughput_run(sdpa_dir, "linear", 4096, 300.0)
    write_throughput_run(sdpa_dir, "softmax", 4096, 240.0, backend="sdpa")
    write_throughput_run(explicit_dir, "linear", 4096, 180.0)  # explicit 会话热态
    write_throughput_run(explicit_dir, "softmax", 4096, 60.0, backend="explicit")
    write_throughput_run(sdpa_dir, "linear", 8192, 310.0)
    write_throughput_run(sdpa_dir, "softmax", 8192, 230.0, backend="sdpa")
    write_throughput_run(sdpa_dir, "linear", 16384, 305.0)
    write_throughput_run(sdpa_dir, "softmax", 16384, 165.0, backend="sdpa")

    summary = plot_three_way_throughput([sdpa_dir, explicit_dir], tmp_path / "v4.png")

    # explicit 目录的 linear 没有进入 linear 序列：T=4096 只有 1 次运行、值为 300。
    assert summary["runs_per_point"]["linear"][4096] == 1
    assert summary["series"]["linear"] == [
        (4096, pytest.approx(300.0)), (8192, pytest.approx(310.0)), (16384, pytest.approx(305.0)),
    ]
    assert 4096 not in summary["yerr"]["linear"]
    # 300 > 240：T=4096 首次反超（不再被热态 180 拉低到 8192）。
    assert summary["crossover"] == 4096
    # explicit 序列不受影响。
    assert summary["series"]["softmax_explicit"] == [(4096, pytest.approx(60.0))]

    # 只给 explicit 目录时不回退到其中的 linear：linear 序列为空。
    explicit_only = plot_three_way_throughput([explicit_dir], tmp_path / "explicit_only.png")
    assert explicit_only["series"]["linear"] == []
    assert explicit_only["crossover"] is None


def test_three_way_explicit_max_length_clips_points_and_moves_prediction_anchor(tmp_path):
    sdpa_dir = tmp_path / "sdpa"
    explicit_dir = tmp_path / "explicit"
    for length, linear_tps, sdpa_tps, explicit_tps in (
        (1024, 100.0, 200.0, 150.0),
        (2048, 300.0, 400.0, 45.0),
        (4096, 305.0, 240.0, 11.0),  # v4 锁频下的异常点：应被裁剪，不进入实测
    ):
        write_throughput_run(sdpa_dir, "linear", length, linear_tps)
        write_throughput_run(sdpa_dir, "softmax", length, sdpa_tps, backend="sdpa")
        write_throughput_run(explicit_dir, "softmax", length, explicit_tps, backend="explicit")

    summary = plot_three_way_throughput(
        [sdpa_dir, explicit_dir], tmp_path / "clipped.png", explicit_max_length=2048)

    assert [length for length, _ in summary["series"]["softmax_explicit"]] == [1024, 2048]
    assert 4096 not in summary["series"]["softmax_explicit"]
    # 外推锚点变为裁剪后的最后实测点 T=2048：45 / 4 = 11.25 @4096。
    assert [length for length, _ in summary["predicted"]] == [4096]
    assert summary["predicted"][0][1] == pytest.approx(45.0 / 4)

    # CLI：--three-way-explicit-max 传给绘图函数，图能生成。
    cli_figure = tmp_path / "cli_clipped.png"
    assert experiment.main([
        "--three-way-dirs", str(sdpa_dir), str(explicit_dir),
        "--three-way-figure", str(cli_figure), "--three-way-explicit-max", "2048",
    ]) == []
    assert cli_figure.is_file() and cli_figure.stat().st_size > 0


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
        assert row["seed"] == 42 and row["split_seed"] == 42
        assert row["batch_size"] == 16 and row["device"] == "cpu"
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


def test_no_save_checkpoints_keeps_other_run_artifacts(tmp_path):
    results = run_matrix(tmp_path, "--no-save-checkpoints", lengths=[8])
    assert len(results) == len(ATTENTIONS)
    for row in results:
        run_dir = Path(row["output_dir"])
        assert not (run_dir / "checkpoint.pt").exists()
        for name in ("metrics.json", "history.json", "training_curves.png", "samples.txt"):
            assert (run_dir / name).is_file()


def test_training_seed_is_independent_from_split_seed(tmp_path):
    results = run_matrix(tmp_path, "--seed", "43", "--split-seed", "42")
    assert {row["seed"] for row in results} == {43}
    assert {row["split_seed"] for row in results} == {42}
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["seed"] == 43
    assert summary["split_seed"] == 42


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


def test_softmax_label_distinguishes_backends():
    def row(attention="softmax", backend="sdpa", length=8):
        payload = {"attention": attention, "max_length": length}
        if backend is not None:
            payload["softmax_backend"] = backend
        return payload

    # 同一组运行的后端一致时给出具体标签；linear 行不参与判断。
    assert _softmax_label([row(), row(length=16)]) == "softmax SDPA"
    assert _softmax_label([row(backend="explicit"), row(backend="explicit", length=16)]) == "softmax explicit"
    assert _softmax_label([row(attention="linear", backend=None), row()]) == "softmax SDPA"
    # 混合后端、字段缺失、只有 linear 行时退回通用标签，避免误导。
    assert _softmax_label([row(), row(backend="explicit")]) == "softmax"
    assert _softmax_label([row(backend=None)]) == "softmax"
    assert _softmax_label([row(attention="linear", backend=None)]) == "softmax"
    assert _softmax_label([]) == "softmax"


def test_length_validation():
    assert validate_lengths([16, 8]) == (16, 8)
    for bad in ([1], [8, 8], []):
        with pytest.raises(ValueError):
            validate_lengths(bad)
    with pytest.raises(ValueError, match="lengths"):
        experiment.main(["--output-dir", "unused", "--lengths", "1", "--device", "cpu"])
    with pytest.raises(ValueError, match="divisible"):
        experiment.main(["--output-dir", "unused", "--d-model", "18", "--num-heads", "4", "--device", "cpu"])
    with pytest.raises(ValueError, match="three-way-explicit-max"):
        experiment.main(["--output-dir", "unused", "--three-way-explicit-max", "1", "--device", "cpu"])


def test_formal_runs_keep_repeats_one_but_reduce_blocks(tmp_path):
    # 正式实验禁止靠重复文本凑块：小语料现在自动减块（不重复），而不是静默重复。
    reduced = build_dataset(TINY_CORPUS, 32, require_unique_blocks=True)
    assert reduced.train_blocks.size(0) < 128
    assert reduced.train_repeats == 1 and reduced.val_repeats == 1
    # 语料连一个块都填不满时必须报错，断言没有被关闭，也没有被自适应规则绕过。
    with pytest.raises(ValueError, match="cannot fill one block"):
        build_dataset(TINY_CORPUS, 4096, require_unique_blocks=True)
    with pytest.raises(ValueError, match="cannot fill one block"):
        experiment.main([
            "--output-dir", str(tmp_path), "--corpus", str(TINY_CORPUS), "--lengths", "4096",
            "--epochs", "1", "--device", "cpu", *SMALL_MODEL,
        ])
    assert not list(tmp_path.glob("*/metrics.json"))
    # smoke 模式允许重复（小语料只用于冒烟）。
    smoke = build_dataset(TINY_CORPUS, 32, smoke=True)
    assert smoke.train_repeats > 1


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
        for length, batch_size in ((64, 16), (128, 8)):
            for attention in ATTENTIONS:
                run_dir = tmp_path / f"s{seed}" / f"{attention}_T{length}"
                run_dir.mkdir(parents=True)
                (run_dir / "metrics.json").write_text(json.dumps({
                    "attention": attention, "max_length": length, "seed": seed, "split_seed": 42,
                    "smoke": False,
                    "max_batches": None, "epochs": 20, "batch_size": batch_size,
                    "final_train_loss": 1.0, "final_val_loss": 9.0,
                    "best_val_loss": values["best_val_loss"][index],
                    "steady_state_tokens_per_second": values["steady_state_tokens_per_second"][index],
                    "peak_memory_mib": None,
                }), encoding="utf-8")
    path = write_multiseed_summary([tmp_path / f"s{seed}" for seed in seeds], tmp_path / "ms.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4  # 两种注意力 × 2 个长度；batch size 可随长度自适应
    softmax = rows[0]
    assert softmax["attention"] == "softmax" and softmax["n_seeds"] == "3"
    assert softmax["seeds"] == "42 43 44"
    assert softmax["split_seed"] == "42"
    assert float(softmax["best_val_loss_mean"]) == pytest.approx(5.0)
    assert float(softmax["best_val_loss_std"]) == pytest.approx(1.0)  # 样本标准差（ddof=1）
    assert float(softmax["steady_state_tokens_per_second_mean"]) == pytest.approx(200.0)
    assert softmax["peak_memory_mib_mean"] == "" and softmax["peak_memory_mib_std"] == ""
    # 同一长度的不同 seed / 注意力必须保持 batch size 一致。
    mixed = json.loads((tmp_path / "s42" / "softmax_T64" / "metrics.json").read_text(encoding="utf-8"))
    mixed["batch_size"] = 8
    (tmp_path / "s42" / "softmax_T64" / "metrics.json").write_text(json.dumps(mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="different batch_size at T=64"):
        write_multiseed_summary([tmp_path / f"s{seed}" for seed in seeds], tmp_path / "ms2.csv")
    mixed["batch_size"] = 16
    mixed["split_seed"] = 43
    (tmp_path / "s42" / "softmax_T64" / "metrics.json").write_text(json.dumps(mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="different split_seed"):
        write_multiseed_summary([tmp_path / f"s{seed}" for seed in seeds], tmp_path / "ms3.csv")
    # 混入不同 epochs 的运行要拒绝，避免把 smoke 与正式运行统计在一起。
    mixed["split_seed"] = 42
    mixed["epochs"] = 2
    (tmp_path / "s42" / "softmax_T64" / "metrics.json").write_text(json.dumps(mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="different epochs"):
        write_multiseed_summary([tmp_path / f"s{seed}" for seed in seeds], tmp_path / "ms4.csv")


def test_adaptive_block_count_keeps_repeats_one_for_long_sequences():
    # 规则本身：不超过基准块数，且不超过语料可容纳的块数。
    assert adaptive_block_count(262_327, 4096, 128) == 64  # 262 327 // 4096 = 64
    assert adaptive_block_count(262_327, 2048, 128) == 128
    assert adaptive_block_count(66_154, 4096, 16) == 16
    with pytest.raises(ValueError, match="cannot fill one block"):
        adaptive_block_count(1024, 4096, 128)
    # 正式数据：T=4096 自动减到 64/16 块，repeats 仍为 1，断言没有被绕过。
    long_dataset = build_dataset(FORMAL_CORPUS, 4096, require_unique_blocks=True)
    assert long_dataset.train_blocks.shape == (64, 4096)
    assert long_dataset.val_blocks.shape == (16, 4096)
    assert long_dataset.train_repeats == 1 and long_dataset.val_repeats == 1
    # T=2048 仍是 128/16 块。
    mid = build_dataset(FORMAL_CORPUS, 2048, require_unique_blocks=True)
    assert mid.train_blocks.shape == (128, 2048) and mid.val_blocks.shape == (16, 2048)
    assert mid.train_repeats == 1 and mid.val_repeats == 1


def test_adaptive_batch_size_rule():
    for requested, length, expected in (
        (16, 128, 16), (16, 512, 16), (16, 1024, 16), (16, 2048, 8), (16, 4096, 4),
        (16, 8192, 2), (4, 4096, 4), (32, 1024, 16),
    ):
        assert adaptive_batch_size(requested, length) == expected
    with pytest.raises(ValueError):
        adaptive_batch_size(16, 0)


def test_long_sequence_run_records_adapted_batch_and_blocks(tmp_path):
    # 小规模验证记录路径：请求 batch 32、T=1024 → 实际 16（16384 / 1024）；块数用 --train-blocks 限制。
    results = experiment.main([
        "--output-dir", str(tmp_path), "--lengths", "1024", "--epochs", "1", "--max-batches", "1",
        "--batch-size", "32", "--train-blocks", "2", "--val-blocks", "1",
        "--device", "cpu", "--corpus", str(FORMAL_CORPUS), *SMALL_MODEL,
    ])
    assert len(results) == 2
    for row in results:
        assert row["batch_size"] == 16 and row["batch_size_requested"] == 32
        assert row["batch_size_adapted"] is True
        assert row["train_blocks"] == 2 and row["val_blocks"] == 1
        assert row["train_repeats"] == 1 and row["val_repeats"] == 1
        assert row["steps"] == 1  # 只有 1 个 batch（max-batches=1）
    # --no-adapt-batch-size 关闭后按请求值记录。
    closed = experiment.main([
        "--output-dir", str(tmp_path / "fixed"), "--lengths", "1024", "--epochs", "1",
        "--max-batches", "1", "--batch-size", "32", "--train-blocks", "2", "--val-blocks", "1",
        "--no-adapt-batch-size", "--device", "cpu", "--corpus", str(FORMAL_CORPUS), *SMALL_MODEL,
    ])
    assert all(row["batch_size"] == 32 and row["batch_size_adapted"] is False for row in closed)


def _write_benchmark_csv(path: Path) -> None:
    header = ("device,precision,torch_version,cuda_version,git_commit,device_name,mode,attention,"
              "implementation,length,batch_size,new_tokens,first_token_ms,decode_tokens_per_second,"
              "peak_memory_bytes,attention_cache_bytes")
    rows = []
    for batch in (1, 4):
        for attention in ("linear", "softmax"):
            for length in (1024, 4096):
                cache = 8704 * batch if attention == "linear" else 2176 * length * batch
                for implementation in ("full", "cached"):
                    cache_bytes = cache if implementation == "cached" else 0
                    decode = 1000.0 if implementation == "cached" else 800.0
                    rows.append(
                        f"cuda,bf16,2.14.1+cu130,13.0,deadbee,RTX,generate,{attention},{implementation},"
                        f"{length},{batch},64,2.5,{decode},1000000,{cache_bytes}"
                    )
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def test_inference_plots_from_benchmark_csv(tmp_path):
    csv_path = tmp_path / "benchmark.csv"
    _write_benchmark_csv(csv_path)
    rows = load_benchmark_rows(csv_path)
    assert len(rows) == 16 and rows[0]["length"] == 1024.0
    cache_path = plot_inference_cache(rows, tmp_path / INFERENCE_CACHE_FIGURE)
    decode_path = plot_inference_decode(rows, tmp_path / INFERENCE_DECODE_FIGURE)
    for path in (cache_path, decode_path):
        assert path.is_file() and path.stat().st_size > 0
    assert cache_path.name == "inference_cache.png" and decode_path.name == "inference_decode.png"
    # 默认 batch=4；显式指定不存在的 batch 要报错。
    plot_inference_cache(rows, tmp_path / "b1.png", batch=1)
    with pytest.raises(ValueError, match="not in benchmark csv"):
        plot_inference_cache(rows, tmp_path / "bad.png", batch=3)
    # CLI 入口：只画图，不训练。
    experiment.main([
        "--inference-csv", str(csv_path), "--inference-plot-dir", str(tmp_path / "figs"),
        "--cache-batch", "4",
    ])
    assert (tmp_path / "figs" / INFERENCE_CACHE_FIGURE).is_file()
    assert (tmp_path / "figs" / INFERENCE_DECODE_FIGURE).is_file()
