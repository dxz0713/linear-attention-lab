# 模块 D 交接：报告与文档收尾

> **归档稿**：2026-12-08 后推理基准已扩展到 T=128–16384（`outputs/benchmark_v4.csv`，图按 batch=4），最新数据与表格以仓库根 README 为准。
>
> 状态：2026-12-07，模块 A（注意力核）、B（数据/模型）、C（实验）已完成并在 v4 冻结；实验不再重跑。模块 D（正式报告、引用核验、课程提交）交 lhl。

## 已完成的部分（dxz）

- 模块 A：`src/attention.py` 线性注意力核与递推接口，数值单测对照稠密参考实现；交付时 CPU 80 项 + CUDA 6 项，v4 复验 150 passed / 10 CUDA（新增 explicit 图标签测试后 151 passed / 10 CUDA；2026-12-07 验收记录见 `docs/linear-attention.md`）。
- 模块 B：`src/data.py` 数据管道（Tiny Shakespeare、句子级 80/20 划分、`pack_blocks` 的 `repeats == 1` 断言、长序列只减块数）、`src/models.py`（TinyGPT、softmax SDPA/explicit、linear 接入、stateful 缓存生成）。
- 模块 C：`experiment.py` 实验矩阵与汇总、`src/experiment.py` 汇总/绘图、`benchmark.py` 核与推理基准。v4 正式实验共 84 组（3 轮 × 28 组），GPU 锁 SM 2550 MHz / mem 8001 MHz。
- 文档：`README.md` 与 `report-template.md` 的结果章节已按 v4 重写，含版本沿革；`docs/results/summary_v4.csv`（84 行）与 `summary_v4_ratios.csv`（同会话比值）已核对；`docs/results/` 的曲线与三方吞吐图已重生成。

## v4 数据位置

- 逐组汇总：`docs/results/summary_v4.csv`（84 行，含轮次、`steady_tps`、`peak_mib`、`best_val_loss`、`git_commit`、时间戳）。
- 比值：`docs/results/summary_v4_ratios.csv`（同一会话、同一 T 的相邻运行相除；T=4096 的 explicit 列留空并注明无效）。
- 图：SDPA 组 `docs/results/comparison_curves.png` 与 `loss_curves_T{128,256,512,1024,2048,4096,8192,16384}.png`（8 张，来自 `r1_sdpa`，标签 `softmax SDPA`）；explicit 组 `docs/results/comparison_curves_explicit.png`（吞吐止于 2048）与 `loss_curves_T{128,256,512,1024,2048,4096}_explicit.png`（6 张，来自 `r1_explicit`，标签 `softmax explicit`，含有效的 T=4096 loss）；`docs/results/three_way_throughput.png`（六个 v4 目录，`--three-way-explicit-max 2048`）；`inference_cache.png` / `inference_decode.png`（来自 `benchmark_v3.csv`，v3 归档）。
- 证据包：`outputs/formal_v4_paired_evidence.zip`（284 175 B，SHA256 `9f03e9e9…f51112`；84 组 metrics/history/samples + telemetry + summary + `benchmark_v4.csv` 推理基准），与 `outputs/benchmark_v4.csv` 一起是 `outputs/` 中仅被跟踪的文件；full 归档（313 MiB，含 `.pt`）被 gitignore，不要提交。
- 原始运行：实验机 `outputs/formal_v4_paired/r{1,2,3}_{sdpa,explicit}`（`metrics.json`、`history.json`、checkpoint），已 gitignore；仓库内没有原始输出。
- 核与推理基准：`outputs/benchmark_v3.csv`（v3 归档，v4 未重跑）。

## 关键数字（报告正文以此为准）

- 端到端 linear/SDPA（三轮中位）：T=128 0.650、256 0.647、512 0.824、1024 0.874、2048 0.938、**4096 1.095（1.087–1.096，首次稳定反超，插值交叉约 T≈2.7–2.9k）**、8192 1.351、16384 1.868。
- linear/explicit：512 为 1.42、1024 为 2.16、2048 为 3.50。
- 绝对吞吐在 T=256–2048 比 v3 高约 19–20%，来自锁频；**绝对值不可与 v3 混比**。
- 质量：同 T 最佳验证 loss 差 ≤0.06；linear 在每组的所有运行中逐位相同；SDPA 因 memory-efficient 反向非确定性最大相对差 0.11%。
- 缓存字节：linear 34 816 B 与 T 无关；T=4096 时 softmax KV cache 为 8 517 632 B，差 244.65×；linear cached/full 为 1.2–4.5×。

## 两个数据质量问题（必须在报告中如实呈现）

1. explicit r1 的 T=128/256 首次运行偏低（226 031 / 282 383 vs 后续约 280k/295k），中位数落在 r2/r3（r1 偏低）；CSV 保留原始值。
2. explicit T=4096 在锁频下异常（11 174.8 / 11 013.6 / 10 892.5 tok/s，平坦；解锁诊断 38 561），**不采用**：不进图、不进比值、不进结论；explicit 只画到 T=2048，之后按 $O(T^2)$ 预测并注明非实测。

## 不要重跑

- 实验已冻结在 v4，禁止重跑训练矩阵；报告与提交只使用上面的数据文件。
- 若确有重跑需求，必须先确认 GPU 无其他任务，并按 `README.md`「GPU 锁频/解锁（v4 正式实验的前提）」用**管理员 PowerShell** 执行 `nvidia-smi -lgc "2550,2550"`、`nvidia-smi -lmc "8001,8001"`，跑后用 `-rgc` / `-rmc` 解锁；命令与轮次见 README 的 v4 三段循环。重跑会改变绝对数值，旧数据即作废，需重新核对 `summary_v4.csv`。
- 不修改 `src/attention.py`、`src/data.py`、`src/models.py`（v4 已验收）；`src/experiment.py` 与 `tests/` 只做绘图标签/测试增补（不涉及数值逻辑），如需再改先与 dxz 确认并重跑受影响测试。

## 交给 lhl 的 TODO

- [ ] 按 `report-template.md` 完成正式报告：补封面/组员信息，正文数值全部取自本文与 v4 CSV，不引用 v1–v3 的旧结论。
- [ ] 核验引用：Katharopoulos et al. ICML 2020 的 PMLR 页码与 DOI；Tiny Shakespeare 的仓库与许可证表述（仓库 MIT、文本公有领域）；lab8 链接按课程要求处理（是否需要引用课程页面）。
- [ ] 检查图表标题/图注与正文口径一致：三方图 explicit 到 2048 为止、虚线为预测、交叉点 4096；推理两张图注明来自 `benchmark_v3.csv`（v3 归档）。
- [ ] 如实保留局限：遥测缺失（运行期间无 GPU 采样）、explicit 4096 异常、单 seed、语料前缀与块数变化。
- [ ] 课程提交：确认提交物清单（报告、代码仓库、结果文件）与命名；如需打包 `docs/results/`，注意 `summary_v4.csv` 是 gitignore 之外的跟踪文件、`benchmark_v3.csv` 在 `outputs/` 下。
- [ ] 提交前运行 `uv run --frozen --extra cu130 pytest -q` 确认 151 passed（文档改动不应影响，但作为最终闸门）。

## 联系与边界

- 模块 A 的接口与数值口径以 `docs/linear-attention.md` 为准；模块 B/C 的 v4 口径以 README 与 `report-template.md` 为准。
- 不再新增实验组；如答辩需要补充数据，先报告需求再由项目经理决定是否重开 v5。
