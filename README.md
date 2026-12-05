# linear-attention-lab

> Linear Attention 组件复现 —— 大模型技术基础课程大作业

## 项目名称

`linear-attention-lab`

## 方向

复现论文提出的 Transformer 组件：**Linear Attention（线性注意力）**。
当前阶段为项目初始化，仅搭建可运行骨架，核心算法尚未实现。

## 背景

标准自注意力的计算与显存开销随序列长度呈平方增长（`O(n²)`），限制了长上下文场景的效率。
Katharopoulos 等人提出基于特征映射的线性注意力，将训练阶段的注意力计算降至线性复杂度 `O(n)`，
并使自回归推理具备 RNN 式的逐步状态更新形式。

本课程大作业以"复现论文组件"为主题，本项目选择 Linear Attention 作为复现对象。
目标不是提出新算法，而是完成一个**可运行、可测试、可对照、可复现**的组件复现项目。

## 方法概述

- **Baseline**：标准 softmax 注意力 `softmax(QKᵀ/√d)V`，作为对照。
- **线性注意力**：以特征映射 `φ` 替代 softmax 与 `QKᵀ`，写为 `φ(Q)(φ(K)ᵀV)`；因果版本通过前缀累积和实现。
- **对照方式**：保持模型结构、训练数据、超参数与随机种子一致，仅替换注意力模块；在多个序列长度下比较损失、吞吐、显存与生成表现。
- 详细范围与风险见 Program 根目录下的《实验方案.md》（讨论初稿）。

## 环境依赖

- Python >= 3.11
- 运行依赖：`pytest`、`numpy`、`torch`、`matplotlib`
- 包管理：`uv`（用于依赖解析与虚拟环境）

## 运行命令

```bash
# 安装依赖并生成 uv.lock
uv sync

# 运行 smoke 测试（应至少 1 passed）
uv run pytest -q

# 训练入口（占位，逻辑待实现）
uv run python train.py --help
```

## 实验计划

1. 论文精读与公式整理，明确特征映射与因果实现细节。
2. 线性注意力核心实现与数值一致性单元测试。
3. baseline 与 linear 模型的可运行版本。
4. 单变量对照实验：序列长度、注意力类型，必要时加入特征映射变体。
5. 指标统计（吞吐、显存、损失/准确率）与曲线可视化。
6. 实验报告整理与结果复核。

> 实验设备、随机种子、数据划分与超参数等细节待确定后补充（TODO）。

## 参考资料

- Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020. <https://arxiv.org/abs/2006.16236>
- 更多参考资料待补充（TODO）。

## 组员与分工

> TODO：组员名单尚未确定，待补充，勿编造。

| 组员 | 分工 | 备注 |
| --- | --- | --- |
| TODO | TODO | 待补充 |
