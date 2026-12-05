# Linear Attention 组件复现 —— 实验报告

> 模板说明：所有 `TODO` 处需在实验完成后填写。请勿编造数据、结果或参考文献。

## 1. 背景

- 研究问题：TODO
- 主线论文：Katharopoulos et al., *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020.
- 复现目标与意义：TODO

## 2. 方法

- 标准 softmax 注意力（baseline）：TODO（公式与实现位置）
- 线性注意力：TODO（特征映射 φ、因果累积、归一化分母）
- 模型与数据：TODO
- 对照设置：设备为本机 RTX 4060（8GB）；随机种子 42；超参数沿用 lab8 默认值（`d_model=64`、`num_heads=4`、`num_layers=2`、`d_ff=128`、`dropout=0.1`、`lr=3e-3`、`batch_size=16`、`epochs=20`）；数据划分 TODO（lab8 无 train/val 切分，本项目是否沿用待定）

## 3. 实验

- 实验环境：设备 RTX 4060 8GB；Python 3.11.18；dxz 用 `uv sync --extra cu130` 安装 CUDA 版 torch（锁定 `2.14.1+cu130`），lhl 用 `--extra cpu` 安装 CPU 版（`2.15.0+cpu`）。实际版本号与 CUDA 可用性待执行时由 `torch.__version__` / `torch.version.cuda` / `torch.cuda.is_available()` 记录
- 评价指标：loss、训练吞吐（tokens/s）、峰值显存；按序列长度 `T ∈ {128, 256, 512, 1024}` 画对比曲线
- 实验分组与设置：两组（softmax baseline / linear attention），每组固定同一 seed 与超参数，仅替换注意力模块；序列长度扫描点 `{128, 256, 512, 1024}`；TODO（数据划分方案待定）

## 4. 结果

- 定量结果：TODO（表格）
- 可视化曲线：TODO（图）
- 样例输出：TODO
- 关键观察：TODO

## 5. 结论

- 主要结论：TODO
- 复杂度—质量权衡分析：TODO
- 局限与后续工作：TODO

## 6. 参考资料

- Katharopoulos et al., ICML 2020, arXiv:2006.16236. <https://arxiv.org/abs/2006.16236>
- TODO（其他实际使用的参考资料）
