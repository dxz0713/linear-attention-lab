"""命令行训练入口（占位）。

当前仅提供参数解析骨架，核心训练逻辑待实现。
"""

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Linear Attention 复现 - 训练入口（占位）"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="实验配置文件路径（TODO）"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="输出目录（TODO）"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="随机种子（TODO）"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: 加载数据、构建模型、启动训练、记录结果
    print(f"[placeholder] train.py 参数解析成功: {args}")


if __name__ == "__main__":
    main()
