"""
模块 04：结果可视化、Bootstrap 置信区间、Kupiec 回测与模型改进实验（负责人：成员 4）。

输入：
    - src.config 全局常量与路径
    - artifacts/trials/trials.parquet
    - data/processed/stocks_returns.parquet
    - artifacts/models/*.npy

输出（接口 F 与评估产物）：
    - outputs/figures/portfolio_return_kde.png         (300 DPI)
    - outputs/figures/model_improvement_comparison.png (300 DPI)
    - outputs/tables/eval_backtest_summary.json
    - outputs/notes/04_eval_improve_note.md

运行方式：
    python -m src.04_eval_improve
"""

from src import config


def main() -> None:
    """评估、回测与模型改进实验主流程入口。"""
    config.ensure_project_dirs()
    # TODO (成员 4): 绘制组合回报 KDE + VaR/CVaR 标注、Spark 100 次 Bootstrap 95% 置信区间、
    # 实现历史样本 Kupiec POF 回测，并完成至少 1 项对比改进实验（如厚尾多元 t 分布或加权组合）。
    raise NotImplementedError("成员 4 待实现：src/04_eval_improve.py")


if __name__ == "__main__":
    main()
