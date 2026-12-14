"""
模块 04：基准模型可视化、Bootstrap 置信区间与 Kupiec POF 回测（负责人：成员 4）。

输入：
    - src.config 全局常量与路径
    - artifacts/trials/trials.parquet
    - data/processed/stocks_returns.parquet
    - outputs/tables/var_cvar_summary.json

输出（接口 F1 与评估产物）：
    - outputs/figures/portfolio_return_kde.png     (基准组合回报 KDE + VaR/CVaR 标注，300 DPI)
    - outputs/figures/bootstrap_ci_distribution.png (100 次 Bootstrap 自举 VaR/CVaR 分布与 95% 置信区间图，300 DPI)
    - outputs/tables/eval_backtest_summary.json
    - outputs/notes/04_evaluation_note.md

运行方式：
    python -m src.04_evaluation
"""

from src import config


def main() -> None:
    """基准模型评估、Bootstrap 置信区间与 Kupiec POF 回测主流程入口。"""
    config.ensure_project_dirs()
    # TODO (成员 4):
    # 1. 绘制基准模拟组合回报 KDE 概率密度图，并用虚线标注 5% VaR 与 5% CVaR；
    # 2. 使用 Spark sample(withReplacement=True, fraction=1.0) 重复 100 次计算 VaR/CVaR 95% Bootstrap 置信区间并绘图；
    # 3. 基于真实历史组合收益率计算 Kupiec POF 回测（违约次数 x、对数似然比统计量、chi2(1) p 值）；
    # 4. 导出 outputs/tables/eval_backtest_summary.json 与 outputs/notes/04_evaluation_note.md。
    raise NotImplementedError("成员 4 待实现：src/04_evaluation.py")


if __name__ == "__main__":
    main()
