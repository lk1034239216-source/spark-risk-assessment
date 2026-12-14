"""
模块 05：模型缺陷诊断与改进对照实验（负责人：成员 5）。

输入：
    - src.config 全局常量与路径
    - artifacts/trials/trials.parquet
    - data/processed/stocks_returns.parquet
    - artifacts/models/*.npy
    - outputs/tables/var_cvar_summary.json

输出（接口 F2 与改进对比产物）：
    - outputs/figures/model_improvement_comparison.png (原正态模型 vs. 改进模型尾部风险与分布对比图，300 DPI)
    - outputs/figures/portfolio_weighting_sensitivity.png (等权 vs. 风险加权/多自由度 t 分布敏感性对比图，300 DPI)
    - outputs/tables/model_improvement_summary.json
    - outputs/notes/05_model_improve_note.md

运行方式：
    python -m src.05_model_improve
"""

from src import config


def main() -> None:
    """模型缺陷分析与改进对照实验主流程入口。"""
    config.ensure_project_dirs()
    # TODO (成员 5): 针对原书 9.11 节模型假设缺陷完成对比改进实验：
    # 1. 厚尾改进：用多元 t 分布（如自由度 df=4/5/6）在 PySpark 中重采样替换正态分布；
    # 2. 组合权重改进：对比等权组合与波动率倒数/风险平价加权组合；
    # 3. 计算改进前后 VaR / CVaR 与历史 Kupiec POF p 值变化，导出对照图与 model_improvement_summary.json。
    raise NotImplementedError("成员 5 待实现：src/05_model_improve.py")


if __name__ == "__main__":
    main()
