"""
模块 02：特征工程、OLS 线性回归与市场因素分布分析（负责人：成员 2）。

输入：
    - src.config 全局常量与路径
    - data/processed/stocks_returns.parquet
    - data/processed/factors_returns.parquet

输出（接口 C / D 与分析产物）：
    - artifacts/models/factor_weights.npy   (float64, shape=(N, 10): [截距, 平方x3, 平方根x3, 原始x3])
    - artifacts/models/symbols.json         (长度 N 的股票代码列表，与权重矩阵行顺序严格一致)
    - artifacts/models/factor_means.npy     (float64, shape=(3,))
    - artifacts/models/factor_cov.npy       (float64, shape=(3, 3), 对称正定协方差矩阵)
    - outputs/tables/factor_correlation.csv (3x3 皮尔森相关系数矩阵)
    - outputs/tables/ols_validation_summary.csv
    - outputs/figures/factor_kde_distributions.png (300 DPI)
    - outputs/notes/02_modeling_note.md

运行方式：
    python -m src.02_modeling
"""

import numpy as np

from src import config


def featurize(factor_returns: np.ndarray) -> np.ndarray:
    """按接口 C 规范构造 9 维非线性特征矩阵（k=3 市场因素）。

    参数:
        factor_returns: shape 为 (T, 3) 的市场因素收益率矩阵，列顺序与 config.FACTOR_SYMBOLS 一致。

    返回:
        shape 为 (T, 9) 的特征矩阵，列顺序为：
        [sign(x)*x^2 (3列), sign(x)*sqrt(|x|) (3列), 原始收益率 x (3列)]。
    """
    squared = np.sign(factor_returns) * (factor_returns ** 2)
    sqrt_abs = np.sign(factor_returns) * np.sqrt(np.abs(factor_returns))
    return np.hstack([squared, sqrt_abs, factor_returns])


def main() -> None:
    """特征工程、OLS 批量回归与因素统计分析主流程入口。"""
    config.ensure_project_dirs()
    # TODO (成员 2): 读取 Parquet 宽表、调用 featurize 构造特征、批量 OLS 拟合、
    # 计算均值/协方差/相关系数、前后端切分验证、绘制 KDE 图并导出接口 C/D 文件。
    raise NotImplementedError("成员 2 待实现：src/02_modeling.py")


if __name__ == "__main__":
    main()
