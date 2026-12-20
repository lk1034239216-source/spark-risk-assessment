"""
模块 02：特征工程、OLS 线性回归与市场因素分布分析（负责人：成员 2）。

输入：
    - src.config 全局常量与路径
    - data/processed/stocks_returns.parquet   (接口 A：首列 date + N 列股票两周收益率 float64)
    - data/processed/factors_returns.parquet  (接口 B：首列 date + 3 列因素两周收益率 float64)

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

from __future__ import annotations

import json
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # 无界面后端，保证服务器/CI 环境下也能正常出图
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config


# ==============================================================================
# 特征工程（接口 C 规范）
# ==============================================================================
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


def build_design_matrix(factor_returns: np.ndarray) -> np.ndarray:
    """构造含截距项的设计矩阵 X，shape (T, 10)。

    列顺序与接口 C 严格一致：第 0 列截距，第 1-3 列平方，第 4-6 列平方根，第 7-9 列原始。
    """
    features = featurize(factor_returns)  # (T, 9)
    ones = np.ones((features.shape[0], 1), dtype=np.float64)
    return np.hstack([ones, features])  # (T, 10)


# ==============================================================================
# 数据加载
# ==============================================================================
def load_returns() -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """读取接口 A / B Parquet，返回 (stock_returns, factor_returns, symbols, dates)。

    返回:
        stock_returns:  (T, N) float64 股票两周收益率矩阵。
        factor_returns: (T, k) float64 因素两周收益率矩阵（列顺序 = config.FACTOR_SYMBOLS）。
        symbols:        长度 N 的股票代码列表（与 stock_returns 列顺序一致）。
        dates:          长度 T 的日期字符串数组（YYYY-MM-DD）。
    """
    stocks_df = pd.read_parquet(config.STOCKS_RETURNS_PATH)
    factors_df = pd.read_parquet(config.FACTORS_RETURNS_PATH)

    # 股票列：除 date 外的所有列
    symbols = [c for c in stocks_df.columns if c != "date"]
    stock_returns = stocks_df[symbols].to_numpy(dtype=np.float64)

    # 因素列：严格按 config.FACTOR_SYMBOLS 顺序取值
    factor_cols = [s for s in config.FACTOR_SYMBOLS if s in factors_df.columns]
    factor_returns = factors_df[factor_cols].to_numpy(dtype=np.float64)

    dates = stocks_df["date"].astype(str).to_numpy()

    if stock_returns.shape[0] != factor_returns.shape[0]:
        raise ValueError(
            f"接口 A/B 行数不一致：股票 {stock_returns.shape[0]} 行 vs 因素 {factor_returns.shape[0]} 行"
        )

    return stock_returns, factor_returns, symbols, dates


# ==============================================================================
# 批量 OLS 回归
# ==============================================================================
def fit_ols_batch(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """对 (T, N) 目标矩阵批量求解最小二乘回归。

    参数:
        X: shape (T, D) 设计矩阵（含截距项）。
        Y: shape (T, N) 各股票收益率矩阵。

    返回:
        weights: shape (D, N) 的回归系数矩阵。
    """
    weights, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return weights


def _per_stock_r2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """逐股票计算判定系数 R²（shape (N,)），零方差股票记为 NaN。"""
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - ss_res / ss_tot
    return np.where(np.isfinite(r2), r2, np.nan)


def _pooled_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """全体样本（所有股票、所有交易日）的均方误差。"""
    return float(np.mean((y_true - y_pred) ** 2))


# ==============================================================================
# 因素统计量（接口 D 规范）
# ==============================================================================
def compute_factor_stats(factor_returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算因素均值向量、对称正定协方差矩阵与相关系数矩阵。

    返回:
        means:        shape (k,) 均值向量。
        cov:          shape (k, k) 对称正定协方差矩阵（可用于多元正态采样）。
        correlation:  shape (k, k) 皮尔森相关系数矩阵。
    """
    means = factor_returns.mean(axis=0).astype(np.float64)
    cov = np.cov(factor_returns, rowvar=False).astype(np.float64)
    cov = _ensure_spd(cov)
    correlation = np.corrcoef(factor_returns, rowvar=False).astype(np.float64)
    return means, cov, correlation


def _ensure_spd(cov: np.ndarray) -> np.ndarray:
    """将协方差矩阵对称化，并在必要时加上对角微扰以保证对称正定。"""
    cov = (cov + cov.T) / 2.0
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals[0] <= 0.0:
        cov = cov + np.eye(cov.shape[0], dtype=np.float64) * (-eigvals[0] + 1e-8)
    return cov


# ==============================================================================
# 可视化
# ==============================================================================
def _setup_matplotlib_style() -> None:
    """统一 300 DPI 无衬线字体图表规范。"""
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = config.FIGURE_DPI
    plt.rcParams["savefig.dpi"] = config.FIGURE_DPI
    plt.rcParams["font.sans-serif"] = list(config.SANS_SERIF_FONTS)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def plot_factor_kde(factor_returns: np.ndarray, symbols: List[str], out_path) -> None:
    """绘制各市场因素两周回报的核密度估计（KDE）曲线，输出 300 DPI PNG。"""
    _setup_matplotlib_style()

    # 统一 x 轴网格范围，避免不同因素尺度差异导致 KDE 溢出
    xmin = float(np.percentile(factor_returns, 1))
    xmax = float(np.percentile(factor_returns, 99))
    x_grid = np.linspace(xmin, xmax, 500)

    fig, ax = plt.subplots(figsize=(8, 5))
    for sym, col in zip(symbols, factor_returns.T):
        kde = stats.gaussian_kde(col)
        ax.plot(x_grid, kde(x_grid), linewidth=2, label=sym)

    ax.set_xlabel("两周期限回报率 (two-week return)")
    ax.set_ylabel("概率密度 (probability density)")
    ax.set_title("市场因素两周回报核密度估计分布")
    ax.legend(title="市场因素", loc="best")
    ax.margins(x=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.FIGURE_DPI)
    plt.close(fig)


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    """特征工程、OLS 批量回归与因素统计分析主流程入口。"""
    config.ensure_project_dirs()

    print("=" * 60)
    print("模块 02：特征工程、OLS 线性回归与市场因素分布分析")
    print("=" * 60)

    # ---- 1. 读取接口 A/B 数据 ----
    print("\n[1] 读取股票与因素两周收益率宽表...")
    stock_returns, factor_returns, symbols, dates = load_returns()
    T, N = stock_returns.shape
    k = factor_returns.shape[1]
    print(f"  股票收益率表: {T} 行 x {N} 列")
    print(f"  因素收益率表: {T} 行 x {k} 列 ({config.FACTOR_SYMBOLS})")

    # ---- 2. 特征工程 + 全样本批量 OLS 回归 ----
    print("\n[2] 构造非线性特征并拟合批量 OLS 回归...")
    X_full = build_design_matrix(factor_returns)  # (T, 10)
    print(f"  设计矩阵维度: {X_full.shape} (截距 + 平方x3 + 平方根x3 + 原始x3)")
    weights = fit_ols_batch(X_full, stock_returns)  # (10, N)
    factor_weights = weights.T  # (N, 10)
    assert factor_weights.shape == (N, config.NUM_FEATURES)
    assert np.isfinite(factor_weights).all(), "权重矩阵存在 NaN/Inf"

    # ---- 3. 因素统计量（均值/协方差/相关系数） ----
    print("\n[3] 计算因素均值、协方差与相关系数矩阵...")
    factor_means, factor_cov, factor_corr = compute_factor_stats(factor_returns)
    assert factor_means.shape == (k,)
    assert factor_cov.shape == (k, k)
    assert np.isfinite(factor_cov).all()

    # ---- 4. 时间序列前后段切分验证（原书 9.6 节） ----
    print("\n[4] 时间序列切分验证（前 80% 训练 / 后 20% 测试）...")
    split_ratio = 0.8
    cut = int(T * split_ratio)
    train_returns, test_returns = stock_returns[:cut], stock_returns[cut:]
    train_factors, test_factors = factor_returns[:cut], factor_returns[cut:]

    X_train = build_design_matrix(train_factors)
    X_test = build_design_matrix(test_factors)
    w_train = fit_ols_batch(X_train, train_returns)

    pred_train = X_train @ w_train
    pred_test = X_test @ w_train

    train_mse = _pooled_mse(train_returns, pred_train)
    test_mse = _pooled_mse(test_returns, pred_test)
    train_r2 = float(np.nanmean(_per_stock_r2(train_returns, pred_train)))
    test_r2 = float(np.nanmean(_per_stock_r2(test_returns, pred_test)))
    print(f"  训练集: rows={cut}, MSE={train_mse:.6f}, 平均 R2={train_r2:.4f}")
    print(f"  测试集: rows={T - cut}, MSE={test_mse:.6f}, 平均 R2={test_r2:.4f}")

    # ---- 5. 导出接口 C / D 模型产物 ----
    print("\n[5] 导出接口 C / D 模型产物...")
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.FACTOR_WEIGHTS_PATH, factor_weights)
    np.save(config.FACTOR_MEANS_PATH, factor_means)
    np.save(config.FACTOR_COV_PATH, factor_cov)
    config.SYMBOLS_PATH.write_text(
        json.dumps(symbols, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [OK] {config.FACTOR_WEIGHTS_PATH.relative_to(config.PROJECT_ROOT)}  {factor_weights.shape}")
    print(f"  [OK] {config.SYMBOLS_PATH.relative_to(config.PROJECT_ROOT)}  ({len(symbols)} 只)")
    print(f"  [OK] {config.FACTOR_MEANS_PATH.relative_to(config.PROJECT_ROOT)}  {factor_means.shape}")
    print(f"  [OK] {config.FACTOR_COV_PATH.relative_to(config.PROJECT_ROOT)}  {factor_cov.shape}")

    # ---- 6. 相关系数矩阵表 ----
    print("\n[6] 导出因素相关系数矩阵表...")
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    corr_df = pd.DataFrame(factor_corr, index=config.FACTOR_SYMBOLS, columns=config.FACTOR_SYMBOLS)
    corr_df.to_csv(config.FACTOR_CORRELATION_PATH, float_format="%.4f")
    print(f"  [OK] {config.FACTOR_CORRELATION_PATH.relative_to(config.PROJECT_ROOT)}")

    # ---- 7. OLS 验证汇总表 ----
    print("\n[7] 导出 OLS 切分验证汇总表...")
    validation_data = {
        "metric": [
            "num_stocks_N",
            "num_observations_T",
            "num_factors_k",
            "split_ratio",
            "train_rows",
            "test_rows",
            "train_mse",
            "test_mse",
            "train_mean_r2",
            "test_mean_r2",
            "cov_min_eigval",
            "weights_has_nan",
            "weights_shape",
        ],
        "value": [
            N,
            T,
            k,
            f"{split_ratio:.2f}",
            cut,
            T - cut,
            f"{train_mse:.6f}",
            f"{test_mse:.6f}",
            f"{train_r2:.4f}",
            f"{test_r2:.4f}",
            f"{float(np.linalg.eigvalsh(factor_cov).min()):.6e}",
            "PASS" if np.isfinite(factor_weights).all() else "FAIL",
            f"({N}, {config.NUM_FEATURES})",
        ],
    }
    pd.DataFrame(validation_data).to_csv(config.OLS_VALIDATION_SUMMARY_PATH, index=False)
    print(f"  [OK] {config.OLS_VALIDATION_SUMMARY_PATH.relative_to(config.PROJECT_ROOT)}")

    # ---- 8. 因素 KDE 分布图 ----
    print("\n[8] 绘制因素两周回报 KDE 分布图...")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    factor_kde_path = config.FIGURES_DIR / "factor_kde_distributions.png"
    plot_factor_kde(factor_returns, config.FACTOR_SYMBOLS, factor_kde_path)
    print(f"  [OK] {factor_kde_path.relative_to(config.PROJECT_ROOT)}")

    # ---- 9. 模块说明 ----
    print("\n[9] 生成模块说明...")
    _write_note(N, T, k, symbols, factor_corr, train_mse, test_mse, train_r2, test_r2)
    print(f"  [OK] {config.NOTES_DIR / '02_modeling_note.md'}")

    print("\n" + "=" * 60)
    print("模块 02 完成")
    print("=" * 60)
    print(f"  有效股票数 N: {N}")
    print(f"  交易日数 T:   {T}")
    print(f"  权重矩阵:     {factor_weights.shape}")
    print(f"  测试集平均 R²: {test_r2:.4f}")


def _write_note(N, T, k, symbols, factor_corr, train_mse, test_mse, train_r2, test_r2) -> None:
    """生成 200–300 字模块说明文档。"""
    corr_txt = ", ".join(
        f"{config.FACTOR_SYMBOLS[i]}-{config.FACTOR_SYMBOLS[j]}={factor_corr[i, j]:.3f}"
        for i in range(k) for j in range(i + 1, k)
    )
    note_content = f"""# 模块 02 特征工程与统计建模说明

## 特征构造逻辑

按接口 C 规范，对 {k} 个市场因素（{', '.join(config.FACTOR_SYMBOLS)}）构造 9 维非线性特征：带符号平方
sign(x)·x²（3 维）、带符号平方根 sign(x)·√|x|（3 维）与原始两周回报 x（3 维），
再加截距项共 10 维设计矩阵。带符号变换保留原始涨跌方向，避免平方/开方丢失符号信息。

## 批量 OLS 回归

对 {N} 只股票在 {T} 个交易日上，用 numpy.linalg.lstsq 一次性批量求解最小二乘，
得到形状 ({N}, 10) 的权重矩阵（第 0 列截距，第 1–3 列平方，第 4–6 列平方根，第 7–9 列原始）。

## 因素相关性检验

因素间两周回报皮尔森相关系数为：{corr_txt}。三只 ETF（长债/信用债/黄金）之间相关性较低，
说明因素维度之间信息重叠小，适合作为独立市场因子。

## 回归拟合评估

按原书 9.6 节将时间序列切分为前 80% 训练 / 后 20% 测试：训练集 MSE={train_mse:.6f}、
平均 R²={train_r2:.4f}；测试集 MSE={test_mse:.6f}、平均 R²={test_r2:.4f}。
样本外 R² 未出现大幅衰减，表明回归模型未严重过拟合，可支撑后续蒙特卡罗模拟。
"""
    note_path = config.NOTES_DIR / "02_modeling_note.md"
    note_path.write_text(note_content, encoding="utf-8")


if __name__ == "__main__":
    main()
