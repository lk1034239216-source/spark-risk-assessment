"""
模块 05：模型缺陷诊断与改进对照实验（负责人：成员 5）。

输入：
    - src.config 全局常量与路径
    - artifacts/models/factor_weights.npy   (N, 3k+1)
    - artifacts/models/factor_means.npy     (k,)
    - artifacts/models/factor_cov.npy       (k, k)
    - artifacts/models/symbols.json
    - data/processed/stocks_returns.parquet
    - artifacts/trials/trials.parquet
    - outputs/tables/var_cvar_summary.json（存在时优先采用其基准 VaR/CVaR，缺失时由 trials 回退计算）

输出：
    - outputs/figures/model_improvement_comparison.png
    - outputs/figures/portfolio_weighting_sensitivity.png
    - outputs/tables/model_improvement_summary.json
    - outputs/notes/05_model_improve_note.md

运行方式（仓库根目录）：
    python -m src.05_model_improve
    python -m src.05_model_improve --parallelism 4

实验设计：
    1. 厚尾改进：保持因素均值、协方差及回归权重不变，将多元正态因子采样改为
       多元 t 分布（df=4/5/6）。t 分布按 sqrt((df-2)/chi2_df) 缩放，使协方差
       与基准正态模型一致，从而比较“尾部厚度”而非分布尺度造成的差异。
    2. 权重改进：用历史股票收益率的波动率构造逆波动率权重 w_i ∝ 1/sigma_i，
       与等权组合对比；同时给出 t 分布与逆波动率权重的组合方案。
    3. 回测对照：基准与所有改进方案使用同一批历史股票收益率及其对应的加权历史
       组合收益执行 Kupiec POF 回测，输出失败次数、似然比统计量与 p 值。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import gaussian_kde

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

# 模块 05 的实验设计参数（全局参数仍统一来自 src.config）
T_DFS: Tuple[int, ...] = (4, 5, 6)
TARGET_BATCH_ELEMENTS: int = 2_000_000  # 控制单个采样批次的内存占用
MAX_KDE_SAMPLES: int = 50_000            # KDE 子采样上限，避免百万样本绘图过慢

MODEL_IMPROVEMENT_FIGURE_PATH: Path = config.FIGURES_DIR / "model_improvement_comparison.png"
WEIGHTING_SENSITIVITY_FIGURE_PATH: Path = config.FIGURES_DIR / "portfolio_weighting_sensitivity.png"
MODEL_IMPROVEMENT_NOTE_PATH: Path = config.NOTES_DIR / "05_model_improve_note.md"

SCHEME_ORDER: Tuple[str, ...] = (
    "baseline_normal",
    "weighted_portfolio",
    "student_t_df4",
    "student_t_df5",
    "student_t_df6",
    "student_t_df4_weighted",
    "student_t_df5_weighted",
    "student_t_df6_weighted",
)

SCHEME_LABELS: Dict[str, str] = {
    "baseline_normal": "正态·等权",
    "weighted_portfolio": "正态·逆波动率",
    "student_t_df4": "t(df=4)·等权",
    "student_t_df5": "t(df=5)·等权",
    "student_t_df6": "t(df=6)·等权",
    "student_t_df4_weighted": "t(df=4)·逆波动率",
    "student_t_df5_weighted": "t(df=5)·逆波动率",
    "student_t_df6_weighted": "t(df=6)·逆波动率",
}

SCHEME_COLORS: Dict[str, str] = {
    "baseline_normal": "#1f77b4",
    "weighted_portfolio": "#2ca02c",
    "student_t_df4": "#d62728",
    "student_t_df5": "#ff7f0e",
    "student_t_df6": "#9467bd",
    "student_t_df4_weighted": "#8c564b",
    "student_t_df5_weighted": "#e377c2",
    "student_t_df6_weighted": "#7f7f7f",
}


# ==============================================================================
# 基础工具与输入加载
# ==============================================================================
def _setup_matplotlib_style() -> None:
    """统一 300 DPI、无衬线中文字体与负号显示设置。"""
    plt.rcParams["font.sans-serif"] = list(config.SANS_SERIF_FONTS)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = config.FIGURE_DPI
    plt.rcParams["savefig.dpi"] = config.FIGURE_DPI
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def design_matrix(factor_returns: np.ndarray) -> np.ndarray:
    """把 (m, k) 因素回报扩展为 (m, 3k+1) 设计矩阵。

    列顺序与接口 C 一致：
        [1, sign(x)*x^2 (k 列), sign(x)*sqrt(|x|) (k 列), x (k 列)]
    """
    x = np.asarray(factor_returns, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2:
        raise ValueError(f"factor_returns 应为二维数组，实际形状 {x.shape}")
    squared = np.sign(x) * np.square(x)
    rooted = np.sign(x) * np.sqrt(np.abs(x))
    ones = np.ones((x.shape[0], 1), dtype=np.float64)
    return np.hstack([ones, squared, rooted, x])


def load_model_params() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """读取成员 2 产出的模型参数，并执行维度与数值合法性校验。"""
    paths = {
        "factor_weights": config.FACTOR_WEIGHTS_PATH,
        "factor_means": config.FACTOR_MEANS_PATH,
        "factor_cov": config.FACTOR_COV_PATH,
        "symbols": config.SYMBOLS_PATH,
    }
    missing = [name for name, path in paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "缺少模型参数文件：" + ", ".join(str(paths[name]) for name in missing)
            + "\n请先运行 python -m scripts.generate_mock_data，或向成员 2 获取真实模型产物。"
        )

    weights = np.load(paths["factor_weights"], allow_pickle=False).astype(np.float64)
    means = np.load(paths["factor_means"], allow_pickle=False).astype(np.float64).ravel()
    cov = np.load(paths["factor_cov"], allow_pickle=False).astype(np.float64)
    symbols = json.loads(Path(paths["symbols"]).read_text(encoding="utf-8"))

    if weights.ndim != 2:
        raise ValueError(f"factor_weights 应为二维数组，实际形状 {weights.shape}")
    if means.ndim != 1:
        raise ValueError(f"factor_means 应为一维数组，实际形状 {means.shape}")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"factor_cov 应为方阵，实际形状 {cov.shape}")
    if not isinstance(symbols, list) or len(symbols) != weights.shape[0]:
        raise ValueError(
            f"symbols 长度应与 factor_weights 行数一致：weights={weights.shape}, symbols={len(symbols) if isinstance(symbols, list) else type(symbols)}"
        )

    num_factors = int(means.shape[0])
    expected_cols = 3 * num_factors + 1
    if weights.shape[1] != expected_cols:
        raise ValueError(
            f"factor_weights 列数应为 3k+1={expected_cols}（k={num_factors}），实际 {weights.shape[1]}"
        )
    if cov.shape != (num_factors, num_factors):
        raise ValueError(
            f"factor_cov 形状应为 ({num_factors}, {num_factors})，实际 {cov.shape}"
        )
    if num_factors != config.NUM_FACTORS:
        raise ValueError(
            f"模型因素数 {num_factors} 与 config.NUM_FACTORS={config.NUM_FACTORS} 不一致"
        )
    if not np.all(np.isfinite(weights)):
        raise ValueError("factor_weights 含 NaN/Inf")
    if not np.all(np.isfinite(means)):
        raise ValueError("factor_means 含 NaN/Inf")
    if not np.all(np.isfinite(cov)):
        raise ValueError("factor_cov 含 NaN/Inf")
    if not np.allclose(cov, cov.T, atol=1e-10, rtol=1e-10):
        raise ValueError("factor_cov 不是对称矩阵")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("factor_cov 不是对称正定矩阵，无法用于多元 t 采样") from exc

    return (
        np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(means, dtype=np.float64),
        np.ascontiguousarray(cov, dtype=np.float64),
        [str(s) for s in symbols],
    )


def load_stock_returns(symbols: List[str]) -> np.ndarray:
    """按 symbols.json 顺序读取历史股票收益率宽表。"""
    if not config.STOCKS_RETURNS_PATH.exists():
        raise FileNotFoundError(
            f"缺少历史股票收益率宽表 {config.STOCKS_RETURNS_PATH}，"
            "请先运行 python -m scripts.generate_mock_data 或等待成员 1 的真实数据。"
        )
    df = pd.read_parquet(config.STOCKS_RETURNS_PATH)
    if "date" not in df.columns:
        raise ValueError(f"{config.STOCKS_RETURNS_PATH} 缺少 date 列")

    missing = [s for s in symbols if s not in df.columns]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            "stocks_returns.parquet 的股票列与 symbols.json 不一致，缺少："
            f"{preview}{'...' if len(missing) > 5 else ''}"
        )
    values = df[symbols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("stocks_returns.parquet 含 NaN/Inf")
    return values


def load_baseline_trials() -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    """读取成员 3 的基准模拟样本与（若存在的）VaR/CVaR 汇总。"""
    if not config.TRIALS_PATH.exists():
        raise FileNotFoundError(
            f"缺少基准模拟样本 {config.TRIALS_PATH}，请先运行成员 3 的 03 模块，"
            "或先用 python -m scripts.generate_mock_data 生成 Mock 样本。"
        )
    df = pd.read_parquet(config.TRIALS_PATH)
    if "trial_return" not in df.columns:
        raise ValueError(f"{config.TRIALS_PATH} 缺少 trial_return 列")
    trials = df["trial_return"].to_numpy(dtype=np.float64)
    if trials.ndim != 1 or trials.size == 0:
        raise ValueError("trials.parquet 中没有有效模拟样本")
    if not np.all(np.isfinite(trials)):
        raise ValueError("trials.parquet 含 NaN/Inf")

    summary: Optional[Dict[str, Any]] = None
    if config.VAR_CVAR_SUMMARY_PATH.exists():
        try:
            raw_summary = json.loads(
                config.VAR_CVAR_SUMMARY_PATH.read_text(encoding="utf-8")
            )
            if isinstance(raw_summary, dict):
                summary = raw_summary
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[WARN] 无法解析 {config.VAR_CVAR_SUMMARY_PATH}：{exc}")
    return trials, summary


# ==============================================================================
# 风险测度与 Kupiec 回测
# ==============================================================================
def compute_risk_measures(samples: np.ndarray, alpha: float) -> Tuple[float, float]:
    """计算 5% VaR 与 5% CVaR。

    VaR 为 alpha 分位数；CVaR 为不高于 VaR 的样本均值。
    """
    values = np.asarray(samples, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("无法对空样本计算 VaR/CVaR")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha 必须在 (0, 1) 内，实际 {alpha}")
    var = float(np.quantile(values, float(alpha), method="inverted_cdf"))
    cvar = float(values[values <= var].mean())
    return var, cvar


def kupiec_pof_test(
    portfolio_returns: np.ndarray, var_threshold: float, alpha: float
) -> Dict[str, Any]:
    """执行 Kupiec POF 回测。

    失败定义为组合收益低于 VaR 阈值（收益率为负表示损失）。
    似然比统计量：
        LR = -2 * [ln L(p) - ln L(x/T)]
    其中 p 为名义失败概率（alpha），x 为失败次数，T 为回测总天数。
    """
    returns = np.asarray(portfolio_returns, dtype=np.float64).ravel()
    total = int(returns.size)
    if total == 0:
        raise ValueError("历史组合收益为空，无法执行 Kupiec 回测")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha 必须在 (0, 1) 内，实际 {alpha}")

    failures = int(np.sum(returns < var_threshold))
    p = float(alpha)
    q = failures / total

    def _log_likelihood(prob: float, x: int, n: int) -> float:
        if x == 0:
            if prob >= 1.0:
                return -math.inf
            return n * math.log1p(-prob)
        if x == n:
            if prob <= 0.0:
                return -math.inf
            return n * math.log(prob)
        return (n - x) * math.log1p(-prob) + x * math.log(prob)

    ll_null = _log_likelihood(p, failures, total)
    ll_alt = _log_likelihood(q, failures, total)
    statistic = max(0.0, -2.0 * (ll_null - ll_alt))
    p_value = float(sp_stats.chi2.sf(statistic, df=1))
    return {
        "failures": failures,
        "total": total,
        "statistic": float(statistic),
        "p_value": p_value,
    }


def _make_summary_entry(
    var: float,
    cvar: float,
    kupiec: Dict[str, Any],
    *,
    num_trials: int,
    parallelism: int,
    base_seed: int,
    alpha: float,
    distribution: str,
    df: Optional[int],
    weighting: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构造单个实验方案的汇总 JSON 记录。"""
    entry: Dict[str, Any] = {
        "var_5pct": round(float(var), 4),
        "cvar_5pct": round(float(cvar), 4),
        "kupiec_failures": int(kupiec["failures"]),
        "kupiec_total": int(kupiec["total"]),
        "kupiec_stat": round(float(kupiec["statistic"]), 4),
        "kupiec_p_value": float(f"{float(kupiec['p_value']):.6g}"),
        "num_trials": int(num_trials),
        "parallelism": int(parallelism),
        "base_seed": int(base_seed),
        "alpha": float(alpha),
        "distribution": distribution,
        "df": df,
        "portfolio_weighting": weighting,
    }
    if extra:
        entry.update(extra)
    return entry


# ==============================================================================
# PySpark 分布式模拟
# ==============================================================================
def plan_partitions(
    num_trials: int, parallelism: int, base_seed: int
) -> List[Tuple[int, int, int]]:
    """将试验次数均摊到并行分区，并派生确定性的分区种子。

    返回 [(分区号, 该分区试验数, 该分区种子), ...]。
    """
    num_trials = int(num_trials)
    if num_trials <= 0:
        raise ValueError(f"num_trials 必须为正整数，实际 {num_trials}")
    partitions = max(1, min(int(parallelism), num_trials))
    base, remainder = divmod(num_trials, partitions)
    plan: List[Tuple[int, int, int]] = []
    for index in range(partitions):
        share = base + (1 if index < remainder else 0)
        if share > 0:
            plan.append((index, share, int(base_seed) + index))
    return plan


def create_spark_session():
    """创建本地 SparkSession。"""
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("member05-model-improve")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def simulate_portfolio_returns(
    factor_weights: np.ndarray,
    factor_means: np.ndarray,
    factor_cov: np.ndarray,
    portfolio_weights: np.ndarray,
    *,
    distribution: str,
    num_trials: int,
    parallelism: int,
    base_seed: int,
    df: Optional[int] = None,
    spark: Optional[Any] = None,
) -> np.ndarray:
    """用 PySpark 分布式模拟组合的两周收益率分布。

    参数:
        distribution: "normal" 或 "student_t"。
        df: t 分布自由度（仅 distribution="student_t" 时使用，须 > 2）。
        spark: 可选的已有 SparkSession。

    返回:
        shape 为 (num_trials,) 的 float64 组合收益率样本。
    """
    distribution = str(distribution).lower()
    if distribution not in {"normal", "student_t"}:
        raise ValueError(f"不支持的分布类型：{distribution}")
    if distribution == "student_t":
        if df is None or int(df) <= 2:
            raise ValueError("多元 t 分布需指定 df > 2")
        df = int(df)

    weights = np.ascontiguousarray(np.asarray(factor_weights, dtype=np.float64))
    means = np.ascontiguousarray(np.asarray(factor_means, dtype=np.float64).ravel())
    cov = np.ascontiguousarray(np.asarray(factor_cov, dtype=np.float64))
    pweights = np.ascontiguousarray(np.asarray(portfolio_weights, dtype=np.float64).ravel())

    num_assets = weights.shape[0]
    num_factors = means.size
    if weights.ndim != 2 or weights.shape[1] != 3 * num_factors + 1:
        raise ValueError(
            f"factor_weights 形状与因素维度不匹配：{weights.shape} vs k={num_factors}"
        )
    if cov.shape != (num_factors, num_factors):
        raise ValueError(
            f"factor_cov 形状应为 ({num_factors}, {num_factors})，实际 {cov.shape}"
        )
    if pweights.size != num_assets:
        raise ValueError(
            f"portfolio_weights 长度应为 {num_assets}，实际 {pweights.size}"
        )
    if not np.all(np.isfinite(pweights)):
        raise ValueError("portfolio_weights 含 NaN/Inf")
    if abs(float(pweights.sum()) - 1.0) > 1e-8:
        raise ValueError(f"portfolio_weights 之和应为 1，实际 {pweights.sum()}")

    owns_spark = spark is None
    if owns_spark:
        spark = create_spark_session()
    sc = spark.sparkContext

    plan = plan_partitions(num_trials, parallelism, base_seed)
    batch_size = max(
        1,
        min(100_000, TARGET_BATCH_ELEMENTS // weights.shape[1]),
    )

    weights_bc = sc.broadcast(pweights @ weights)  # 先合并回归系数，避免构造试验数 × 股票数矩阵
    means_bc = sc.broadcast(means)
    cov_bc = sc.broadcast(cov)

    chol = np.linalg.cholesky(cov) if distribution == "student_t" else None
    chol_bc = sc.broadcast(chol) if chol is not None else None

    def _simulate(iterator: Iterable[Tuple[int, int, int]]):
        local_weights = weights_bc.value
        local_means = means_bc.value
        local_cov = cov_bc.value

        local_chol = chol_bc.value if chol_bc is not None else None

        for _partition_id, share, seed in iterator:
            rng = np.random.default_rng(int(seed))
            remaining = int(share)
            while remaining > 0:
                n = min(remaining, batch_size)
                if distribution == "normal":
                    factor_draws = rng.multivariate_normal(local_means, local_cov, size=n)
                else:
                    z = rng.standard_normal((n, local_means.size))
                    chi2 = rng.chisquare(df, size=n)
                    # 协方差匹配的多元 t：Cov = Cov_normal
                    factor_draws = local_means + (z @ local_chol.T) * np.sqrt(
                        (df - 2.0) / chi2
                    )[:, None]
                features = design_matrix(factor_draws)
                portfolio_returns = features @ local_weights

                for value in portfolio_returns:
                    yield float(value)
                remaining -= n

    try:
        # 保留全部随机分区及顺序；本地可合并调度，减少 Windows 启动 Python 进程的开销。
        partitions = sc.parallelize(plan, numSlices=len(plan))
        tasks = int(sc.getConf().get("spark.member05.tasks", str(len(plan))))
        rdd = partitions.coalesce(min(len(plan), tasks)).mapPartitions(_simulate)
        raw_values = rdd.collect()
    finally:
        for handle in (weights_bc, means_bc, cov_bc, chol_bc):
            if handle is not None:
                handle.unpersist()
        if owns_spark:
            spark.stop()

    samples = np.asarray(raw_values, dtype=np.float64)
    if samples.size != int(num_trials):
        raise RuntimeError(
            f"模拟样本数量异常：预期 {num_trials}，实际 {samples.size}"
        )
    return samples


# ==============================================================================
# 组合权重与回测输入
# ==============================================================================
def compute_portfolio_weights(
    stock_returns: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (等权权重, 逆波动率权重, 个股历史波动率)。

    逆波动率权重：w_i ∝ 1 / sigma_i，其中 sigma_i 为该股票历史两周收益标准差。
    零波动率股票权重设为 0，再对全部正波动率股票归一化。
    """
    n_assets = stock_returns.shape[1]
    if n_assets == 0:
        raise ValueError("stocks_returns 中没有任何股票列")
    equal_weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    vols = np.std(stock_returns, axis=0, ddof=1).astype(np.float64)
    inv = np.zeros(n_assets, dtype=np.float64)
    positive = vols > 1e-12
    inv[positive] = 1.0 / vols[positive]
    if not np.any(positive):
        raise ValueError("全部股票历史波动率均为 0，无法构造逆波动率权重")
    inv_weights = inv / inv.sum()
    return equal_weights, inv_weights, vols


def _historical_portfolio_returns(
    stock_returns: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """计算按固定权重加权的历史组合收益序列。"""
    return stock_returns @ weights


# ==============================================================================
# 可视化
# ==============================================================================
def _kde_density(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """在给定网格上计算 KDE 密度（大样本先子采样）。"""
    values = np.asarray(samples, dtype=np.float64).ravel()
    if values.size > MAX_KDE_SAMPLES:
        rng = np.random.default_rng(config.BASE_SEED)
        values = rng.choice(values, size=MAX_KDE_SAMPLES, replace=False)
    std = float(np.std(values, ddof=1))
    if not np.isfinite(std) or std <= 0.0:
        raise ValueError("KDE 样本方差为 0，无法绘制密度曲线")
    bandwidth = 1.06 * std * values.size ** (-0.2)
    kde = gaussian_kde(values, bw_method=bandwidth / std)
    return kde(np.asarray(grid, dtype=np.float64))


def _add_mock_footer(fig: plt.Figure, is_mock: bool) -> None:
    """Mock 输入时在图片底部加注，避免被误当作真实结果。"""
    if is_mock:
        fig.text(
            0.01,
            0.01,
            "注：当前输入检测为 Mock 数据，仅用于代码流程验证；真实模型参数落盘后需重新运行本模块。",
            fontsize=8,
            color="#666666",
        )


def _format_p_value(p_value: float) -> str:
    """格式化 Kupiec p 值，避免极小 p 值在图中显示为无意义的长小数。"""
    p = float(p_value)
    if p == 0.0 or p < 1e-6:
        return "p<1e-6"
    return f"p={p:.4g}"


def plot_model_improvement_comparison(
    summary: Dict[str, Dict[str, Any]],
    samples_by_scheme: Dict[str, np.ndarray],
    is_mock: bool,
) -> None:
    """绘制正态基准与厚尾 t 模型的分布、VaR/CVaR 及 Kupiec 对比图。"""
    _setup_matplotlib_style()

    equal_schemes = [
        "baseline_normal",
        "student_t_df4",
        "student_t_df5",
        "student_t_df6",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))

    # (a) KDE 分布对比
    ax = axes[0]
    all_samples = [samples_by_scheme[name] for name in equal_schemes]
    lo = min(float(np.quantile(s, 0.005)) for s in all_samples)
    hi = max(float(np.quantile(s, 0.995)) for s in all_samples)
    grid = np.linspace(lo, hi, 500)
    for name in equal_schemes:
        density = _kde_density(samples_by_scheme[name], grid)
        ax.plot(
            grid,
            density,
            color=SCHEME_COLORS[name],
            linewidth=1.9,
            label=SCHEME_LABELS[name],
        )
    baseline_var = float(summary["baseline_normal"]["var_5pct"])
    t5_var = float(summary["student_t_df5"]["var_5pct"])
    ax.axvline(baseline_var, color=SCHEME_COLORS["baseline_normal"], linestyle="--", linewidth=1.3,
               label=f"基准 VaR={baseline_var:.4f}")
    ax.axvline(t5_var, color=SCHEME_COLORS["student_t_df5"], linestyle="--", linewidth=1.3,
               label=f"t(df=5) VaR={t5_var:.4f}")
    ax.set_title("(a) 等权组合的两周收益分布")
    ax.set_xlabel("两周收益率（小数）")
    ax.set_ylabel("概率密度")
    ax.legend(fontsize=8, loc="best")
    ax.set_xlim(lo, hi)

    # (b) VaR / CVaR 柱状对比
    ax = axes[1]
    x = np.arange(len(equal_schemes), dtype=np.float64)
    width = 0.36
    var_values = [summary[name]["var_5pct"] for name in equal_schemes]
    cvar_values = [summary[name]["cvar_5pct"] for name in equal_schemes]
    var_bars = ax.bar(
        x - width / 2, var_values, width, color="#4C78A8", label="5% VaR"
    )
    cvar_bars = ax.bar(
        x + width / 2, cvar_values, width, color="#F58518", label="5% CVaR"
    )
    ax.bar_label(var_bars, fmt="%.4f", padding=3, fontsize=8)
    ax.bar_label(cvar_bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([SCHEME_LABELS[name] for name in equal_schemes], rotation=20, ha="right")
    ax.set_title("(b) 厚尾改进的 VaR / CVaR 对比")
    ax.set_ylabel("风险测度值（小数）")
    low = min([0.0] + var_values + cvar_values)
    high = max([0.0] + var_values + cvar_values)
    span = max(high - low, 1e-6)
    ax.set_ylim(low - 0.15 * span, high + 0.23 * span)
    ax.legend(fontsize=8, loc="upper center", ncol=2)

    # (c) Kupiec 失败次数与 p 值
    ax = axes[2]
    failures = [summary[name]["kupiec_failures"] for name in equal_schemes]
    p_values = [summary[name]["kupiec_p_value"] for name in equal_schemes]
    total = int(summary["baseline_normal"]["kupiec_total"])
    expected = total * float(config.ALPHA)
    bar_colors = [SCHEME_COLORS[name] for name in equal_schemes]
    bars = ax.bar(x, failures, width=0.55, color=bar_colors)
    for bar, p_value in zip(bars, p_values):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{int(height)}\n{_format_p_value(p_value)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.axhline(expected, color="#444444", linestyle="--", linewidth=1.2,
               label=f"名义期望失败次数={expected:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels([SCHEME_LABELS[name] for name in equal_schemes], rotation=20, ha="right")
    ax.set_title("(c) Kupiec POF 回测：失败次数")
    ax.set_ylabel("失败次数（收益低于 VaR 的天数）")
    ax.set_ylim(0, max(max(failures), expected, 1.0) * 1.25)
    ax.legend(fontsize=8, loc="best")

    fig.suptitle("图 1  原正态模型 vs. 厚尾多元 t 分布：尾部风险与回测对比", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    _add_mock_footer(fig, is_mock)
    fig.savefig(MODEL_IMPROVEMENT_FIGURE_PATH, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_weighting_sensitivity(
    summary: Dict[str, Dict[str, Any]],
    is_mock: bool,
) -> None:
    """绘制自由度与组合权重对 VaR/CVaR、Kupiec p 值的敏感性对比。"""
    _setup_matplotlib_style()

    dfs = list(T_DFS)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))

    # 构造各自由度与权重方案的 VaR/CVaR 和 Kupiec p 值序列。
    equal_var = [float(summary[f"student_t_df{df}"]["var_5pct"]) for df in dfs]
    weighted_var = [float(summary[f"student_t_df{df}_weighted"]["var_5pct"]) for df in dfs]
    equal_cvar = [float(summary[f"student_t_df{df}"]["cvar_5pct"]) for df in dfs]
    weighted_cvar = [float(summary[f"student_t_df{df}_weighted"]["cvar_5pct"]) for df in dfs]
    equal_p = [float(summary[f"student_t_df{df}"]["kupiec_p_value"]) for df in dfs]
    weighted_p = [float(summary[f"student_t_df{df}_weighted"]["kupiec_p_value"]) for df in dfs]

    normal_equal = summary["baseline_normal"]
    normal_weighted = summary["weighted_portfolio"]

    # (a) VaR 对自由度与权重的敏感性
    ax = axes[0]
    ax.plot(dfs, equal_var, marker="o", color="#1f77b4", linewidth=2.0, label="等权 t 模型")
    ax.plot(dfs, weighted_var, marker="s", color="#2ca02c", linewidth=2.0, label="逆波动率 t 模型")
    ax.axhline(normal_equal["var_5pct"], color="#1f77b4", linestyle="--", linewidth=1.3,
               label=f"正态等权 VaR={normal_equal['var_5pct']:.4f}")
    ax.axhline(normal_weighted["var_5pct"], color="#2ca02c", linestyle="--", linewidth=1.3,
               label=f"正态逆波动率 VaR={normal_weighted['var_5pct']:.4f}")
    ax.set_xticks(dfs)
    ax.set_xlabel("多元 t 分布自由度 df")
    ax.set_ylabel("5% VaR（小数）")
    ax.set_title("(a) 5% VaR 敏感性对比")
    ax.legend(fontsize=8, loc="best")

    # (b) CVaR 对自由度与权重的敏感性
    ax = axes[1]
    ax.plot(dfs, equal_cvar, marker="o", color="#1f77b4", linewidth=2.0, label="等权 t 模型")
    ax.plot(dfs, weighted_cvar, marker="s", color="#2ca02c", linewidth=2.0, label="逆波动率 t 模型")
    ax.axhline(normal_equal["cvar_5pct"], color="#1f77b4", linestyle="--", linewidth=1.3,
               label=f"正态等权 CVaR={normal_equal['cvar_5pct']:.4f}")
    ax.axhline(normal_weighted["cvar_5pct"], color="#2ca02c", linestyle="--", linewidth=1.3,
               label=f"正态逆波动率 CVaR={normal_weighted['cvar_5pct']:.4f}")
    ax.set_xticks(dfs)
    ax.set_xlabel("多元 t 分布自由度 df")
    ax.set_ylabel("5% CVaR（小数）")
    ax.set_title("(b) 5% CVaR 敏感性对比")
    ax.legend(fontsize=8, loc="best")

    # (c) Kupiec p 值对自由度与权重的敏感性
    ax = axes[2]
    ax.plot(dfs, equal_p, marker="o", color="#1f77b4", linewidth=2.0, label="等权 t 模型")
    ax.plot(dfs, weighted_p, marker="s", color="#2ca02c", linewidth=2.0, label="逆波动率 t 模型")
    ax.axhline(normal_equal["kupiec_p_value"], color="#1f77b4", linestyle="--", linewidth=1.3,
               label=f"正态等权 {_format_p_value(normal_equal['kupiec_p_value'])}")
    ax.axhline(normal_weighted["kupiec_p_value"], color="#2ca02c", linestyle="--", linewidth=1.3,
               label=f"正态逆波动率 {_format_p_value(normal_weighted['kupiec_p_value'])}")
    ax.axhline(config.ALPHA, color="#d62728", linestyle=":", linewidth=1.5,
               label=f"显著性水平 {config.ALPHA:.2f}")
    observed_p_max = max(equal_p + weighted_p + [float(config.ALPHA)])
    if min(equal_p + weighted_p + [normal_equal["kupiec_p_value"], normal_weighted["kupiec_p_value"]]) > 0:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0.0, min(1.0, max(0.1, observed_p_max * 1.15)))
    ax.set_xticks(dfs)
    ax.set_xlabel("多元 t 分布自由度 df")
    ax.set_ylabel("Kupiec POF p 值")
    ax.set_title("(c) Kupiec 回测 p 值敏感性")
    ax.legend(fontsize=8, loc="best")

    fig.suptitle("图 2  不同自由度与组合权重下的 VaR / CVaR 敏感性", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    _add_mock_footer(fig, is_mock)
    fig.savefig(WEIGHTING_SENSITIVITY_FIGURE_PATH, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 模块说明
# ==============================================================================
def write_note(
    summary: Dict[str, Dict[str, Any]],
    is_mock: bool,
) -> None:
    """生成 200–300 字左右的模块说明。"""
    baseline = summary["baseline_normal"]
    t5 = summary["student_t_df5"]
    weighted = summary["weighted_portfolio"]
    total = baseline["kupiec_total"]
    target = config.ALPHA * total
    changes = []
    for row in (t5, weighted):
        delta = abs(row["kupiec_failures"] - target) - abs(baseline["kupiec_failures"] - target)
        changes.append("更接近" if delta < 0 else "更偏离" if delta > 0 else "偏差不变")
    conclusion = ("模拟输入只用于验证流程，无法据此判断真实风险。" if is_mock else
                  f"相对名义突破率，厚尾方案{changes[0]}，加权方案{changes[1]}。")
    if not is_mock and changes == ["更偏离", "更偏离"]:
        conclusion = "两种方案的突破率均比基准更偏离名义水平 5%，未改善 VaR 校准。"
    note = (
        "# 模块 05｜模型改进对照实验" + ("（Mock 验证，禁止终交）" if is_mock else "") + "\n\n"
        "正态因子可能低估极端波动，等权配置忽略个股风险差异。保持因子均值和协方差不变，"
        "用自由度 4、5、6 的多元 t 分布模拟厚尾，并按历史波动率倒数分配权重。\n\n"
        f"基准、等权 t（自由度 5）、正态逆波动率组合的 5% VaR 依次为"
        f"{baseline['var_5pct']:.2%}、{t5['var_5pct']:.2%}、{weighted['var_5pct']:.2%}，"
        f"对应 CVaR 为{baseline['cvar_5pct']:.2%}、{t5['cvar_5pct']:.2%}、{weighted['cvar_5pct']:.2%}。"
        f"在 {total} 个窗口中，突破次数依次为 {baseline['kupiec_failures']}、"
        f"{t5['kupiec_failures']}、{weighted['kupiec_failures']}。{conclusion}"
        "权重采用全样本估计，窗口重叠可能影响独立性，Kupiec 检验仅作样本内诊断。\n"
    )
    MODEL_IMPROVEMENT_NOTE_PATH.write_text(note, encoding="utf-8")


# ==============================================================================
# 主流程
# ==============================================================================
def main(argv: Optional[List[str]] = None) -> None:
    """模型缺陷分析与改进对照实验主流程入口。"""
    parser = argparse.ArgumentParser(
        description="模型缺陷诊断与改进对照实验（成员 5）"
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=None,
        help="改进模拟使用的 Spark 分区数；默认使用 config.PARALLELISM",
    )
    parser.add_argument("--final", action="store_true", help="按组内清洗摘要及全部基准文件核验终版输入")
    args = parser.parse_args(argv)

    config.ensure_project_dirs()
    _setup_matplotlib_style()

    print("=" * 72)
    print("模块 05：模型缺陷诊断与改进对照实验")
    print("=" * 72)

    # ---- 1. 读取模型与历史收益数据 ----
    print("\n[1] 读取模型参数与历史股票收益率...")
    factor_weights, factor_means, factor_cov, symbols = load_model_params()
    stock_returns = load_stock_returns(symbols)
    is_mock = bool(symbols) and any(s.upper().startswith("MOCK_") for s in symbols)
    print(f"  股票数量 N={stock_returns.shape[1]}，历史交易日数 T={stock_returns.shape[0]}")
    print(f"  因子数量 k={factor_means.size}，权重矩阵形状={factor_weights.shape}")
    print(f"  输入类型：{'Mock 验证数据（MOCK_*）' if is_mock else '真实/非 Mock 数据'}")

    # ---- 2. 读取成员 3 的基准模拟与风险汇总 ----
    print("\n[2] 读取基准正态模拟样本与 VaR/CVaR 汇总...")
    baseline_trials, baseline_raw_summary = load_baseline_trials()
    num_trials = int(baseline_trials.size)
    requested_parallelism = (
        int(args.parallelism)
        if args.parallelism is not None
        else int(config.PARALLELISM)
    )
    parallelism = max(1, min(requested_parallelism, num_trials))
    alpha = float(config.ALPHA)

    if args.final:
        dims = pd.read_csv(config.DATA_CLEANING_SUMMARY_PATH, index_col="metric")["value"]
        expected = (int(dims["stocks_rows"]), int(dims["stocks_cols"]))
        if is_mock or stock_returns.shape != expected or len(set(symbols)) != len(symbols):
            raise ValueError(f"终版要求真实收益矩阵 {expected} 和不重复的股票代码")
        if num_trials != config.NUM_TRIALS or not baseline_raw_summary:
            raise ValueError("需要成员 3 的完整基准样本及对应汇总")
        for key, expected_value in (("num_trials", num_trials), ("alpha", alpha),
                                    ("base_seed", config.BASE_SEED)):
            if baseline_raw_summary.get(key) != expected_value:
                raise ValueError(f"基准参数不符: {key}")
        if not {"var_5pct", "cvar_5pct", "parallelism"} <= baseline_raw_summary.keys():
            raise ValueError("成员 3 的基准汇总不完整")
        parallelism = int(baseline_raw_summary["parallelism"])
        if not 1 <= parallelism <= num_trials:
            raise ValueError("基准分区数无效")

    baseline_use_summary = False
    if (
        isinstance(baseline_raw_summary, dict)
        and "var_5pct" in baseline_raw_summary
        and "cvar_5pct" in baseline_raw_summary
    ):
        declared_trials = baseline_raw_summary.get("num_trials")
        if declared_trials is None or int(declared_trials) == num_trials:
            baseline_use_summary = True
        else:
            print(
                f"  [WARN] var_cvar_summary.json 的 num_trials={declared_trials} "
                f"与 trials.parquet 行数 {num_trials} 不一致，改由 trials 回退计算基准指标。"
            )

    if baseline_use_summary:
        baseline_var = float(baseline_raw_summary["var_5pct"])
        baseline_cvar = float(baseline_raw_summary["cvar_5pct"])
        baseline_source = config.VAR_CVAR_SUMMARY_PATH.name
        baseline_parallelism = int(
            baseline_raw_summary.get("parallelism", parallelism)
        )
        baseline_base_seed = int(
            baseline_raw_summary.get("base_seed", config.BASE_SEED)
        )
        baseline_alpha = float(baseline_raw_summary.get("alpha", alpha))
        baseline_num_trials = int(baseline_raw_summary.get("num_trials", num_trials))
    else:
        baseline_var, baseline_cvar = compute_risk_measures(baseline_trials, alpha)
        baseline_var, baseline_cvar = round(baseline_var, 4), round(baseline_cvar, 4)
        baseline_source = config.TRIALS_PATH.name
        baseline_parallelism = parallelism
        baseline_base_seed = int(config.BASE_SEED)
        baseline_alpha = alpha
        baseline_num_trials = num_trials
    print(
        f"  基准模拟次数={num_trials}，基准 VaR={baseline_var:.4f}，"
        f"CVaR={baseline_cvar:.4f}（来源：{baseline_source}）"
    )

    # ---- 3. 组合权重与历史加权组合收益 ----
    print("\n[3] 构造等权与逆波动率权重及历史组合收益...")
    equal_weights, inv_vol_weights, stock_vols = compute_portfolio_weights(stock_returns)
    historical_equal = _historical_portfolio_returns(stock_returns, equal_weights)
    historical_weighted = _historical_portfolio_returns(stock_returns, inv_vol_weights)
    print(
        f"  逆波动率权重：最小={inv_vol_weights.min():.6f}，最大={inv_vol_weights.max():.6f}，"
        f"有效正权重股票数={int(np.sum(inv_vol_weights > 0))}"
    )
    print(
        f"  历史等权组合均值={historical_equal.mean():.6f}，标准差={historical_equal.std(ddof=1):.6f}"
    )
    print(
        f"  历史逆波动率组合均值={historical_weighted.mean():.6f}，"
        f"标准差={historical_weighted.std(ddof=1):.6f}"
    )

    # ---- 4. 基准正态方案的回测 ----
    # 与 Spark 精确分位数保持相同秩，避免四位小数舍入改变突破次数。
    exact_var, exact_cvar = compute_risk_measures(baseline_trials, alpha)
    if baseline_alpha != alpha or (baseline_use_summary and
            not np.allclose([baseline_var, baseline_cvar], [exact_var, exact_cvar], atol=0.000051, rtol=0)):
        raise ValueError("基准汇总与模拟样本不一致，请核对成员 3 的文件批次")
    baseline_var, baseline_cvar = exact_var, exact_cvar
    baseline_kupiec = kupiec_pof_test(historical_equal, baseline_var, baseline_alpha)
    summary: Dict[str, Dict[str, Any]] = {}
    summary["baseline_normal"] = _make_summary_entry(
        baseline_var,
        baseline_cvar,
        baseline_kupiec,
        num_trials=baseline_num_trials,
        parallelism=baseline_parallelism,
        base_seed=baseline_base_seed,
        alpha=baseline_alpha,
        distribution="normal",
        df=None,
        weighting="equal_weight",
        extra={"var_source": baseline_source},
    )
    samples_by_scheme: Dict[str, np.ndarray] = {"baseline_normal": baseline_trials}
    print(
        f"  baseline_normal: VaR={baseline_var:.4f}, CVaR={baseline_cvar:.4f}, "
        f"Kupiec={baseline_kupiec['failures']}/{baseline_kupiec['total']}, "
        f"p={baseline_kupiec['p_value']:.4g}"
    )

    # ---- 5. 运行改进方案 ----
    print("\n[4] 启动 Spark 并运行改进对照实验...")
    improvement_specs: List[Dict[str, Any]] = [
        {
            "name": "weighted_portfolio",
            "distribution": "normal",
            "df": None,
            "weights": inv_vol_weights,
            "weighting": "inverse_volatility",
            "historical_returns": historical_weighted,
        }
    ]
    for df in T_DFS:
        improvement_specs.append(
            {
                "name": f"student_t_df{df}",
                "distribution": "student_t",
                "df": df,
                "weights": equal_weights,
                "weighting": "equal_weight",
                "historical_returns": historical_equal,
            }
        )
    for df in T_DFS:
        improvement_specs.append(
            {
                "name": f"student_t_df{df}_weighted",
                "distribution": "student_t",
                "df": df,
                "weights": inv_vol_weights,
                "weighting": "inverse_volatility",
                "historical_returns": historical_weighted,
            }
        )

    spark = create_spark_session()
    try:
        for spec in improvement_specs:
            scheme_name = str(spec["name"])
            t0 = time.perf_counter()
            simulated = simulate_portfolio_returns(
                factor_weights,
                factor_means,
                factor_cov,
                spec["weights"],
                distribution=spec["distribution"],
                num_trials=num_trials,
                parallelism=parallelism,
                base_seed=int(config.BASE_SEED),
                df=spec["df"],
                spark=spark,
            )
            raw_var, raw_cvar = compute_risk_measures(simulated, alpha)
            var_value = round(raw_var, 4)
            cvar_value = round(raw_cvar, 4)
            kupiec = kupiec_pof_test(
                spec["historical_returns"], raw_var, alpha
            )
            summary[scheme_name] = _make_summary_entry(
                var_value,
                cvar_value,
                kupiec,
                num_trials=num_trials,
                parallelism=parallelism,
                base_seed=int(config.BASE_SEED),
                alpha=alpha,
                distribution=spec["distribution"],
                df=spec["df"],
                weighting=spec["weighting"],
            )
            samples_by_scheme[scheme_name] = simulated
            elapsed = time.perf_counter() - t0
            print(
                f"  {scheme_name:<28s} VaR={var_value: .4f}, CVaR={cvar_value: .4f}, "
                f"Kupiec={kupiec['failures']}/{kupiec['total']}, "
                f"p={kupiec['p_value']:.4g}, 用时={elapsed:.2f}s"
            )
    finally:
        spark.stop()

    # 稳定输出顺序。
    ordered_summary = {
        name: summary[name] for name in SCHEME_ORDER if name in summary
    }
    missing_schemes = [name for name in SCHEME_ORDER if name not in ordered_summary]
    if missing_schemes:
        raise RuntimeError(f"结果缺少方案：{missing_schemes}")

    for entry in ordered_summary.values():
        entry["is_mock"] = is_mock
        entry["num_assets"] = len(symbols)

    # ---- 6. 输出 JSON ----
    print("\n[5] 写出汇总 JSON 与图表...")
    config.MODEL_IMPROVEMENT_SUMMARY_PATH.write_text(
        json.dumps(ordered_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"  [OK] {config.MODEL_IMPROVEMENT_SUMMARY_PATH.relative_to(config.PROJECT_ROOT)}"
    )

    # ---- 7. 绘图与模块说明 ----
    plot_model_improvement_comparison(ordered_summary, samples_by_scheme, is_mock)
    print(f"  [OK] {MODEL_IMPROVEMENT_FIGURE_PATH.relative_to(config.PROJECT_ROOT)}")
    plot_weighting_sensitivity(ordered_summary, is_mock)
    print(f"  [OK] {WEIGHTING_SENSITIVITY_FIGURE_PATH.relative_to(config.PROJECT_ROOT)}")

    write_note(ordered_summary, is_mock)
    print(f"  [OK] {MODEL_IMPROVEMENT_NOTE_PATH.relative_to(config.PROJECT_ROOT)}")

    print("\n" + "=" * 72)
    print("模块 05 完成")
    print("=" * 72)
    print(f"  基准正态: VaR={ordered_summary['baseline_normal']['var_5pct']:.4f}, "
          f"CVaR={ordered_summary['baseline_normal']['cvar_5pct']:.4f}")
    print(f"  t(df=5)等权: VaR={ordered_summary['student_t_df5']['var_5pct']:.4f}, "
          f"CVaR={ordered_summary['student_t_df5']['cvar_5pct']:.4f}")
    print(f"  逆波动率: VaR={ordered_summary['weighted_portfolio']['var_5pct']:.4f}, "
          f"CVaR={ordered_summary['weighted_portfolio']['cvar_5pct']:.4f}")


if __name__ == "__main__":
    main()
