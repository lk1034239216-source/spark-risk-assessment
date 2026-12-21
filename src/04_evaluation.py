"""
模块 04：基准模型可视化、Bootstrap 置信区间与 Kupiec POF 回测（负责人：成员 4）。

输入：
    - src.config 全局常量与路径
    - artifacts/trials/trials.parquet            （成员 3 输出，接口 E）
    - data/processed/stocks_returns.parquet      （成员 1 输出，接口 A）
    - outputs/tables/var_cvar_summary.json       （成员 3 输出，接口 E；缺失时自动从 trials 回退计算）

输出：
    - outputs/figures/portfolio_return_kde.png      (基准组合回报 KDE + VaR/CVaR 标注，300 DPI)
    - outputs/figures/bootstrap_ci_distribution.png (100 次 Bootstrap 自举 VaR/CVaR 分布与 95% 置信区间图，300 DPI)
    - outputs/tables/eval_backtest_summary.json
    - outputs/notes/04_evaluation_note.md

运行方式（仓库根目录）：
    python -m src.04_evaluation
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import gaussian_kde
from pyspark.sql import DataFrame, SparkSession

from src import config

# ----------------------------------------------------------------------------
# 全局绘图配置：无衬线中文字体（SimHei），负号正常显示
# ----------------------------------------------------------------------------
def _setup_chinese_font() -> None:
    candidates = (
        glob.glob(str(Path.home() / ".local/share/fonts/simhei.ttf"))
        + glob.glob("/usr/share/fonts/**/simhei.ttf", recursive=True)
        + glob.glob(str(Path.home() / ".fonts/simhei.ttf"))
    )
    if candidates:
        fm.fontManager.addfont(candidates[0])
        plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        print("[WARN] 未找到 simhei.ttf，中文标注可能乱码，图表将回退英文字体。")
    plt.rcParams["axes.unicode_minus"] = False


# ----------------------------------------------------------------------------
# 风险测度统计量（供 Spark Bootstrap 重复调用）
# ----------------------------------------------------------------------------
def five_percent_var(df: DataFrame) -> float:
    """5% VaR：trial_return 列的 5% 分位数（approxQuantile，精确模式）。"""
    return float(df.approxQuantile("trial_return", [config.ALPHA], 0.0)[0])


def five_percent_cvar(df: DataFrame) -> float:
    """5% CVaR：最差 5% 试验回报的平均值（与原书 fivePercentCVaR 一致）。"""
    n = df.count()
    k = max(int(n / 20), 1)  # 5% = 1/20
    row = (
        df.orderBy("trial_return")
        .limit(k)
        .agg({"trial_return": "avg"})
        .collect()[0]
    )
    return float(row["avg(trial_return)"])


def bootstrapped_confidence_interval(
    trials: DataFrame,
    compute_statistic,
    num_resamples: int = 100,
    probability: float = 0.05,
) -> tuple[tuple[float, float], list[float]]:
    """
    Spark 有放回抽样 Bootstrap 置信区间（与原书 §9.9 逻辑一致）：
    每次 trials.sample(withReplacement=True, fraction=1.0) 重抽样后计算统计量，
    重复 num_resamples 次，取排序后第 probability/2 与 1-probability/2 分位为置信区间。
    为可复现，每次重抽样使用 BASE_SEED + i 作为种子。
    """
    resampled_stats: list[float] = []
    for i in range(num_resamples):
        resample = trials.sample(
            withReplacement=True, fraction=1.0, seed=config.BASE_SEED + i
        )
        resampled_stats.append(compute_statistic(resample))
    resampled_stats.sort()
    lower_index = int(num_resamples * probability / 2 - 1)
    upper_index = math.ceil(num_resamples * (1 - probability / 2))
    lower_index = max(0, min(lower_index, num_resamples - 1))
    upper_index = max(0, min(upper_index - 1, num_resamples - 1))
    return (resampled_stats[lower_index], resampled_stats[upper_index]), resampled_stats


# ----------------------------------------------------------------------------
# KDE 密度估计（Silverman 经验带宽，与原书 §9.7 一致：1.06 * std * n^-0.2）
# ----------------------------------------------------------------------------
def kde_curve(samples: np.ndarray, n_grid: int = 200) -> tuple[np.ndarray, np.ndarray]:
    n = samples.size
    std = float(np.std(samples, ddof=1))
    bandwidth = 1.06 * std * n ** (-0.2)
    # 样本量过大时子采样以控制计算量（不影响分布形态，带宽仍用全样本统计量）
    fit_samples = samples
    if n > 50_000:
        rng = np.random.default_rng(config.BASE_SEED)
        fit_samples = rng.choice(samples, size=50_000, replace=False)
    kd = gaussian_kde(fit_samples)
    kd.set_bandwidth(bandwidth)
    lo, hi = float(samples.min()), float(samples.max())
    domain = np.linspace(lo, hi, n_grid)
    return domain, kd(domain)


# ----------------------------------------------------------------------------
# Kupiec POF 回测（原书 §9.10）
# ----------------------------------------------------------------------------
def kupiec_pof_test(portfolio_returns: np.ndarray, var_threshold: float) -> dict:
    """
    历史等权组合日收益对 VaR 阈值的 Kupiec 比例失败（POF）检验。
    失败定义：组合收益 < VaR（即损失超过 VaR 阈值）。
    统计量：LR = -2 * [ (T-x)ln(1-p) + x ln p ] - [ (T-x)ln(1-x/T) + x ln(x/T) ]
    p 值：自由度 1 的卡方分布右尾概率。
    """
    total = int(portfolio_returns.size)
    failures = int(np.sum(portfolio_returns < var_threshold))
    p = config.ALPHA
    x = failures

    log_numer = (total - x) * math.log1p(-p)
    log_denom = (total - x) * math.log1p(-x / total)
    if x > 0:
        log_numer += x * math.log(p)
        log_denom += x * math.log(x / total)
    test_statistic = -2.0 * (log_numer - log_denom)
    p_value = float(sp_stats.chi2.sf(test_statistic, df=1))
    return {
        "failures": failures,
        "total": total,
        "statistic": float(test_statistic),
        "p_value": p_value,
    }


# ----------------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------------
def plot_portfolio_kde(
    trials_np: np.ndarray, var: float, cvar: float, out_path: Path
) -> None:
    domain, density = kde_curve(trials_np)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(domain, density, color="#1f77b4", lw=2, label="KDE density")
    ax.fill_between(domain, density, alpha=0.15, color="#1f77b4")
    ax.axvline(var, color="#d62728", ls="--", lw=1.8,
               label=f"5% VaR = {var:.4f}")
    ax.axvline(cvar, color="#9467bd", ls="--", lw=1.8,
               label=f"5% CVaR = {cvar:.4f}")
    ax.set_title("Baseline Monte Carlo Portfolio Two-Week Return Distribution")
    ax.set_xlabel("Two-Week Return")
    ax.set_ylabel("Density")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_bootstrap_ci(
    var_est: float, var_ci: tuple[float, float], var_boot: list[float],
    cvar_est: float, cvar_ci: tuple[float, float], cvar_boot: list[float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        (axes[0], var_boot, var_est, var_ci, "5% VaR"),
        (axes[1], cvar_boot, cvar_est, cvar_ci, "5% CVaR"),
    ]
    for ax, boot_list, est, ci, label in panels:
        arr = np.asarray(boot_list)
        ax.hist(arr, bins=20, color="#2ca02c", alpha=0.75,
                label="100 bootstrap estimates")
        ax.axvline(est, color="#d62728", lw=2, label=f"point est. = {est:.4f}")
        ax.axvline(ci[0], color="#ff7f0e", ls="--", lw=1.6,
                   label=f"95% CI = [{ci[0]:.4f}, {ci[1]:.4f}]")
        ax.axvline(ci[1], color="#ff7f0e", ls="--", lw=1.6)
        ax.set_title(f"Bootstrap Distribution — {label}")
        ax.set_xlabel("Statistic value")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
    fig.suptitle("Bootstrap 95% Confidence Intervals (100 resamples, Spark sample)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 模块说明文件
# ----------------------------------------------------------------------------
def write_note(summary: dict, out_path: Path) -> None:
    var_ci = summary["var_ci_95"]
    cvar_ci = summary["cvar_ci_95"]
    note = f"""# 模块 04 说明：评估、Bootstrap 置信区间与 Kupiec 回测

**输入**：成员 3 的 `{config.TRIALS_PATH.name}`（{summary['num_trials']} 次模拟试验）与成员 1 的历史股票收益率宽表；VaR/CVaR 点估计取自 `var_cvar_summary.json`（缺失时由试验样本回退计算）。

**基准分布可视化**：对模拟组合两周回报做核密度估计（Silverman 经验带宽 1.06·std·n^-0.2），并以虚线标注 5% VaR（{summary['var_5pct']:.4f}）与 5% CVaR（{summary['cvar_5pct']:.4f}），见 `portfolio_return_kde.png`。

**Bootstrap 置信区间**：用 Spark `sample(withReplacement=True, fraction=1.0)` 有放回重抽样 100 次（种子 BASE_SEED+i 保证可复现），分别重算 VaR 与 CVaR，取排序后 2.5%/97.5% 分位为 95% 置信区间：VaR CI [{var_ci[0]:.4f}, {var_ci[1]:.4f}]，CVaR CI [{cvar_ci[0]:.4f}, {cvar_ci[1]:.4f}]。置信区间反映分位数估计的抽样不确定性，宽度随模拟次数增加而收窄（误差约按 1/√n 收敛）。

**Kupiec POF 回测**：在真实历史数据上取等权组合日收益，统计损失超过 VaR 的失败次数 x={summary['kupiec_failures']}/{summary['kupiec_total']}，似然比统计量 {summary['kupiec_stat']:.4f}，自由度 1 的卡方 p 值 {summary['kupiec_p_value']:.4g}。

**结论与局限**：{summary['conclusion']}
"""
    out_path.write_text(note, encoding="utf-8")


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    config.ensure_project_dirs()
    _setup_chinese_font()

    # ---- 读取输入 ----------------------------------------------------------
    if not config.TRIALS_PATH.exists():
        raise FileNotFoundError(
            f"缺少模拟试验样本 {config.TRIALS_PATH}，请先运行成员 3 模块或生成 Mock 数据。"
        )
    if not config.STOCKS_RETURNS_PATH.exists():
        raise FileNotFoundError(
            f"缺少历史收益率宽表 {config.STOCKS_RETURNS_PATH}，请先运行成员 1 模块或生成 Mock 数据。"
        )

    trials_pandas = pd.read_parquet(config.TRIALS_PATH)
    trials_np = trials_pandas["trial_return"].to_numpy(dtype=np.float64)
    stocks_df = pd.read_parquet(config.STOCKS_RETURNS_PATH)

    # VaR/CVaR 点估计：优先读成员 3 的汇总 JSON，缺失时从试验样本回退计算
    if config.VAR_CVAR_SUMMARY_PATH.exists():
        summary_json = json.loads(
            config.VAR_CVAR_SUMMARY_PATH.read_text(encoding="utf-8")
        )
        var_point = float(summary_json["var_5pct"])
        cvar_point = float(summary_json["cvar_5pct"])
        print(f"[INFO] 已加载成员 3 汇总：VaR={var_point:.4f}, CVaR={cvar_point:.4f}")
    else:
        print("[WARN] 未找到 var_cvar_summary.json（成员 3 尚未合并产出），"
              "改由 trials 样本回退计算点估计。")
        s = pd.Series(trials_np)
        var_point = float(s.quantile(config.ALPHA))
        k = max(len(trials_np) // 20, 1)
        cvar_point = float(s.nsmallest(k).mean())

    # ---- 历史等权组合收益（Kupiec 回测用） --------------------------------
    portfolio_returns = stocks_df.drop(columns=["date"]).mean(axis=1).to_numpy(
        dtype=np.float64
    )

    # ---- Spark 会话 ---------------------------------------------------------
    spark = (
        SparkSession.builder.master("local[*]")
        .appName("member04-evaluation")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        trials_df = spark.createDataFrame(trials_pandas)

        # ---- 1) 基准 KDE 分布图 -------------------------------------------
        plot_portfolio_kde(
            trials_np, var_point, cvar_point,
            config.FIGURES_DIR / "portfolio_return_kde.png",
        )
        print("[OK] outputs/figures/portfolio_return_kde.png")

        # ---- 2) Bootstrap 95% 置信区间（VaR 与 CVaR 各 100 次） -----------
        var_ci, var_boot = bootstrapped_confidence_interval(
            trials_df, five_percent_var, num_resamples=100,
            probability=config.ALPHA,
        )
        cvar_ci, cvar_boot = bootstrapped_confidence_interval(
            trials_df, five_percent_cvar, num_resamples=100,
            probability=config.ALPHA,
        )
        print(f"[OK] VaR  95% CI: [{var_ci[0]:.4f}, {var_ci[1]:.4f}]")
        print(f"[OK] CVaR 95% CI: [{cvar_ci[0]:.4f}, {cvar_ci[1]:.4f}]")

        plot_bootstrap_ci(
            var_point, var_ci, var_boot,
            cvar_point, cvar_ci, cvar_boot,
            config.FIGURES_DIR / "bootstrap_ci_distribution.png",
        )
        print("[OK] outputs/figures/bootstrap_ci_distribution.png")

        # ---- 3) Kupiec POF 回测 -------------------------------------------
        kupiec = kupiec_pof_test(portfolio_returns, var_point)
        print(
            f"[OK] Kupiec: x={kupiec['failures']}/{kupiec['total']}, "
            f"stat={kupiec['statistic']:.4f}, p={kupiec['p_value']:.4g}"
        )

        # ---- 4) 汇总 JSON ---------------------------------------------------
        var_contains = var_ci[0] <= var_point <= var_ci[1]
        cvar_contains = cvar_ci[0] <= cvar_point <= cvar_ci[1]
        if kupiec["p_value"] < 0.05:
            conclusion = (
                f"Kupiec 检验 p 值 {kupiec['p_value']:.4g} < 0.05，拒绝原假设：基准模型"
                "（多元正态假设）对尾部风险的估计存在显著偏差，历史失败频率与 5% 名义水平不一致，"
                "提示正态假设低估/高估了极端损失概率，需引入厚尾分布或改进加权方案（见模块 05）。"
            )
        else:
            conclusion = (
                f"Kupiec 检验 p 值 {kupiec['p_value']:.4g} ≥ 0.05，未拒绝原假设：在本回测窗口内"
                "历史失败频率与 5% 名义水平无显著差异，基准模型通过了比例失败检验；"
                "但正态假设的尾部失真风险仍需结合分布图进一步诊断。"
            )

        result = {
            "var_ci_95": [round(var_ci[0], 4), round(var_ci[1], 4)],
            "cvar_ci_95": [round(cvar_ci[0], 4), round(cvar_ci[1], 4)],
            "kupiec_failures": kupiec["failures"],
            "kupiec_total": kupiec["total"],
            "kupiec_stat": round(kupiec["statistic"], 4),
            "kupiec_p_value": round(kupiec["p_value"], 6),
            # 附加追溯字段（便于报告核对，不影响接口字段）
            "var_5pct": round(var_point, 4),
            "cvar_5pct": round(cvar_point, 4),
            "num_trials": int(trials_np.size),
            "var_ci_contains_point_estimate": bool(var_contains),
            "cvar_ci_contains_point_estimate": bool(cvar_contains),
            "conclusion": conclusion,
        }
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        config.EVAL_BACKTEST_SUMMARY_PATH.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[OK] {config.EVAL_BACKTEST_SUMMARY_PATH}")

        # ---- 5) 模块说明 ----------------------------------------------------
        write_note(result, config.NOTES_DIR / "04_evaluation_note.md")
        print(f"[OK] {config.NOTES_DIR / '04_evaluation_note.md'}")

        # ---- 验收自检 ---------------------------------------------------------
        print("\n===== 验收自检 =====")
        print(f"VaR CI 包含点估计: {var_contains}")
        print(f"CVaR CI 包含点估计: {cvar_contains}")
        assert var_contains, "VaR 置信区间未包含点估计！"
        assert cvar_contains, "CVaR 置信区间未包含点估计！"
        print("全部通过 ✅")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()