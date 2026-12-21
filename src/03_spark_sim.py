"""
模块 03：PySpark 分布式蒙特卡罗模拟与 VaR / CVaR 计算（负责人：成员 3）。

输入：
    - src.config 全局常量与路径
    - artifacts/models/factor_weights.npy
    - artifacts/models/factor_means.npy
    - artifacts/models/factor_cov.npy

输出（接口 E）：
    - artifacts/trials/trials.parquet        (单列 trial_return, float64, 行数 == NUM_TRIALS)
    - outputs/tables/var_cvar_summary.json
    - outputs/notes/03_spark_sim_note.md

运行方式：
    python -m src.03_spark_sim
    python -m src.03_spark_sim --trials 100000 --parallelism 100
    （或通过 spark-submit src/03_spark_sim.py 运行）

实现要点：
    1. 按 PARALLELISM 把总试验次数切成互不重叠的份额，第 p 份使用 BASE_SEED + p
       派生确定性种子，保证同一 BASE_SEED 下多次运行结果完全可复现。
    2. 权重矩阵、因素均值与协方差矩阵通过 Broadcast 变量下发，避免每个 Task 重复序列化。
    3. mapPartitions 内用 numpy.random.default_rng(seed).multivariate_normal 一次性抽取
       整个分区的因素回报，再用 NumPy 矩阵乘法向量化算出全部股票回报与组合均值，
       避免 Python 层逐试验循环。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


def featurize(factor_returns: np.ndarray) -> np.ndarray:
    """把 k 维市场因素回报扩展为 3k+1 维非线性特征矩阵。

    列顺序（与接口 C 严格一致）：
        第 0 列        常数 1（对应截距）
        第 1..k 列     sign(x) * x^2
        第 k+1..2k 列  sign(x) * sqrt(|x|)
        第 2k+1..3k 列 原始回报 x

    参数:
        factor_returns: shape (m, k) 的因素回报，m 为样本数。

    返回:
        shape (m, 3k+1) 的特征矩阵，dtype float64。
    """
    x = np.asarray(factor_returns, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    squared = np.sign(x) * np.square(x)
    rooted = np.sign(x) * np.sqrt(np.abs(x))
    ones = np.ones((x.shape[0], 1), dtype=np.float64)
    return np.hstack([ones, squared, rooted, x])


def load_model_params() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载成员 2 产出的接口 C / D 模型参数，并做维度与数值合法性校验。"""
    paths = {
        "factor_weights": config.FACTOR_WEIGHTS_PATH,
        "factor_means": config.FACTOR_MEANS_PATH,
        "factor_cov": config.FACTOR_COV_PATH,
    }
    missing = [name for name, path in paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "缺少模型参数文件：" + ", ".join(str(paths[name]) for name in missing)
            + "\n请先运行 python -m scripts.generate_mock_data 生成 Mock 参数，"
              "或等待成员 2 产出真实 factor_weights.npy。"
        )

    weights = np.load(paths["factor_weights"], allow_pickle=False)
    means = np.load(paths["factor_means"], allow_pickle=False)
    cov = np.load(paths["factor_cov"], allow_pickle=False)

    if weights.ndim != 2:
        raise ValueError(f"factor_weights 必须是二维矩阵，实际形状 {weights.shape}")
    if means.ndim != 1:
        raise ValueError(f"factor_means 必须是一维向量，实际形状 {means.shape}")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"factor_cov 必须是方阵，实际形状 {cov.shape}")

    num_factors = means.shape[0]
    expected_cols = 3 * num_factors + 1
    if weights.shape[1] != expected_cols:
        raise ValueError(
            f"factor_weights 列数应为 3k+1={expected_cols}（k={num_factors}），实际 {weights.shape[1]}"
        )
    if cov.shape != (num_factors, num_factors):
        raise ValueError(f"factor_cov 形状应为 ({num_factors}, {num_factors})，实际 {cov.shape}")
    for name, array in (("factor_weights", weights), ("factor_means", means), ("factor_cov", cov)):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} 含 NaN 或 Inf，无法用于蒙特卡罗模拟")

    return (
        np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(means, dtype=np.float64),
        np.ascontiguousarray(cov, dtype=np.float64),
    )


def plan_partitions(num_trials: int, parallelism: int, base_seed: int) -> List[Tuple[int, int, int]]:
    """把总试验次数均摊到各分区，并派生出互不相同的确定性种子。

    返回:
        [(分区序号, 该分区试验数, 该分区种子), ...]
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


SUMMARY_KEYS = (
    "num_trials",
    "parallelism",
    "base_seed",
    "alpha",
    "var_5pct",
    "cvar_5pct",
    "runtime_sec",
)


def validate_summary(summary: Dict[str, Any]) -> None:
    """校验接口 E 的七键 summary 字段完整、类型与数值合法（拒绝 NaN/Inf 落盘）。"""
    missing = [key for key in SUMMARY_KEYS if key not in summary]
    if missing:
        raise ValueError(f"summary 缺少字段：{missing}")
    if not isinstance(summary["num_trials"], int) or summary["num_trials"] <= 0:
        raise ValueError("num_trials 必须为正整数")
    if not isinstance(summary["parallelism"], int) or summary["parallelism"] <= 0:
        raise ValueError("parallelism 必须为正整数")
    if not isinstance(summary["base_seed"], int):
        raise ValueError("base_seed 必须为整数")
    if not 0.0 < float(summary["alpha"]) < 1.0:
        raise ValueError("alpha 必须位于 (0, 1)")
    for key in ("var_5pct", "cvar_5pct", "runtime_sec"):
        value = float(summary[key])
        if not np.isfinite(value):
            raise ValueError(f"{key} 必须为有限数值，实际为 {summary[key]!r}")
    if float(summary["runtime_sec"]) < 0.0:
        raise ValueError("runtime_sec 不能为负")


def run_monte_carlo_simulation(
    factor_weights: np.ndarray,
    factor_means: np.ndarray,
    factor_cov: np.ndarray,
    num_trials: int = config.NUM_TRIALS,
    parallelism: int = config.PARALLELISM,
    base_seed: int = config.BASE_SEED,
    alpha: float = config.ALPHA,
    spark: Optional[Any] = None,
    save_trials: bool = True,
    master: Optional[str] = None,
) -> Dict[str, Any]:
    """可复用的 PySpark 分布式蒙特卡罗模拟核心函数（供本模块主流程与成员 6 压测调用）。

    参数:
        factor_weights: shape (N, 3k+1) 的回归系数矩阵。
        factor_means: shape (k,) 的市场因素均值向量。
        factor_cov: shape (k, k) 的市场因素协方差矩阵。
        num_trials: 蒙特卡罗总试验次数。
        parallelism: Spark 分区数。
        base_seed: 基准随机种子（各分区需派生互异确定性种子）。
        alpha: 风险分位数阈值（默认 0.05）。
        spark: 可选的已有 SparkSession；若为 None 则在函数内创建并管理。
        save_trials: 是否将 trials 写入 config.TRIALS_PATH（成员 6 压测时通常设为 False）。
        master: 自建 SparkSession 时使用的 master URL；为 None 时依次读取环境变量
            SPARK_MASTER_URL，最后回退 local[*]。通过 spark-submit 提交且外部已指定
            master 时，应传入已有 spark 或设置该参数，避免被 local[*] 覆盖。

    返回:
        包含 num_trials, parallelism, base_seed, alpha, var_5pct, cvar_5pct, runtime_sec 的字典。
        runtime_sec 为模拟与指标计算耗时，不含 Parquet 落盘。
    """
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as sf
    from pyspark.sql.types import DoubleType, StructField, StructType

    weights = np.ascontiguousarray(np.asarray(factor_weights, dtype=np.float64))
    means = np.ascontiguousarray(np.asarray(factor_means, dtype=np.float64).ravel())
    cov = np.ascontiguousarray(np.asarray(factor_cov, dtype=np.float64))

    num_factors = means.shape[0]
    if weights.ndim != 2 or weights.shape[1] != 3 * num_factors + 1:
        raise ValueError(
            f"factor_weights 形状与因素维度不匹配：{weights.shape} vs k={num_factors}"
        )
    if cov.shape != (num_factors, num_factors):
        raise ValueError(f"factor_cov 形状应为 ({num_factors}, {num_factors})，实际 {cov.shape}")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha 必须在 (0, 1) 区间内，实际 {alpha}")

    owns_session = spark is None
    if owns_session:
        master_url = master or os.environ.get("SPARK_MASTER_URL") or "local[*]"
        spark = (
            SparkSession.builder.appName("RiskAssessmentMonteCarlo")
            .master(master_url)
            .config("spark.ui.showConsoleProgress", "false")
            .config("spark.sql.shuffle.partitions", str(max(1, int(parallelism))))
            .getOrCreate()
        )
    spark.sparkContext.setLogLevel("ERROR")

    plan = plan_partitions(num_trials, parallelism, base_seed)

    try:
        started = time.perf_counter()

        weights_bc = spark.sparkContext.broadcast(weights)
        means_bc = spark.sparkContext.broadcast(means)
        cov_bc = spark.sparkContext.broadcast(cov)

        def _simulate(iterator):
            local_weights = weights_bc.value
            local_means = means_bc.value
            local_cov = cov_bc.value
            for _partition_id, share, seed in iterator:
                rng = np.random.default_rng(seed)
                factor_draws = rng.multivariate_normal(local_means, local_cov, size=share)
                features = featurize(factor_draws)
                instrument_returns = features @ local_weights.T
                portfolio_returns = instrument_returns.mean(axis=1)
                for value in portfolio_returns.tolist():
                    yield (float(value),)

        schema = StructType([StructField("trial_return", DoubleType(), False)])
        rdd = spark.sparkContext.parallelize(plan, numSlices=len(plan)).mapPartitions(_simulate)
        trials = spark.createDataFrame(rdd, schema=schema).cache()

        total_rows = trials.count()
        if total_rows != int(num_trials):
            raise RuntimeError(f"trials 行数异常：预期 {num_trials}，实际 {total_rows}")

        var_value = float(
            trials.approxQuantile("trial_return", [float(alpha)], 0.0)[0]
        )
        cvar_row = (
            trials.filter(sf.col("trial_return") <= sf.lit(var_value))
            .agg(sf.avg("trial_return").alias("cvar"))
            .first()
        )
        if cvar_row is None or cvar_row["cvar"] is None:
            raise RuntimeError("CVaR 计算失败：最差分位区间内没有可用样本")
        cvar_value = float(cvar_row["cvar"])

        runtime_sec = time.perf_counter() - started
    finally:
        for handle in ("weights_bc", "means_bc", "cov_bc"):
            variable = locals().get(handle)
            if variable is not None:
                variable.unpersist()

    sink = None
    try:
        if save_trials:
            config.ensure_project_dirs()
            sink = write_trials_parquet(trials, config.TRIALS_PATH)
            print(f"[OK] trials 落盘方式：{sink}", flush=True)
        trials.unpersist()
    finally:
        if owns_session:
            spark.stop()

    summary = {
        "num_trials": int(num_trials),
        "parallelism": int(parallelism),
        "base_seed": int(base_seed),
        "alpha": float(alpha),
        "var_5pct": round(var_value, 4),
        "cvar_5pct": round(cvar_value, 4),
        "runtime_sec": round(float(runtime_sec), 2),
    }
    validate_summary(summary)
    return summary


def write_trials_parquet(trials: Any, output_path: Path) -> str:
    """把单列 trials 结果落盘为 parquet，返回实际使用的写出方式。

    优先使用 Spark 分布式写出（集群/完整 Hadoop 环境）。在 Windows 本地缺少
    hadoop.dll/winutils 时，FileOutputCommitter 提交阶段会抛
    UnsatisfiedLinkError(NativeIO$Windows.access0)；此时计算已完成，回退为
    collect 单列浮点数到 Driver，再用 pyarrow/pandas 写为 schema 完全一致的
    单列 parquet，保证接口 E 可交付、成员 4 无感知。
    """
    output_path = Path(output_path)
    try:
        trials.write.mode("overwrite").parquet(str(output_path))
        return "spark"
    except Exception as exc:  # noqa: BLE001 - 本地 Hadoop 原生库缺失等提交期错误
        print(
            f"[WARN] Spark 分布式写 parquet 失败（{type(exc).__name__}: {str(exc)[:200]}）；"
            "回退为 collect + pyarrow 本地落盘。",
            flush=True,
        )
        values = trials.rdd.map(lambda row: float(row[0])).collect()

        if output_path.exists() or output_path.is_symlink():
            if output_path.is_dir() and not output_path.is_symlink():
                shutil.rmtree(output_path)
            else:
                output_path.unlink()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        import pandas as pd

        pd.DataFrame({"trial_return": np.asarray(values, dtype=np.float64)}).to_parquet(
            output_path, index=False
        )
        return "collect-pyarrow"


def plot_return_distribution(
    trial_returns: np.ndarray,
    output_path: Path,
    var_value: float,
    cvar_value: float,
    subtitle: str = "",
) -> Path:
    """绘制蒙特卡罗组合回报分布直方图并以 300 DPI 落盘（任务书第五章素材）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(trial_returns, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("没有可用于绘图的有效回报样本")

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = list(config.SANS_SERIF_FONTS)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(
        values,
        bins=80,
        density=True,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.4,
        alpha=0.85,
    )
    ax.axvline(
        float(var_value),
        color="#D62728",
        linestyle="--",
        linewidth=1.8,
        label=f"5% VaR = {float(var_value):.4f}",
    )
    ax.axvline(
        float(cvar_value),
        color="#FF7F0E",
        linestyle="--",
        linewidth=1.8,
        label=f"5% CVaR = {float(cvar_value):.4f}",
    )
    ax.set_xlabel("组合两周收益率")
    ax.set_ylabel("概率密度")
    title = "蒙特卡罗模拟组合回报分布"
    if subtitle:
        title += "\n" + subtitle
    ax.set_title(title, fontsize=13)
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=config.FIGURE_DPI)
    plt.close(fig)
    return output_path


def main(argv: Optional[List[str]] = None) -> None:
    """PySpark 分布式蒙特卡罗模拟主流程入口。"""
    parser = argparse.ArgumentParser(description="PySpark 分布式蒙特卡罗模拟与 VaR / CVaR 计算")
    parser.add_argument("--trials", type=int, default=config.NUM_TRIALS, help="总试验次数")
    parser.add_argument("--parallelism", type=int, default=config.PARALLELISM, help="Spark 分区数")
    parser.add_argument("--no-save", action="store_true", help="只做模拟，不写 trials.parquet（压测用）")
    parser.add_argument("--no-plot", action="store_true", help="不生成回报分布直方图")
    parser.add_argument(
        "--master",
        default=None,
        help="自建 SparkSession 的 master URL；默认取 SPARK_MASTER_URL，再回退 local[*]",
    )
    args = parser.parse_args(argv)

    config.ensure_project_dirs()

    weights, means, cov = load_model_params()
    print(f"[INFO] 投资组合标的数 N = {weights.shape[0]}，市场因素数 k = {means.shape[0]}")
    print(f"[INFO] 试验次数 = {args.trials}，分区数 = {args.parallelism}，基准种子 = {config.BASE_SEED}")

    summary = run_monte_carlo_simulation(
        weights,
        means,
        cov,
        num_trials=args.trials,
        parallelism=args.parallelism,
        save_trials=not args.no_save,
        master=args.master,
    )
    validate_summary(summary)

    config.VAR_CVAR_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    figure_path = None
    if not args.no_save and not args.no_plot:
        import pandas as pd

        trial_returns = pd.read_parquet(config.TRIALS_PATH)["trial_return"].to_numpy(dtype=np.float64)
        figure_path = plot_return_distribution(
            trial_returns,
            config.FIGURES_DIR / "monte_carlo_return_hist.png",
            var_value=summary["var_5pct"],
            cvar_value=summary["cvar_5pct"],
            subtitle=(
                f"N={weights.shape[0]} 只标的 · {summary['num_trials']:,} 次试验 · "
                f"α={summary['alpha']} · 基准种子 {summary['base_seed']}"
            ),
        )

    print(f"[OK] 5% VaR  = {summary['var_5pct']}")
    print(f"[OK] 5% CVaR = {summary['cvar_5pct']}")
    print(f"[OK] 耗时    = {summary['runtime_sec']} s")
    if not args.no_save:
        print(f"[OK] 已写入 {config.TRIALS_PATH}")
    if figure_path is not None:
        print(f"[OK] 已写入 {figure_path}")
    print(f"[OK] 已写入 {config.VAR_CVAR_SUMMARY_PATH}")

    if summary["cvar_5pct"] <= summary["var_5pct"] < 0:
        print("[CHECK] 通过：CVaR <= VaR < 0")
    else:
        print(
            "[WARN] 未满足 CVaR <= VaR < 0："
            f"VaR={summary['var_5pct']}, CVaR={summary['cvar_5pct']}。"
            "当前模型参数若来自 generate_mock_data 的随机系数与正均值，组合回报会整体平移为正；"
            "需以成员 2 对真实行情拟合的 factor_weights/means/cov 重跑后再核验。"
        )


if __name__ == "__main__":
    main()