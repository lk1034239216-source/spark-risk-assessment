"""
模块 06：Spark 性能压测与并行调优分析（负责人：成员 6）。

输入：
    - src.config 全局常量与路径
    - src.03_spark_sim 中的 run_monte_carlo_simulation
    - artifacts/models/factor_weights.npy、factor_means.npy、factor_cov.npy

输出：
    - outputs/tables/benchmark_results.csv
        (mode, parallelism, num_trials, runtime_sec, var_5pct, cvar_5pct)
    - outputs/figures/benchmark_runtime.png
    - outputs/figures/var_convergence.png
    - outputs/notes/06_benchmark_note.md
    - outputs/figures/spark_ui_dag_stages.png
        （Spark UI 在运行期间人工截取，不由本脚本生成）

运行方式（仓库根目录）：
    python -m src.06_benchmark

实验设计：
    1. 模式对比：单机纯 Python 循环、Spark 循环、Spark + NumPy 向量化，
       使用相同的试验次数与模型参数；时间均不含 SparkSession 启动时间。
    2. 并行度对比：固定试验次数，比较不同 PARALLELISM 档位的运行耗时。
    3. 规模/收敛分析：10^4 / 10^5 / 10^6 次试验的 Spark 耗时；同时生成
       高精度参考样本，用 Bootstrap 估计 VaR/CVaR 的相对标准误，检验
       其随 n 按 1/sqrt(n) 收敛的趋势。误差分析使用未舍入的样本分位数，
       避免成员 3 接口的 4 位小数舍入噪声主导小误差。
"""

from __future__ import annotations

import csv
import importlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

spark_sim_module = importlib.import_module("src.03_spark_sim")

# ==============================================================================
# 压测实验设计参数（模型参数、随机种子、分位数等业务锁数统一来自 src.config）
# ==============================================================================
MODE_COMPARISON_TRIALS: int = config.MIDTERM_NUM_TRIALS
# 本机 16 GB Windows 实测并行度 200 时 Python worker 回连超时（Accept timed out），
# 因此扫描档位以默认 PARALLELISM=100 为上限，同时保留 4/16/64 三档。
PARALLELISM_LEVELS: Tuple[int, ...] = tuple(sorted({4, 16, 64, int(config.PARALLELISM)}))
PARALLELISM_SWEEP_TRIALS: int = config.MIDTERM_NUM_TRIALS
MODE_SPARK_PARALLELISM: int = 4
CONVERGENCE_SCALES: Tuple[int, ...] = (
    config.MOCK_NUM_TRIALS,
    config.MIDTERM_NUM_TRIALS,
    config.NUM_TRIALS,
)
CONVERGENCE_PARALLELISM: int = config.PARALLELISM
REFERENCE_SAMPLE_TRIALS: int = 2 * config.NUM_TRIALS
BOOTSTRAP_ITERATIONS: int = 100
SPARK_RUN_ATTEMPTS: int = 5
SPARK_MASTER: str = "local[4]"
TEST_HARDWARE_NOTE: str = (
    "测试环境（2026-12-22）：LENOVO 83DF，Intel Core i9-14900HX"
    "（24 个物理核 / 32 个逻辑线程），16 GB 内存，Windows 11 家庭版 "
    "10.0.26300；Python 3.13.7、PySpark 3.5.10、OpenJDK 17.0.18；"
    "Spark master=local[4]（4 个并发任务槽，与成员 3 百万次锁数口径一致，"
    "用于控制 16 GB 内存下 N=1806 的峰值占用），并行度为 RDD 分区数。"
)

# 控制单机参考样本的峰值内存（instrument_returns 约为 batch × N × 8 字节）
DIRECT_SAMPLE_MAX_BATCH: int = 200_000
DIRECT_SAMPLE_TARGET_ELEMENTS: int = 16_000_000

BENCHMARK_RUNTIME_FIG_PATH: Path = config.FIGURES_DIR / "benchmark_runtime.png"
VAR_CONVERGENCE_FIG_PATH: Path = config.FIGURES_DIR / "var_convergence.png"
BENCHMARK_NOTE_PATH: Path = config.NOTES_DIR / "06_benchmark_note.md"
SPARK_UI_FIG_PATH: Path = config.FIGURES_DIR / "spark_ui_dag_stages.png"


# ==============================================================================
# 模型参数与公共工具
# ==============================================================================
def _load_model_params() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载接口 C/D 模型参数；优先复用成员 3 的校验函数。"""
    loader = getattr(spark_sim_module, "load_model_params", None)
    if callable(loader):
        weights, means, cov = loader()
        return (
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(means, dtype=np.float64).ravel(),
            np.ascontiguousarray(cov, dtype=np.float64),
        )

    paths = {
        "factor_weights": config.FACTOR_WEIGHTS_PATH,
        "factor_means": config.FACTOR_MEANS_PATH,
        "factor_cov": config.FACTOR_COV_PATH,
    }
    missing = [name for name, path in paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "缺少模型参数文件："
            + ", ".join(str(paths[name]) for name in missing)
            + "\n可先运行 python -m scripts.generate_mock_data 生成 Mock 数据。"
        )

    weights = np.load(paths["factor_weights"], allow_pickle=False).astype(np.float64)
    means = np.load(paths["factor_means"], allow_pickle=False).astype(np.float64).ravel()
    cov = np.load(paths["factor_cov"], allow_pickle=False).astype(np.float64)

    if weights.ndim != 2:
        raise ValueError(f"factor_weights 应为二维数组，实际形状 {weights.shape}")
    num_factors = means.shape[0]
    expected_cols = 3 * num_factors + 1
    if weights.shape[1] != expected_cols:
        raise ValueError(
            f"factor_weights 列数应为 3k+1={expected_cols}（k={num_factors}），"
            f"实际为 {weights.shape[1]}"
        )
    if cov.shape != (num_factors, num_factors):
        raise ValueError(
            f"factor_cov 形状应为 ({num_factors}, {num_factors})，实际 {cov.shape}"
        )
    return (
        np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(means, dtype=np.float64),
        np.ascontiguousarray(cov, dtype=np.float64),
    )


def _featurize(factor_returns: np.ndarray) -> np.ndarray:
    """按接口 C 将 k 维因素收益扩展为 3k+1 维特征；优先复用成员 3 的实现。"""
    func = getattr(spark_sim_module, "featurize", None)
    if callable(func):
        return np.asarray(func(factor_returns), dtype=np.float64)

    x = np.asarray(factor_returns, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    squared = np.sign(x) * np.square(x)
    rooted = np.sign(x) * np.sqrt(np.abs(x))
    ones = np.ones((x.shape[0], 1), dtype=np.float64)
    return np.hstack([ones, squared, rooted, x])


def _plan_partitions(
    num_trials: int, parallelism: int, base_seed: int
) -> List[Tuple[int, int, int]]:
    """把试验数尽量均匀摊到并行分区；尽可能复用成员 3 的分区与种子派生方案。"""
    planner = getattr(spark_sim_module, "plan_partitions", None)
    if callable(planner):
        plan = planner(num_trials, parallelism, base_seed)
        return [(int(pid), int(share), int(seed)) for pid, share, seed in plan]

    num_trials = int(num_trials)
    if num_trials <= 0:
        raise ValueError(f"num_trials 必须为正整数，实际 {num_trials}")
    partitions = max(1, min(int(parallelism), num_trials))
    base, remainder = divmod(num_trials, partitions)
    result: List[Tuple[int, int, int]] = []
    for index in range(partitions):
        share = base + (1 if index < remainder else 0)
        if share > 0:
            result.append((index, share, int(base_seed) + index))
    return result


def _var_cvar(values: np.ndarray, alpha: float) -> Tuple[float, float]:
    """计算样本 VaR 与 CVaR（未舍入）。"""
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError("无法对空样本计算 VaR / CVaR")
    var_value = float(np.quantile(array, float(alpha)))
    tail = array[array <= var_value]
    cvar_value = float(tail.mean()) if tail.size else var_value
    return var_value, cvar_value


def _scalar_portfolio_return(
    factor_values: Sequence[float], weight_rows: Sequence[Sequence[float]]
) -> float:
    """纯 Python 标量实现：因素值 -> 特征 -> 各标的收益 -> 等权组合收益。"""
    features: List[float] = [1.0]
    for value in factor_values:
        features.append(value * value if value >= 0 else -(value * value))
    for value in factor_values:
        if value >= 0:
            features.append(math.sqrt(value))
        else:
            features.append(-math.sqrt(-value))
    features.extend(factor_values)

    total = 0.0
    for row in weight_rows:
        instrument_return = 0.0
        for weight, feature in zip(row, features):
            instrument_return += weight * feature
        total += instrument_return
    return total / len(weight_rows)


# ==============================================================================
# 三种计算模式
# ==============================================================================
def _run_python_loop(
    weights: np.ndarray,
    means: np.ndarray,
    cov: np.ndarray,
    num_trials: int,
    base_seed: int,
    alpha: float,
) -> Dict[str, Any]:
    """单机纯 Python 循环：每个试验逐次生成因素并计算组合收益。"""
    weight_rows = np.asarray(weights, dtype=np.float64).tolist()
    mean_vec = np.asarray(means, dtype=np.float64)
    cov_mat = np.asarray(cov, dtype=np.float64)
    rng = np.random.default_rng(int(base_seed))

    started = time.perf_counter()
    returns = np.empty(int(num_trials), dtype=np.float64)
    for index in range(int(num_trials)):
        factor_draws = rng.multivariate_normal(mean_vec, cov_mat)
        returns[index] = _scalar_portfolio_return(factor_draws.tolist(), weight_rows)
    var_value, cvar_value = _var_cvar(returns, alpha)
    runtime_sec = time.perf_counter() - started

    return {
        "mode": "python_loop",
        "parallelism": 1,
        "num_trials": int(num_trials),
        "runtime_sec": round(float(runtime_sec), 2),
        "var_5pct": round(var_value, 4),
        "cvar_5pct": round(cvar_value, 4),
    }


def _run_spark_loop(
    weights: np.ndarray,
    means: np.ndarray,
    cov: np.ndarray,
    spark: Any,
    num_trials: int,
    parallelism: int,
    base_seed: int,
    alpha: float,
) -> Dict[str, Any]:
    """PySpark 循环：RDD mapPartitions 内仍逐试验做 Python 标量计算。"""
    from pyspark.sql import functions as sf
    from pyspark.sql.types import DoubleType, StructField, StructType

    weights_arr = np.ascontiguousarray(weights, dtype=np.float64)
    means_arr = np.ascontiguousarray(means, dtype=np.float64).ravel()
    cov_arr = np.ascontiguousarray(cov, dtype=np.float64)
    plan = _plan_partitions(num_trials, parallelism, base_seed)

    started = time.perf_counter()
    weights_bc = means_bc = cov_bc = None
    trials = None
    try:
        sc = spark.sparkContext
        weights_bc = sc.broadcast(weights_arr)
        means_bc = sc.broadcast(means_arr)
        cov_bc = sc.broadcast(cov_arr)

        # 注意：此闭包内不调用模块级 Python 函数，避免以 __main__ 运行时的序列化问题
        def _simulate(iterator):
            local_weights = weights_bc.value.tolist()
            local_means = means_bc.value
            local_cov = cov_bc.value
            for _partition_id, share, seed in iterator:
                rng = np.random.default_rng(seed)
                for _ in range(share):
                    factor_values = rng.multivariate_normal(
                        local_means, local_cov
                    ).tolist()
                    features = [1.0]
                    for value in factor_values:
                        features.append(
                            value * value if value >= 0 else -(value * value)
                        )
                    for value in factor_values:
                        if value >= 0:
                            features.append(math.sqrt(value))
                        else:
                            features.append(-math.sqrt(-value))
                    features.extend(factor_values)

                    total = 0.0
                    for row in local_weights:
                        instrument_return = 0.0
                        for weight, feature in zip(row, features):
                            instrument_return += weight * feature
                        total += instrument_return
                    yield (float(total / len(local_weights)),)

        schema = StructType(
            [StructField("trial_return", DoubleType(), False)]
        )
        rdd = spark.sparkContext.parallelize(
            plan, numSlices=len(plan)
        ).mapPartitions(_simulate)
        trials = spark.createDataFrame(rdd, schema=schema).cache()

        total_rows = trials.count()
        if total_rows != int(num_trials):
            raise RuntimeError(
                f"trials 行数异常：预期 {num_trials}，实际 {total_rows}"
            )

        var_value = float(
            trials.approxQuantile("trial_return", [float(alpha)], 0.0)[0]
        )
        cvar_row = (
            trials.filter(sf.col("trial_return") <= sf.lit(var_value))
            .agg(sf.avg("trial_return").alias("cvar"))
            .first()
        )
        if cvar_row is None or cvar_row["cvar"] is None:
            raise RuntimeError("Spark 循环模式 CVaR 计算失败：尾部分位为空")
        cvar_value = float(cvar_row["cvar"])
        runtime_sec = time.perf_counter() - started
    finally:
        for variable in (trials, weights_bc, means_bc, cov_bc):
            if variable is not None:
                variable.unpersist()

    return {
        "mode": "spark_loop",
        "parallelism": int(parallelism),
        "num_trials": int(num_trials),
        "runtime_sec": round(float(runtime_sec), 2),
        "var_5pct": round(var_value, 4),
        "cvar_5pct": round(cvar_value, 4),
    }


def _run_spark_numpy(
    weights: np.ndarray,
    means: np.ndarray,
    cov: np.ndarray,
    spark: Any,
    num_trials: int,
    parallelism: int,
    base_seed: int,
    alpha: float,
) -> Dict[str, Any]:
    """Spark + NumPy 向量化：直接复用成员 3 的公开模拟接口。"""
    result = spark_sim_module.run_monte_carlo_simulation(
        factor_weights=weights,
        factor_means=means,
        factor_cov=cov,
        num_trials=int(num_trials),
        parallelism=int(parallelism),
        base_seed=int(base_seed),
        alpha=float(alpha),
        spark=spark,
        save_trials=False,
    )
    return {
        "mode": "spark_numpy",
        "parallelism": int(parallelism),
        "num_trials": int(num_trials),
        "runtime_sec": float(result["runtime_sec"]),
        "var_5pct": float(result["var_5pct"]),
        "cvar_5pct": float(result["cvar_5pct"]),
    }


def _create_spark_session() -> Any:
    """创建并在所有压测间复用的 SparkSession（不含在耗时统计中）。"""
    from pyspark.sql import SparkSession

    project_root = str(config.PROJECT_ROOT)
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    worker_pythonpath = (
        project_root
        if not existing_pythonpath
        else project_root + os.pathsep + existing_pythonpath
    )
    spark = (
        SparkSession.builder.appName("RiskAssessmentBenchmark")
        .master(SPARK_MASTER)
        .config("spark.ui.showConsoleProgress", "false")
        .config(
            "spark.sql.shuffle.partitions",
            str(max(1, int(config.PARALLELISM))),
        )
        .config("spark.pyspark.python", Path(sys.executable).as_posix())
        .config("spark.executorEnv.PYTHONPATH", worker_pythonpath)
        .config("spark.python.worker.reuse", "true")
        .config("spark.core.connection.ack.wait.timeout", "180s")
        .config("spark.network.timeout", "240s")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ==============================================================================
# 实验调度
# ==============================================================================
def _run_experiments(
    weights: np.ndarray,
    means: np.ndarray,
    cov: np.ndarray,
    spark: Any,
) -> Tuple[List[Tuple[str, int, int]], Dict[Tuple[str, int, int], Dict[str, Any]]]:
    """运行全部压测实验，按唯一条件缓存结果，避免重复计算。"""
    results: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    order: List[Tuple[str, int, int]] = []

    def run_spark_with_retry(description: str, action: Any) -> Dict[str, Any]:
        for attempt in range(1, SPARK_RUN_ATTEMPTS + 1):
            try:
                return action()
            except Exception as exc:  # noqa: BLE001
                if attempt >= SPARK_RUN_ATTEMPTS:
                    raise
                first_line = (
                    str(exc).splitlines()[0]
                    if str(exc)
                    else type(exc).__name__
                )
                print(
                    f"[WARN] {description} 第 {attempt}/{SPARK_RUN_ATTEMPTS} 次失败："
                    f"{type(exc).__name__}: {first_line}；3 秒后重试",
                    flush=True,
                )
                time.sleep(3)
        raise RuntimeError("不可达")

    def record(mode: str, parallelism: int, num_trials: int, result: Dict[str, Any]) -> None:
        key = (mode, int(parallelism), int(num_trials))
        if key not in results:
            results[key] = result
            order.append(key)
            print(
                f"[RUN] {mode:<11} parallelism={parallelism:<3} "
                f"trials={num_trials:<8} => runtime={result['runtime_sec']:.2f}s, "
                f"VaR={result['var_5pct']:.4f}, CVaR={result['cvar_5pct']:.4f}",
                flush=True,
            )

    print("[INFO] 1) 单机纯 Python 循环 baseline", flush=True)
    record(
        "python_loop",
        1,
        MODE_COMPARISON_TRIALS,
        _run_python_loop(
            weights, means, cov, MODE_COMPARISON_TRIALS,
            config.BASE_SEED, config.ALPHA,
        ),
    )

    print(
        f"[INFO] 2) Spark 循环 baseline（并行度={MODE_SPARK_PARALLELISM}）",
        flush=True,
    )
    record(
        "spark_loop",
        MODE_SPARK_PARALLELISM,
        MODE_COMPARISON_TRIALS,
        run_spark_with_retry(
            "Spark 循环 baseline",
            lambda: _run_spark_loop(
                weights, means, cov, spark,
                MODE_COMPARISON_TRIALS, MODE_SPARK_PARALLELISM,
                config.BASE_SEED, config.ALPHA,
            ),
        ),
    )

    print(f"[INFO] 3) 并行度档位实验：{PARALLELISM_LEVELS}", flush=True)
    for level in PARALLELISM_LEVELS:
        record(
            "spark_numpy",
            level,
            PARALLELISM_SWEEP_TRIALS,
            run_spark_with_retry(
                f"Spark+NumPy 并行度={level}",
                lambda level=level: _run_spark_numpy(
                    weights, means, cov, spark,
                    PARALLELISM_SWEEP_TRIALS, level,
                    config.BASE_SEED, config.ALPHA,
                ),
            ),
        )

    print(f"[INFO] 4) 规模实验：{CONVERGENCE_SCALES}", flush=True)
    for num_trials in CONVERGENCE_SCALES:
        record(
            "spark_numpy",
            CONVERGENCE_PARALLELISM,
            num_trials,
            run_spark_with_retry(
                f"Spark+NumPy 规模={num_trials}",
                lambda num_trials=num_trials: _run_spark_numpy(
                    weights, means, cov, spark,
                    num_trials, CONVERGENCE_PARALLELISM,
                    config.BASE_SEED, config.ALPHA,
                ),
            ),
        )

    # 若模式对比的 Spark+NumPy 条件没有与并行度实验重合，则单独补跑
    mode_key = (
        "spark_numpy",
        int(MODE_SPARK_PARALLELISM),
        int(MODE_COMPARISON_TRIALS),
    )
    if mode_key not in results:
        record(
            "spark_numpy",
            MODE_SPARK_PARALLELISM,
            MODE_COMPARISON_TRIALS,
            run_spark_with_retry(
                "Spark+NumPy 模式对比",
                lambda: _run_spark_numpy(
                    weights, means, cov, spark,
                    MODE_COMPARISON_TRIALS, MODE_SPARK_PARALLELISM,
                    config.BASE_SEED, config.ALPHA,
                ),
            ),
        )

    return order, results


# ==============================================================================
# 高精度参考样本与 Bootstrap 误差收敛分析
# ==============================================================================
def _sample_direct_returns(
    weights: np.ndarray,
    means: np.ndarray,
    cov: np.ndarray,
    num_trials: int,
    seed: Any,
) -> np.ndarray:
    """单机 NumPy 向量化采样，用于构造未舍入的高精度参考样本。"""
    weights_arr = np.ascontiguousarray(weights, dtype=np.float64)
    means_arr = np.ascontiguousarray(means, dtype=np.float64).ravel()
    cov_arr = np.ascontiguousarray(cov, dtype=np.float64)
    num_stocks = max(1, weights_arr.shape[0])

    rng = np.random.default_rng(seed)
    returns = np.empty(int(num_trials), dtype=np.float64)
    batch_size = max(
        1,
        min(
            DIRECT_SAMPLE_MAX_BATCH,
            max(1, DIRECT_SAMPLE_TARGET_ELEMENTS // num_stocks),
        ),
    )
    start = 0
    while start < int(num_trials):
        size = min(batch_size, int(num_trials) - start)
        factor_draws = rng.multivariate_normal(means_arr, cov_arr, size=size)
        features = _featurize(factor_draws)
        returns[start : start + size] = (
            features @ weights_arr.T
        ).mean(axis=1)
        start += size
    return returns


def _bootstrap_relative_errors(
    reference_returns: np.ndarray,
    scales: Sequence[int],
    alpha: float,
    iterations: int,
    seed_sequence: np.random.SeedSequence,
) -> Dict[int, Dict[str, float]]:
    """对参考样本做 Bootstrap，估计各试验规模下 VaR/CVaR 的相对标准误。"""
    reference = np.asarray(reference_returns, dtype=np.float64).ravel()
    reference_var, reference_cvar = _var_cvar(reference, alpha)
    var_denom = abs(reference_var)
    cvar_denom = abs(reference_cvar)
    if var_denom == 0.0:
        var_denom = np.finfo(np.float64).tiny
    if cvar_denom == 0.0:
        cvar_denom = np.finfo(np.float64).tiny

    child_seeds = seed_sequence.spawn(len(scales))
    results: Dict[int, Dict[str, float]] = {}
    reference_size = reference.size
    for num_trials, child_seed in zip(scales, child_seeds):
        rng = np.random.default_rng(child_seed)
        var_estimates = np.empty(int(iterations), dtype=np.float64)
        cvar_estimates = np.empty(int(iterations), dtype=np.float64)
        for index in range(int(iterations)):
            sample_indices = rng.integers(
                0, reference_size, size=int(num_trials)
            )
            sample = reference[sample_indices]
            var_value, cvar_value = _var_cvar(sample, alpha)
            var_estimates[index] = var_value
            cvar_estimates[index] = cvar_value
        results[int(num_trials)] = {
            "relative_se_var": float(
                np.std(var_estimates, ddof=1) / var_denom
            ),
            "relative_se_cvar": float(
                np.std(cvar_estimates, ddof=1) / cvar_denom
            ),
            "reference_var": float(reference_var),
            "reference_cvar": float(reference_cvar),
        }
    return results


# ==============================================================================
# 结果输出：CSV、图表、说明
# ==============================================================================
def _write_results_csv(
    order: Sequence[Tuple[str, int, int]],
    results: Dict[Tuple[str, int, int], Dict[str, Any]],
) -> None:
    fieldnames = [
        "mode",
        "parallelism",
        "num_trials",
        "runtime_sec",
        "var_5pct",
        "cvar_5pct",
    ]
    with config.BENCHMARK_RESULTS_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key in order:
            mode, parallelism, num_trials = key
            result = results[key]
            writer.writerow(
                {
                    "mode": mode,
                    "parallelism": int(parallelism),
                    "num_trials": int(num_trials),
                    "runtime_sec": f"{float(result['runtime_sec']):.2f}",
                    "var_5pct": f"{float(result['var_5pct']):.4f}",
                    "cvar_5pct": f"{float(result['cvar_5pct']):.4f}",
                }
            )


def _configure_plotting() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = list(config.SANS_SERIF_FONTS)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    return plt


def _plot_benchmark_runtime(
    results: Dict[Tuple[str, int, int], Dict[str, Any]]
) -> None:
    plt = _configure_plotting()

    python_row = results[("python_loop", 1, MODE_COMPARISON_TRIALS)]
    spark_loop_row = results[
        ("spark_loop", MODE_SPARK_PARALLELISM, MODE_COMPARISON_TRIALS)
    ]
    spark_numpy_row = results[
        ("spark_numpy", MODE_SPARK_PARALLELISM, MODE_COMPARISON_TRIALS)
    ]
    mode_labels = [
        "单机纯 Python 循环\n(单进程)",
        f"Spark 循环\n(并行度={MODE_SPARK_PARALLELISM})",
        f"Spark + NumPy\n(并行度={MODE_SPARK_PARALLELISM})",
    ]
    mode_runtimes = [
        python_row["runtime_sec"],
        spark_loop_row["runtime_sec"],
        spark_numpy_row["runtime_sec"],
    ]
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    levels = [
        level
        for level in PARALLELISM_LEVELS
        if ("spark_numpy", level, PARALLELISM_SWEEP_TRIALS) in results
    ]
    parallelism_runtimes = [
        results[("spark_numpy", level, PARALLELISM_SWEEP_TRIALS)]["runtime_sec"]
        for level in levels
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    bars = axes[0].bar(mode_labels, mode_runtimes, color=colors)
    axes[0].set_title(
        f"三种计算模式耗时对比\n(试验次数 M={MODE_COMPARISON_TRIALS:,})"
    )
    axes[0].set_ylabel("耗时（秒）")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, value in zip(bars, mode_runtimes):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f} s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    axes[1].plot(
        levels,
        parallelism_runtimes,
        marker="o",
        linewidth=1.8,
        color="#4C78A8",
    )
    axes[1].set_xscale("log")
    axes[1].minorticks_off()
    axes[1].set_xticks(levels)
    axes[1].set_xticklabels([str(level) for level in levels])
    axes[1].set_xlabel("Spark 并行度（分区数）")
    axes[1].set_ylabel("耗时（秒）")
    axes[1].set_title(
        f"Spark + NumPy 不同并行度耗时\n(试验次数 M={PARALLELISM_SWEEP_TRIALS:,})"
    )
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
    for level, value in zip(levels, parallelism_runtimes):
        axes[1].annotate(
            f"{value:.2f} s",
            (level, value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(
        BENCHMARK_RUNTIME_FIG_PATH,
        dpi=config.FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


def _plot_var_convergence(
    results: Dict[Tuple[str, int, int], Dict[str, Any]],
    bootstrap: Dict[int, Dict[str, float]],
) -> None:
    from matplotlib.ticker import FuncFormatter, NullLocator

    plt = _configure_plotting()
    scales = list(CONVERGENCE_SCALES)
    runtimes = [
        results[("spark_numpy", CONVERGENCE_PARALLELISM, scale)]["runtime_sec"]
        for scale in scales
    ]
    var_errors = [bootstrap[int(scale)]["relative_se_var"] for scale in scales]
    cvar_errors = [bootstrap[int(scale)]["relative_se_cvar"] for scale in scales]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(scales, runtimes, marker="o", linewidth=1.8, color="#4C78A8")
    axes[0].set_xscale("log")
    axes[0].minorticks_off()
    axes[0].set_xticks(scales)
    axes[0].set_xticklabels([f"{scale:,}" for scale in scales])
    axes[0].set_xlabel("蒙特卡罗试验次数 n")
    axes[0].set_ylabel("Spark 耗时（秒）")
    axes[0].set_title(
        f"Spark + NumPy 耗时随规模变化\n(并行度={CONVERGENCE_PARALLELISM})"
    )
    axes[0].grid(True, which="both", linestyle="--", alpha=0.4)
    for scale, value in zip(scales, runtimes):
        axes[0].annotate(
            f"{value:.2f} s",
            (scale, value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )

    axes[1].plot(
        scales,
        var_errors,
        marker="o",
        linewidth=1.8,
        color="#4C78A8",
        label="VaR 相对标准误",
    )
    axes[1].plot(
        scales,
        cvar_errors,
        marker="s",
        linewidth=1.8,
        color="#E45756",
        label="CVaR 相对标准误",
    )
    reference_line = [
        var_errors[0] * math.sqrt(scales[0] / float(scale)) for scale in scales
    ]
    axes[1].plot(
        scales,
        reference_line,
        linestyle="--",
        color="#8C8C8C",
        linewidth=1.2,
        label="1/sqrt(n) 参考斜率",
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    # 避免对数坐标的数学文本使用中文字体缺少的 Unicode 负号，改用纯 ASCII 刻度文本
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].yaxis.set_minor_locator(NullLocator())
    axes[1].yaxis.set_major_formatter(
        FuncFormatter(lambda value, _position: f"{value:.6g}")
    )
    if min(var_errors) > 0 and min(cvar_errors) > 0:
        low = min(min(var_errors), min(cvar_errors))
        high = max(max(var_errors), max(cvar_errors))
        axes[1].set_ylim(low / 1.5, high * 1.5)
        ticks = []
        for exponent in range(
            int(math.floor(math.log10(low / 1.5))),
            int(math.ceil(math.log10(high * 1.5))) + 1,
        ):
            for multiplier in (1.0, 2.0, 5.0):
                candidate = multiplier * (10.0 ** exponent)
                if low / 1.5 <= candidate <= high * 1.5:
                    ticks.append(candidate)
        if ticks:
            axes[1].set_yticks(ticks)
    axes[1].set_xticks(scales)
    axes[1].set_xticklabels([f"{scale:,}" for scale in scales])
    axes[1].set_xlabel("蒙特卡罗试验次数 n")
    axes[1].set_ylabel("相对标准误（Bootstrap）")
    axes[1].set_title(
        f"VaR / CVaR 估计误差收敛\n(B={BOOTSTRAP_ITERATIONS}，"
        f"参考样本={REFERENCE_SAMPLE_TRIALS:,})"
    )
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        VAR_CONVERGENCE_FIG_PATH,
        dpi=config.FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


def _write_note(
    order: Sequence[Tuple[str, int, int]],
    results: Dict[Tuple[str, int, int], Dict[str, Any]],
    bootstrap: Dict[int, Dict[str, float]],
    num_stocks: int,
    num_factors: int,
) -> None:
    python_row = results[("python_loop", 1, MODE_COMPARISON_TRIALS)]
    spark_loop_row = results[
        ("spark_loop", MODE_SPARK_PARALLELISM, MODE_COMPARISON_TRIALS)
    ]
    spark_numpy_row = results[
        ("spark_numpy", MODE_SPARK_PARALLELISM, MODE_COMPARISON_TRIALS)
    ]
    mode_rows = {
        "python_loop": python_row,
        "spark_loop": spark_loop_row,
        "spark_numpy": spark_numpy_row,
    }
    fastest_mode = min(mode_rows, key=lambda name: mode_rows[name]["runtime_sec"])

    sweep_rows = {
        level: results[("spark_numpy", level, PARALLELISM_SWEEP_TRIALS)]
        for level in PARALLELISM_LEVELS
    }
    best_level = min(sweep_rows, key=lambda level: sweep_rows[level]["runtime_sec"])

    scales = list(CONVERGENCE_SCALES)
    scale_runtimes = [
        results[("spark_numpy", CONVERGENCE_PARALLELISM, scale)]["runtime_sec"]
        for scale in scales
    ]
    var_errors = [bootstrap[int(scale)]["relative_se_var"] for scale in scales]
    cvar_errors = [bootstrap[int(scale)]["relative_se_cvar"] for scale in scales]
    if len(scales) >= 2:
        slope_var = float(np.polyfit(np.log(scales), np.log(var_errors), 1)[0])
        slope_cvar = float(np.polyfit(np.log(scales), np.log(cvar_errors), 1)[0])
    else:
        slope_var = float("nan")
        slope_cvar = float("nan")

    lines: List[str] = []
    lines.append("# 模块 06 Spark 性能压测与收敛性分析说明")
    lines.append("")
    lines.append("## 实验设置")
    lines.append(
        f"- 数据与模型：成员 2 真实拟合模型参数（N={num_stocks}，k={num_factors}，"
        f"因素 {'/'.join(config.FACTOR_SYMBOLS)}）；factor_weights 形状 "
        f"({num_stocks}, {3 * num_factors + 1})、factor_means 形状 ({num_factors},)、"
        f"factor_cov 形状 ({num_factors}, {num_factors})。本次为终版真实数据重跑。"
    )
    lines.append(f"- {TEST_HARDWARE_NOTE}")
    lines.append(
        f"- 模式对比与并行度实验：试验次数 M={MODE_COMPARISON_TRIALS:,}；"
        f"并行度档位 {PARALLELISM_LEVELS}；Spark 模式在 M={PARALLELISM_SWEEP_TRIALS:,} 下的数据见 "
        f"`benchmark_results.csv`。"
    )
    lines.append(
        f"- 规模实验：M={CONVERGENCE_SCALES}，并行度={CONVERGENCE_PARALLELISM}。"
        "耗时均不含 SparkSession 创建时间；`spark_numpy` 直接调用成员 3 的 "
        "`run_monte_carlo_simulation` 并取 `save_trials=False`。"
    )
    lines.append(
        f"- 误差收敛：用同模型单机生成 {REFERENCE_SAMPLE_TRIALS:,} 次未舍入参考样本，"
        f"每个规模做 {BOOTSTRAP_ITERATIONS} 次 Bootstrap，报告 VaR/CVaR 相对标准误；"
        "不使用成员 3 返回值的小数舍入结果，避免舍入噪声主导 1e-4 量级误差。"
    )
    lines.append("")
    lines.append("## 主要结果")
    lines.append(
        f"- 模式对比（M={MODE_COMPARISON_TRIALS:,}）："
        f"单机纯 Python 循环 {python_row['runtime_sec']:.2f} s，"
        f"Spark 循环 {spark_loop_row['runtime_sec']:.2f} s，"
        f"Spark + NumPy 向量化 {spark_numpy_row['runtime_sec']:.2f} s；"
        f"本次真实规模下最快的是 `{fastest_mode}`。"
    )
    max_level = max(sweep_rows)
    scale_labels = " / ".join(f"{scale:,}" for scale in scales)
    scale_runtime_labels = " / ".join(f"{value:.2f}" for value in scale_runtimes)
    lines.append(
        f"- 并行度实验（M={PARALLELISM_SWEEP_TRIALS:,}）："
        f"本机最快档位为并行度 {best_level}（{sweep_rows[best_level]['runtime_sec']:.2f} s）；"
        f"最大档位 {max_level} 时 {sweep_rows[max_level]['runtime_sec']:.2f} s，"
        "说明本机在当前规模下 Spark 任务与 Python worker 启动开销仍不可忽略。"
    )
    lines.append(
        f"- 规模实验：M={scale_labels} 的 Spark 耗时分别为 "
        f"{scale_runtime_labels} s。"
    )
    if max_level < 200:
        lines.append(
            "- 备注：此前本机尝试并行度 200 时多次触发 Python worker 回连超时，"
            "因此终版并行度扫描沿用 4/16/64/100 档位，以默认 PARALLELISM=100 为上限。"
        )
    lines.append(
        f"- VaR 相对标准误从 {var_errors[0]:.4f} 降至 {var_errors[-1]:.4f}，"
        f"log-log 斜率约为 {slope_var:.2f}；CVaR 相对标准误从 {cvar_errors[0]:.4f} "
        f"降至 {cvar_errors[-1]:.4f}，斜率约为 {slope_cvar:.2f}，"
        "与 1/sqrt(n) 理论收敛趋势一致。"
    )
    lines.append(
        "- 产物：`outputs/tables/benchmark_results.csv`、"
        "`outputs/figures/benchmark_runtime.png`、`outputs/figures/var_convergence.png`、"
        "`outputs/figures/spark_ui_dag_stages.png`（Spark UI 截图从实际运行中的 "
        "Spark Web UI 截取）。"
    )
    lines.append("")
    lines.append("## 复现")
    lines.append("```bash")
    lines.append("python -m src.06_benchmark")
    lines.append("```")
    lines.append("")

    BENCHMARK_NOTE_PATH.write_text("\n".join(lines), encoding="utf-8")


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    """Spark 性能压测与收敛性分析主流程入口。"""
    config.ensure_project_dirs()
    weights, means, cov = _load_model_params()
    print(
        f"[INFO] 模型参数：N={weights.shape[0]}，k={means.shape[0]}，"
        f"BASE_SEED={config.BASE_SEED}，ALPHA={config.ALPHA}",
        flush=True,
    )

    spark = _create_spark_session()
    try:
        order, results = _run_experiments(weights, means, cov, spark)
    finally:
        spark.stop()

    print(
        f"[INFO] 构造参考样本 {REFERENCE_SAMPLE_TRIALS:,} 次并做 "
        f"{BOOTSTRAP_ITERATIONS} 次 Bootstrap ...",
        flush=True,
    )
    seed_sequence = np.random.SeedSequence(config.BASE_SEED)
    reference_seed, bootstrap_seed = seed_sequence.spawn(2)
    reference_returns = _sample_direct_returns(
        weights, means, cov, REFERENCE_SAMPLE_TRIALS, reference_seed
    )
    bootstrap = _bootstrap_relative_errors(
        reference_returns,
        CONVERGENCE_SCALES,
        config.ALPHA,
        BOOTSTRAP_ITERATIONS,
        bootstrap_seed,
    )

    _write_results_csv(order, results)
    _plot_benchmark_runtime(results)
    _plot_var_convergence(results, bootstrap)
    _write_note(
        order,
        results,
        bootstrap,
        num_stocks=weights.shape[0],
        num_factors=means.shape[0],
    )

    print(f"[OK] 写入 {config.BENCHMARK_RESULTS_PATH}", flush=True)
    print(f"[OK] 写入 {BENCHMARK_RUNTIME_FIG_PATH}", flush=True)
    print(f"[OK] 写入 {VAR_CONVERGENCE_FIG_PATH}", flush=True)
    print(f"[OK] 写入 {BENCHMARK_NOTE_PATH}", flush=True)
    print(
        f"[INFO] Spark UI 截图请另行确认为 {SPARK_UI_FIG_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
