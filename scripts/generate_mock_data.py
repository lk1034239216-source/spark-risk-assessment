"""
并行开发标准 Mock 数据生成脚本（阶段 2 供成员 2–6 独立调试使用）。

严格遵循《项目任务书与接口规范》第 4 节并行开发 Mock 约定：
    - 股票数 N = 100
    - 时间跨度 T = 1250（跳过周末）
    - 因素数 k = 3（严格按 config.FACTOR_SYMBOLS = ["TLT", "CRED", "GLD"] 顺序）
    - 模拟试验次数 M = 10000

安全保护：
    默认不会覆盖已存在的真实数据或模型文件；如需重建请显式传入 `--force`。

运行方式（在仓库根目录执行）：
    python -m scripts.generate_mock_data
    python -m scripts.generate_mock_data --force
"""

import argparse
import json
from typing import List

import numpy as np
import pandas as pd

from src import config


def _generate_business_dates(num_days: int, start_date: str) -> List[str]:
    dates = pd.bdate_range(start=start_date, periods=num_days)
    return [d.strftime("%Y-%m-%d") for d in dates]


def _write_if_allowed(path, writer_fn, force: bool) -> bool:
    if path.exists() and not force:
        print(f"[SKIP] 已存在文件（传入 --force 可覆盖）: {path.relative_to(config.PROJECT_ROOT)}")
        return False
    writer_fn(path)
    print(f"[OK]   已生成 Mock 文件: {path.relative_to(config.PROJECT_ROOT)}")
    return True


def generate_all_mock_data(force: bool = False) -> None:
    config.ensure_project_dirs()
    rng = np.random.default_rng(config.BASE_SEED)

    n_stocks = config.MOCK_NUM_STOCKS
    n_days = config.MOCK_NUM_DAYS
    n_factors = config.MOCK_NUM_FACTORS
    n_trials = config.MOCK_NUM_TRIALS

    dates = _generate_business_dates(n_days, config.START_DATE)
    symbols = [f"MOCK_{i:03d}" for i in range(n_stocks)]

    # 接口 A：股票收益率宽表 (T x (1 + N))
    stock_data = rng.normal(loc=0.002, scale=0.035, size=(n_days, n_stocks)).astype(np.float64)
    stocks_df = pd.DataFrame(stock_data, columns=symbols)
    stocks_df.insert(0, "date", dates)
    _write_if_allowed(
        config.STOCKS_RETURNS_PATH,
        lambda p: stocks_df.to_parquet(p, index=False, compression="snappy"),
        force,
    )

    # 接口 B：市场因素收益率宽表 (T x (1 + 3))
    factor_data = rng.normal(loc=0.001, scale=0.020, size=(n_days, n_factors)).astype(np.float64)
    factors_df = pd.DataFrame(factor_data, columns=config.FACTOR_SYMBOLS)
    factors_df.insert(0, "date", dates)
    _write_if_allowed(
        config.FACTORS_RETURNS_PATH,
        lambda p: factors_df.to_parquet(p, index=False, compression="snappy"),
        force,
    )

    # 接口 C & D：回归系数矩阵 (N, 10)、标的清单与对称正定协方差矩阵
    weights = rng.normal(loc=0.0, scale=0.5, size=(n_stocks, config.NUM_FEATURES)).astype(np.float64)
    means = factor_data.mean(axis=0).astype(np.float64)
    cov = np.cov(factor_data, rowvar=False).astype(np.float64)
    cov = (cov + cov.T) / 2.0 + np.eye(n_factors, dtype=np.float64) * 1e-6

    _write_if_allowed(config.FACTOR_WEIGHTS_PATH, lambda p: np.save(p, weights), force)
    _write_if_allowed(
        config.SYMBOLS_PATH,
        lambda p: p.write_text(json.dumps(symbols, indent=2, ensure_ascii=False), encoding="utf-8"),
        force,
    )
    _write_if_allowed(config.FACTOR_MEANS_PATH, lambda p: np.save(p, means), force)
    _write_if_allowed(config.FACTOR_COV_PATH, lambda p: np.save(p, cov), force)

    # 接口 E：模拟试验样本 Parquet (M,)
    trials = rng.normal(loc=0.002, scale=0.040, size=n_trials).astype(np.float64)
    trials_df = pd.DataFrame({"trial_return": trials})
    _write_if_allowed(
        config.TRIALS_PATH,
        lambda p: trials_df.to_parquet(p, index=False, compression="snappy"),
        force,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="生成符合数据契约的标准 Mock 测试数据")
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制覆盖已存在的 Parquet / NPY / JSON 文件",
    )
    args = parser.parse_args()
    generate_all_mock_data(force=args.force)


if __name__ == "__main__":
    main()
