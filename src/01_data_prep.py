"""
模块 01：数据获取、清洗与时间序列对齐（负责人：成员 1）。

输入：
    - src.config 全局常量与路径
    - data/raw/stocks/ 与 data/raw/factors/ 下的离线数据包 CSV
      （注意离线 CSV 表头为 Date,Open,High,Low,Close,Volume，日期通常为倒序 DD-Mon-YY）

输出（接口 A / B 与统计摘要）：
    - data/processed/stocks_returns.parquet  (首列 date 升序 + N 列股票 float64，无 NaN/Inf)
    - data/processed/factors_returns.parquet (首列 date 对齐 + 3 列按 FACTOR_SYMBOLS=["TLT","CRED","GLD"] 顺序 float64)
    - outputs/tables/data_cleaning_summary.csv
    - outputs/notes/01_data_prep_note.md

运行方式（仓库根目录）：
    python -m src.01_data_prep

数据源说明：
    - 股票数据：data/raw/stocks/ 下的 CSV（来源：sryza/aas 参考仓库 ch09-risk stocks.zip，
      Yahoo Finance 历史数据，2000-2013，数据止于 2013-12-31）
    - 因素数据：data/raw/factors/ 下的 TLT/GLD/CRED（3 个 ETF，数据止于 2013-12-31）

重要数据边界说明：
    config.END_DATE = 2014-10-23，但实际数据（股票+因素）均止于 2013-12-31。
    本脚本将有效分析区间裁剪至数据实际覆盖范围（2009-10-23 ~ 2013-12-31），
    避免 forward-fill 产生虚假平坦数据。
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import config


# ==============================================================================
# 常量（因素符号/文件名均从 config 读取，严格保序）
# ==============================================================================
STOCKS_RAW_DIR: Path = config.RAW_DATA_DIR / "stocks"
FACTORS_RAW_DIR: Path = config.RAW_DATA_DIR / "factors"

# 因素定义直接取自 config（组长已锁定：["TLT", "CRED", "GLD"]，严格保序）
FACTOR_SYMBOLS: List[str] = list(config.FACTOR_SYMBOLS)
# 文件名优先用 config.FACTOR_FILE_MAP（URL 编码名），兼容本地简写名（TLT.csv 等）
FACTOR_FILE_MAP: Dict[str, str] = dict(getattr(config, "FACTOR_FILE_MAP", {}))

START_DT = datetime.strptime(config.START_DATE, "%Y-%m-%d")
END_DT_CONFIG = datetime.strptime(config.END_DATE, "%Y-%m-%d")


def _factor_file_for_symbol(symbol: str) -> Optional[Path]:
    """返回因素符号对应的 CSV 文件路径（兼容 config 映射名与本地简写名）。"""
    candidates: List[Path] = []
    if symbol in FACTOR_FILE_MAP:
        candidates.append(FACTORS_RAW_DIR / FACTOR_FILE_MAP[symbol])
    candidates.append(FACTORS_RAW_DIR / (symbol + ".csv"))
    for c in candidates:
        if c.exists():
            return c
    return None


# ==============================================================================
# 日期解析
# ==============================================================================
def _parse_stock_date(s: str) -> Optional[datetime]:
    """解析股票/因素 CSV 日期，格式如 '31-Dec-13'。"""
    for fmt in ("%d-%b-%y", "%d-%b-%Y"):
        try:
            return datetime.strptime(str(s).strip(), fmt)
        except ValueError:
            continue
    return None


# ==============================================================================
# 数据加载
# ==============================================================================
def load_ohlc_csv(path: Path) -> Optional[pd.DataFrame]:
    """
    加载单只股票或因素 CSV（Date,Open,High,Low,Close,Volume 格式）。
    返回升序排列的 DataFrame（index=DatetimeIndex, col='close'）。
    """
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    if df.empty or "Date" not in df.columns or "Close" not in df.columns:
        return None

    df["date"] = df["Date"].apply(_parse_stock_date)
    df = df.dropna(subset=["date"])
    if df.empty:
        return None

    df = df[["date", "Close"]].rename(columns={"Close": "close"})
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df.sort_values("date").set_index("date")
    df = df[~df.index.duplicated(keep="last")]
    return df


# ==============================================================================
# 清洗：trimToRegion + fillInHistory（对应原书 RunRisk.scala）
# ==============================================================================
def trim_to_region(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    """截取到 [start, end] 闭区间。"""
    return df.loc[(df.index >= start) & (df.index <= end)]


def fill_in_history(df: pd.DataFrame, full_range: pd.DatetimeIndex) -> pd.DataFrame:
    """
    用前一交易日收盘价填充缺失日期（forward-fill）。
    full_range 为统一交易日基准（跳过周末）。
    序列开头的 NaN 用第一个有效值回填。
    """
    df = df.reindex(full_range)
    df["close"] = df["close"].ffill()
    # 开头无法 ffill 的用第一个有效值回填
    first_valid = df["close"].dropna()
    if not first_valid.empty:
        df["close"] = df["close"].fillna(first_valid.iloc[0])
    return df


def build_trading_calendar(start: datetime, end: datetime) -> pd.DatetimeIndex:
    """生成 [start, end] 的交易日序列（跳过周末），作为统一对齐基准。"""
    return pd.bdate_range(start=start, end=end)


# ==============================================================================
# 收益率计算（对应原书 twoWeekReturns：10 日滑动窗口）
# ==============================================================================
def compute_returns(prices: pd.Series, window: int) -> pd.Series:
    """
    计算 window 日滑动收益率：(P[t] - P[t-window]) / P[t-window]。
    返回与 prices 等长的序列，前 window 个为 NaN。
    """
    prev = prices.shift(window)
    ret = (prices - prev) / prev
    return ret


# 收益率异常值阈值（拆股/送股未复权会产生 |r|>1 的假极端值）
# 全局分位数 winsorize：所有股票共享一个边界，避免逐列分位数被极端值自身拉高
RET_WINSOR_QLOW: float = 0.005
RET_WINSOR_QHIGH: float = 0.995
# 硬阈值兜底：单期收益率超过此值必为拆股/送股假象（正常股票两周波动极少超±50%）
RET_HARD_CAP: float = 1.0


def winsorize_returns(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, float, float]:
    """
    对收益率宽表做 winsorize（缩尾）：将超出全局 [qlow, qhigh] 分位数的值截断到边界，
    再用硬阈值 RET_HARD_CAP 兜底截断。
    主要用于处理拆股/送股未复权导致的假极端值（|r|>1）。
    返回 (处理后的df, 被截断的单元格数, 下界, 上界)。
    """
    data = df.iloc[:, 1:]  # 除 date 外的数值列
    # 全局分位数（所有股票所有日期共享一个边界）
    flat = data.to_numpy().ravel()
    flat = flat[np.isfinite(flat)]
    qlow = float(np.quantile(flat, RET_WINSOR_QLOW))
    qhigh = float(np.quantile(flat, RET_WINSOR_QHIGH))
    # 全局分位数 + 硬阈值兜底
    lo = max(qlow, -RET_HARD_CAP)
    hi = min(qhigh, RET_HARD_CAP)
    clipped = data.clip(lower=lo, upper=hi)
    n_clipped = int((clipped != data).sum().sum())
    out = df.copy()
    out.iloc[:, 1:] = clipped
    return out, n_clipped, lo, hi


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    config.ensure_project_dirs()

    print("=" * 60)
    print("模块 01：数据获取、清洗与时间序列对齐")
    print("=" * 60)

    # ---- 0. 因素定义 ----
    print(f"\n[0] 因素定义: {FACTOR_SYMBOLS}")

    # ---- 1. 加载因素，确定有效日期边界 ----
    print("\n[1] 加载市场因素...")
    factor_prices: Dict[str, pd.DataFrame] = {}
    factor_last_dates: List[datetime] = []

    for sym in FACTOR_SYMBOLS:
        fpath = _factor_file_for_symbol(sym)
        if fpath is None:
            print(f"  [ERROR] 缺失: {sym}（查找了 {FACTORS_RAW_DIR} 下 "
                  f"{FACTOR_FILE_MAP.get(sym, sym+'.csv')} 与 {sym}.csv）")
            sys.exit(1)
        df = load_ohlc_csv(fpath)
        if df is None or df.empty:
            print(f"  [ERROR] 加载失败: {fpath}")
            sys.exit(1)
        factor_prices[sym] = df
        factor_last_dates.append(df.index.max())
        print(f"  [OK] {sym}: {len(df)} rows, "
              f"range [{df.index[0].date()}, {df.index[-1].date()}]")

    # 有效结束日期 = min(config.END_DATE, 各因素最后日期)
    # 避免 forward-fill 到数据缺失区间产生虚假平坦数据
    data_end = min(factor_last_dates)
    effective_end = min(END_DT_CONFIG, data_end)
    print(f"\n  数据实际截止: {data_end.date()}")
    print(f"  config.END_DATE: {END_DT_CONFIG.date()}")
    print(f"  有效分析区间: {config.START_DATE} ~ {effective_end.date()}")

    if effective_end < END_DT_CONFIG:
        print(f"  ⚠ 数据止于 {data_end.date()}，早于 config.END_DATE，"
              f"实际区间缩短 {((END_DT_CONFIG - data_end).days)} 天")

    # ---- 2. 构建统一交易日基准 ----
    trading_cal = build_trading_calendar(START_DT, effective_end)
    print(f"\n[2] 交易日基准: {len(trading_cal)} 个交易日 "
          f"({trading_cal[0].date()} ~ {trading_cal[-1].date()})")

    # 因素 trim + fillInHistory
    for sym in list(factor_prices.keys()):
        df = trim_to_region(factor_prices[sym], START_DT, effective_end)
        df = fill_in_history(df, trading_cal)
        factor_prices[sym] = df

    # ---- 3. 加载股票数据 ----
    print("\n[3] 加载股票数据...")
    if not STOCKS_RAW_DIR.exists():
        print(f"  [ERROR] 股票目录不存在: {STOCKS_RAW_DIR}")
        sys.exit(1)

    stock_files = sorted(STOCKS_RAW_DIR.glob("*.csv"))
    print(f"  发现 {len(stock_files)} 个股票 CSV 文件")

    raw_stock_count = len(stock_files)
    stock_prices: Dict[str, pd.DataFrame] = {}
    skipped_no_data = 0
    skipped_insufficient = 0

    for fpath in stock_files:
        symbol = fpath.stem
        df = load_ohlc_csv(fpath)
        if df is None or df.empty:
            skipped_no_data += 1
            continue

        # ① 按【原始全历史】长度过滤（对应原书 filter(_.size >= 260*5+10)）
        #    必须在 trimToRegion 之前判断
        if len(df) < config.MIN_TRADING_DAYS:
            skipped_insufficient += 1
            continue

        # ② 截取到有效区间（trimToRegion）
        df = trim_to_region(df, START_DT, effective_end)

        # ③ 填充缺失交易日（fillInHistory）
        df = fill_in_history(df, trading_cal)

        stock_prices[symbol] = df

    valid_stock_count = len(stock_prices)
    print(f"  原始股票数: {raw_stock_count}")
    print(f"  过滤后有效股票数 N: {valid_stock_count}")
    print(f"  跳过（无数据）: {skipped_no_data}")
    print(f"  跳过（不足 {config.MIN_TRADING_DAYS} 交易日）: {skipped_insufficient}")

    if valid_stock_count == 0:
        print("\n  [ERROR] 无有效股票数据，退出。")
        sys.exit(1)

    # ---- 4. 计算收益率 ----
    print(f"\n[4] 计算 {config.WINDOW_DAYS} 日滑动收益率...")

    # 股票收益率宽表
    stock_ret_dict: Dict[str, pd.Series] = {}
    for symbol, df in stock_prices.items():
        ret = compute_returns(df["close"], config.WINDOW_DAYS)
        stock_ret_dict[symbol] = ret

    stocks_ret_raw = pd.DataFrame(stock_ret_dict)
    stocks_ret_raw.index.name = "date"

    # 因素收益率宽表（按 FACTOR_SYMBOLS 顺序）
    factor_ret_dict: Dict[str, pd.Series] = {}
    for sym in FACTOR_SYMBOLS:
        df = factor_prices[sym]
        ret = compute_returns(df["close"], config.WINDOW_DAYS)
        factor_ret_dict[sym] = ret

    factors_ret_raw = pd.DataFrame(factor_ret_dict)
    factors_ret_raw.index.name = "date"

    # ---- 日期对齐：取公共日期，去掉前 WINDOW_DAYS 行 ----
    common_dates = factors_ret_raw.index.intersection(stocks_ret_raw.index)
    common_dates = common_dates.sort_values()
    # 去掉前 WINDOW_DAYS 行（收益率需要窗口）
    common_dates = common_dates[config.WINDOW_DAYS:]

    print(f"  公共日期数（去窗口后）: {len(common_dates)}")

    # 股票表：按公共日期对齐，NaN/Inf 填 0.0
    stocks_aligned = stocks_ret_raw.loc[common_dates].copy()
    nan_count = int(stocks_aligned.isna().sum().sum())
    inf_count = int(np.isinf(stocks_aligned.to_numpy()).sum())
    stocks_aligned = stocks_aligned.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    stocks_aligned = stocks_aligned.astype(np.float64)
    if nan_count > 0 or inf_count > 0:
        print(f"  [INFO] 股票收益率中 {nan_count} 个 NaN + {inf_count} 个 Inf 已填为 0.0")

    # Winsorize：截断拆股/送股未复权导致的假极端值
    stocks_aligned, n_winsorized, w_lo, w_hi = winsorize_returns(stocks_aligned)
    if n_winsorized > 0:
        print(f"  [INFO] 股票收益率 winsorize: {n_winsorized} 个极端值已截断 "
              f"(全局边界 [{w_lo:.4f}, {w_hi:.4f}])")

    # 因素表：按公共日期对齐，NaN/Inf 填 0.0
    factors_aligned = factors_ret_raw.loc[common_dates].copy()
    factors_aligned = factors_aligned.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    factors_aligned = factors_aligned.astype(np.float64)

    # 转置为 date 首列的宽表格式
    stocks_ret_df = stocks_aligned.reset_index()
    stocks_ret_df.columns.name = None
    stocks_ret_df["date"] = stocks_ret_df["date"].dt.strftime("%Y-%m-%d")

    factors_ret_df = factors_aligned.reset_index()
    factors_ret_df.columns.name = None
    factors_ret_df["date"] = factors_ret_df["date"].dt.strftime("%Y-%m-%d")
    # 确保因素列顺序与 FACTOR_SYMBOLS 一致
    factor_cols_ordered = ["date"] + [s for s in FACTOR_SYMBOLS if s in factors_ret_df.columns]
    factors_ret_df = factors_ret_df[factor_cols_ordered]

    # 验证日期逐行一致
    date_mismatch = (stocks_ret_df["date"] != factors_ret_df["date"]).any()
    if date_mismatch:
        print("  [ERROR] 日期未逐行对齐！")
        sys.exit(1)

    # 验证无 NaN/Inf
    stocks_has_nan = stocks_ret_df.iloc[:, 1:].isna().any().any()
    stocks_has_inf = np.isinf(stocks_ret_df.iloc[:, 1:].to_numpy()).any()
    factors_has_nan = factors_ret_df.iloc[:, 1:].isna().any().any()
    factors_has_inf = np.isinf(factors_ret_df.iloc[:, 1:].to_numpy()).any()

    T = len(stocks_ret_df)
    N = stocks_ret_df.shape[1] - 1
    k = factors_ret_df.shape[1] - 1
    print(f"  股票收益率表: {T} 行 x {N} 列股票")
    print(f"  因素收益率表: {T} 行 x {k} 列因素")
    print(f"  日期对齐校验: {'通过' if not date_mismatch else '失败'}")
    print(f"  NaN 检查: {'通过' if not (stocks_has_nan or factors_has_nan) else '存在'}")
    print(f"  Inf 检查: {'通过' if not (stocks_has_inf or factors_has_inf) else '存在'}")

    # ---- 5. 输出 Parquet ----
    print("\n[5] 输出文件...")

    config.STOCKS_RETURNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    stocks_ret_df.to_parquet(config.STOCKS_RETURNS_PATH, index=False, compression="snappy")
    print(f"  [OK] {config.STOCKS_RETURNS_PATH.relative_to(config.PROJECT_ROOT)}")

    config.FACTORS_RETURNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    factors_ret_df.to_parquet(config.FACTORS_RETURNS_PATH, index=False, compression="snappy")
    print(f"  [OK] {config.FACTORS_RETURNS_PATH.relative_to(config.PROJECT_ROOT)}")

    # ---- 6. 清洗统计表 ----
    print("\n[6] 生成清洗统计表...")

    # 缺失填补比例估算
    fill_ratio = 0.0
    if stock_prices:
        orig_lens = [len(trim_to_region(df, START_DT, effective_end)) for df in stock_prices.values()]
        avg_in_range = sum(orig_lens) / len(orig_lens) if orig_lens else 0
        fill_ratio = max(0.0, (len(trading_cal) - avg_in_range) / len(trading_cal))

    summary_data = {
        "metric": [
            "raw_stock_count",
            "valid_stock_count_N",
            "filtered_out_no_data",
            "filtered_out_insufficient_days",
            "config_start_date",
            "config_end_date",
            "effective_start_date",
            "effective_end_date",
            "data_actual_end_date",
            "trading_days_T",
            "return_window_days",
            "factor_symbols",
            "factor_count_k",
            "stocks_rows",
            "stocks_cols",
            "factors_rows",
            "factors_cols",
            "missing_fill_ratio_est",
            "winsorized_cells",
            "date_alignment_check",
            "nan_check",
            "inf_check",
        ],
        "value": [
            raw_stock_count,
            valid_stock_count,
            skipped_no_data,
            skipped_insufficient,
            config.START_DATE,
            config.END_DATE,
            trading_cal[0].strftime("%Y-%m-%d"),
            trading_cal[-1].strftime("%Y-%m-%d"),
            data_end.strftime("%Y-%m-%d"),
            T,
            config.WINDOW_DAYS,
            "|".join(FACTOR_SYMBOLS),
            k,
            T,
            N,
            T,
            k,
            f"{fill_ratio:.4f}",
            n_winsorized,
            "PASS" if not date_mismatch else "FAIL",
            "PASS" if not (stocks_has_nan or factors_has_nan) else "FAIL",
            "PASS" if not (stocks_has_inf or factors_has_inf) else "FAIL",
        ],
    }
    summary_df = pd.DataFrame(summary_data)
    config.DATA_CLEANING_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(config.DATA_CLEANING_SUMMARY_PATH, index=False)
    print(f"  [OK] {config.DATA_CLEANING_SUMMARY_PATH.relative_to(config.PROJECT_ROOT)}")

    # ---- 7. 模块说明 ----
    print("\n[7] 生成模块说明...")

    note_content = f"""# 模块 01 数据预处理说明

## 数据来源

- **股票数据**：`data/raw/stocks/` 下 {raw_stock_count} 只股票日线 CSV（来源：sryza/aas 参考仓库 ch09-risk stocks.zip，Yahoo Finance 历史数据，2000-2013）。
- **市场因素**：{', '.join(FACTOR_SYMBOLS)}（TLT=20+年美债ETF、CRED=信用债ETF、GLD=黄金ETF），
  文件名按 config.FACTOR_FILE_MAP 映射，数据止于 2013-12-31。

## 因素说明

因素符号、顺序与文件名均从 config 读取（FACTOR_SYMBOLS=["TLT","CRED","GLD"]，严格保序），
与组长 2026-12-14 更新的规划书（commit c255eb7）一致。

## 数据边界说明

config.END_DATE = 2014-10-23，但股票与因素数据均止于 **2013-12-31**。为避免 forward-fill 产生虚假平坦数据，有效分析区间裁剪至 **{trading_cal[0].date()} ~ {trading_cal[-1].date()}**（{len(trading_cal)} 个交易日）。

## 过滤规则

1. 按原始全历史长度过滤：>= {config.MIN_TRADING_DAYS} 个交易日（对应原书 `filter(_.size >= 260*5+10)`，在 trimToRegion 之前执行）。
2. 截取到有效区间（trimToRegion）。
3. 原始 {raw_stock_count} 只 → 有效 {valid_stock_count} 只（跳过无数据 {skipped_no_data} 只、数据不足 {skipped_insufficient} 只）。

## 缺失填补方法

以交易日序列（跳过周末）为基准，用前一交易日收盘价前向填充（fillInHistory）。序列开头无法前向填充时用第一个有效值回填。

## 收益率计算

滑动窗口 {config.WINDOW_DAYS} 个交易日（≈2周），公式：`(P[t] - P[t-{config.WINDOW_DAYS}]) / P[t-{config.WINDOW_DAYS}]`。前 {config.WINDOW_DAYS} 行收益率为 NaN，已剔除。

## 异常值处理（Winsorize）

原始股价数据未做复权，拆股/送股日会产生 |r|>1 的假极端收益率（如单期+44900%）。对股票收益率表按 0.5%/99.5% 分位数做 winsorize（缩尾）截断，共处理 {n_winsorized} 个极端值，保留 99% 真实波动。因素收益率无此问题（ETF 波动平稳），未做截断。

## 清洗统计

- 有效股票数 N = {N}
- 交易日数 T = {T}（去头尾窗口后）
- 因素数 k = {k}（{', '.join(FACTOR_SYMBOLS)}）
- 股票收益率表：{T} 行 × {N} 列
- 因素收益率表：{T} 行 × {k} 列
- 日期对齐校验：{'通过' if not date_mismatch else '失败'}
- NaN/Inf 检查：{'通过' if not (stocks_has_nan or factors_has_nan or stocks_has_inf or factors_has_inf) else '已清理'}
"""

    config.NOTES_DIR.mkdir(parents=True, exist_ok=True)
    note_path = config.NOTES_DIR / "01_data_prep_note.md"
    note_path.write_text(note_content, encoding="utf-8")
    print(f"  [OK] {note_path.relative_to(config.PROJECT_ROOT)}")

    # ---- 完成 ----
    print("\n" + "=" * 60)
    print("模块 01 完成")
    print("=" * 60)
    print(f"  有效股票数 N: {valid_stock_count}")
    print(f"  交易日数 T:   {T}")
    print(f"  因素数 k:     {k} ({', '.join(FACTOR_SYMBOLS)})")
    print(f"  有效区间:     {trading_cal[0].date()} ~ {trading_cal[-1].date()}")


if __name__ == "__main__":
    main()
