"""
模块 01：数据获取、清洗与时间序列对齐（负责人：成员 1）。

输入：
    - src.config 全局常量与路径
    - data/raw/stocks/*.csv        原始股票日线 CSV（Date,Open,High,Low,Close,Volume）
    - data/raw/fred_*.csv          已下载的市场因素 CSV（FRED 源）
    - data/raw/GSPC.csv            标普500 因素 CSV（需手动提供，见下方说明）

输出（接口 A / B 与统计摘要）：
    - data/processed/stocks_returns.parquet   首列 date 升序 + N 列股票 float64，无 NaN/Inf
    - data/processed/factors_returns.parquet  首列 date 对齐 + 4 列按 FACTOR_SYMBOLS 顺序 float64
    - outputs/tables/data_cleaning_summary.csv
    - outputs/notes/01_data_prep_note.md

运行方式（仓库根目录）：
    python -m src.01_data_prep

数据源说明：
    - 股票数据：data/raw/stocks/ 下的 CSV（来自 sryza/aas 参考仓库 stocks.zip，2972 只）
    - 因素数据：
        ^IXIC -> data/raw/fred_^IXIC.csv (FRED NASDAQCOM)
        ^TYX  -> data/raw/fred_^TYX.csv  (FRED DGS30)
        ^FVX  -> data/raw/fred_^FVX.csv  (FRED DGS5)
        ^GSPC -> data/raw/GSPC.csv       (需手动提供，格式：Date,Close 或 observation_date,SP500)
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
# 常量
# ==============================================================================
STOCKS_RAW_DIR: Path = config.RAW_DATA_DIR / "stocks"

# FRED 因素文件映射：config symbol -> (本地文件名, FRED 序列名)
FRED_FACTOR_FILES: Dict[str, Tuple[str, str]] = {
    "^IXIC": ("fred_^IXIC.csv", "NASDAQCOM"),
    "^TYX":  ("fred_^TYX.csv",  "DGS30"),
    "^FVX":  ("fred_^FVX.csv",  "DGS5"),
}

# ^GSPC 需要手动提供的文件（用户放置于 data/raw/GSPC.csv）
GSPC_LOCAL_FILE: str = "GSPC.csv"

START_DT = datetime.strptime(config.START_DATE, "%Y-%m-%d")
END_DT   = datetime.strptime(config.END_DATE,   "%Y-%m-%d")


# ==============================================================================
# 日期解析
# ==============================================================================
def _parse_stock_date(s: str) -> Optional[datetime]:
    """解析股票 CSV 日期，格式如 '31-Dec-13'。"""
    for fmt in ("%d-%b-%y", "%d-%b-%Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


def _parse_fred_date(s: str) -> Optional[datetime]:
    """解析 FRED CSV 日期，格式如 '2009-10-23'。"""
    try:
        return datetime.strptime(s.strip(), "%Y-%m-%d")
    except ValueError:
        return None


# ==============================================================================
# 数据加载
# ==============================================================================
def load_stock_csv(path: Path) -> Optional[pd.DataFrame]:
    """
    加载单只股票 CSV，返回升序排列的 DataFrame（index=date, col='close'）。
    股票 CSV 格式：Date,Open,High,Low,Close,Volume（降序）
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
    df = df.sort_values("date").set_index("date")
    # 去重（保留最后出现的）
    df = df[~df.index.duplicated(keep="last")]
    return df


def load_fred_csv(path: Path, value_col: str) -> Optional[pd.DataFrame]:
    """
    加载 FRED CSV，返回升序 DataFrame（index=date, col='close'）。
    FRED CSV 格式：observation_date,VALUE（升序）
    """
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    if df.empty:
        return None

    # FRED 文件列名可能是 observation_date 或序列名
    date_col = df.columns[0]
    val_col = df.columns[1] if len(df.columns) > 1 else None
    if val_col is None:
        return None

    df["date"] = df[date_col].apply(_parse_fred_date)
    df = df.dropna(subset=["date"])
    if df.empty:
        return None

    # 值列可能有 "." 表示缺失
    df["close"] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[["date", "close"]].sort_values("date").set_index("date")
    df = df[~df.index.duplicated(keep="last")]
    return df


def load_gspc_csv(path: Path) -> Optional[pd.DataFrame]:
    """
    加载用户提供的标普500 CSV。
    支持格式：
      - Date,Close（Yahoo 风格）
      - observation_date,SP500（FRED 风格）
      - Date,Open,High,Low,Close,Volume（完整 Yahoo 风格）
    """
    if not path.exists():
        return None

    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    if df.empty:
        return None

    # 自动识别日期列和收盘价列
    date_col = None
    close_col = None
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ("date", "observation_date"):
            date_col = c
        elif cl in ("close", "adj close", "sp500", "value"):
            close_col = c

    if date_col is None or close_col is None:
        # 尝试按位置：第一列日期，找含 Close 的列
        date_col = df.columns[0]
        for c in df.columns:
            if "close" in c.lower():
                close_col = c
                break
        if close_col is None and len(df.columns) >= 5:
            close_col = df.columns[4]  # 通常 Close 在第5列

    if date_col is None or close_col is None:
        return None

    # 尝试多种日期格式
    def try_parse(s):
        for fmt in ("%Y-%m-%d", "%d-%b-%y", "%d-%b-%Y", "%m/%d/%Y"):
            try:
                return datetime.strptime(str(s).strip(), fmt)
            except ValueError:
                continue
        return None

    df["date"] = df[date_col].apply(try_parse)
    df = df.dropna(subset=["date"])
    if df.empty:
        return None

    df["close"] = pd.to_numeric(df[close_col], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[["date", "close"]].sort_values("date").set_index("date")
    df = df[~df.index.duplicated(keep="last")]
    return df


# ==============================================================================
# 清洗：trimToRegion + fillInHistory
# ==============================================================================
def trim_to_region(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    """截取到 [start, end] 闭区间（对应原书 trimToRegion）。"""
    return df.loc[(df.index >= start) & (df.index <= end)]


def fill_in_history(df: pd.DataFrame, full_range: pd.DatetimeIndex) -> pd.DataFrame:
    """
    用前一交易日收盘价填充缺失日期（对应原书 fillInHistory）。
    跳过周末：full_range 只含交易日（由调用方保证）。
    """
    df = df.reindex(full_range)
    df["close"] = df["close"].ffill()
    return df


def build_trading_calendar(start: datetime, end: datetime) -> pd.DatetimeIndex:
    """生成 [start, end] 的交易日序列（跳过周末），作为统一对齐基准。"""
    return pd.bdate_range(start=start, end=end)


# ==============================================================================
# 收益率计算
# ==============================================================================
def compute_returns(prices: pd.Series, window: int) -> pd.Series:
    """
    计算 window 日滑动收益率：(P[t] - P[t-window]) / P[t-window]。
    返回与 prices 等长的序列，前 window 个为 NaN。
    """
    prev = prices.shift(window)
    ret = (prices - prev) / prev
    return ret


# ==============================================================================
# 主流程
# ==============================================================================
def main() -> None:
    config.ensure_project_dirs()

    print("=" * 60)
    print("模块 01：数据获取、清洗与时间序列对齐")
    print("=" * 60)

    # ---- 1. 构建统一交易日基准 ----
    trading_cal = build_trading_calendar(START_DT, END_DT)
    print(f"\n[1] 交易日基准: {config.START_DATE} ~ {config.END_DATE}, "
          f"共 {len(trading_cal)} 个交易日")

    # ---- 2. 加载市场因素 ----
    print("\n[2] 加载市场因素...")
    factor_prices: Dict[str, pd.DataFrame] = {}

    # 2a. FRED 因素（已下载）
    for symbol, (filename, fred_name) in FRED_FACTOR_FILES.items():
        fpath = config.RAW_DATA_DIR / filename
        if not fpath.exists():
            print(f"  [WARN] 缺失: {fpath}，请先下载 FRED {fred_name} 数据")
            continue
        df = load_fred_csv(fpath, fred_name)
        if df is None or df.empty:
            print(f"  [WARN] 加载失败: {filename}")
            continue
        df = trim_to_region(df, START_DT, END_DT)
        df = fill_in_history(df, trading_cal)
        factor_prices[symbol] = df
        print(f"  [OK] {symbol} ({fred_name}): {len(df)} rows, "
              f"range [{df.index[0].date()}, {df.index[-1].date()}]")

    # 2b. ^GSPC（用户手动提供）
    gspc_path = config.RAW_DATA_DIR / GSPC_LOCAL_FILE
    if gspc_path.exists():
        df = load_gspc_csv(gspc_path)
        if df is not None and not df.empty:
            df = trim_to_region(df, START_DT, END_DT)
            df = fill_in_history(df, trading_cal)
            factor_prices["^GSPC"] = df
            print(f"  [OK] ^GSPC: {len(df)} rows, "
                  f"range [{df.index[0].date()}, {df.index[-1].date()}]")
        else:
            print(f"  [WARN] ^GSPC 文件存在但加载失败: {gspc_path}")
    else:
        print(f"  [MISSING] ^GSPC 数据文件不存在: {gspc_path}")
        print(f"            请将标普500数据保存为 {gspc_path} 后重新运行")

    # 检查因素完整性
    missing_factors = [s for s in config.FACTOR_SYMBOLS if s not in factor_prices]
    if missing_factors:
        print(f"\n  [ERROR] 缺失因素: {missing_factors}")
        print(f"  请提供缺失数据后重新运行。当前仅处理 {len(factor_prices)}/{len(config.FACTOR_SYMBOLS)} 个因素。")
        # 不中断，但记录到 summary
    else:
        print(f"\n  [OK] 全部 {len(config.FACTOR_SYMBOLS)} 个因素加载完成")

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
        df = load_stock_csv(fpath)
        if df is None or df.empty:
            skipped_no_data += 1
            continue

        # ① 按【原始全历史】长度过滤（对应原书 filter(_.size >= 260*5+10)）
        #    注意：必须在 trimToRegion 之前判断，否则数据止于 2013 的股票会被误杀
        if len(df) < config.MIN_TRADING_DAYS:
            skipped_insufficient += 1
            continue

        # ② 截取到 [START_DATE, END_DATE]（trimToRegion）
        df = trim_to_region(df, START_DT, END_DT)

        # ③ 填充缺失交易日（fillInHistory）
        df = fill_in_history(df, trading_cal)

        # 检查填充后是否仍有 NaN（开头可能无法 ffill）
        nan_count = df["close"].isna().sum()
        if nan_count > 0:
            # 用第一个有效值回填开头
            first_valid = df["close"].dropna()
            if first_valid.empty:
                skipped_insufficient += 1
                continue
            df["close"] = df["close"].fillna(first_valid.iloc[0])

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

    # 因素收益率宽表（严格按 FACTOR_SYMBOLS 顺序）
    factor_ret_dict: Dict[str, pd.Series] = {}
    for symbol in config.FACTOR_SYMBOLS:
        if symbol not in factor_prices:
            print(f"  [WARN] 因素 {symbol} 缺失，跳过")
            continue
        df = factor_prices[symbol]
        ret = compute_returns(df["close"], config.WINDOW_DAYS)
        factor_ret_dict[symbol] = ret

    factors_ret_raw = pd.DataFrame(factor_ret_dict)
    factors_ret_raw.index.name = "date"

    # ---- 日期对齐：取公共日期基准，缺收益位置填 0.0（不剔行）----
    # 因素表日期是完整基准（已 fillInHistory），股票表以此为基准对齐
    common_dates = factors_ret_raw.index.intersection(stocks_ret_raw.index)
    common_dates = common_dates.sort_values()
    # 去掉前 WINDOW_DAYS 行（收益率需要窗口）
    common_dates = common_dates[config.WINDOW_DAYS:]

    print(f"  公共日期数: {len(common_dates)}")

    # 股票表：按公共日期对齐，NaN/Inf 填 0.0
    stocks_aligned = stocks_ret_raw.loc[common_dates].copy()
    nan_count = int(stocks_aligned.isna().sum().sum())
    inf_count = int(np.isinf(stocks_aligned.to_numpy()).sum())
    stocks_aligned = stocks_aligned.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    stocks_aligned = stocks_aligned.astype(np.float64)
    if nan_count > 0 or inf_count > 0:
        print(f"  [INFO] 股票收益率中 {nan_count} 个 NaN + {inf_count} 个 Inf 已填为 0.0")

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
    # 确保因素列顺序严格为 FACTOR_SYMBOLS
    factor_cols_ordered = ["date"] + [s for s in config.FACTOR_SYMBOLS if s in factors_ret_df.columns]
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
    print(f"  股票收益率表: {T} 行 x {stocks_ret_df.shape[1]-1} 列股票")
    print(f"  因素收益率表: {T} 行 x {factors_ret_df.shape[1]-1} 列因素")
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

    # 计算缺失填补比例（估算：交易日基准长度 vs 股票原始平均长度）
    fill_ratio = 0.0
    if stock_prices:
        orig_lens = [len(df) for df in stock_prices.values()]
        avg_orig = sum(orig_lens) / len(orig_lens)
        fill_ratio = max(0.0, (len(trading_cal) - avg_orig) / len(trading_cal))

    summary_data = {
        "metric": [
            "raw_stock_count",
            "valid_stock_count_N",
            "filtered_out_no_data",
            "filtered_out_insufficient_days",
            "start_date",
            "end_date",
            "trading_days_T",
            "return_window_days",
            "factor_count",
            "factors_loaded",
            "factors_missing",
            "missing_fill_ratio_est",
            "stocks_rows",
            "stocks_cols",
            "factors_rows",
            "factors_cols",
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
            T,
            config.WINDOW_DAYS,
            config.NUM_FACTORS,
            len(factor_prices),
            len(missing_factors),
            f"{fill_ratio:.4f}",
            stocks_ret_df.shape[0],
            stocks_ret_df.shape[1] - 1,
            factors_ret_df.shape[0],
            factors_ret_df.shape[1] - 1,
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
- **市场因素**：4 个因素（{', '.join(config.FACTOR_SYMBOLS)}），其中 ^IXIC/^TYX/^FVX 来自 FRED（NASDAQCOM/DGS30/DGS5），^GSPC 由手动提供。

## 过滤规则

1. 截取 {config.START_DATE} ~ {config.END_DATE} 闭区间（trimToRegion）。
2. 过滤历史数据不足 {config.MIN_TRADING_DAYS} 个交易日的股票（MIN_TRADING_DAYS = 260×5+10）。
3. 原始 {raw_stock_count} 只 → 有效 {valid_stock_count} 只（跳过无数据 {skipped_no_data} 只、数据不足 {skipped_insufficient} 只）。

## 缺失填补方法

- 以交易日序列（跳过周末）为基准，用前一交易日收盘价前向填充（fillInHistory）。
- 序列开头无法前向填充时用第一个有效值回填。

## 收益率计算

- 滑动窗口 {config.WINDOW_DAYS} 个交易日（≈2周），公式：`(P[t] - P[t-{config.WINDOW_DAYS}]) / P[t-{config.WINDOW_DAYS}]`。
- 前 {config.WINDOW_DAYS} 行收益率为 NaN，已剔除。

## 清洗统计

- 交易日数 T = {T}（去头尾窗口后）
- 股票收益率表：{stocks_ret_df.shape[0]} 行 × {stocks_ret_df.shape[1]-1} 列
- 因素收益率表：{factors_ret_df.shape[0]} 行 × {factors_ret_df.shape[1]-1} 列
- 日期对齐校验：{'通过' if not date_mismatch else '失败'}
- NaN/Inf 检查：{'通过' if not (nan_mask.any() or inf_mask.any()) else '已清理'}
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
    print(f"  因素加载:     {len(factor_prices)}/{len(config.FACTOR_SYMBOLS)}")
    if missing_factors:
        print(f"  ⚠ 缺失因素:    {missing_factors}")
        print(f"    请提供数据后重新运行以生成完整输出")


if __name__ == "__main__":
    main()
