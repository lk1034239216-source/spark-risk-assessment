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

运行方式：
    python -m src.01_data_prep
"""

from src import config


def main() -> None:
    """数据预处理主流程入口。"""
    config.ensure_project_dirs()
    # TODO (成员 1): 实现数据获取、过滤 (>= MIN_TRADING_DAYS)、trimToRegion、
    # fillInHistory、WINDOW_DAYS 滑动窗口收益率计算、日期对齐校验与 Parquet 导出。
    raise NotImplementedError("成员 1 待实现：src/01_data_prep.py")


if __name__ == "__main__":
    main()
