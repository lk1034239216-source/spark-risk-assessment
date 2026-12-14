"""
全局常量、超参数与接口路径配置（全员只读共享）。

注意：
1. 本文件由组长在阶段 1（Day 1–2）锁定，除组长外任何成员禁止修改全局参数。
2. 所有模块必须统一从 `src.config` 导入常量与路径，严禁在业务脚本中硬编码。
"""

from pathlib import Path
from typing import Final, List

# ==============================================================================
# 1. 工程目录与接口契约路径（Data Contracts）
# ==============================================================================
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

SRC_DIR: Final[Path] = PROJECT_ROOT / "src"
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
RAW_STOCKS_DIR: Final[Path] = RAW_DATA_DIR / "stocks"
RAW_FACTORS_DIR: Final[Path] = RAW_DATA_DIR / "factors"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

ARTIFACTS_DIR: Final[Path] = PROJECT_ROOT / "artifacts"
MODELS_DIR: Final[Path] = ARTIFACTS_DIR / "models"
TRIALS_DIR: Final[Path] = ARTIFACTS_DIR / "trials"

OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"
FIGURES_DIR: Final[Path] = OUTPUTS_DIR / "figures"
TABLES_DIR: Final[Path] = OUTPUTS_DIR / "tables"
NOTES_DIR: Final[Path] = OUTPUTS_DIR / "notes"

REPORT_DIR: Final[Path] = PROJECT_ROOT / "report"
REPORT_FIGURES_DIR: Final[Path] = REPORT_DIR / "figures"

# 接口 A & B：清洗对齐后的收益率宽表（成员 1 输出 -> 成员 2, 4, 5 输入）
STOCKS_RETURNS_PATH: Final[Path] = PROCESSED_DATA_DIR / "stocks_returns.parquet"
FACTORS_RETURNS_PATH: Final[Path] = PROCESSED_DATA_DIR / "factors_returns.parquet"

# 接口 C & D：模型参数与统计量（成员 2 输出 -> 成员 3, 4, 5, 6 输入）
FACTOR_WEIGHTS_PATH: Final[Path] = MODELS_DIR / "factor_weights.npy"
SYMBOLS_PATH: Final[Path] = MODELS_DIR / "symbols.json"
FACTOR_MEANS_PATH: Final[Path] = MODELS_DIR / "factor_means.npy"
FACTOR_COV_PATH: Final[Path] = MODELS_DIR / "factor_cov.npy"

# 接口 E：模拟试验样本与风险测度指标（成员 3 输出 -> 成员 4, 5, 6 输入）
TRIALS_PATH: Final[Path] = TRIALS_DIR / "trials.parquet"
VAR_CVAR_SUMMARY_PATH: Final[Path] = TABLES_DIR / "var_cvar_summary.json"

# 接口 F & 各模块统计汇总报表（成员 1, 2, 4, 5, 6 输出 -> 组长汇总入报告）
DATA_CLEANING_SUMMARY_PATH: Final[Path] = TABLES_DIR / "data_cleaning_summary.csv"
FACTOR_CORRELATION_PATH: Final[Path] = TABLES_DIR / "factor_correlation.csv"
OLS_VALIDATION_SUMMARY_PATH: Final[Path] = TABLES_DIR / "ols_validation_summary.csv"
EVAL_BACKTEST_SUMMARY_PATH: Final[Path] = TABLES_DIR / "eval_backtest_summary.json"
MODEL_IMPROVEMENT_SUMMARY_PATH: Final[Path] = TABLES_DIR / "model_improvement_summary.json"
BENCHMARK_RESULTS_PATH: Final[Path] = TABLES_DIR / "benchmark_results.csv"

# ==============================================================================
# 2. 全局固定业务与实验参数（严禁个人脚本内私自覆写）
# ==============================================================================
START_DATE: Final[str] = "2008-12-31"  # 5 年历史回测起始日期（闭区间，匹配离线包）
END_DATE: Final[str] = "2013-12-31"    # 5 年历史回测截止日期（闭区间，匹配离线包共同末日）
MIN_TRADING_DAYS: Final[int] = 1250    # 单只股票最低有效交易日阈值（5年 * ~250交易日）

# 3 大市场因素代码（k=3，严格保序：20+年美债ETF、美国信用债ETF、黄金ETF）
FACTOR_SYMBOLS: Final[List[str]] = ["TLT", "CRED", "GLD"]
FACTOR_FILE_MAP: Final[dict[str, str]] = {
    "TLT": "NASDAQ%3ATLT.csv",
    "CRED": "NYSEARCA%3ACRED.csv",
    "GLD": "NYSEARCA%3AGLD.csv",
}
NUM_FACTORS: Final[int] = len(FACTOR_SYMBOLS)
NUM_FEATURES: Final[int] = 3 * NUM_FACTORS + 1  # 10 = 1(截距) + 3(平方) + 3(平方根) + 3(原始)

WINDOW_DAYS: Final[int] = 10           # 两周持有期滑动窗口跨度（10 个连续交易日）
BASE_SEED: Final[int] = 1496           # 蒙特卡罗伪随机数发生器基准种子
PARALLELISM: Final[int] = 100          # Spark RDD/DataFrame 基准并行分区数
NUM_TRIALS: Final[int] = 1_000_000     # 终期锁数总试验次数（中期联调可用 100_000）
MIDTERM_NUM_TRIALS: Final[int] = 100_000
ALPHA: Final[float] = 0.05             # 风险置信分位数阈值（5% VaR / 5% CVaR）

# Bootstrap 与回测参数
BOOTSTRAP_ITERATIONS: Final[int] = 100

# ==============================================================================
# 3. 并行开发标准 Mock 约定参数（阶段 2 供成员 2–6 独立调试使用）
# ==============================================================================
MOCK_NUM_STOCKS: Final[int] = 100      # N = 100
MOCK_NUM_DAYS: Final[int] = 1250       # T = 1250
MOCK_NUM_FACTORS: Final[int] = 3       # k = 3
MOCK_NUM_TRIALS: Final[int] = 10_000   # M = 10000

# ==============================================================================
# 4. 统一可视化图表规范（300 DPI + 无衬线中文字体）
# ==============================================================================
FIGURE_DPI: Final[int] = 300
SANS_SERIF_FONTS: Final[List[str]] = [
    "SimHei",
    "Source Han Sans SC",
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "PingFang SC",
    "DejaVu Sans",
]


def ensure_project_dirs() -> None:
    """确保所有标准数据、模型、输出与报告目录均存在。"""
    for directory in (
        RAW_DATA_DIR,
        RAW_STOCKS_DIR,
        RAW_FACTORS_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        TRIALS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        NOTES_DIR,
        REPORT_FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
