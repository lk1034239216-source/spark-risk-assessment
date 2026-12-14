"""
阶段 1 环境与 PySpark 连通性自检脚本（全员通用）。

用途：
    1. 校验 Python 版本 (>= 3.10) 与全局依赖库安装情况；
    2. 校验 `src.config` 导入与目录结构完整性；
    3. 启动本地 PySpark 会话，验证 RDD mapPartitions + NumPy 协同及 Parquet 读写。

运行方式（在仓库根目录执行）：
    python -m scripts.test_env
"""

import importlib
import sys
import tempfile
from pathlib import Path

from src import config


REQUIRED_PACKAGES = [
    ("numpy", "1.24.0"),
    ("pandas", "2.0.0"),
    ("pyarrow", "12.0.0"),
    ("scipy", "1.10.0"),
    ("sklearn", "1.2.0"),
    ("matplotlib", "3.7.0"),
    ("seaborn", "0.12.0"),
    ("yfinance", "0.2.28"),
    ("pyspark", "3.4.0"),
]


def _parse_version(ver_str: str) -> tuple:
    parts = []
    for item in ver_str.split(".")[:3]:
        digits = "".join(ch for ch in item if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def check_python_and_packages() -> bool:
    print("=== 1. 检查 Python 与核心依赖库 ===")
    ok = True
    py_ver = sys.version_info
    print(f"Python 版本: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if (py_ver.major, py_ver.minor) < (3, 10):
        print("[FAIL] 需要 Python 3.10 及以上版本")
        ok = False

    for pkg_name, min_ver in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg_name)
            ver = getattr(mod, "__version__", "unknown")
            status = "PASS"
            if ver != "unknown" and _parse_version(ver) < _parse_version(min_ver):
                status = "WARN"
            print(f"[{status}] {pkg_name:<12} 已安装版本={ver} (要求 >= {min_ver})")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {pkg_name:<12} 导入失败: {exc}")
            ok = False

    return ok


def check_fonts() -> None:
    print("\n=== 2. 检查无衬线中文字体可用性 ===")
    try:
        from matplotlib import font_manager

        available = {f.name for f in font_manager.fontManager.ttflist}
        matched = [f for f in config.SANS_SERIF_FONTS if f in available]
        if matched:
            print(f"[PASS] 检测到可用字体: {matched}")
        else:
            print(f"[WARN] 未检测到预设中文字体 {config.SANS_SERIF_FONTS}，绘图中文可能显示为方框")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 字体检查跳过: {exc}")


def check_pyspark_smoke() -> bool:
    print("\n=== 3. 检查 PySpark 驱动与 Parquet 读写 ===")
    try:
        import numpy as np
        from pyspark.sql import SparkSession
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] 无法导入 PySpark 或 NumPy: {exc}")
        return False

    spark = None
    try:
        spark = (
            SparkSession.builder.appName("RiskAssessmentEnvCheck")
            .master("local[2]")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")

        def sample_partition(iterator):
            seeds = list(iterator)
            if not seeds:
                return iter([])
            rng = np.random.default_rng(config.BASE_SEED + seeds[0])
            vals = rng.normal(0.0, 0.02, size=5)
            return iter([(float(v),) for v in vals])

        rdd = spark.sparkContext.parallelize(range(2), numSlices=2)
        rows = rdd.mapPartitions(sample_partition).collect()
        assert len(rows) == 10, f"预期收集 10 条样本，实际 {len(rows)}"

        with tempfile.TemporaryDirectory() as tmp_dir:
            pq_path = str(Path(tmp_dir) / "smoke_test.parquet")
            df = spark.createDataFrame(rows, schema=["trial_return"])
            df.write.mode("overwrite").parquet(pq_path)
            loaded = spark.read.parquet(pq_path)
            assert loaded.count() == 10

        print(f"[PASS] Spark {spark.version} 本地模式、mapPartitions+NumPy 与 Parquet 读写测试通过")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] PySpark 冒烟测试失败: {exc}")
        return False
    finally:
        if spark is not None:
            spark.stop()


def main() -> int:
    config.ensure_project_dirs()
    pkg_ok = check_python_and_packages()
    check_fonts()
    spark_ok = check_pyspark_smoke()

    print("\n=== 环境自检结论 ===")
    if pkg_ok and spark_ok:
        print("全部核心检查通过，可进入阶段 2 并行开发。")
        return 0
    print("存在未通过项，请根据上方提示修复环境后重新运行。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
