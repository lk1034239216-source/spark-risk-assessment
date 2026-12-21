# 模块 06 Spark 性能压测与收敛性分析说明

## 实验设置
- 模型：阶段 2 Mock 因子模型参数（N=100，k=3）；真实清洗数据与成员 2 的模型合入后需要重跑本模块。
- 模式对比与并行度实验：试验次数 M=100,000；并行度档位 (4, 16, 64, 100)；Spark 模式在 M=100,000 下的数据见 `benchmark_results.csv`。
- 规模实验：M=(10000, 100000, 1000000)，并行度=100。耗时均不含 SparkSession 创建时间；`spark_numpy` 直接调用成员 3 的 `run_monte_carlo_simulation` 并取 `save_trials=False`。
- 误差收敛：用同模型单机生成 2,000,000 次未舍入参考样本，每个规模做 100 次 Bootstrap，报告 VaR/CVaR 相对标准误；不使用成员 3 返回值的小数舍入结果，避免舍入噪声主导 1e-4 量级误差。

## 主要结果
- 模式对比（M=100,000）：单机纯 Python 循环 7.32 s，Spark 循环 8.38 s，Spark + NumPy 向量化 3.14 s；本次 Mock 规模下最快的是 `spark_numpy`。
- 并行度实验（M=100,000）：本机最快档位为并行度 4（3.14 s）；最大档位 100 时 70.18 s，说明本机小规模下 Spark 任务与 Python worker 启动开销不可忽略。
- 规模实验：M=10,000 / 100,000 / 1,000,000 的 Spark 耗时分别为 63.14 / 70.18 / 63.84 s。
- 备注：本机尝试并行度 200 时触发 Python worker 回连超时，故最终并行度扫描以默认 PARALLELISM=100 为最高档位。
- VaR 相对标准误从 0.0041 降至 0.0004，log-log 斜率约为 -0.52；CVaR 相对标准误从 0.0046 降至 0.0005，斜率约为 -0.48，与 1/sqrt(n) 理论收敛趋势一致。
- 产物：`outputs/tables/benchmark_results.csv`、`outputs/figures/benchmark_runtime.png`、`outputs/figures/var_convergence.png`、`outputs/figures/spark_ui_dag_stages.png`（Spark UI 截图从实际运行中的 Spark Web UI 截取）。

## 复现
```bash
python -m src.06_benchmark
```
