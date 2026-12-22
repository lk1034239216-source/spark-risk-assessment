# 模块 06 Spark 性能压测与收敛性分析说明

## 实验设置
- 数据与模型：成员 2 真实拟合模型参数（N=1806，k=3，因素 TLT/CRED/GLD）；factor_weights 形状 (1806, 10)、factor_means 形状 (3,)、factor_cov 形状 (3, 3)。本次为终版真实数据重跑。
- 测试环境（2026-12-22）：LENOVO 83DF，Intel Core i9-14900HX（24 个物理核 / 32 个逻辑线程），16 GB 内存，Windows 11 家庭版 10.0.26300；Python 3.13.7、PySpark 3.5.10、OpenJDK 17.0.18；Spark master=local[4]（4 个并发任务槽，与成员 3 百万次锁数口径一致，用于控制 16 GB 内存下 N=1806 的峰值占用），并行度为 RDD 分区数。
- 模式对比与并行度实验：试验次数 M=100,000；并行度档位 (4, 16, 64, 100)；Spark 模式在 M=100,000 下的数据见 `benchmark_results.csv`。
- 规模实验：M=(10000, 100000, 1000000)，并行度=100。耗时均不含 SparkSession 创建时间；`spark_numpy` 直接调用成员 3 的 `run_monte_carlo_simulation` 并取 `save_trials=False`。
- 误差收敛：用同模型单机生成 2,000,000 次未舍入参考样本，每个规模做 100 次 Bootstrap，报告 VaR/CVaR 相对标准误；不使用成员 3 返回值的小数舍入结果，避免舍入噪声主导 1e-4 量级误差。

## 主要结果
- 模式对比（M=100,000）：单机纯 Python 循环 70.82 s，Spark 循环 25.38 s，Spark + NumPy 向量化 3.01 s；本次真实规模下最快的是 `spark_numpy`。
- 并行度实验（M=100,000）：本机最快档位为并行度 4（3.01 s）；最大档位 100 时 72.65 s，说明本机在当前规模下 Spark 任务与 Python worker 启动开销仍不可忽略。
- 规模实验：M=10,000 / 100,000 / 1,000,000 的 Spark 耗时分别为 67.42 / 72.65 / 69.56 s。
- 备注：此前本机尝试并行度 200 时多次触发 Python worker 回连超时，因此终版并行度扫描沿用 4/16/64/100 档位，以默认 PARALLELISM=100 为上限。
- VaR 相对标准误从 0.0172 降至 0.0015，log-log 斜率约为 -0.53；CVaR 相对标准误从 0.0163 降至 0.0013，斜率约为 -0.54，与 1/sqrt(n) 理论收敛趋势一致。
- 产物：`outputs/tables/benchmark_results.csv`、`outputs/figures/benchmark_runtime.png`、`outputs/figures/var_convergence.png`、`outputs/figures/spark_ui_dag_stages.png`（Spark UI 截图从实际运行中的 Spark Web UI 截取）。

## 复现
```bash
python -m src.06_benchmark
```
