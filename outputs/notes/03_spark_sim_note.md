# 模块 03 · PySpark 分布式蒙特卡罗模拟与 VaR / CVaR

本次已切换为成员 2 真实拟合参数：N=1806 只股票、k=3 个因素（TLT/CRED/GLD），权重矩阵 (1806,10)、因素均值 (3,)、协方差 (3,3)。在 `NUM_TRIALS=1_000_000`、`BASE_SEED=1496`、`PARALLELISM=100`、`α=0.05` 下完成百万次锁数。

模拟得到等权组合两周收益率的 **5% VaR=-0.0302、5% CVaR=-0.0403**，满足 `CVaR ≤ VaR < 0`：即两周收益跌破 -3.02% 的概率约为 5%，而最差 5% 情形的平均收益约为 -4.03%。本次分布式模拟与风险指标计算耗时 103.86 秒（本地 `local[4]`、100 个分区）；`artifacts/trials/trials.parquet` 恰为 1,000,000 行、单列 `trial_return`，无 NaN/Inf，回报分布见 `outputs/figures/monte_carlo_return_hist.png`。

可复现性方面，权重、均值与协方差经 Broadcast 下发，第 p 个分区使用 `BASE_SEED+p` 派生独立确定性种子，分区内一次性抽样并以矩阵乘算完成全部标的估值；同种子重复运行的 VaR/CVaR 一致。trials 供成员 4 回测与成员 5 改进实验使用，核心函数另以 `save_trials=False` 供成员 6 压测复用。

Windows 本地缺少 Hadoop 原生库时，Spark 会在 parquet 作业提交阶段抛出 `NativeIO$Windows.access0`；脚本在保留 Spark 分布式抽样、聚合与分位计算的前提下，自动回退为 collect + pyarrow 写出 schema 完全一致的单列 parquet，集群环境仍优先使用 Spark 原生写出。复现命令：`python -m src.03_spark_sim`。
