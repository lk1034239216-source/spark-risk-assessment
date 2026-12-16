# 基于 PySpark 与蒙特卡罗模拟的金融风险评估（VaR / CVaR）

> **团队官方仓库**：<https://github.com/lk1034239216-source/spark-risk-assessment>

本项目为《大数据技术原理与应用》课程设计 **7 人协作工程仓库**（1 名组长 + 6 名开发成员），参考《Spark 高级数据分析》（第 9 章 金融风险分析）与 [sryza/aas `ch09-risk`](https://github.com/sryza/aas)，将原书 Scala + Spark 体系整体迁移至 **Python 3.10+ / PySpark 3.x** 生态，完成历史金融数据清洗对齐、非线性特征工程与批量 OLS 回归、PySpark 分布式蒙特卡罗模拟、Bootstrap 置信区间与 Kupiec POF 回测、模型改进对照实验及 Spark 性能压测分析。

---

## 1. 仓库目录结构

```text
spark-risk-assessment/
├── README.md                          # 项目综述、环境搭建、协作规范与一键复现指引
├── requirements.txt                   # 全局 Python 依赖清单
├── .gitignore                         # 忽略原始大文件、中间模型/模拟产物与临时文件
├── scripts/                           # 组长提供的阶段 1 工具脚本
│   ├── test_env.py                    # 环境与 PySpark 连通性自检脚本
│   └── generate_mock_data.py          # 标准 Mock 数据生成脚本（供并行开发自测）
├── src/                               # 核心业务源码（全员从仓库根目录以 -m 方式运行）
│   ├── __init__.py
│   ├── config.py                      # 全局常量、超参数与接口路径配置（全员只读共享）
│   ├── 01_data_prep.py                # 成员 1：数据获取、清洗对齐与收益率计算
│   ├── 02_modeling.py                 # 成员 2：特征工程、批量 OLS 回归与因素分布
│   ├── 03_spark_sim.py                # 成员 3：PySpark 分布式蒙特卡罗模拟与指标计算
│   ├── 04_evaluation.py               # 成员 4：基准分布可视化、Bootstrap 置信区间与 Kupiec 回测
│   ├── 05_model_improve.py            # 成员 5：模型缺陷分析与改进对照实验（厚尾 t 分布/加权组合）
│   └── 06_benchmark.py                # 成员 6：Spark 并行性能调优与收敛性压测
├── data/                              # 数据资产目录（Git 忽略原始与中间大文件）
│   ├── raw/                           # 离线数据包（stocks/ 与 factors/ 目录）
│   └── processed/                     # 接口 A/B：对齐清洗后的收益率 Parquet 文件
├── artifacts/                         # 中间计算产物与权重矩阵（Git 忽略大文件）
│   ├── models/                        # 接口 C/D：回归系数矩阵、均值向量、协方差矩阵、标的清单
│   └── trials/                        # 接口 E：分布式模拟回报值 Parquet 文件
├── outputs/                           # 交付成果与实验报表（需提交入 Git 供报告整合）
│   ├── figures/                       # 统一 300 DPI 无衬线字体图表（PNG）
│   ├── tables/                        # 接口 E/F 与统计汇总报表（CSV / JSON）
│   └── notes/                         # 各成员模块说明文档（01_~06_*_note.md）
└── report/                            # 最终课程设计报告
    └── figures/                       # 报告排版专用图表索引
```

> **目录纪律**：严禁在仓库根目录或 `src/` 中散落临时测试文件、数据文件或输出图片。

---

## 2. 环境配置与阶段 1 自检

### 2.1 运行环境要求

* **操作系统**：Linux / macOS / Windows（需确保本地或集群已配置 Java 8/11/17 与 Spark 3.x）
* **Python 版本**：`Python >= 3.10`
* **核心依赖**：见 [requirements.txt](requirements.txt)

### 2.2 安装依赖与运行环境自检

```bash
# 1. 创建并激活虚拟环境（推荐）
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. 安装项目依赖
pip install -r requirements.txt

# 3. 运行阶段 1 环境与 PySpark 冒烟测试（必过项）
python -m scripts.test_env
```

自检脚本会校验所有核心依赖包版本、中文字体可用性以及 PySpark `local[2]` 模式下的 `mapPartitions + NumPy` 与 Parquet 读写功能。

---

## 3. 全局固定参数约定（`src/config.py`）

`src/config.py` 已由组长锁定，**全员只读导入使用，严禁在各模块脚本中硬编码自定义取值**：

| 参数常量名 | 固定设定值 | 含义说明 |
| :--- | :--- | :--- |
| `START_DATE` / `END_DATE` | `"2008-12-31"` ～ `"2013-12-31"` | 5 年历史回测起止日期（闭区间，匹配离线数据包） |
| `MIN_TRADING_DAYS` | `1250` | 单只股票最低有效交易日阈值（5 年 * ~250 交易日） |
| `FACTOR_SYMBOLS` | `["TLT", "CRED", "GLD"]` | 3 大市场因素代码（k=3，严格保序：20+年美债ETF、信用债ETF、黄金ETF） |
| `WINDOW_DAYS` | `10` | 两周持有期滑动窗口跨度（10 个连续交易日） |
| `BASE_SEED` | `1496` | 蒙特卡罗伪随机数发生器基准种子 |
| `PARALLELISM` | `100` | Spark 基准并行分区数 |
| `NUM_TRIALS` | `1000000` | 终期锁数试验次数（中期联调可用 `MIDTERM_NUM_TRIALS = 100000`） |
| `ALPHA` | `0.05` | 风险置信分位数阈值（5% VaR / 5% CVaR） |

---

## 4. 并行开发 Mock 数据与全流程运行指引

### 4.1 阶段 2 并行开发 Mock 数据（成员 2–6）

在成员 1 的真实清洗数据落盘前，成员 2–6 可先生成符合接口规范的标准 Mock 数据（$N=100, T=1250, k=3, M=10000$）进行独立调试：

```bash
python -m scripts.generate_mock_data
# 如需强制覆盖已有文件：python -m scripts.generate_mock_data --force
```

### 4.2 全链路端到端执行命令

所有脚本均在仓库根目录通过 `python -m src.<模块名>` 执行（保证 `from src import config` 正常解析）：

```bash
# Step 1 (成员 1): 数据获取、清洗对齐与两周收益率计算
python -m src.01_data_prep

# Step 2 (成员 2): 非线性特征工程、批量 OLS 回归与因素分析
python -m src.02_modeling

# Step 3 (成员 3): PySpark 分布式蒙特卡罗模拟与 VaR / CVaR 计算
python -m src.03_spark_sim
# 如需通过 spark-submit 提交（Linux/macOS 示例）：
# PYTHONPATH=. spark-submit --driver-memory 2g src/03_spark_sim.py

# Step 4 (成员 4): 基准分布绘图、Bootstrap 置信区间与 Kupiec 回测
python -m src.04_evaluation

# Step 5 (成员 5): 模型缺陷验证与改进对照实验（多元 t 分布 / 加权组合）
python -m src.05_model_improve

# Step 6 (成员 6): Spark 性能压测、分区调优与收敛性分析
python -m src.06_benchmark
```

> **Python 跨模块导入提示**：由于源码文件名以数字开头（如 `03_spark_sim.py`），成员 6 复用成员 3 函数时需使用 `importlib.import_module("src.03_spark_sim")`（已在 `src/06_benchmark.py` 骨架中预置）。

---

## 5. 团队分工与接口契约总览（7 人：1 组长 + 6 组员）

| 成员 | 负责模块 | 核心输入 | 关键交付产物（代码 + 数据/图表 + 说明） |
| :--- | :--- | :--- | :--- |
| **组长** | 全局管控、代码验收与报告撰写 | 全体 `outputs/*` | `src/config.py`、`requirements.txt`、`README.md`、`report/final_report.docx` |
| **成员 1** | `src/01_data_prep.py` | `data/raw/*` | `stocks_returns.parquet`、`factors_returns.parquet`、`data_cleaning_summary.csv`、`01_data_prep_note.md` |
| **成员 2** | `src/02_modeling.py` | 接口 A、B | `factor_weights.npy` `(N,10)`、`symbols.json`、`factor_means.npy` `(3,)`、`factor_cov.npy` `(3,3)`、`factor_correlation.csv`、`ols_validation_summary.csv`、`factor_kde_distributions.png`、`02_modeling_note.md` |
| **成员 3** | `src/03_spark_sim.py` | 接口 C、D | `trials.parquet`、`var_cvar_summary.json`、`03_spark_sim_note.md` |
| **成员 4** | `src/04_evaluation.py` | 接口 A、E | `portfolio_return_kde.png`、`bootstrap_ci_distribution.png`、`eval_backtest_summary.json`、`04_evaluation_note.md` |
| **成员 5** | `src/05_model_improve.py` | 接口 A、C、D、E | `model_improvement_comparison.png`、`portfolio_weighting_sensitivity.png`、`model_improvement_summary.json`、`05_model_improve_note.md` |
| **成员 6** | `src/06_benchmark.py` | `03_spark_sim.py`、接口 C、D | `benchmark_results.csv`、`benchmark_runtime.png`、`var_convergence.png`、`spark_ui_dag_stages.png`、`06_benchmark_note.md` |

### 统一可视化图表规范
* 所有图表输出至 `outputs/figures/`，格式为 **300 DPI PNG**。
* 使用无衬线中文字体（`config.SANS_SERIF_FONTS`，如 SimHei / Source Han Sans），杜绝中文乱码与负号方框（需配置 `plt.rcParams["axes.unicode_minus"] = False`）。
* 必须包含完整图例、坐标轴名称及单位，统计指标保留 4 位有效小数。

---

## 6. Git 协作与代码提交规范

* **远程仓库**：`https://github.com/lk1034239216-source/spark-risk-assessment.git`

1. **分支管理**：
   * `main` 分支受保护，仅由组长合并经过验收的 PR。
   * 每位成员基于 `main` 拉取个人开发分支：
     * 成员 1：`feat/01-data-prep`
     * 成员 2：`feat/02-modeling`
     * 成员 3：`feat/03-spark-sim`
     * 成员 4：`feat/04-evaluation`
     * 成员 5：`feat/05-model-improve`
     * 成员 6：`feat/06-benchmark`
2. **提交守则**：
   * **禁止修改** `src/config.py` 与其他成员负责的模块文件（跨模块接口需求先向组长提出）。
   * **禁止提交** `data/` 和 `artifacts/` 下的原始大文件或 `.parquet`/`.npy` 产物（`.gitignore` 已拦截）。
   * **必须提交** 各自模块脚本、`outputs/tables/*`、`outputs/figures/*` 及 200–300 字模块说明 `outputs/notes/0x_*_note.md`。
3. **Commit 信息格式**：`<type>(<scope>): <简明描述>`，例如 `feat(02-modeling): implement featurize and batch OLS regression`。

---

## 7. 里程碑推进计划

* **阶段 1（Day 1–2）**：组长完成仓库搭建与 `config.py` 锁数；全员跑通 `python -m scripts.test_env`。
* **阶段 2（Day 3–6）**：成员 1 清洗真实数据；成员 2–6 基于 `scripts/generate_mock_data.py` 并行开发并提交第一版 PR。
* **阶段 3（Day 7–8）**：组长牵头串联模块 `01 -> 02 -> 03`，跑通真实全量数据与 10 万次中期模拟联调。
* **阶段 4（Day 9–11）**：成员 4 完成 Bootstrap 与 Kupiec 基准回测；成员 5 完成模型缺陷诊断与改进对照实验；成员 6 完成 Spark 压测、收敛分析与 Spark UI 截图。
* **阶段 5（Day 12–14）**：锁定 `NUM_TRIALS = 1_000_000` 终期数据，全员归档代码与说明文档，组长完成代码复现验收与课程设计报告终稿排版。
