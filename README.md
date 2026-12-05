# Wander Join：基于随机游走的在线聚合复现

本项目使用 **Python** 复现 SIGMOD 2016 最佳论文 **Wander Join: Online Aggregation via Random Walks** 的核心算法，并提供中文详细注释、确定性正确性测试、合成数据、TPC-H 模式迷你数据、完整评估脚本和不超过 15 页的中文复现报告。

- 原论文作者：Feifei Li、Bin Wu、Ke Yi、Zhuoyue Zhao。
- 发表信息：SIGMOD 2016，第 615–629 页。
- DOI：<https://doi.org/10.1145/2882903.2915235>
- 作者公开论文：<https://www.cse.ust.hk/~yike/sigmod16.pdf>
- 原系统 XDB：<https://initialdlab.github.io/XDB/>

> **复现范围说明**：这是核心算法的可读、可测试、可实验复现，不是 PostgreSQL/XDB 内核移植。项目不声称复刻原论文的 C++/PostgreSQL 墙钟性能。所有报告数字均由本仓库脚本实际运行产生；TPC-H mini 是合成模式数据，不是官方 dbgen 输出。

## 1. 已实现功能

1. **通用等值连接查询图**：支持链式、星型、有环连接，不要求显式构造完整连接数据图。
2. **Wander Join 随机游走**：从起点均匀取元组，沿哈希索引在连接邻居中随机行走；星型查询可“跳回”先前父表。
3. **Horvitz–Thompson 无偏估计**：按路径采样概率的倒数加权；失败游走必须记为 0，不能拒绝后重抽。
4. **COUNT、SUM、AVG**：Welford 在线均值/方差/协方差，O(1) 额外内存；AVG 使用比值估计及 Delta 方法方差。
5. **在线置信区间**：任意游走次数后可读取点估计和正态近似置信区间。
6. **选择谓词与 GROUP BY**：起点使用满足谓词的候选下标列表；后续表先按原始连接度累计路径概率，从同一原始候选集合均匀抽样，再检查谓词；不满足则失败记零。
7. **有环查询**：沿生成树采样后恢复并检查非树边，失败时记 0。
8. **游走计划生成与优化**：回溯枚举合法顺序和生成树，按论文的 `Var[X] × E[T]` 准则轮转试验，试验样本可合并进最终估计。
9. **精确验证工具**：索引嵌套循环精确连接、穷举所有游走分支的期望，用于发现权重和概率空间错误。
10. **独立批次 Ripple Join 风格基线**：用于验证盲目抽样导致低连接命中率的机制；不是 DBO/Turbo DBO，也不复刻原始 Ripple Join 相关样本方差公式。

## 2. 项目结构

```text
wander-join-reproduction/
├── src/wander_join/          # 核心 Python 包，核心运行仅用标准库
│   ├── schema.py             # Table、Query、JoinCondition、哈希索引
│   ├── plans.py              # 计划枚举、试验、Var[X]E[T] 优化
│   ├── walker.py             # 单次随机游走、路径概率、非树边检查
│   ├── estimator.py          # Welford 统计量、COUNT/SUM/AVG、置信区间
│   ├── online.py             # 在线聚合与分组接口、试验样本复用
│   ├── exact.py              # 精确连接与穷举期望真值
│   ├── ripple.py             # 独立批次 Ripple Join 风格基线
│   ├── datasets.py           # 链/星/环及 TPC-H 模式合成数据、CSV 读写
│   └── __main__.py           # 最小命令行演示
├── tests/                    # 15 项 pytest 测试
├── experiments/
│   └── run_experiments.py    # E1–E6 完整实验、CSV 和图形生成
├── scripts/
│   ├── generate_datasets.py  # 生成随附 CSV 数据
│   └── run_all.py            # 数据、测试、实验一键入口
├── data/
│   ├── chain_small/          # 三表链，每表 100 行，合成
│   └── tpch_q3_mini/         # 120/600/1800 行，TPC-H Q3 模式，合成
├── results/                  # 正式实验原始 CSV、汇总 JSON 和 PNG 图
├── reports/
│   ├── report.md             # 中文报告源文
│   ├── build_report.py       # ReportLab PDF 构建脚本
│   ├── Wander_Join_复现报告.docx  # 最新版 Word 复现报告
│   └── Wander_Join_复现报告.pdf   # 内容同步的 PDF 版本
├── requirements.txt          # 实验依赖
├── requirements-dev.txt      # 测试和报告依赖
└── pyproject.toml            # 可编辑安装与 pytest 配置
```

## 3. 环境与依赖

- Python **3.10 或更高版本**；本次实际验证使用 Python 3.12.16。
- 核心算法不依赖 NumPy/pandas，可只安装项目本身运行。
- `numpy`、`pandas`、`matplotlib`：实验汇总与绘图。
- `pytest`：测试。
- `reportlab`：生成 PDF 报告；`pypdf` 可用于页数检查。

### 安装

Windows PowerShell：

```powershell
cd wander-join-reproduction
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

macOS/Linux：

```bash
cd wander-join-reproduction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

若不想安装包，可在仓库根目录使用 `PYTHONPATH=src python ...`（Windows PowerShell 为 `$env:PYTHONPATH="src"`）。

## 4. 如何运行

### 4.1 最小示例

```bash
python -m wander_join --walks 10000 --n 2000 --seed 2026
```

输出 JSON 包含：游走计划、估计 COUNT、精确 COUNT、95% 区间、成功游走率等。

### 4.2 单元测试

```bash
python -m pytest -q
```

当前为 **15 项测试全部通过**。测试不仅做冒烟检查，还验证：

- 四种三表链计划的穷举 `E[u]` 和 `E[uv]` 分别等于精确 COUNT 和 SUM；
- 选择谓词使用过滤前连接度，并通过确定性回归测试验证先抽样、再检查谓词；
- 失败游走保留为 0；
- 有环查询检查非树边；
- 星型计划正确跳回事实表；
- 在线统计量合并与一次性计算一致；
- 分组 COUNT/SUM 把未命中该组的游走计为 0；
- CSV 读写、计划优化样本复用、Ripple 基线与随机种子可复现性。

### 4.3 重新生成数据

```bash
python scripts/generate_datasets.py
```

只覆盖 `data/` 下同名合成 CSV，不访问网络。

### 4.4 完整实验

```bash
python experiments/run_experiments.py
```

快速检查流程（报告不要采用 quick 数字）：

```bash
python experiments/run_experiments.py --quick --output results-quick
```

一键执行数据生成、测试与完整实验：

```bash
python scripts/run_all.py
```

重新生成 PDF 报告：

```bash
python reports/build_report.py
```

## 5. 核心算法说明

### 5.1 路径概率与逆概率权重

对游走顺序 `λ(1),…,λ(k)`，成功路径 `γ=(tλ(1),…,tλ(k))` 的概率为：

```text
p(γ) = 1 / |起点候选集| × Π(i=2..k) 1 / dλ(i)(tη(i))
```

`d` 是父元组在下一表中的**选择过滤前**连接候选数。对表达式值 `v(γ)`：

```text
u(γ) = 1/p(γ)（成功）；u = 0（失败）
x(γ) = u(γ) × v(γ)
COUNT = mean(u)，SUM = mean(x)，AVG = mean(x)/mean(u)
```

失败游走也属于概率空间。若只平均成功路径，就会系统性地偏向可连接区域，破坏无偏性。

### 5.2 置信区间

COUNT/SUM 的均值方差为样本方差除以 `n`。AVG 使用论文附录 A 的比值方差：

```text
r = mean(x)/mean(u)
Var(AVG) ≈ [Var(x) - 2r Cov(x,u) + r² Var(u)] / [n mean(u)²]
half_width = z_(1+confidence)/2 × sqrt(Var)
```

实现使用标准正态分位数；95% 时约为 1.95996。该区间是**大样本渐近区间**，并非重尾或任意可选停止场景下的有限样本保证。

### 5.3 计划优化

固定时间内，估计量方差近似正比于 `Var[X]E[T]`。各计划轮转试验；任一计划达到 `τ` 次成功后停止，仅在至少 `τ/2` 次成功的计划中选分数最小者。成本 `T` 在本实现中定义为索引访问与候选索引项读取数，而非易波动的 Python 墙钟时间。试验游走均为无偏样本，因此可合并而不是丢弃。

## 6. 正式实验结果摘要

完整原始数字见 `results/*.csv` 和 `results/machine_summary.json`。运行环境：Windows 11、Python 3.12.16；所有随机种子固定。

| 实验 | 设置 | 主要结果 |
|---|---|---|
| E1 穷举无偏性 | 四种链式计划，枚举全部路径 | COUNT 与 SUM 的期望误差均为 0 |
| E2 Monte Carlo | 240 次重复，每次 3000 游走 | COUNT/SUM/AVG 相对偏差约 0.071%/0.106%/0.037% |
| E2 区间覆盖 | 标称 95% | 实际覆盖率 93.75%/95.00%/95.42% |
| E3 收敛 | SUM，40000 次游走 | 相对误差 0.0124%，95% CI 相对半宽 1.0988% |
| E4 扩展性 | 每表 1000 至 80000 行，固定 20000 游走 | 游走总耗时约 0.117→0.166 秒；精确连接约 0.035→3.329 秒 |
| E5 计划优化 | R2 上 10% 选择谓词 | 自动选择 `R2 → R1 → R0`；固定 15000 游走 CI 半宽 1.435%，其他计划约 6.799%–7.001% |
| E6 Q3 mini | 40000 游走，SUM | 真值 1868084.70，估计 1851647.54，相对误差 0.880%，真值在 95% CI 内 |

E5 还显示：低成功率计划的 CI 半宽增至约 6.8%–7.0%，本次一个低成功率计划的区间未覆盖真值；最佳计划误差为 0.924%、CI 半宽为 1.435%。这说明无偏估计不保证单次覆盖，优化起点可显著增加有效样本。小实验的绝对耗时不应与原论文 C++/PostgreSQL/TPC-H GB 级结果直接比较。

## 7. 与原论文的实现偏差

1. 使用 Python 内存表和哈希索引，不修改 PostgreSQL，不实现 SQL 解析、事务、B-tree、缓冲池和外存 I/O。
2. 聚焦等值连接；不实现 theta-join、缺失索引时的有向生成树分解及组件级 Ripple Join。
3. 起点选择索引用预物化合格行下标模拟，而非 B-tree/Olken 范围采样。
4. Ripple 基线采用独立批次，不使用原 Ripple Join 的增量相关样本置信区间。
5. 优化器成本采用确定性逻辑操作计数；不包括缓存缺页和磁盘随机 I/O。
6. 全局估计会复用计划试验样本；分组便捷接口只从优化后阶段累计分组统计，避免把无组标签的失败路径错误分配到某组。
7. 报告只进行机制、趋势和统计正确性对照，不宣称复刻原论文的绝对加速比。

## 8. 数据与结果可复现性

- `data/chain_small/`：三表各 100 行，包含重复键和 dangling 键。
- `data/tpch_q3_mini/`：CUSTOMER 120 行、ORDERS 600 行、LINEITEM 1800 行。
- `results/e1…e6*.csv`：每个实验的原始观测或汇总。
- `results/e2_monte_carlo_raw.csv`：240×3 条独立估计记录，可重新计算覆盖率。
- `results/machine_summary.json`：环境、各阶段耗时和关键结论。
- `results/figure_*.png`：由本次结果直接绘制，无手工修改。

## 9. 常见问题

**为什么估计值可能暂时远离真值？** 非均匀路径概率会造成权重倾斜；样本少或存在稀有巨权重时，均值和正态区间都不稳定。增加游走、改善起点/计划并检查权重分布是首要步骤。

**为什么不能把失败游走丢掉？** 丢弃会改变采样分布，HT 权重不再对应原概率空间。

**为什么精确连接也包含在项目中？** 它只用于小数据正确性验证和实验真值，不参与 Wander Join 的在线估计。

**能否直接用于生产？** 不建议。该项目以教学和论文复现为目标，没有并发、更新、外存、容错和完整 SQL 支持。

## 10. 许可与引用

本复现代码采用 MIT 许可，见 `LICENSE`。原论文及 TPC-H 相关内容权利归各自作者/组织所有。学术提交时请引用原论文，而不要把本复现当作原始算法出处。
