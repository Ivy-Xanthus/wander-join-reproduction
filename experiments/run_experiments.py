"""Wander Join 的可复现实验入口。

默认配置在个人电脑上约需一两分钟（实际取决于 Python 与硬件），输出全部原始
CSV、图 PNG 和 machine_summary.json。``--quick`` 仅用于快速检查流程，报告应使用
默认配置。所有实验固定种子，不依赖网络或外部数据库。

实验矩阵：
E1 穷举所有分支，无 Monte Carlo 误差地验证无偏性；
E2 重复独立估计，检查偏差、RMSE、相对误差与 95% CI 经验覆盖率；
E3 比较 Wander Join 与独立批次 Ripple Join 风格基线的收敛；
E4 固定游走次数，改变表规模，观察代价和区间宽度；
E5 比较不同游走计划及 Var[X]E[T] 在线优化器；
E6 TPC-H Q3 模式迷你数据上的 SUM/AVG 与 GROUP BY 示例。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wander_join import (
    JoinCondition, OnlineAggregator, Query, Table, exact_aggregate,
    exhaustive_walk_expectation, generate_walk_plans, run_optimized,
)
from wander_join.datasets import make_chain_query, make_tpch_q3_mini, make_triangle_query, write_query_csv
from wander_join.ripple import IndependentRippleJoin


def configure_chinese_font() -> None:
    """优先使用运行环境提供的中文字体，避免图中汉字显示为方框。"""
    candidates = [os.environ.get("DAIMON_CJK_FONT_REGULAR"),
                  r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc"]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            name = font_manager.FontProperties(fname=candidate).get_name()
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.bbox"] = "tight"


def relative_error(estimate: float, truth: float) -> float:
    return abs(estimate - truth) / abs(truth) if truth else float("nan")


def e1_exhaustive_correctness(output: Path) -> pd.DataFrame:
    """构造包含重复键和失败路径的小例子，对所有计划穷举精确期望。"""
    r0 = Table("R0", [{"k0": 1}, {"k0": 2}, {"k0": 3}])
    r1 = Table("R1", [{"k0": 1, "k1": 10}, {"k0": 1, "k1": 11},
                      {"k0": 2, "k1": 12}, {"k0": 4, "k1": 10}])
    r2 = Table("R2", [{"k1": 10, "v": 2.0}, {"k1": 10, "v": 4.0},
                      {"k1": 11, "v": 8.0}, {"k1": 99, "v": 16.0}])
    query = Query({t.name: t for t in [r0, r1, r2]},
                  [JoinCondition("R0", "k0", "R1", "k0"),
                   JoinCondition("R1", "k1", "R2", "k1")])
    value_fn = lambda path: path["R2"]["v"]
    truth = exact_aggregate(query, value_fn)
    rows = []
    for plan in generate_walk_plans(query):
        count, total, success = exhaustive_walk_expectation(query, plan, value_fn)
        rows.append({"plan": plan.label(), "exact_count": truth["count"],
                     "expected_count": count, "count_abs_error": abs(count - truth["count"]),
                     "exact_sum": truth["sum"], "expected_sum": total,
                     "sum_abs_error": abs(total - truth["sum"]),
                     "exact_success_probability": success})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "e1_exhaustive_correctness.csv", index=False, encoding="utf-8-sig")
    return frame


def e2_monte_carlo(output: Path, quick: bool) -> pd.DataFrame:
    """重复独立运行，分开观察点估计误差和置信区间覆盖，而非展示单次好运结果。"""
    repeats, walks = (60, 1000) if quick else (240, 3000)
    query = make_chain_query(n=400, key_domain=100, seed=101)
    plan = next(p for p in generate_walk_plans(query) if p.order == ("R0", "R1", "R2"))
    value_fn = lambda path: path["R2"]["value"]
    truth = exact_aggregate(query, value_fn)
    rows = []
    for repeat in range(repeats):
        aggregator = OnlineAggregator(query, plan, "sum", value_fn, seed=10_000 + repeat)
        aggregator.run(walks)
        for aggregate in ["count", "sum", "avg"]:
            estimate = aggregator.global_moments.estimate(aggregate)
            rows.append({"repeat": repeat, "aggregate": aggregate, "walks": walks,
                         "truth": truth[aggregate], "estimate": estimate.value,
                         "relative_error": relative_error(estimate.value, truth[aggregate]),
                         "ci_half_width": estimate.half_width,
                         "covered": estimate.lower <= truth[aggregate] <= estimate.upper})
    raw = pd.DataFrame(rows)
    raw.to_csv(output / "e2_monte_carlo_raw.csv", index=False, encoding="utf-8-sig")
    summary = []
    for aggregate, group in raw.groupby("aggregate"):
        errors = group["estimate"] - group["truth"]
        summary.append({"aggregate": aggregate, "repeats": len(group), "walks_each": walks,
                        "truth": group["truth"].iloc[0], "mean_estimate": group["estimate"].mean(),
                        "relative_bias": errors.mean() / abs(group["truth"].iloc[0]),
                        "rmse": float(np.sqrt(np.mean(errors ** 2))),
                        "mean_relative_error": group["relative_error"].mean(),
                        "ci_coverage": group["covered"].mean(),
                        "nominal_coverage": 0.95})
    frame = pd.DataFrame(summary)
    frame.to_csv(output / "e2_monte_carlo_summary.csv", index=False, encoding="utf-8-sig")
    return frame


def e3_convergence(output: Path, quick: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在完全相同数据上记录 Wander Join 与基线的误差、区间和时间。"""
    query = make_chain_query(n=2000, key_domain=500, seed=202)
    value_fn = lambda path: path["R2"]["value"]
    truth = exact_aggregate(query, value_fn)
    plan = next(p for p in generate_walk_plans(query) if p.order == ("R0", "R1", "R2"))
    checkpoints = [100, 500, 2000] if quick else [100, 500, 2000, 5000, 15000, 40000]
    aggregator = OnlineAggregator(query, plan, "sum", value_fn, seed=303)
    wj_rows, previous = [], 0
    start = time.perf_counter()
    for checkpoint in checkpoints:
        aggregator.run(checkpoint - previous)
        previous = checkpoint
        estimate = aggregator.global_moments.estimate("sum")
        wj_rows.append({"method": "Wander Join", "budget": checkpoint,
                        "budget_unit": "walks", "elapsed_seconds": time.perf_counter() - start,
                        "estimate": estimate.value, "truth": truth["sum"],
                        "relative_error": relative_error(estimate.value, truth["sum"]),
                        "relative_ci_half_width": estimate.relative_half_width,
                        "success_or_nonempty_rate": aggregator.success_rate})
    wj = pd.DataFrame(wj_rows)
    wj.to_csv(output / "e3_wander_convergence.csv", index=False, encoding="utf-8-sig")

    ripple_rows = []
    sizes = [5, 20] if quick else [5, 10, 20, 40, 80, 160]
    batches = 30 if quick else 100
    for sample_size in sizes:
        baseline = IndependentRippleJoin(query, sample_size, "sum", value_fn, seed=404)
        start = time.perf_counter()
        baseline.run(batches)
        estimate = baseline.estimate()
        ripple_rows.append({"method": "Independent Ripple", "sample_size_each_table": sample_size,
                            "batches": batches, "sampled_tuples": baseline.sampled_tuples,
                            "elapsed_seconds": time.perf_counter() - start,
                            "estimate": estimate.value, "truth": truth["sum"],
                            "relative_error": relative_error(estimate.value, truth["sum"]),
                            "relative_ci_half_width": estimate.relative_half_width,
                            "success_or_nonempty_rate": baseline.nonempty_rate,
                            "mean_sampled_join_results": baseline.sampled_join_results / batches})
    ripple = pd.DataFrame(ripple_rows)
    ripple.to_csv(output / "e3_ripple_convergence.csv", index=False, encoding="utf-8-sig")
    return wj, ripple


def e4_scalability(output: Path, quick: bool) -> pd.DataFrame:
    """固定行域比例与游走次数，使不同规模的数据分布保持可比。"""
    sizes = [500, 2000] if quick else [1000, 5000, 20000, 80000]
    walks = 3000 if quick else 20000
    rows = []
    for n in sizes:
        query = make_chain_query(n=n, key_domain=n // 4, seed=505)
        plan = next(p for p in generate_walk_plans(query) if p.order == ("R0", "R1", "R2"))
        truth_start = time.perf_counter()
        truth = exact_aggregate(query)["count"]
        exact_seconds = time.perf_counter() - truth_start
        aggregator = OnlineAggregator(query, plan, "count", seed=606)
        start = time.perf_counter()
        aggregator.run(walks)
        elapsed = time.perf_counter() - start
        estimate = aggregator.estimate()
        rows.append({"rows_per_table": n, "walks": walks, "exact_count": truth,
                     "exact_join_seconds": exact_seconds, "wander_seconds": elapsed,
                     "microseconds_per_walk": elapsed * 1e6 / walks,
                     "estimate": estimate.value, "relative_error": relative_error(estimate.value, truth),
                     "relative_ci_half_width": estimate.relative_half_width,
                     "success_rate": aggregator.success_rate, "mean_cost": aggregator.mean_cost})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "e4_scalability.csv", index=False, encoding="utf-8-sig")
    return frame


def e5_plan_optimization(output: Path, quick: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """用 R2 上 10% 选择谓词制造计划差异，并审计优化器试验成本。"""
    query = make_chain_query(n=1500 if quick else 4000, key_domain=300 if quick else 800,
                             seed=707, selective_r2=True)
    value_fn = lambda path: path["R2"]["value"]
    truth = exact_aggregate(query, value_fn)
    tau, walks = (10, 2000) if quick else (50, 15000)
    aggregator, optimization = run_optimized(query, walks, "sum", value_fn, tau=tau, seed=808)
    trials = pd.DataFrame(optimization.as_rows())
    trials.to_csv(output / "e5_plan_trials.csv", index=False, encoding="utf-8-sig")

    rows = []
    for plan in generate_walk_plans(query):
        fixed = OnlineAggregator(query, plan, "sum", value_fn, seed=909).run(walks)
        estimate = fixed.estimate()
        rows.append({"plan": plan.label(), "walks": walks, "estimate": estimate.value,
                     "truth": truth["sum"], "relative_error": relative_error(estimate.value, truth["sum"]),
                     "relative_ci_half_width": estimate.relative_half_width,
                     "success_rate": fixed.success_rate, "mean_cost": fixed.mean_cost,
                     "selected_by_optimizer": plan == optimization.best_plan})
    optimized_estimate = aggregator.estimate()
    rows.append({"plan": f"优化后（{optimization.best_plan.label()}，含试验样本）",
                 "walks": aggregator.n, "estimate": optimized_estimate.value, "truth": truth["sum"],
                 "relative_error": relative_error(optimized_estimate.value, truth["sum"]),
                 "relative_ci_half_width": optimized_estimate.relative_half_width,
                 "success_rate": aggregator.success_rate, "mean_cost": aggregator.mean_cost,
                 "selected_by_optimizer": True})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output / "e5_plan_comparison.csv", index=False, encoding="utf-8-sig")
    return trials, comparison


def e6_tpch_and_group(output: Path, quick: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """运行 Q3 模式 SUM，并去掉选择谓词演示五个市场分组的 GROUP BY。"""
    query = make_tpch_q3_mini()
    write_query_csv(query, ROOT / "data" / "tpch_q3_mini")
    value_fn = lambda path: float(path["LINEITEM"]["l_extendedprice"]) * (1 - float(path["LINEITEM"]["l_discount"]))
    truth = exact_aggregate(query, value_fn)
    plan = next(p for p in generate_walk_plans(query)
                if p.order == ("CUSTOMER", "ORDERS", "LINEITEM"))
    aggregator = OnlineAggregator(query, plan, "sum", value_fn, seed=111)
    aggregator.run(5000 if quick else 40000)
    estimate = aggregator.estimate()
    q3 = pd.DataFrame([{"rows_customer": 120, "rows_orders": 600, "rows_lineitem": 1800,
                        "walks": aggregator.n, "exact_count": truth["count"],
                        "exact_sum": truth["sum"], "estimated_sum": estimate.value,
                        "relative_error": relative_error(estimate.value, truth["sum"]),
                        "ci_lower": estimate.lower, "ci_upper": estimate.upper,
                        "relative_ci_half_width": estimate.relative_half_width,
                        "success_rate": aggregator.success_rate}])
    q3.to_csv(output / "e6_tpch_q3_mini.csv", index=False, encoding="utf-8-sig")

    group_query = make_tpch_q3_mini()
    group_query.selections = {}  # 让所有市场分组都有结果，专门验证分组统计。
    group_fn = lambda path: path["CUSTOMER"]["c_mktsegment"]
    group_truth = exact_aggregate(group_query, value_fn, group_fn)["groups"]
    grouped = OnlineAggregator(group_query, plan, "sum", value_fn, group_fn, seed=112)
    grouped.run(10000 if quick else 60000)
    rows = []
    for group, values in group_truth.items():
        estimate = grouped.group_estimates()[group]
        rows.append({"segment": group, "walks": grouped.n, "exact_sum": values["sum"],
                     "estimated_sum": estimate.value,
                     "relative_error": relative_error(estimate.value, values["sum"]),
                     "ci_lower": estimate.lower, "ci_upper": estimate.upper,
                     "relative_ci_half_width": estimate.relative_half_width})
    groups = pd.DataFrame(rows)
    groups.to_csv(output / "e6_group_by.csv", index=False, encoding="utf-8-sig")
    return q3, groups


def make_plots(output: Path, wj: pd.DataFrame, ripple: pd.DataFrame,
               scale: pd.DataFrame, comparison: pd.DataFrame, groups: pd.DataFrame) -> None:
    """图全部由本次 CSV 结果生成，报告不嵌入手工编造或外部截图。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(wj["budget"], wj["relative_error"] * 100, "o-", label="实际相对误差")
    axes[0].plot(wj["budget"], wj["relative_ci_half_width"] * 100, "s--", label="95% CI 相对半宽")
    axes[0].set_xscale("log"); axes[0].set_xlabel("随机游走次数（对数轴）")
    axes[0].set_ylabel("百分比（%）"); axes[0].set_title("Wander Join 收敛")
    axes[0].legend(); axes[0].grid(alpha=.25)
    axes[1].plot(wj["elapsed_seconds"], wj["relative_ci_half_width"] * 100,
                 "o-", label="Wander Join")
    axes[1].plot(ripple["elapsed_seconds"], ripple["relative_ci_half_width"] * 100,
                 "s--", label="独立 Ripple 基线")
    axes[1].set_xlabel("墙钟时间（秒）"); axes[1].set_ylabel("95% CI 相对半宽（%）")
    axes[1].set_title("相同数据上的收敛对比"); axes[1].legend(); axes[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(output / "figure_convergence.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(scale["rows_per_table"], scale["microseconds_per_walk"], "o-", label="每次游走微秒数")
    ax.set_xlabel("每张表行数"); ax.set_ylabel("微秒/游走")
    ax.set_title(f"固定游走次数下的规模扩展性"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(output / "figure_scalability.png"); plt.close(fig)

    fixed = comparison[~comparison["plan"].str.startswith("优化后")].copy()
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#b2182b" if selected else "#2166ac" for selected in fixed["selected_by_optimizer"]]
    ax.bar(fixed["plan"], fixed["relative_ci_half_width"] * 100, color=colors)
    ax.set_ylabel("95% CI 相对半宽（%）"); ax.set_xlabel("游走计划（红色为优化器选择）")
    ax.set_title("游走顺序对估计精度的影响"); ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(output / "figure_plan_optimizer.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(groups)); width = .38
    ax.bar(x - width/2, groups["exact_sum"], width, label="精确 SUM")
    ax.bar(x + width/2, groups["estimated_sum"], width, label="Wander Join 估计")
    ax.set_xticks(x, groups["segment"], rotation=20); ax.set_ylabel("聚合值")
    ax.set_title("TPC-H 模式迷你数据的 GROUP BY 估计"); ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(output / "figure_group_by.png"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="缩小实验，仅检查流程")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="结果目录")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure_chinese_font()

    stages = []
    def run_stage(name, function):
        print(f"\n===== {name} =====", flush=True)
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
        stages.append({"stage": name, "seconds": elapsed})
        print(f"完成，用时 {elapsed:.2f} 秒", flush=True)
        return result

    e1 = run_stage("E1 穷举无偏性", lambda: e1_exhaustive_correctness(args.output))
    e2 = run_stage("E2 Monte Carlo", lambda: e2_monte_carlo(args.output, args.quick))
    wj, ripple = run_stage("E3 收敛对比", lambda: e3_convergence(args.output, args.quick))
    scale = run_stage("E4 规模扩展性", lambda: e4_scalability(args.output, args.quick))
    trials, comparison = run_stage("E5 计划优化", lambda: e5_plan_optimization(args.output, args.quick))
    q3, groups = run_stage("E6 TPC-H 与分组", lambda: e6_tpch_and_group(args.output, args.quick))
    make_plots(args.output, wj, ripple, scale, comparison, groups)

    summary = {
        "configuration": {"quick": args.quick, "python": sys.version,
                          "platform": platform.platform(), "processor": platform.processor(),
                          "seed_policy": "各实验固定种子，详见源代码"},
        "stage_seconds": stages,
        "e1_max_expected_count_error": float(e1["count_abs_error"].max()),
        "e1_max_expected_sum_error": float(e1["sum_abs_error"].max()),
        "e2": e2.to_dict(orient="records"),
        "e3_final_wander": wj.iloc[-1].to_dict(),
        "e4": scale.to_dict(orient="records"),
        "e5_selected_plan": trials.loc[trials["selected"], "plan"].iloc[0],
        "e6_q3": q3.iloc[0].to_dict(),
        "notes": ["所有数字由本次运行生成", "Ripple 为独立批次风格基线，不是 DBO",
                  "TPC-H mini 为合成模式数据，不是官方 dbgen 数据"],
    }
    with (args.output / "machine_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    pd.DataFrame(stages).to_csv(args.output / "stage_seconds.csv", index=False, encoding="utf-8-sig")
    print(f"\n全部结果已写入：{args.output}")


if __name__ == "__main__":
    main()
