"""核心算法的确定性测试：以穷举期望和精确连接为基准。"""

import math

import pytest

from wander_join import (
    JoinCondition, OnlineAggregator, OnlineMoments, Table, WanderJoin,
    exact_aggregate, exhaustive_walk_expectation, generate_walk_plans,
)
from wander_join.datasets import make_chain_query, make_star_query, make_triangle_query
from wander_join.schema import Query


def small_chain() -> Query:
    """含一对多、dangling 键和重复键的最小三表链。"""
    r0 = Table("R0", [{"k0": 1}, {"k0": 2}, {"k0": 3}])
    r1 = Table("R1", [
        {"k0": 1, "k1": 10}, {"k0": 1, "k1": 11},
        {"k0": 2, "k1": 12}, {"k0": 4, "k1": 10},
    ])
    r2 = Table("R2", [
        {"k1": 10, "v": 2.0}, {"k1": 10, "v": 4.0},
        {"k1": 11, "v": 8.0}, {"k1": 99, "v": 16.0},
    ])
    return Query(
        {table.name: table for table in [r0, r1, r2]},
        [JoinCondition("R0", "k0", "R1", "k0"),
         JoinCondition("R1", "k1", "R2", "k1")],
    )


@pytest.mark.parametrize("plan_id", range(4))
def test_chain_every_plan_has_exact_unbiased_expectation(plan_id):
    """四种合法顺序均满足 E[u]=COUNT、E[uv]=SUM，而非只验证默认顺序。"""
    query = small_chain()
    plans = generate_walk_plans(query)
    assert len(plans) == 4
    truth = exact_aggregate(query, lambda path: path["R2"]["v"])
    value_fn = lambda path: path["R2"]["v"]
    expected = exhaustive_walk_expectation(query, plans[plan_id], value_fn)
    assert truth["count"] == 3  # k1=10 的两条 R2 行与 k1=11 的一行，共 2+1 条。
    assert expected[0] == pytest.approx(truth["count"])
    assert expected[1] == pytest.approx(truth["sum"])
    assert 0 < expected[2] < 1  # dangling 键使成功率严格小于 1。


def test_selection_weight_uses_degree_before_predicate():
    """谓词在候选抽样后检查，穷举分支概率仍使用过滤前的连接度。"""
    query = small_chain()
    query.selections["R2"] = lambda row: row["v"] >= 4
    truth = exact_aggregate(query, lambda path: path["R2"]["v"])
    for plan in generate_walk_plans(query):
        count, total, _ = exhaustive_walk_expectation(query, plan, lambda path: path["R2"]["v"])
        assert count == pytest.approx(truth["count"])
        assert total == pytest.approx(truth["sum"])


def test_selection_samples_raw_candidate_before_predicate():
    """回归测试：后续表先按原始候选抽样，再执行选择谓词。

    固定随机数生成器总是选择第一个候选。R2 的原始候选值为 2 和 4，谓词为
    v>=4，因此正确实现会抽中 2 并失败；若错误地先过滤再抽样，则只会看到 4，
    本测试就会错误地得到成功游走。
    """
    class FirstChoice:
        def __init__(self):
            self.seen = []

        def choice(self, sequence):
            self.seen.append(list(sequence))
            return sequence[0]

    query = small_chain()
    query.selections["R2"] = lambda row: row["v"] >= 4
    plan = next(p for p in generate_walk_plans(query)
                if p.order == ("R0", "R1", "R2"))
    rng = FirstChoice()
    result = WanderJoin(query, plan, rng=rng).walk(lambda path: path["R2"]["v"])

    assert not result.success
    assert result.failed_at == "R2"
    assert result.weight == 0 and result.value == 0
    assert len(rng.seen[-1]) == 2  # 抽样时必须仍能看到两个原始候选。


def test_failed_walk_is_zero_and_not_rejected():
    """起点无连接时直接返回失败；不能把失败样本丢掉后重抽。"""
    r0 = Table("R0", [{"k": 1}, {"k": 2}])
    r1 = Table("R1", [{"k": 1}])
    query = Query({"R0": r0, "R1": r1}, [JoinCondition("R0", "k", "R1", "k")])
    plan = next(p for p in generate_walk_plans(query) if p.order == ("R0", "R1"))
    walker = WanderJoin(query, plan, seed=1)
    results = [walker.walk() for _ in range(100)]
    assert any(not result.success for result in results)
    assert all(result.weight == 0 and result.value == 0 for result in results if not result.success)
    assert exhaustive_walk_expectation(query, plan)[0] == pytest.approx(1)


def test_cyclic_query_checks_residual_edge():
    """三角形查询只沿生成树采样不够，还必须检查第三条边。"""
    query = make_triangle_query(extra_noise=10)
    truth = exact_aggregate(query, lambda path: path["R"]["value"])
    assert truth["count"] == 7
    plans = generate_walk_plans(query)
    assert len(plans) == 12
    for plan in plans:
        count, total, success_probability = exhaustive_walk_expectation(
            query, plan, lambda path: path["R"]["value"])
        assert count == pytest.approx(truth["count"])
        assert total == pytest.approx(truth["sum"])
        assert success_probability <= 1


def test_star_query_can_jump_back_to_fact_table():
    """星型计划 F-D0-D1-D2 中，每个维表都以 F 为父表。"""
    query = make_star_query(n=40, key_domain=10)
    plan = next(p for p in generate_walk_plans(query) if p.order[0] == "F")
    assert set(plan.parents.values()) == {"F"}
    count, _, _ = exhaustive_walk_expectation(query, plan)
    assert count == pytest.approx(exact_aggregate(query)["count"])


def test_online_moments_merge_equals_single_batch():
    """计划优化样本合并必须与一次性顺序更新数值一致。"""
    left, right, combined = OnlineMoments(), OnlineMoments(), OnlineMoments()
    observations = [(3.0, 2.0), (0.0, 0.0), (7.0, 4.0), (2.0, 5.0)]
    for u, v in observations[:2]:
        left.update(u, v)
        combined.update(u, v)
    for u, v in observations[2:]:
        right.update(u, v)
        combined.update(u, v)
    left.merge(right)
    for aggregate in ["count", "sum", "avg"]:
        a = left.estimate(aggregate)
        b = combined.estimate(aggregate)
        assert a.value == pytest.approx(b.value)
        assert a.variance == pytest.approx(b.variance)


def test_group_estimates_include_zero_weight_nonhits():
    """分组 COUNT/SUM 的分母是全部游走，不是该组成功命中次数。"""
    query = small_chain()
    plan = generate_walk_plans(query)[0]
    group_fn = lambda path: path["R0"]["k0"]
    value_fn = lambda path: path["R2"]["v"]
    aggregator = OnlineAggregator(query, plan, "sum", value_fn, group_fn, seed=11)
    aggregator.run(30_000)
    truth = exact_aggregate(query, value_fn, group_fn)["groups"]
    estimates = aggregator.group_estimates()
    assert set(estimates) == set(truth)
    for group, estimate in estimates.items():
        assert estimate.n == aggregator.n
        # 小样本数据权重有界，3 万次下游走估计应较接近；阈值保持宽松以避免
        # 把统计涨落误当失败，严格无偏性已由穷举期望测试承担。
        assert estimate.value == pytest.approx(truth[group]["sum"], rel=0.2)
