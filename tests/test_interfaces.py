"""数据读写、计划优化、在线接口和基线的冒烟测试。"""

import math

from wander_join import OnlineAggregator, exact_aggregate, generate_walk_plans, run_optimized
from wander_join.datasets import (
    load_query_csv, make_chain_query, make_tpch_q3_mini, write_query_csv,
)
from wander_join.ripple import IndependentRippleJoin


def test_csv_roundtrip(tmp_path):
    query = make_tpch_q3_mini(customers=10, orders=30, lineitems=60)
    write_query_csv(query, tmp_path)
    loaded = load_query_csv(tmp_path, query.joins, query.selections)
    assert exact_aggregate(loaded) == exact_aggregate(query)


def test_optimizer_returns_trials_and_reuses_samples():
    query = make_chain_query(n=80, key_domain=20, selective_r2=True)
    aggregator, optimization = run_optimized(query, walks=100, tau=10, seed=3)
    assert optimization.best_plan in generate_walk_plans(query)
    assert optimization.trials
    assert aggregator.n == 100 + sum(trial.attempts for trial in optimization.trials)
    assert math.isfinite(aggregator.estimate().value)
    assert any(row["selected"] for row in optimization.as_rows())


def test_ripple_join_produces_estimates_and_counts_empty_batches():
    query = make_chain_query(n=100, key_domain=50)
    ripple = IndependentRippleJoin(query, sample_size=5, seed=5).run(10)
    assert ripple.batches == 10
    assert ripple.moments.n == 10
    assert ripple.estimate().value >= 0
    assert 0 <= ripple.nonempty_rate <= 1


def test_online_aggregator_reproducible():
    query = make_chain_query(n=100, key_domain=20)
    plan = generate_walk_plans(query)[0]
    a = OnlineAggregator(query, plan, seed=123).run(500).estimate()
    b = OnlineAggregator(query, plan, seed=123).run(500).estimate()
    assert a.value == b.value
    assert a.half_width == b.half_width
