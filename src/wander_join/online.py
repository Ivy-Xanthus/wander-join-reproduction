"""把随机游走、在线统计、分组与计划优化组合成易用接口。"""

from __future__ import annotations

from typing import Iterable

from .estimator import Estimate, OnlineMoments
from .plans import OptimizationResult, WalkPlan, choose_plan
from .schema import GroupFunction, Query, ValueFunction
from .walker import WanderJoin


class OnlineAggregator:
    """面向单个聚合查询的在线估计器。

    使用流程：
        1. ``run(walks)`` 追加任意数量独立游走；
        2. 随时调用 ``estimate()`` 获取点估计和置信区间；
        3. 如需分组，传入 ``group_fn``，再调用 ``group_estimates()``。

    全局 COUNT/SUM 的失败游走仍保留在 ``global_moments`` 中。分组 AVG 的分母
    使用全体游走中该组的逆概率贡献；没有命中过的组无法凭空给出区间，故不输出。
    """

    def __init__(self, query: Query, plan: WalkPlan, aggregate: str = "count",
                 value_fn: ValueFunction | None = None,
                 group_fn: GroupFunction | None = None,
                 confidence: float = 0.95, seed: int = 2026):
        self.query = query
        self.plan = plan
        self.aggregate = aggregate.lower()
        self.value_fn = value_fn or (lambda path: 1.0)
        self.group_fn = group_fn
        self.confidence = confidence
        self.walker = WanderJoin(query, plan, seed=seed)
        self.global_moments = OnlineMoments()
        self.group_moments: dict[object, OnlineMoments] = {}
        self.successes = 0
        self.total_cost = 0

    def run(self, walks: int) -> "OnlineAggregator":
        """追加指定次数游走；返回自身以支持链式调用。"""
        if walks < 0:
            raise ValueError("walks 不能为负数")
        for _ in range(walks):
            result = self.walker.walk(self.value_fn, self.group_fn)
            self.global_moments.update(result.weight, result.value)
            self.total_cost += result.cost
            if result.success:
                self.successes += 1
            if self.group_fn is not None:
                if result.success and result.group not in self.group_moments:
                    moments = OnlineMoments()
                    # 新组第一次出现时，把此前所有未命中该组的游走补成 0。
                    # 这样每个组的 n 都与全局 n 相同，COUNT/SUM 才不会误算成
                    # “仅以命中该组的成功游走为分母”的条件总量。
                    for _ in range(self.n - 1):
                        moments.update(0.0, 0.0)
                    self.group_moments[result.group] = moments
                for group, moments in self.group_moments.items():
                    if result.success and group == result.group:
                        moments.update(result.weight, result.value)
                    else:
                        moments.update(0.0, 0.0)
        return self

    def estimate(self) -> Estimate:
        return self.global_moments.estimate(self.aggregate, self.confidence)

    def group_estimates(self) -> dict[object, Estimate]:
        return {
            group: moments.estimate(self.aggregate, self.confidence, group)
            for group, moments in sorted(self.group_moments.items(), key=lambda item: str(item[0]))
        }

    @property
    def n(self) -> int:
        return self.global_moments.n

    @property
    def success_rate(self) -> float:
        return self.successes / self.n if self.n else 0.0

    @property
    def mean_cost(self) -> float:
        return self.total_cost / self.n if self.n else 0.0


def run_optimized(query: Query, walks: int, aggregate: str = "count",
                  value_fn: ValueFunction | None = None,
                  group_fn: GroupFunction | None = None,
                  confidence: float = 0.95, tau: int = 100,
                  seed: int = 2026) -> tuple[OnlineAggregator, OptimizationResult]:
    """先在线选计划，再把全部试验样本与后续游走合并。

    试验阶段每个计划都产生同一目标的无偏样本，因此不能像传统优化器那样丢弃
    优化开销对应的样本。合并由 ``OnlineMoments.merge`` 完成，保留论文这一优点。
    """
    value_fn = value_fn or (lambda path: 1.0)
    optimization = choose_plan(
        query,
        walker_factory=lambda plan, rng: WanderJoin(query, plan, rng=rng),
        value_fn=value_fn,
        tau=tau,
        seed=seed,
    )
    aggregator = OnlineAggregator(query, optimization.best_plan, aggregate,
                                  value_fn, group_fn, confidence, seed + 99)
    aggregator.global_moments.merge(optimization.pooled_moments)
    # 分组试验样本不能仅靠 pooled_moments 还原，因此本便捷接口在 group_fn
    # 非空时不声称保留分组试验样本；全局估计仍完整保留。分组实验使用固定计划。
    aggregator.run(walks)
    return aggregator, optimization
