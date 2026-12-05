"""Wander Join 的随机游走执行器。"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Mapping

from .plans import WalkPlan
from .schema import GroupFunction, JoinIndex, Query, Row, ValueFunction


@dataclass(frozen=True)
class WalkResult:
    """一次游走的完整记录，既用于聚合，也用于单元测试审计采样概率。

    weight 是 Horvitz–Thompson 权重 1/p；失败游走 weight=0。``probability``
    仅用于测试与演示，成功时等于 1/weight；生产估计无须保存它。
    """

    success: bool
    weight: float
    value: float
    cost: int
    probability: float
    path: dict[str, Row]
    group: object | None
    failed_at: str | None = None


class WanderJoin:
    """在给定查询和计划上执行独立随机游走。

    每次调用 ``walk`` 都从起点重新抽样，前后游走不使用上一个路径的状态，
    因而估计样本相互独立（伪随机数生成器的统计独立性前提除外）。
    """

    def __init__(self, query: Query, plan: WalkPlan, seed: int | None = None,
                 rng: random.Random | None = None):
        self.query = query
        self.plan = plan
        self.index = JoinIndex(query)
        self.rng = rng if rng is not None else random.Random(seed)
        self._start_indices = {
            name: query.eligible_indices(name) for name in query.tables
        }

    def walk(self, value_fn: ValueFunction | None = None,
             group_fn: GroupFunction | None = None) -> WalkResult:
        """执行一次随机游走并返回逆概率加权所需的信息。

        对成功路径 gamma，采样概率严格为：

            p(gamma) = 1/|起点候选集| × Π_i 1/d_i(parent)

        其中 d_i 是应用该表选择谓词之前的全部等值连接候选数。后续表必须先从
        ``raw_candidates`` 中均匀抽样，再检查被抽中元组是否满足选择谓词；不满足时
        将本次游走记为失败零值。这样实际抽样概率与这里累计的 ``probability`` 完全
        一致。若先过滤再抽样，实际分母会变成过滤后的候选数，却仍使用原始度记录
        权重，就会破坏 Horvitz–Thompson 估计的无偏性。
        """
        value_fn = value_fn or (lambda path: 1.0)
        path: dict[str, Row] = {}
        probability = 1.0
        cost = 0

        start = self.plan.order[0]
        candidates = self._start_indices[start]
        if not candidates:
            return self._failure(value_fn, group_fn, path, cost, start)
        start_id = self.rng.choice(candidates)
        path[start] = self.query.tables[start].rows[start_id]
        probability /= len(candidates)
        cost += 1  # 起点数组的一次随机访问。

        for table in self.plan.order[1:]:
            parent = self.plan.parents[table]
            # 找到 parent -> table 的条件，并取得两边连接列。
            condition = next(c for c in self.query.joins
                             if c.touches(table) and c.touches(parent))
            _, parent_key, child_key = condition.other(parent)
            parent_value = path[parent][parent_key]
            raw_candidates = self.index.lookup(table, child_key, parent_value)
            degree = len(raw_candidates)
            cost += 1 + degree  # 一次哈希访问及读取全部候选索引项的逻辑成本。
            if degree == 0:
                return self._failure(value_fn, group_fn, path, cost, table)

            # 先按原始连接度累计路径概率，再从同一原始候选集合均匀抽样。
            probability /= degree
            row_id = self.rng.choice(raw_candidates)
            path[table] = self.query.tables[table].rows[row_id]

            # 原论文第 3.5 节：谓词作用于已经抽中的元组；不满足即失败并记零，
            # 不能改成“只在满足谓词的候选中抽样”，也不能丢弃失败后重新抽样。
            predicate = self.query.selections.get(table)
            if predicate is not None and not predicate(path[table]):
                return self._failure(value_fn, group_fn, path, cost, table)

        # 有环查询先沿生成树采样，再恢复并检查所有非树边。检查不额外改变
        # 概率：不满足时整条路径失败并记 0，满足时沿用生成树路径的权重。
        for condition in self.plan.residual_conditions(self.query):
            left = path[condition.left_table]
            right = path[condition.right_table]
            cost += 1
            if left[condition.left_key] != right[condition.right_key]:
                return self._failure(value_fn, group_fn, path, cost, "residual_join")

        group = group_fn(path) if group_fn is not None else None
        return WalkResult(
            success=True,
            weight=1.0 / probability,
            value=float(value_fn(path)),
            cost=cost,
            probability=probability,
            path=path,
            group=group,
        )

    def _failure(self, value_fn: ValueFunction, group_fn: GroupFunction | None,
                 path: dict[str, Row], cost: int, failed_at: str) -> WalkResult:
        """构造失败游走。

        失败路径没有完整表达式值，因此 value 取 0；group 也无法可靠确定，统一为
        None。分组估计时失败游走不进入任何组，这对应“每组的成功路径逆概率和”
        除以全体游走数，而不是把失败随意分配给某一组。
        """
        return WalkResult(False, 0.0, 0.0, cost, 0.0, path, None, failed_at)
