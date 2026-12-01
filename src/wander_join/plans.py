"""枚举合法随机游走计划，并实现论文的在线计划选择准则。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable

from .estimator import OnlineMoments
from .schema import JoinCondition, Query, ValueFunction


@dataclass(frozen=True)
class WalkPlan:
    """一棵有向生成树及其拓扑游走顺序。

    ``parents[child]`` 给出采样 child 时所依赖的、已访问父表。无环查询中父表
    唯一；有环查询中不同父表选择代表不同生成树，未进入生成树的条件最后统一检查。
    """

    order: tuple[str, ...]
    parents: dict[str, str]

    def tree_conditions(self, query: Query) -> list[JoinCondition]:
        return [c for c in query.joins if self._is_tree_edge(c)]

    def residual_conditions(self, query: Query) -> list[JoinCondition]:
        return [c for c in query.joins if not self._is_tree_edge(c)]

    def _is_tree_edge(self, condition: JoinCondition) -> bool:
        a, b = condition.left_table, condition.right_table
        return self.parents.get(a) == b or self.parents.get(b) == a

    def label(self) -> str:
        return " -> ".join(self.order)


def generate_walk_plans(query: Query) -> list[WalkPlan]:
    """用回溯法枚举全部合法顺序和生成树。

    每加入一张表，它必须与至少一张已访问表相邻。若与多张已访问表相邻，则每个
    父表选择都会生成不同计划，因为非树边检查失败率可能不同。表数通常很小，
    穷举与论文一致；本实现额外设置 12 表保护，避免误用导致组合爆炸。
    """
    names = tuple(query.tables)
    if len(names) > 12:
        raise ValueError("教学版计划枚举最多支持 12 张表；更大查询需剪枝或外部优化器")
    if not names:
        raise ValueError("查询至少包含一张表")

    plans: list[WalkPlan] = []

    def backtrack(order: tuple[str, ...], parents: dict[str, str]) -> None:
        if len(order) == len(names):
            plans.append(WalkPlan(order, dict(parents)))
            return
        remaining = [name for name in names if name not in order]
        for candidate in remaining:
            # parent_candidates 保存所有能支持本次索引查找的已访问邻表。
            parent_candidates = [other for other, _ in query.neighbors(candidate) if other in order]
            if not order:
                parent_candidates = [""]
            for parent in parent_candidates:
                new_parents = dict(parents)
                if parent:
                    new_parents[candidate] = parent
                backtrack(order + (candidate,), new_parents)

    backtrack(tuple(), {})
    # 去重是防御性处理：正常单条件查询图不会产生重复，但调用者若重复给出
    # 同一连接条件，不应让优化器把同一个计划误当成多个独立方案。
    unique: dict[tuple[tuple[str, ...], tuple[tuple[str, str], ...]], WalkPlan] = {}
    for plan in plans:
        key = (plan.order, tuple(sorted(plan.parents.items())))
        unique[key] = plan
    return list(unique.values())


@dataclass
class PlanTrial:
    """单个计划试验期的可审计统计结果。"""

    plan: WalkPlan
    successes: int
    attempts: int
    mean_cost: float
    variance_x: float
    score: float
    moments: OnlineMoments


@dataclass
class OptimizationResult:
    """优化结果及未被丢弃的试验样本。"""

    best_plan: WalkPlan
    trials: list[PlanTrial]
    pooled_moments: OnlineMoments

    def as_rows(self) -> list[dict[str, object]]:
        """输出试验表，供实验脚本保存 CSV 和绘制计划对比图。"""
        return [
            {
                "plan": trial.plan.label(),
                "parents": str(trial.plan.parents),
                "attempts": trial.attempts,
                "successes": trial.successes,
                "success_rate": trial.successes / trial.attempts if trial.attempts else 0.0,
                "mean_cost": trial.mean_cost,
                "variance_x": trial.variance_x,
                "score": trial.score,
                "selected": trial.plan == self.best_plan,
            }
            for trial in self.trials
        ]


def choose_plan(
    query: Query,
    walker_factory: Callable[[WalkPlan, random.Random], object],
    value_fn: ValueFunction | None = None,
    tau: int = 100,
    max_rounds: int = 100_000,
    seed: int = 2026,
) -> OptimizationResult:
    """轮转试验各计划，最小化 ``Var[X] * E[T]``。

    这是论文第 4.2 节的核心：固定时间内估计量方差与单次游走方差和平均成本的
    乘积成正比。成本 T 在本项目中定义为索引访问及候选检查数，而非墙钟时间，
    因此比 Python 计时更稳定。任一计划积累 tau 次成功后停止；只有成功数至少
    tau/2 的计划参与最优比较，避免依据极少数成功路径估计方差。
    """
    if tau < 2:
        raise ValueError("tau 至少为 2，否则无法估计样本方差")
    plans = generate_walk_plans(query)
    value_fn = value_fn or (lambda path: 1.0)
    states = []
    for plan_id, plan in enumerate(plans):
        rng = random.Random(seed + plan_id * 1_000_003)
        walker = walker_factory(plan, rng)
        states.append({"plan": plan, "walker": walker, "successes": 0, "cost": 0.0,
                       "attempts": 0, "moments": OnlineMoments()})

    for _ in range(max_rounds):
        for state in states:
            result = state["walker"].walk(value_fn=value_fn)
            state["attempts"] += 1
            state["cost"] += result.cost
            state["moments"].update(result.weight, result.value)
            if result.success:
                state["successes"] += 1
        if any(state["successes"] >= tau for state in states):
            break
    else:
        raise RuntimeError("达到 max_rounds 仍无计划积累足够成功游走，请检查连接和选择谓词")

    trials: list[PlanTrial] = []
    pooled = OnlineMoments()
    for state in states:
        moments: OnlineMoments = state["moments"]
        attempts = state["attempts"]
        mean_cost = state["cost"] / attempts
        variance_x = moments.m2_x / (attempts - 1) if attempts > 1 else math.inf
        score = variance_x * mean_cost
        plan_trial = PlanTrial(state["plan"], state["successes"], attempts,
                               mean_cost, variance_x, score, moments)
        trials.append(plan_trial)
        pooled.merge(moments)

    eligible = [trial for trial in trials if trial.successes >= tau / 2]
    if not eligible:
        # 极端低成功率下没有计划达到支持阈值；选择已成功最多者并明确保留其
        # 试验统计，而不是让程序无结果。调用方可通过 trials 检查这一情形。
        eligible = trials
    best = min(eligible, key=lambda trial: trial.score)
    return OptimizationResult(best.plan, trials, pooled)
