"""小规模精确连接与穷举期望，用作随机算法的正确性基准。"""

from __future__ import annotations

import math
from typing import Iterator, Mapping

from .plans import WalkPlan
from .schema import GroupFunction, JoinIndex, Query, Row, ValueFunction


def iter_exact_join(query: Query) -> Iterator[dict[str, Row]]:
    """用索引嵌套循环枚举满足全部条件的连接路径。

    该函数只用于测试和生成真实答案，不属于 Wander Join。选择下一个表时优先
    使用已与路径相邻的表，以便通过哈希索引限制候选；随后检查它与所有已访问表
    的连接条件，保证有环查询的非树边也不会遗漏。
    """
    index = JoinIndex(query)
    remaining = set(query.tables)
    # 从满足选择谓词后最小的表开始，降低精确基准的运行时间。
    start = min(remaining, key=lambda name: len(query.eligible_indices(name)))
    path: dict[str, Row] = {}

    def visit(table: str, candidates: list[int]) -> Iterator[dict[str, Row]]:
        predicate = query.selections.get(table)
        for row_id in candidates:
            row = query.tables[table].rows[row_id]
            if predicate is not None and not predicate(row):
                continue
            if any(row[c.other(table)[1]] != path[c.other(table)[0]][c.other(table)[2]]
                   for _, c in query.neighbors(table) if c.other(table)[0] in path):
                continue
            path[table] = row
            remaining.remove(table)
            if not remaining:
                yield dict(path)
            else:
                # 优先挑与已访问路径相邻的表，直接使用其中一个连接索引。
                connected = [(name, c) for name in remaining for c in query.joins
                             if c.touches(name) and c.other(name)[0] in path]
                if connected:
                    next_table, condition = connected[0]
                    parent, next_key, parent_key = condition.other(next_table)
                    parent_value = path[parent][parent_key]
                    next_candidates = index.lookup(next_table, next_key, parent_value)
                else:
                    # 对不连通查询图退化为笛卡尔积；论文应用场景一般为连通图，
                    # 保留该分支可让精确基准行为完整且容易发现查询书写错误。
                    next_table = sorted(remaining)[0]
                    next_candidates = query.eligible_indices(next_table)
                yield from visit(next_table, next_candidates)
            remaining.add(table)
            del path[table]

    yield from visit(start, query.eligible_indices(start))


def exact_aggregate(query: Query, value_fn: ValueFunction | None = None,
                    group_fn: GroupFunction | None = None) -> dict[str, object]:
    """计算 COUNT、SUM、AVG 以及可选分组的真实答案。"""
    value_fn = value_fn or (lambda path: 1.0)
    count = 0
    total = 0.0
    groups: dict[object, list[float]] = {}
    for path in iter_exact_join(query):
        value = float(value_fn(path))
        count += 1
        total += value
        if group_fn is not None:
            group = group_fn(path)
            groups.setdefault(group, [0, 0.0])
            groups[group][0] += 1
            groups[group][1] += value
    result: dict[str, object] = {
        "count": count,
        "sum": total,
        "avg": total / count if count else math.nan,
    }
    if group_fn is not None:
        result["groups"] = {
            group: {"count": int(values[0]), "sum": values[1],
                    "avg": values[1] / values[0] if values[0] else math.nan}
            for group, values in groups.items()
        }
    return result


def exhaustive_walk_expectation(query: Query, plan: WalkPlan,
                                value_fn: ValueFunction | None = None) -> tuple[float, float, float]:
    """枚举所有可能游走，精确计算单步 COUNT/SUM 权重及成功率的期望。

    与 Monte Carlo 检验不同，这里没有随机抽样误差。递归分支概率严格按执行器
    定义计算，最终 ``E[u]`` 必须精确等于连接 COUNT，``E[u*v]`` 必须精确等于
    SUM（只受浮点舍入影响）。单元测试借此能定位权重分母、失败记零等细微错误。
    """
    value_fn = value_fn or (lambda path: 1.0)
    index = JoinIndex(query)
    start = plan.order[0]
    start_candidates = query.eligible_indices(start)
    total_count = 0.0
    total_sum = 0.0
    total_success_probability = 0.0

    if not start_candidates:
        return 0.0, 0.0, 0.0

    def recurse(position: int, path: dict[str, Row], probability: float) -> None:
        nonlocal total_count, total_sum, total_success_probability
        if position == len(plan.order):
            for condition in plan.residual_conditions(query):
                if (path[condition.left_table][condition.left_key]
                        != path[condition.right_table][condition.right_key]):
                    return  # 失败路径对期望贡献 0，但其概率保留在分支总和中。
            value = float(value_fn(path))
            inverse_probability = 1.0 / probability
            total_count += probability * inverse_probability
            total_sum += probability * inverse_probability * value
            total_success_probability += probability
            return

        table = plan.order[position]
        parent = plan.parents[table]
        condition = next(c for c in query.joins if c.touches(table) and c.touches(parent))
        _, parent_key, child_key = condition.other(parent)
        raw = index.lookup(table, child_key, path[parent][parent_key])
        if not raw:
            return
        predicate = query.selections.get(table)
        candidates = [row_id for row_id in raw
                      if predicate is None or predicate(query.tables[table].rows[row_id])]
        for row_id in candidates:
            path[table] = query.tables[table].rows[row_id]
            recurse(position + 1, path, probability / len(raw))
            del path[table]

    for row_id in start_candidates:
        recurse(1, {start: query.tables[start].rows[row_id]}, 1.0 / len(start_candidates))
    return total_count, total_sum, total_success_probability
