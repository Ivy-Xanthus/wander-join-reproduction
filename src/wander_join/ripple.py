"""独立批次 Ripple Join 风格基线。

原论文比较的是完整 Ripple Join 及其专用置信区间。本复现为了把评估重点放在
“盲目均匀抽样导致连接命中率低”这一机制上，使用独立批次：每批从每表无放回
抽取 n_i 行，计算样本子表精确连接，再乘 Π_i |R_i|/n_i。每批估计无偏，批间
独立，因此可直接使用与主算法相同的大样本置信区间。它不是 DBO/Turbo DBO，
也不声称复刻 Ripple Join 的增量相关样本方差公式。
"""

from __future__ import annotations

import random

from .estimator import Estimate, OnlineMoments
from .exact import iter_exact_join
from .schema import Query, Table, ValueFunction


class IndependentRippleJoin:
    """以独立子表连接批次估计连接聚合。"""

    def __init__(self, query: Query, sample_size: int = 20,
                 aggregate: str = "count", value_fn: ValueFunction | None = None,
                 confidence: float = 0.95, seed: int = 2026):
        if sample_size < 1:
            raise ValueError("sample_size 必须为正整数")
        self.query = query
        self.sample_size = sample_size
        self.aggregate = aggregate
        self.value_fn = value_fn or (lambda path: 1.0)
        self.confidence = confidence
        self.rng = random.Random(seed)
        self.moments = OnlineMoments()
        self.batches = 0
        self.nonempty_batches = 0
        self.sampled_tuples = 0
        self.sampled_join_results = 0

    def run(self, batches: int = 1) -> "IndependentRippleJoin":
        """追加独立批次；每批样本行数为各表 sample_size 之和。"""
        for _ in range(batches):
            sampled_tables: dict[str, Table] = {}
            scale = 1.0
            for name, table in self.query.tables.items():
                n = min(self.sample_size, len(table.rows))
                rows = self.rng.sample(list(table.rows), n)
                sampled_tables[name] = Table(name, rows)
                scale *= len(table.rows) / n
                self.sampled_tuples += n
            sampled_query = Query(sampled_tables, self.query.joins, self.query.selections)
            count = 0
            total = 0.0
            for path in iter_exact_join(sampled_query):
                count += 1
                total += float(self.value_fn(path))
            # 将一批看作一个观测：U 是总量 COUNT 估计，X=U*V 是 SUM 估计。
            # AVG 最终通过所有批次的 X/U 比值获得，与全文 AVG 定义一致。
            u = scale * count
            x = scale * total
            v = x / u if u else 0.0
            self.moments.update(u, v)
            self.batches += 1
            self.sampled_join_results += count
            if count:
                self.nonempty_batches += 1
        return self

    def estimate(self) -> Estimate:
        return self.moments.estimate(self.aggregate, self.confidence)

    @property
    def nonempty_rate(self) -> float:
        return self.nonempty_batches / self.batches if self.batches else 0.0
