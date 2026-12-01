"""命令行最小示例：``python -m wander_join --walks 10000``。"""

from __future__ import annotations

import argparse
import json

from .datasets import make_chain_query
from .exact import exact_aggregate
from .online import OnlineAggregator
from .plans import generate_walk_plans


def main() -> None:
    parser = argparse.ArgumentParser(description="Wander Join 三表链在线 COUNT 演示")
    parser.add_argument("--walks", type=int, default=10_000, help="随机游走次数")
    parser.add_argument("--n", type=int, default=2000, help="每张表的行数")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    args = parser.parse_args()

    query = make_chain_query(n=args.n, seed=args.seed)
    plan = generate_walk_plans(query)[0]
    aggregator = OnlineAggregator(query, plan, "count", seed=args.seed).run(args.walks)
    truth = exact_aggregate(query)
    result = aggregator.estimate().as_dict()
    result.update({"plan": plan.label(), "success_rate": aggregator.success_rate,
                   "exact_count": truth["count"]})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
