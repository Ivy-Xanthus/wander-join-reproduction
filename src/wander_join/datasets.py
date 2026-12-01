"""可复现的合成数据集与 TPC-H 模式迷你数据生成器。

所有随机生成均显式接收 seed。数据是为了验证算法机制而生成的合成数据，不能
把其中的性能数字当作原论文 TPC-H 官方数据的复刻结果。
"""

from __future__ import annotations

import csv
from pathlib import Path
import random

from .schema import JoinCondition, Query, Table


def make_chain_query(n: int = 2000, key_domain: int = 500, seed: int = 7,
                     dangling_rate: float = 0.1, selective_r2: bool = False) -> Query:
    """生成 R0(k0) ⋈ R1(k0,k1) ⋈ R2(k1) 三表链。

    R0 的键均匀覆盖有限域；R1 同时含两个连接键；R2 的 value 既用于 SUM/AVG，
    也用于可选高选择率谓词。``dangling_rate`` 控制 R1 指向不存在 R0 键的比例，
    从而制造失败游走。R2 约有 10% 的 dangling 键，避免数据过于理想化。
    """
    rng = random.Random(seed)
    r0 = [{"id": i, "k0": i % key_domain} for i in range(n)]
    r1 = []
    for i in range(n):
        k0 = -i - 1 if rng.random() < dangling_rate else rng.randrange(key_domain)
        k1 = -i - 1 if rng.random() < 0.1 else rng.randrange(key_domain)
        r1.append({"id": i, "k0": k0, "k1": k1, "r1_value": rng.random() * 10})
    r2 = [
        {"id": i, "k1": rng.randrange(key_domain), "value": float(rng.randrange(1, 101)),
         "flag": i % 10 == 0}
        for i in range(n)
    ]
    tables = [Table("R0", r0), Table("R1", r1), Table("R2", r2)]
    joins = [JoinCondition("R0", "k0", "R1", "k0"),
             JoinCondition("R1", "k1", "R2", "k1")]
    selections = {"R2": lambda row: bool(row["flag"])} if selective_r2 else {}
    return Query({table.name: table for table in tables}, joins, selections)


def make_star_query(n: int = 500, key_domain: int = 100, seed: int = 17) -> Query:
    """生成一个中心事实表与三张维表连接的星型查询，用于测试“跳回父表”。"""
    rng = random.Random(seed)
    dimensions = []
    for dimension in range(3):
        key = f"k{dimension}"
        rows = [{"id": i, key: i % key_domain, f"v{dimension}": float(i % 13)}
                for i in range(n)]
        dimensions.append(Table(f"D{dimension}", rows))
    fact_rows = [{"id": i, **{f"k{d}": rng.randrange(key_domain) for d in range(3)},
                  "amount": float(rng.randrange(100))} for i in range(n)]
    fact = Table("F", fact_rows)
    joins = [JoinCondition("F", f"k{d}", f"D{d}", f"k{d}") for d in range(3)]
    tables = [fact, *dimensions]
    return Query({table.name: table for table in tables}, joins)


def make_triangle_query(extra_noise: int = 0, seed: int = 23) -> Query:
    """生成 R(A,B)⋈S(B,C)⋈T(C,A) 三角形有环查询。

    基本元组来自同一组完整三角形，因此一定存在连接结果；额外噪声边用于形成
    非树边检查失败。该查询常用来验证“生成树采样后恢复剩余边”的实现。
    """
    rng = random.Random(seed)
    triangles = [(i, (i + 1) % 7, (i + 2) % 11) for i in range(7)]
    r = [{"a": a, "b": b, "value": float(a + 1)} for a, b, _ in triangles]
    s = [{"b": b, "c": c} for _, b, c in triangles]
    t = [{"c": c, "a": a} for a, _, c in triangles]
    for i in range(extra_noise):
        r.append({"a": 100 + i, "b": rng.randrange(100), "value": 1.0})
        s.append({"b": rng.randrange(100), "c": 200 + i})
        t.append({"c": 200 + i, "a": 300 + i})
    tables = [Table("R", r), Table("S", s), Table("T", t)]
    joins = [JoinCondition("R", "b", "S", "b"),
             JoinCondition("S", "c", "T", "c"),
             JoinCondition("T", "a", "R", "a")]
    return Query({table.name: table for table in tables}, joins)


def write_query_csv(query: Query, directory: str | Path) -> None:
    """将查询涉及的所有表写为 UTF-8 CSV，供仓库直接附带小型数据。"""
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in query.tables.items():
        columns = list(table.rows[0])
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(table.rows)


def _parse(value: str) -> object:
    """读取 CSV 时恢复常用数值类型，避免连接键 '1' 与 1 不相等。"""
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            if value == "True":
                return True
            if value == "False":
                return False
            return value


def load_query_csv(directory: str | Path, joins: list[JoinCondition],
                   selections: dict[str, object] | None = None) -> Query:
    """从目录中的 ``表名.csv`` 重建查询；选择谓词由调用者提供。"""
    path = Path(directory)
    tables: dict[str, Table] = {}
    names = {condition.left_table for condition in joins} | {condition.right_table for condition in joins}
    for name in sorted(names):
        with (path / f"{name}.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [{key: _parse(value) for key, value in row.items()}
                    for row in csv.DictReader(handle)]
        tables[name] = Table(name, rows)
    return Query(tables, joins, selections or {})


def make_tpch_q3_mini(customers: int = 120, orders: int = 600,
                      lineitems: int = 1800, seed: int = 42) -> Query:
    """生成 TPC-H Q3 三表连接模式的迷你合成数据。

    表结构与查询语义借鉴 TPC-H Q3：CUSTOMER—ORDERS—LINEITEM，选择
    c_mktsegment='BUILDING'，聚合 l_extendedprice*(1-l_discount)。这些行不是
    官方 dbgen 输出，因此目录名和报告均明确标注 mini/synthetic。
    """
    rng = random.Random(seed)
    segments = ["BUILDING", "AUTOMOBILE", "MACHINERY", "HOUSEHOLD", "FURNITURE"]
    customer_rows = [{"c_custkey": i, "c_mktsegment": segments[i % len(segments)],
                      "c_nationkey": i % 25} for i in range(customers)]
    order_rows = [{"o_orderkey": i, "o_custkey": rng.randrange(customers),
                   "o_orderdate": f"1995-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}",
                   "o_shippriority": 0} for i in range(orders)]
    lineitem_rows = [{"l_orderkey": rng.randrange(orders),
                      "l_linenumber": i % 4 + 1,
                      "l_extendedprice": round(rng.uniform(100, 10000), 2),
                      "l_discount": round(rng.uniform(0, 0.1), 2),
                      "l_shipdate": f"1995-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"}
                     for i in range(lineitems)]
    tables = [Table("CUSTOMER", customer_rows), Table("ORDERS", order_rows),
              Table("LINEITEM", lineitem_rows)]
    joins = [JoinCondition("CUSTOMER", "c_custkey", "ORDERS", "o_custkey"),
             JoinCondition("ORDERS", "o_orderkey", "LINEITEM", "l_orderkey")]
    selections = {"CUSTOMER": lambda row: row["c_mktsegment"] == "BUILDING"}
    return Query({table.name: table for table in tables}, joins, selections)
