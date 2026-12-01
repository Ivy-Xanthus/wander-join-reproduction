"""关系数据、连接查询与内存哈希索引的定义。

本模块只负责描述“数据是什么”以及“查询要连接什么”，不执行随机游走。
表和查询均使用 Python 原生对象表示，便于读者在测试中直接构造小规模例子，
也便于从 CSV 文件载入数据。生产数据库通常会把这些元数据保存在系统目录中，
这里为了突出论文算法而做了有意简化。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable, Iterable, Mapping, Sequence


# 一行数据采用“列名 -> 值”的字典。算法只要求连接键可哈希、聚合值可转为浮点数。
Row = dict[str, object]
Selection = Callable[[Row], bool]
ValueFunction = Callable[[Mapping[str, Row]], float]
GroupFunction = Callable[[Mapping[str, Row]], Hashable]


@dataclass(frozen=True)
class Table:
    """一张内存关系表。

    参数：
        name: 表名，也是查询结果路径中访问该表的键。
        rows: 不可变序列语义下的行集合；构造后不应原地增删行，否则索引会失效。
    """

    name: str
    rows: Sequence[Row]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("表名不能为空")
        if len(self.rows) == 0:
            raise ValueError(f"表 {self.name} 至少应包含一行；空表请在外层特判")


@dataclass(frozen=True)
class JoinCondition:
    """一个等值连接条件，例如 ``R1.k = R2.k``。

    论文还支持 theta-join；本复现聚焦最常见的等值自然连接和主外键连接。
    两个方向都会在查询图中保留，游走时由父表和子表的角色决定索引查找方向。
    """

    left_table: str
    left_key: str
    right_table: str
    right_key: str

    def touches(self, table: str) -> bool:
        """判断条件是否涉及指定表。"""
        return table in (self.left_table, self.right_table)

    def other(self, table: str) -> tuple[str, str, str]:
        """从 ``table`` 的视角返回（另一张表、本表键、另一表键）。"""
        if table == self.left_table:
            return self.right_table, self.left_key, self.right_key
        if table == self.right_table:
            return self.left_table, self.right_key, self.left_key
        raise KeyError(f"连接条件 {self} 不涉及表 {table}")


@dataclass
class Query:
    """描述一个 select-project-join-aggregate 查询的连接部分。

    ``selections`` 是表级过滤谓词；``joins`` 构成查询图。聚合表达式不放在
    这里，而由估计器的 ``value_fn`` 传入，这样同一查询可以复用索引估计多个
    COUNT/SUM/AVG，无须重复构建数据图。
    """

    tables: dict[str, Table]
    joins: list[JoinCondition]
    selections: dict[str, Selection] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for condition in self.joins:
            if condition.left_table not in self.tables or condition.right_table not in self.tables:
                raise ValueError(f"连接条件引用了不存在的表：{condition}")
            if condition.left_table == condition.right_table:
                raise ValueError("本实现不支持同一表实例的自连接；请用不同别名创建两个 Table")
        for table_name in self.selections:
            if table_name not in self.tables:
                raise ValueError(f"选择谓词引用了不存在的表：{table_name}")

    def neighbors(self, table: str) -> list[tuple[str, JoinCondition]]:
        """返回查询图中的相邻表及对应条件，顺序稳定以保证实验可复现。"""
        result: list[tuple[str, JoinCondition]] = []
        for condition in self.joins:
            if condition.touches(table):
                other, _, _ = condition.other(table)
                result.append((other, condition))
        return result

    def eligible_indices(self, table: str) -> list[int]:
        """返回满足表级选择谓词的行下标。

        若该表是随机游走起点，算法会从这些行中均匀抽样，并把分母从 |R|
        换成满足谓词的元组数。这对应论文第 3.5 节利用选择索引直接采样；
        这里用预先物化的下标列表模拟该索引。
        """
        predicate = self.selections.get(table)
        if predicate is None:
            return list(range(len(self.tables[table].rows)))
        return [i for i, row in enumerate(self.tables[table].rows) if predicate(row)]


class JoinIndex:
    """按表和连接列组织的哈希索引。

    索引内容为 ``(table, column) -> (连接键 -> [行下标])``。保存行下标而非
    复制整行，既避免内存膨胀，也对应原论文二级索引保存记录指针的做法。
    等值查找平均复杂度为 O(1)，返回具有相同键的全部候选行。
    """

    def __init__(self, query: Query):
        self._query = query
        self._entries: dict[tuple[str, str], dict[Hashable, list[int]]] = {}
        required_columns = {(c.left_table, c.left_key) for c in query.joins}
        required_columns.update((c.right_table, c.right_key) for c in query.joins)
        for table_name, column in sorted(required_columns):
            index: dict[Hashable, list[int]] = {}
            for row_id, row in enumerate(query.tables[table_name].rows):
                if column not in row:
                    raise KeyError(f"表 {table_name} 的第 {row_id} 行缺少连接列 {column}")
                index.setdefault(row[column], []).append(row_id)
            self._entries[(table_name, column)] = index

    def lookup(self, table: str, column: str, key: Hashable) -> list[int]:
        """返回匹配行下标；不存在键时返回空列表而不是抛出异常。"""
        return self._entries[(table, column)].get(key, [])

    def memory_entry_count(self) -> int:
        """返回索引键值项数量，用于报告索引开销的粗略量级。"""
        return sum(len(index) for index in self._entries.values())


def make_query(
    tables: Iterable[Table],
    joins: Iterable[JoinCondition],
    selections: dict[str, Selection] | None = None,
) -> Query:
    """从表序列便捷构造查询，并检查表名是否重复。"""
    table_list = list(tables)
    table_dict = {table.name: table for table in table_list}
    if len(table_dict) != len(table_list):
        raise ValueError("查询中的表名（或别名）不能重复")
    return Query(table_dict, list(joins), selections or {})
