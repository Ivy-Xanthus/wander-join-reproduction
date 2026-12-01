"""在线无偏估计、Welford 方差和正态近似置信区间。

每次随机游走产生两个量：
    u = 成功路径的逆采样概率 1/p；失败路径的 u = 0；
    x = u * v，其中 v 是该连接结果上的聚合表达式值。

COUNT 使用 mean(u)，SUM 使用 mean(x)，AVG 使用 mean(x)/mean(u)。
所有游走（包括失败游走）都必须进入统计量，否则估计会产生选择偏差。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist


@dataclass(frozen=True)
class Estimate:
    """某一时点的聚合估计。

    ``half_width`` 是置信区间半宽而非全宽；``relative_half_width`` 用绝对值
    归一化，便于跨不同真实值的查询比较。均值接近零时该相对指标没有稳定意义，
    因而返回 ``inf``，不掩盖其不可解释性。
    """

    aggregate: str
    value: float
    variance: float
    half_width: float
    n: int
    confidence: float
    group: object | None = None

    @property
    def lower(self) -> float:
        return self.value - self.half_width

    @property
    def upper(self) -> float:
        return self.value + self.half_width

    @property
    def relative_half_width(self) -> float:
        if self.value == 0 or not math.isfinite(self.value):
            return math.inf
        return self.half_width / abs(self.value)

    def as_dict(self) -> dict[str, object]:
        """转成便于 pandas/CSV 输出的扁平字典。"""
        return {
            "aggregate": self.aggregate,
            "group": self.group,
            "n": self.n,
            "estimate": self.value,
            "variance": self.variance,
            "ci_lower": self.lower,
            "ci_upper": self.upper,
            "ci_half_width": self.half_width,
            "relative_half_width": self.relative_half_width,
            "confidence": self.confidence,
        }


class OnlineMoments:
    """用一次遍历维护 u、x 的均值、方差和协方差。

    直接使用 ``sum((x-mean)**2)`` 需要保存全部样本；本类使用 Welford 在线
    更新，只用 O(1) 内存，且比“平方和减和的平方”具有更好的数值稳定性。
    ``m2_u``/``m2_x`` 是离差平方和，``cross`` 是离差乘积和；除以 n-1 才得到
    样本方差/协方差。估计均值的方差还要再除以 n，这一点在 ``estimate`` 中完成。
    """

    def __init__(self) -> None:
        self.n = 0
        self.mean_u = 0.0
        self.mean_x = 0.0
        self.m2_u = 0.0
        self.m2_x = 0.0
        self.cross = 0.0

    def update(self, u: float, v: float) -> None:
        """加入一次游走；``u`` 是逆概率权重，``v`` 是未加权表达式值。"""
        x = u * v
        self.n += 1
        delta_u = u - self.mean_u
        delta_x = x - self.mean_x
        self.mean_u += delta_u / self.n
        self.mean_x += delta_x / self.n
        delta2_u = u - self.mean_u
        delta2_x = x - self.mean_x
        self.m2_u += delta_u * delta2_u
        self.m2_x += delta_x * delta2_x
        # 协方差的在线更新使用“旧均值偏差 × 新均值偏差”。左右交换只会
        # 产生相同极限，这里固定一种写法以保证跨平台结果可复现。
        self.cross += delta_u * delta2_x

    def merge(self, other: "OnlineMoments") -> None:
        """合并另一批独立游走，用于保留计划优化阶段的全部试验样本。"""
        if other.n == 0:
            return
        if self.n == 0:
            self.n = other.n
            self.mean_u = other.mean_u
            self.mean_x = other.mean_x
            self.m2_u = other.m2_u
            self.m2_x = other.m2_x
            self.cross = other.cross
            return
        total = self.n + other.n
        delta_u = other.mean_u - self.mean_u
        delta_x = other.mean_x - self.mean_x
        self.m2_u += other.m2_u + delta_u * delta_u * self.n * other.n / total
        self.m2_x += other.m2_x + delta_x * delta_x * self.n * other.n / total
        self.cross += other.cross + delta_u * delta_x * self.n * other.n / total
        self.mean_u += delta_u * other.n / total
        self.mean_x += delta_x * other.n / total
        self.n = total

    def copy(self) -> "OnlineMoments":
        """创建独立副本，防止不同计划或不同分组共享可变状态。"""
        result = OnlineMoments()
        result.merge(self)
        return result

    def estimate(self, aggregate: str, confidence: float = 0.95, group: object | None = None) -> Estimate:
        """根据当前样本计算 COUNT、SUM 或 AVG 及其渐近置信区间。

        论文采用大样本正态近似。样本量不足两次时无法估计方差，返回无穷半宽；
        AVG 的 ``mean_u`` 为零时比值没有定义，返回 NaN 和无穷区间，而不是静默
        返回 0。AVG 的方差来自比值估计量的 Delta 方法，对应原论文附录 A。
        """
        aggregate = aggregate.lower()
        if aggregate not in {"count", "sum", "avg"}:
            raise ValueError("aggregate 仅支持 count、sum、avg")
        if not 0 < confidence < 1:
            raise ValueError("confidence 必须位于 (0, 1)")

        if aggregate == "sum":
            value = self.mean_x
        elif aggregate == "count":
            value = self.mean_u
        else:
            value = self.mean_x / self.mean_u if self.mean_u != 0 else math.nan

        if self.n < 2 or (aggregate == "avg" and self.mean_u == 0):
            variance = math.inf
            half_width = math.inf
        else:
            var_u = self.m2_u / (self.n - 1)
            var_x = self.m2_x / (self.n - 1)
            cov_xu = self.cross / (self.n - 1)
            if aggregate == "sum":
                variance = var_x / self.n
            elif aggregate == "count":
                variance = var_u / self.n
            else:
                ratio = self.mean_x / self.mean_u
                numerator = var_x - 2 * ratio * cov_xu + ratio * ratio * var_u
                # 浮点舍入可能使理论非负的表达式得到极小负数，截断到 0。
                variance = max(0.0, numerator / (self.n * self.mean_u * self.mean_u))
            # z 是 (1+confidence)/2 标准正态分位数，例如 95% 对应约 1.95996。
            z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
            half_width = z * math.sqrt(max(0.0, variance))

        return Estimate(aggregate, value, variance, half_width, self.n, confidence, group)
