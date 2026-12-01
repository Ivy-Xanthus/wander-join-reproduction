"""生成仓库随附的小型 CSV 数据。

用法：``python scripts/generate_datasets.py``。脚本只覆盖 data/ 下同名合成数据，
不会下载或修改任何外部文件。大型实验数据由评估脚本在内存中按需生成。
"""

from pathlib import Path
import sys

# 允许在未 pip install -e . 的情况下直接运行本脚本。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wander_join.datasets import make_chain_query, make_tpch_q3_mini, write_query_csv


def main() -> None:
    chain = make_chain_query(n=100, key_domain=25, seed=7)
    write_query_csv(chain, ROOT / "data" / "chain_small")
    tpch = make_tpch_q3_mini(customers=120, orders=600, lineitems=1800, seed=42)
    write_query_csv(tpch, ROOT / "data" / "tpch_q3_mini")
    print("已生成 data/chain_small 与 data/tpch_q3_mini；两者均为合成数据。")


if __name__ == "__main__":
    main()
