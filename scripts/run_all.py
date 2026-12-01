"""一键执行数据生成、测试与完整实验；报告生成见 reports/build_report.py。"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    python = sys.executable
    run([python, "scripts/generate_datasets.py"])
    run([python, "-m", "pytest", "-q"])
    run([python, "experiments/run_experiments.py"])
    print("测试与实验完成。若已安装 reportlab，可继续运行 python reports/build_report.py")


if __name__ == "__main__":
    main()
