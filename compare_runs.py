"""Compare two evaluated runs metric by metric (a simple regression check).

Usage: uv run python compare_runs.py k3 k1
"""
import json
import sys
from pathlib import Path

baseline_name, experiment_name = sys.argv[1], sys.argv[2]
baseline = json.loads((Path("runs") / baseline_name / "summary.json").read_text())
experiment = json.loads((Path("runs") / experiment_name / "summary.json").read_text())

print(f"\n{'Metric':<20}{baseline_name:>12}{experiment_name:>12}{'Change':>10}")
print("-" * 54)
for metric, b in baseline["metrics"].items():
    e = experiment["metrics"][metric]
    change = e["mean"] - b["mean"]
    flag = "  <- worse" if change < -0.05 else ""
    print(f"{metric:<20}{b['mean']:>12.3f}{e['mean']:>12.3f}{change:>+10.3f}{flag}")
