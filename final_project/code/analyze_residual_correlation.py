"""Descriptive within-run lag-one analysis of saved correction residuals."""
import csv
import math
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/evidence"
with (BASE / "raw/execution_budget/motion_traces.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
out = []
for run in dict.fromkeys(r["run_id"] for r in rows):
    seq = sorted((r for r in rows if r["run_id"] == run), key=lambda r: int(r["step"]))
    values = [float(r["correction_extra_sim_s"]) for r in seq]
    a, b = values[:-1], values[1:]
    ma, mb = stats.mean(a), stats.mean(b)
    denom = math.sqrt(sum((x-ma)**2 for x in a) * sum((y-mb)**2 for y in b))
    out.append({"run_id": run, "actions": len(values), "mean_residual_s": stats.mean(values),
                "lag1_pearson": sum((x-ma)*(y-mb) for x,y in zip(a,b))/denom if denom else "",
                "lag1_mae_s": stats.mean(abs(x-y) for x,y in zip(a,b)),
                "constant_mean_mae_s": stats.mean(abs(y-ma) for y in b)})
dest = BASE / "derived/execution_budget_pacing/residual_lag1.csv"
with dest.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for row in out:
    print(row)

