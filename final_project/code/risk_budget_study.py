"""Evaluate causal motion-budget forecasts on held-out historical routes."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from execution_budget_replay import load_traces, write_csv
from p22_execution_budget import Predictor, calibrate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    source = root / "experiments/evidence/raw/execution_budget/motion_traces.csv"
    output = root / "experiments/evidence/derived/risk_budget"
    output.mkdir(parents=True, exist_ok=True)
    rows = load_traces(source)
    groups = {}
    for row in rows:
        groups.setdefault(row["run_id"], []).append(row)
    for group in groups.values():
        group.sort(key=lambda r: r["step"])
    predictions, budgets = [], []
    modes = ("fixed_q75", "previous_residual", "risk_aware")
    for run, group in groups.items():
        training = [r for other, records in groups.items() if other != run for r in records]
        calibration = calibrate(training)
        object_name = group[0]["object"]
        pair = [sum(r["wall"] for r in records) for records in groups.values()
                if records[0]["object"] == object_name]
        for mode in modes:
            predictor = Predictor(calibration, mode)
            forecasts = []
            for row in group:
                estimate = predictor.predict(row["nominal"])
                forecasts.append(estimate["forecast_s"])
                predictions.append({"run_id": run, "object": object_name, "mode": mode,
                                    "step": row["step"], "wall_s": row["wall"], **estimate,
                                    "covered": estimate["forecast_s"] >= row["wall"]})
                predictor.update(row["nominal"], row["sim"], row["wall"])
            caps = [("nested", p, min(pair) * p / 100) for p in range(30, 71)]
            caps.append(("prospective_absolute", 0, {"Bunny": 40, "Dragon": 115}[object_name]))
            for kind, percent, cap in caps:
                spent, count = 0.0, 0
                for row, forecast in zip(group, forecasts):
                    if forecast > cap - spent:
                        break
                    spent += row["wall"]
                    count += 1
                budgets.append({"run_id": run, "object": object_name, "mode": mode,
                                "kind": kind, "percent": percent, "cap_s": cap,
                                "admitted": count, "spent_s": spent,
                                "utilization": spent / cap, "overrun_s": max(0.0, spent - cap)})
    summary = {"scope": "Retrospective fixed-order prefixes; nested caps are dependent.",
               "calibration": "leave-one-run-out; all completed historical runs for online freeze",
               "risk_weight": 1.0, "mse_ema_alpha": 0.25, "methods": {}}
    for mode in modes:
        pred = [r for r in predictions if r["mode"] == mode]
        nested = [r for r in budgets if r["mode"] == mode and r["kind"] == "nested"]
        absolute = [r for r in budgets if r["mode"] == mode and r["kind"] == "prospective_absolute"]
        summary["methods"][mode] = {
            "actions": len(pred), "upper_coverage": statistics.mean(r["covered"] for r in pred),
            "forecast_mae_s": statistics.mean(abs(r["forecast_s"] - r["wall_s"]) for r in pred),
            "nested_cases": len(nested), "nested_overruns": sum(r["overrun_s"] > 1e-9 for r in nested),
            "nested_max_overrun_s": max(r["overrun_s"] for r in nested),
            "nested_mean_utilization": statistics.mean(r["utilization"] for r in nested),
            "nested_mean_admitted": statistics.mean(r["admitted"] for r in nested),
            "absolute_cases": len(absolute), "absolute_overruns": sum(r["overrun_s"] > 1e-9 for r in absolute)}
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "prefixes.csv", budgets)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "frozen_calibration.json").write_text(json.dumps(calibrate(rows), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
