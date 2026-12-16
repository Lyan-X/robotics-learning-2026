"""Summarize causal online forecast errors and stop decisions per run."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence
    rows = json.loads((root / "online_summary.json").read_text())
    results = []
    for row in rows:
        events = [json.loads(s) for s in (root / (row["run_id"] + "_events.jsonl")).read_text().splitlines()]
        gates = [e for e in events if e["event"] == "admission"]
        done = [e for e in events if e["event"] == "completion"]
        if len(gates) != len(done) + 1 or gates[-1]["admitted"]:
            raise ValueError("expected a single terminal rejection")
        errors = [g["forecast_s"] - d["measured_wall_s"] for g, d in zip(gates, done)]
        nominal_delta = [abs(d["predicted_nominal_sim_s"] - d["actual_nominal_sim_s"]) for d in done]
        stop = gates[-1]
        results.append({"object": row["object"], "mode": row["mode"], "actions": len(done),
                        "forecast_mae_s": statistics.mean(abs(e) for e in errors),
                        "forecast_upper_coverage": statistics.mean(e >= 0 for e in errors),
                        "mean_margin_s": statistics.mean(g["margin_s"] for g in gates[:-1]),
                        "nominal_discrepancy_mae_s": statistics.mean(nominal_delta),
                        "stop_forecast_s": stop["forecast_s"], "stop_remaining_s": stop["remaining_s"],
                        "stop_margin_s": stop["margin_s"], "stop_plan_index": stop["route_index"]})
    (root / "online_forecast_analysis.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (root / "online_forecast_analysis.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

