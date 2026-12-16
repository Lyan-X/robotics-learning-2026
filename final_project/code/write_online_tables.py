"""Write LaTeX tables and a numerical claim ledger from audited results."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    if not args.historical_only:
        rows = json.loads((args.evidence / "online_summary.json").read_text())
        if len(rows) != 6 or len({(r["object"], r["mode"]) for r in rows}) != 6:
            raise ValueError("six distinct conditions required")
        if any(not r["evidence_valid"] or not r["quality"] for r in rows):
            raise ValueError("all runs require audited quality")
    labels = {"fixed_q75": "Fixed q75", "previous_residual": "Previous", "risk_aware": "Risk-aware"}
    lines = [r"\begin{table*}[t]", r"\centering\small",
             r"\caption{Actual online stops under predeclared motion-wall caps. Active views exclude the initial observation. Depth RMSE, mask IoU and target-depth coverage are means over eight held-out views per terminal map. Elapsed time is the mapper-loop interval, including sensing and mapping but excluding launch and preflight. One run per cell.}",
             r"\label{tab:online}", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
             r"Object & Gate & Cap (s) & Motion (s) & Overrun (s) & Views & Loop (s) & RMSE (mm) & IoU & Coverage \\", r"\midrule"]
    if not args.historical_only:
        for obj in ("Bunny", "Dragon"):
            for mode in labels:
                r = next(r for r in rows if r["object"] == obj and r["mode"] == mode)
                q = r["quality"]
                lines.append(f"{obj} & {labels[mode]} & {r['cap_s']:.0f} & {r['motion_s']:.2f} & "
                             f"{r['overrun_s']:.2f} & {r['active_observations']} & {r['end_to_end_s']:.1f} & "
                             f"{q['depth_rmse_mm_mean']:.2f} & {q['mask_iou_mean']:.3f} & "
                             f"{q['depth_target_coverage_fraction_mean']:.3f} " + r"\\")
            if obj == "Bunny":
                lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    if not args.historical_only:
        (args.output / "online_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    hist = json.loads((args.evidence / "risk_replay_summary.json").read_text())["methods"]
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Historical leave-one-route-out forecasts and nested prefix replay. The 164 caps per gate reuse four routes.}",
             r"\label{tab:replay}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"Gate & MAE (s) & Coverage & Overruns \\", r"\midrule"]
    for mode, label in labels.items():
        h = hist[mode]
        lines.append(f"{label} & {h['forecast_mae_s']:.3f} & {100*h['upper_coverage']:.1f}\\% & "
                     f"{h['nested_overruns']}/164 " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (args.output / "replay_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote tables for", len(rows), "runs")


if __name__ == "__main__":
    main()

