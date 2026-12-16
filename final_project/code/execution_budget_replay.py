"""Offline execution-time budget replay for saved ObjSplat ActiveScan traces.

The script can export compact, hashed motion records from the read-only
ActiveScan-RL run folders, then evaluate prefix admission using only the
exported records and saved reconstruction checkpoints. It never starts Isaac
Sim and does not modify the source runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


HZ = 120.0
MINIMUM_SEGMENT_S = 2.4
SETTLE_TICKS = 72
CORRECTION_SEGMENT_S = 3.0
EMA_ALPHA = 0.25
BUDGET_FRACTIONS = (0.30, 0.50, 0.70)
METHODS = (
    "nominal_no_reserve",
    "fixed_q75_reserve",
    "adaptive_ewma",
    "adaptive_ewma_floor",
    "scale_only_ewma",
    "residual_only_ewma",
    "previous_residual",
)
PLOT_METHODS = METHODS[:4]
METHOD_LABELS = {
    "nominal_no_reserve": "Nominal",
    "fixed_q75_reserve": "Fixed q75",
    "adaptive_ewma": "Adaptive EWMA",
    "adaptive_ewma_floor": "Adaptive + floor",
    "scale_only_ewma": "Scale only",
    "residual_only_ewma": "Residual only",
    "previous_residual": "Previous residual",
}
RUNS = {
    "20261128T030544Z_p22_online_bunny_matte_fixed_r06": ("Bunny", "Fixed"),
    "20261128T062918Z_p22_online_bunny_matte_nbpp_r08": ("Bunny", "NBP-P"),
    "20261128T223231Z_p22_online_dragon_fixed_pair02_r02": ("Dragon", "Fixed"),
    "20261128T212829Z_p22_online_dragon_nbpp_pair02_r01": ("Dragon", "NBP-P"),
}

VELOCITY_LIMITS = [2.5] * 7 + [90.0]
ACCELERATION_LIMITS = [25.0] * 7 + [240.0]
JERK_LIMITS = [2500.0] * 7 + [16000.0]

TRACE_FIELDS = [
    "run_id", "object", "policy", "step", "source_status", "decision_index",
    "start_actuators_json", "goal_actuators_json", "nominal_sim_s",
    "measured_sim_s", "measured_wall_s", "correction_extra_sim_s",
    "position_error_m", "orientation_error_deg", "bias_update_count",
    "source_summary_sha256", "source_trace_sha256",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def nominal_duration(start: Sequence[float], goal: Sequence[float]) -> float:
    """Reproduce the recorded P22 synchronized quintic command and settle time."""
    if len(start) != 8 or len(goal) != 8:
        raise ValueError("each start and goal must contain 7 FR3 joints plus table yaw")
    delta = [abs(float(b) - float(a)) for a, b in zip(start, goal)]
    limits = (VELOCITY_LIMITS, ACCELERATION_LIMITS, JERK_LIMITS)
    orders = (
        [1.875 * value for value in delta],
        [(10.0 / math.sqrt(3.0)) * value for value in delta],
        [60.0 * value for value in delta],
    )
    duration_bounds = []
    for derivative_order, terms in enumerate(orders, start=1):
        for axis, term in enumerate(terms):
            duration_bounds.append(
                (term / (0.55 * limits[derivative_order - 1][axis]))
                ** (1.0 / derivative_order)
            )
    move_s = max(MINIMUM_SEGMENT_S, *duration_bounds)
    command_ticks = math.ceil(HZ * move_s - 1e-10)
    return command_ticks / HZ + SETTLE_TICKS / HZ


def find_project_root(script_path: Path) -> Path:
    for candidate in script_path.resolve().parents:
        if (candidate / "experiments" / "evidence" / "raw").is_dir() and (
            candidate / "paper"
        ).is_dir():
            return candidate
    raise FileNotFoundError("cannot locate project root containing experiments/ and paper/")


def export_traces(source_root: Path, output_csv: Path, manifest_path: Path) -> None:
    rows = []
    provenance = {"schema": "execution_budget_trace_export_v1", "runs": []}
    for run_id, (object_name, policy) in RUNS.items():
        run_dir = source_root / run_id
        manifest_file = run_dir / "run_manifest.json"
        if not manifest_file.is_file():
            raise FileNotFoundError("missing run manifest: %s" % run_id)
        run_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        expected_policy = (
            "Fixed" if run_manifest.get("execution_semantics") == "fixed_view_schedule_complete_path"
            else "NBP-P"
        )
        if expected_policy != policy:
            raise ValueError("policy semantics disagree for %s" % run_id)

        summary_files = sorted((run_dir / "robot_trajectory").glob("to_observation_*.json"))
        if not summary_files:
            raise FileNotFoundError("no motion summaries in %s" % run_id)
        run_controller = {}
        for rel in ("source_snapshot/p22_active_loop.py", "source_snapshot/run_p22_active_isaac.py"):
            source_file = run_dir / rel
            if source_file.is_file():
                run_controller[rel] = sha256(source_file)
        run_record = {
            "run_id": run_id,
            "object": object_name,
            "policy": policy,
            "execution_semantics": run_manifest.get("execution_semantics"),
            "manifest_sha256": sha256(manifest_file),
            "controller_source_sha256": run_controller,
            "motion_count": 0,
        }
        for order, summary_file in enumerate(summary_files, start=1):
            record = json.loads(summary_file.read_text(encoding="utf-8"))
            start = [float(x) for x in record["start_fr3_joint_positions_rad"]]
            goal = [float(x) for x in record["requested_fr3_joint_positions_rad"]]
            start.append(float(record["start_table_deg"]))
            goal.append(float(record["requested_table_deg"]))
            nominal_s = nominal_duration(start, goal)
            sim_s = float(record["simulation_motion_s"])
            wall_s = float(record["motion_wall_s"])
            trace_rel = record.get("trace")
            trace_file = run_dir / Path(trace_rel) if trace_rel else None
            if not trace_file or not trace_file.is_file():
                raise FileNotFoundError("missing trace for %s" % summary_file.name)
            trace_digest = sha256(trace_file)
            if record.get("trace_sha256") != trace_digest:
                raise ValueError("trace checksum mismatch for %s" % summary_file.name)
            with trace_file.open("r", encoding="utf-8") as stream:
                sample_count = sum(1 for _ in stream)
            if abs(sample_count / HZ - sim_s) > 0.02:
                raise ValueError("trace sample count and simulation duration disagree: %s" % summary_file.name)
            if not math.isfinite(wall_s) or wall_s <= 0 or sim_s <= 0:
                raise ValueError("invalid execution duration in %s" % summary_file.name)
            extra_s = max(0.0, sim_s - nominal_s)
            correction_segments = round(extra_s / CORRECTION_SEGMENT_S)
            if abs(extra_s - correction_segments * CORRECTION_SEGMENT_S) > 0.12:
                raise ValueError("unexpected correction-time residual in %s" % summary_file.name)
            compensation = record.get("joint_command_bias_compensation") or {}
            rows.append({
                "run_id": run_id,
                "object": object_name,
                "policy": policy,
                "step": order,
                "source_status": record.get("status", ""),
                "decision_index": record.get("decision_index", ""),
                "start_actuators_json": json.dumps(start, separators=(",", ":")),
                "goal_actuators_json": json.dumps(goal, separators=(",", ":")),
                "nominal_sim_s": "%.9f" % nominal_s,
                "measured_sim_s": "%.9f" % sim_s,
                "measured_wall_s": "%.9f" % wall_s,
                "correction_extra_sim_s": "%.9f" % extra_s,
                "position_error_m": record.get("position_error_m", ""),
                "orientation_error_deg": record.get("orientation_error_deg", ""),
                "bias_update_count": len(compensation.get("updates") or []),
                "source_summary_sha256": sha256(summary_file),
                "source_trace_sha256": trace_digest,
            })
            run_record["motion_count"] += 1
        provenance["runs"].append(run_record)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def load_traces(path: Path) -> List[dict]:
    traces = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            start = json.loads(row["start_actuators_json"])
            goal = json.loads(row["goal_actuators_json"])
            nominal_s = nominal_duration(start, goal)
            if abs(nominal_s - float(row["nominal_sim_s"])) > 1e-6:
                raise ValueError("nominal duration does not reproduce for %s step %s" % (row["run_id"], row["step"]))
            traces.append({
                **row,
                "step": int(row["step"]),
                "nominal": nominal_s,
                "sim": float(row["measured_sim_s"]),
                "wall": float(row["measured_wall_s"]),
                "extra": max(0.0, float(row["correction_extra_sim_s"])),
            })
    return traces


def nearest_rank(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(x) for x in values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def predictions_for_run(test_rows: List[dict], train_rows: List[dict]) -> List[dict]:
    wall_scale = statistics.median(x["wall"] / x["sim"] for x in train_rows)
    correction_reserve = nearest_rank([x["extra"] for x in train_rows], 0.75)
    adaptive_scale = wall_scale
    adaptive_reserve = correction_reserve
    floor_scale = wall_scale
    floor_reserve = correction_reserve
    previous_reserve = correction_reserve
    result = []
    for action in test_rows:
        estimates = {
            "nominal_no_reserve": wall_scale * action["nominal"],
            "fixed_q75_reserve": wall_scale * (action["nominal"] + correction_reserve),
            "adaptive_ewma": adaptive_scale * (action["nominal"] + adaptive_reserve),
            "adaptive_ewma_floor": floor_scale * (action["nominal"] + floor_reserve),
            "scale_only_ewma": adaptive_scale * (action["nominal"] + correction_reserve),
            "residual_only_ewma": wall_scale * (action["nominal"] + adaptive_reserve),
            "previous_residual": wall_scale * (action["nominal"] + previous_reserve),
        }
        for method, predicted in estimates.items():
            signed = predicted - action["wall"]
            result.append({
                "run_id": action["run_id"],
                "object": action["object"],
                "policy": action["policy"],
                "step": action["step"],
                "method": method,
                "nominal_sim_s": action["nominal"],
                "measured_sim_s": action["sim"],
                "measured_wall_s": action["wall"],
                "predicted_wall_s": predicted,
                "signed_error_s": signed,
                "absolute_error_s": abs(signed),
                "upper_bound_covered": predicted >= action["wall"],
            })
        observed_scale = action["wall"] / action["sim"]
        observed_extra = action["extra"]
        previous_reserve = observed_extra
        adaptive_scale = (1.0 - EMA_ALPHA) * adaptive_scale + EMA_ALPHA * observed_scale
        adaptive_reserve = (1.0 - EMA_ALPHA) * adaptive_reserve + EMA_ALPHA * observed_extra
        floor_scale = (1.0 - EMA_ALPHA) * floor_scale + EMA_ALPHA * observed_scale
        floor_reserve = max(
            correction_reserve,
            (1.0 - EMA_ALPHA) * floor_reserve + EMA_ALPHA * observed_extra,
        )
    return result


def load_quality(project_root: Path, object_name: str, policy: str, run_id: str) -> Dict[int, dict]:
    if object_name == "Bunny":
        path = project_root / "experiments" / "evidence" / "raw" / "bunny" / "paired_quality_series.csv"
        metric_key = "%s_geometry_f_score_5mm_center_proxy" % policy.lower().replace("-", "")
        quality = {}
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                value = row.get(metric_key, "")
                if value:
                    quality[int(row["active_observations"])] = {
                        "f5_center_proxy": float(value),
                        "depth_rmse_mm": float(row["%s_depth_rmse_mm_mean" % policy.lower().replace("-", "")]),
                    }
        return quality

    path = project_root / "experiments" / "evidence" / "raw" / "dragon" / "quality_curve.csv"
    quality = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("source_run_id") != run_id:
                continue
            value = row.get("geometry_f5_center_proxy", "")
            if value:
                quality[int(row["active_observations"])] = {
                    "f5_center_proxy": float(value),
                    "depth_rmse_mm": float(row["depth_rmse_mm_mean"]),
                }
    return quality


def choose_prefix(rows: List[dict], predictions: Dict[int, float], budget_s: float) -> dict:
    spent = 0.0
    admitted = 0
    violated = False
    for action in rows:
        remaining = budget_s - spent
        if predictions[action["step"]] > remaining:
            break
        admitted += 1
        spent += action["wall"]
        violated = violated or spent > budget_s + 1e-9
    return {"admitted_observations": admitted, "actual_wall_s": spent, "budget_violation": violated}


def replay_budgets(project_root: Path, traces: List[dict], prediction_rows: List[dict]) -> List[dict]:
    by_run = {}
    for row in traces:
        by_run.setdefault(row["run_id"], []).append(row)
    by_run = {k: sorted(v, key=lambda x: x["step"]) for k, v in by_run.items()}
    prediction_map = {}
    for row in prediction_rows:
        prediction_map.setdefault((row["run_id"], row["method"]), {})[row["step"]] = row["predicted_wall_s"]

    budget_rows = []
    for object_name in ("Bunny", "Dragon"):
        pair_ids = [run_id for run_id, meta in RUNS.items() if meta[0] == object_name]
        pair_totals = {run_id: sum(x["wall"] for x in by_run[run_id]) for run_id in pair_ids}
        common_reference_s = min(pair_totals.values())
        for fraction in BUDGET_FRACTIONS:
            budget_s = fraction * common_reference_s
            for run_id in pair_ids:
                actions = by_run[run_id]
                quality = load_quality(project_root, object_name, RUNS[run_id][1], run_id)
                for method in (*METHODS, "oracle_hindsight"):
                    if method == "oracle_hindsight":
                        estimates = {x["step"]: x["wall"] for x in actions}
                    else:
                        estimates = prediction_map[(run_id, method)]
                    result = choose_prefix(actions, estimates, budget_s)
                    checkpoints = [n for n in quality if n <= result["admitted_observations"]]
                    checkpoint_n = max(checkpoints) if checkpoints else None
                    checkpoint_quality = quality.get(checkpoint_n, {}) if checkpoint_n is not None else {}
                    total_reference = pair_totals[run_id]
                    budget_rows.append({
                        "object": object_name,
                        "run_id": run_id,
                        "policy": RUNS[run_id][1],
                        "method": method,
                        "budget_fraction_of_lower_full_trace": fraction,
                        "common_budget_s": budget_s,
                        "lower_full_trace_reference_s": common_reference_s,
                        "run_full_trace_wall_s": total_reference,
                        "admitted_observations": result["admitted_observations"],
                        "actual_wall_s": result["actual_wall_s"],
                        "budget_utilization": result["actual_wall_s"] / budget_s if budget_s else 0.0,
                        "budget_violation": result["budget_violation"],
                        "quality_checkpoint_observations": checkpoint_n if checkpoint_n is not None else "",
                        "f5_center_proxy_at_checkpoint": checkpoint_quality.get("f5_center_proxy", ""),
                        "depth_rmse_mm_at_checkpoint": checkpoint_quality.get("depth_rmse_mm", ""),
                    })
    return budget_rows


def summarize(prediction_rows: List[dict], budget_rows: List[dict]) -> dict:
    summary = {
        "schema": "execution_budget_replay_summary_v1",
        "trace_count": len(RUNS),
        "action_count": len({(x["run_id"], x["step"]) for x in prediction_rows}),
        "budget_scenarios_per_method": len([x for x in budget_rows if x["method"] == "nominal_no_reserve"]),
        "methods": {},
    }
    for method in METHODS:
        predicted = [x for x in prediction_rows if x["method"] == method]
        replay = [x for x in budget_rows if x["method"] == method]
        signed = [x["signed_error_s"] for x in predicted]
        abs_errors = [abs(x) for x in signed]
        summary["methods"][method] = {
            "n_action_predictions": len(predicted),
            "mae_s": statistics.mean(abs_errors),
            "median_absolute_error_s": statistics.median(abs_errors),
            "p90_absolute_error_s": nearest_rank(abs_errors, 0.90),
            "mean_signed_error_s": statistics.mean(signed),
            "upper_coverage_fraction": statistics.mean(1.0 if x >= 0 else 0.0 for x in signed),
            "budget_scenarios": len(replay),
            "budget_violations": sum(bool(x["budget_violation"]) for x in replay),
            "mean_admitted_observations": statistics.mean(x["admitted_observations"] for x in replay),
            "mean_budget_utilization": statistics.mean(x["budget_utilization"] for x in replay),
            "mean_f5_center_proxy_at_available_checkpoint": statistics.mean(
                float(x["f5_center_proxy_at_checkpoint"])
                for x in replay if x["f5_center_proxy_at_checkpoint"] != ""
            ),
        }
    oracle = [x for x in budget_rows if x["method"] == "oracle_hindsight"]
    summary["oracle_hindsight"] = {
        "budget_scenarios": len(oracle),
        "mean_admitted_observations": statistics.mean(x["admitted_observations"] for x in oracle),
        "mean_budget_utilization": statistics.mean(x["budget_utilization"] for x in oracle),
    }
    summary["protocol"] = {
        "cross_validation": "leave-one-run-out; calibration uses the other three complete traces",
        "adaptive_ema_alpha": EMA_ALPHA,
        "fixed_reserve": "nearest-rank 75th percentile of non-negative simulation-time residual above the planned single-segment-plus-settle time",
        "common_budget": "30%, 50%, and 70% of the lower full-trace execution wall time within each Bunny or Dragon fixed/NBP-P pair",
        "scope": "retrospective prefix-stop replay on historical action sequences; no online replanning or new Isaac Sim run",
        "quality_metric": "5-mm Gaussian-center F-score proxy at the latest saved checkpoint not beyond the admitted prefix",
    }
    return summary


def write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("refusing to write empty CSV: %s" % path)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(project_root: Path, prediction_rows: List[dict], budget_rows: List[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    mplconfig = output_dir / ".mplconfig"
    mplconfig.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mplconfig)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    colors = {
        "nominal_no_reserve": "#4477AA",
        "fixed_q75_reserve": "#EEAA33",
        "adaptive_ewma": "#AA3377",
        "adaptive_ewma_floor": "#228866",
    }
    labels = {
        "nominal_no_reserve": "Nominal",
        "fixed_q75_reserve": "Fixed q75",
        "adaptive_ewma": "EWMA",
        "adaptive_ewma_floor": "EWMA + floor",
    }
    fig, (ax_error, ax_budget) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.24, top=0.88, wspace=0.30)
    error_data = [
        [x["absolute_error_s"] for x in prediction_rows if x["method"] == method]
        for method in PLOT_METHODS
    ]
    boxes = ax_error.boxplot(error_data, patch_artist=True, showfliers=False, widths=0.62)
    for method, patch in zip(PLOT_METHODS, boxes["boxes"]):
        patch.set_facecolor(colors[method])
        patch.set_alpha(0.75)
        patch.set_edgecolor("#26384A")
    for line in boxes["medians"]:
        line.set_color("#172B45")
        line.set_linewidth(1.2)
    ax_error.set_xticks(range(1, len(PLOT_METHODS) + 1), [labels[x] for x in PLOT_METHODS])
    ax_error.set_ylabel("Absolute action-time error (s)")
    ax_error.set_title("(a) Leave-one-run-out prediction")
    ax_error.grid(axis="y", color="#D7DEE5", linewidth=0.6)
    ax_error.spines[["top", "right"]].set_visible(False)

    fractions = BUDGET_FRACTIONS
    x_positions = list(range(len(fractions)))
    width = 0.18
    for method_index, method in enumerate(PLOT_METHODS):
        means = []
        for fraction in fractions:
            entries = [x for x in budget_rows if x["method"] == method and x["budget_fraction_of_lower_full_trace"] == fraction]
            means.append(statistics.mean(x["admitted_observations"] for x in entries))
        offsets = [x + (method_index - (len(PLOT_METHODS) - 1) / 2.0) * width for x in x_positions]
        ax_budget.bar(offsets, means, width=width, color=colors[method], label=labels[method])
    ax_budget.set_xticks(x_positions, ["30%", "50%", "70%"])
    ax_budget.set_xlabel("Common execution-time budget")
    ax_budget.set_ylabel("Admitted observations")
    ax_budget.set_title("(b) Historical prefix replay")
    ax_budget.grid(axis="y", color="#D7DEE5", linewidth=0.6)
    ax_budget.spines[["top", "right"]].set_visible(False)
    fig.legend(frameon=False, fontsize=7.0, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.015))
    fig.savefig(output_dir / "execution_budget_pacing.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "execution_budget_pacing.svg", bbox_inches="tight")
    fig.savefig(output_dir / "execution_budget_pacing.png", dpi=320, bbox_inches="tight")
    plt.close(fig)


def write_summary_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Execution-time budget replay",
        "",
        "This is an offline counterfactual replay of saved action sequences. It does not modify or rerun Isaac Sim, and it does not simulate replanning after an early stop.",
        "",
        "- Traces: %d" % summary["trace_count"],
        "- Motion actions: %d" % summary["action_count"],
        "- Prediction evaluation: leave-one-run-out, one complete run held out per fold.",
        "- Budget scenarios per method: %d" % summary["budget_scenarios_per_method"],
        "- Budget fractions: 30%, 50%, and 70% of the lower full-trace cost in each fixed/NBP-P object pair.",
        "",
        "| Method | MAE (s) | Median AE (s) | P90 AE (s) | Upper coverage | Overruns | Mean admitted obs. | Mean utilization |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        values = summary["methods"][method]
        lines.append(
            "| %s | %.3f | %.3f | %.3f | %.1f%% | %d/%d | %.2f | %.1f%% |" % (
                METHOD_LABELS[method], values["mae_s"], values["median_absolute_error_s"],
                values["p90_absolute_error_s"], 100.0 * values["upper_coverage_fraction"],
                values["budget_violations"], values["budget_scenarios"],
                values["mean_admitted_observations"], 100.0 * values["mean_budget_utilization"],
            )
        )
    lines += [
        "",
        "Hindsight oracle prefix: mean admitted observations %.2f; mean budget utilization %.1f%%. This is an unattainable reference that knows each next action's measured execution time." % (
            summary["oracle_hindsight"]["mean_admitted_observations"],
            100.0 * summary["oracle_hindsight"]["mean_budget_utilization"],
        ),
        "",
        "The adaptive update uses the previous completed action's wall/simulation-time ratio and correction residual with EMA alpha %.2f. The safety-floor variant never drops the correction reserve below the calibration-set nearest-rank 75th percentile." % EMA_ALPHA,
        "",
        "Interpretation: these trace-level measurements are descriptive; actions within a run are not independent trials. The method has not been integrated into the online planner or tested on a new simulator run.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, help="project/artifact root; inferred from this file by default")
    parser.add_argument("--extract-root", type=Path, help="read-only ActiveScan-RL output root; export the four pinned runs before replay")
    parser.add_argument("--input", type=Path, help="motion-trace CSV; defaults under project-root/experiments/evidence/raw")
    parser.add_argument("--output-dir", type=Path, help="derived evidence output directory")
    parser.add_argument("--figure-dir", type=Path, help="figure output directory")
    args = parser.parse_args()

    project_root = args.project_root.resolve() if args.project_root else find_project_root(Path(__file__))
    input_csv = args.input or project_root / "experiments" / "evidence" / "raw" / "execution_budget" / "motion_traces.csv"
    provenance_path = input_csv.with_name("source_provenance.json")
    if args.extract_root:
        export_traces(args.extract_root.resolve(), input_csv, provenance_path)
    if not input_csv.is_file():
        raise FileNotFoundError("motion CSV missing; pass --extract-root or provide --input")

    output_dir = args.output_dir or project_root / "experiments" / "evidence" / "derived" / "execution_budget_pacing"
    figure_dir = args.figure_dir or project_root / "paper" / "figures"
    traces = load_traces(input_csv)
    counts = {run_id: sum(1 for x in traces if x["run_id"] == run_id) for run_id in RUNS}
    if set(counts) != set(RUNS) or any(counts[k] == 0 for k in RUNS):
        raise ValueError("input must contain all four pinned traces")
    prediction_rows = []
    for run_id in RUNS:
        test_rows = sorted([x for x in traces if x["run_id"] == run_id], key=lambda x: x["step"])
        train_rows = [x for x in traces if x["run_id"] != run_id]
        prediction_rows.extend(predictions_for_run(test_rows, train_rows))
    budget_rows = replay_budgets(project_root, traces, prediction_rows)
    summary = summarize(prediction_rows, budget_rows)

    write_csv(output_dir / "action_time_predictions.csv", prediction_rows)
    write_csv(output_dir / "common_budget_prefix_replay.csv", budget_rows)
    summary_path = output_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary_markdown(output_dir / "analysis_summary.md", summary)
    make_figure(project_root, prediction_rows, budget_rows, figure_dir)
    print(json.dumps({"summary": summary, "outputs": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()

