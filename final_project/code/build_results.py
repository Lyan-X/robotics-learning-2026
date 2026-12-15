"""Rebuild the empirical result tables and figures from frozen evidence files."""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = PROJECT_ROOT / "experiments" / "evidence" / "raw"


def _load_json(path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _paired_row(object_name, budget, fixed_id, nbpp_id, fixed, nbpp,
                fixed_native, nbpp_native, initial_match, heldout, inference):
    metric_pairs = {
        "psnr_db": ("rgb_psnr_db_mean", "fixed_rgb_psnr_db_mean", "nbpp_rgb_psnr_db_mean"),
        "depth_rmse_mm": ("depth_rmse_mm_mean", "fixed_depth_rmse_mm_mean", "nbpp_depth_rmse_mm_mean"),
        "mask_iou": ("mask_iou_mean", "fixed_mask_iou_mean", "nbpp_mask_iou_mean"),
        "depth_coverage": ("depth_target_coverage_fraction_mean", "fixed_depth_target_coverage_fraction_mean", "nbpp_depth_target_coverage_fraction_mean"),
        "f2_center_proxy": ("geometry_f2_center_proxy", "fixed_geometry_f_score_2mm_center_proxy", "nbpp_geometry_f_score_2mm_center_proxy"),
        "f5_center_proxy": ("geometry_f5_center_proxy", "fixed_geometry_f_score_5mm_center_proxy", "nbpp_geometry_f_score_5mm_center_proxy"),
        "chamfer_center_proxy_mm": ("symmetric_chamfer_l1_sum_mm", "fixed_geometry_symmetric_chamfer_l1_sum_mm", "nbpp_geometry_symmetric_chamfer_l1_sum_mm"),
    }
    row = {
        "object": object_name,
        "matched_observations": int(budget),
        "fixed_run_id": fixed_id,
        "nbpp_run_id": nbpp_id,
        "fixed_native_stop_observations": int(fixed_native),
        "nbpp_native_stop_observations": int(nbpp_native),
        "heldout_views": int(heldout),
        "n_runs_per_policy": 1,
        "initial_state_match_verified": bool(initial_match),
        "inference_scope": inference,
        "psnr_scope": "diagnostic where held-out renderer/light equivalence is incomplete",
        "geometry_proxy_scope": "Gaussian-center distance proxies; not projected surface coverage",
    }
    for metric, (dragon_key, bunny_fixed_key, bunny_nbpp_key) in metric_pairs.items():
        if object_name == "Bunny":
            fixed_value = float(fixed[bunny_fixed_key])
            nbpp_value = float(nbpp[bunny_nbpp_key])
        else:
            fixed_value = float(fixed[dragon_key])
            nbpp_value = float(nbpp[dragon_key])
        row["fixed_" + metric] = fixed_value
        row["nbpp_" + metric] = nbpp_value
        row["nbpp_minus_fixed_" + metric] = nbpp_value - fixed_value
    return row


def build_tables(evidence_root=DEFAULT_EVIDENCE):
    """Validate source evidence and return matched-policy and photometry rows."""
    evidence_root = Path(evidence_root)

    bunny_summary = _load_json(evidence_root / "bunny" / "pair_quality_summary.json")
    if bunny_summary["status"] != "verified_completed" or bunny_summary["official_cuda_exit_code"] != 0:
        raise ValueError("Bunny held-out evaluation is not marked as a completed official CUDA evaluation")
    if not bunny_summary["same_initial_model"]:
        raise ValueError("Bunny policies do not share an initial mapper state")
    bunny_budget = 19
    bunny_checkpoint = next(
        (row for row in bunny_summary["series"] if int(row["active_observations"]) == bunny_budget),
        None,
    )
    if bunny_checkpoint is None:
        raise ValueError("Bunny matched-budget checkpoint 19 is missing")
    bunny_runs = bunny_summary["source_runs"]
    bunny_fixed_id, bunny_fixed = next(
        (run_id, run) for run_id, run in bunny_runs.items()
        if run["planner_policy"] == "frozen_fixed_view"
    )
    bunny_nbpp_id, bunny_nbpp = next(
        (run_id, run) for run_id, run in bunny_runs.items()
        if run["planner_policy"] == "official_nbp_p"
    )
    if bunny_fixed["active_observations"] != bunny_budget or bunny_nbpp["active_observations"] != bunny_budget:
        raise ValueError("Bunny policies do not have the same native observation count")
    bunny_row = _paired_row(
        "Bunny", bunny_budget, bunny_fixed_id, bunny_nbpp_id,
        bunny_checkpoint, bunny_checkpoint, bunny_fixed["active_observations"],
        bunny_nbpp["active_observations"], True, bunny_summary["heldout_views_per_checkpoint"],
        "descriptive matched-budget case; one run per policy; no statistical inference; policy packages differ",
    )

    dragon_plan = _load_json(evidence_root / "dragon" / "pair_quality_plan.json")
    dragon_summary = _load_json(evidence_root / "dragon" / "pair_summary.json")
    shared = dragon_plan["shared_obs0"]
    initial_match = all(shared[key] for key in ("mapper_state_hash_equal", "pose_equal", "rgbd_hash_equal"))
    if not initial_match:
        raise ValueError("Dragon pair does not verify a shared initial state and observation")
    dragon_budget = int(dragon_plan["common_matched_active_budget"])
    dragon_rows = [
        row for row in _read_csv(evidence_root / "dragon" / "quality_curve.csv")
        if int(row["active_observations"]) == dragon_budget and row["is_matched_budget"].lower() == "true"
    ]
    dragon_fixed = next(row for row in dragon_rows if row["policy"] == "Fixed")
    dragon_nbpp = next(row for row in dragon_rows if row["policy"] == "NBP-P")
    dragon_runs = dragon_summary["source_runs"]
    dragon_fixed_id, fixed_source = next(
        (run_id, run) for run_id, run in dragon_runs.items()
        if int(run["active_observations"]) == 30
    )
    dragon_nbpp_id, nbpp_source = next(
        (run_id, run) for run_id, run in dragon_runs.items()
        if int(run["active_observations"]) == 40
    )
    dragon_row = _paired_row(
        "Dragon", dragon_budget, dragon_fixed_id, dragon_nbpp_id,
        dragon_fixed, dragon_nbpp, fixed_source["active_observations"],
        nbpp_source["active_observations"], initial_match, 8,
        "descriptive matched-budget checkpoint; one run per policy; policy package not isolated; no statistical inference",
    )

    capture_result = _load_json(evidence_root / "sphere" / "capture_result.json")
    capture_ledger = _load_json(evidence_root / "sphere" / "capture_ledger.json")["rows"]
    if capture_result["status"] != "completed" or capture_result["captures"] != len(capture_ledger):
        raise ValueError("Sphere photometry capture count does not match its completed capture record")
    groups = {}
    for row in capture_ledger:
        groups.setdefault(row["condition"], []).append(row)
    if len(groups) != 6 or any(len(rows) != 8 for rows in groups.values()):
        raise ValueError("Sphere photometry must contain six conditions with eight frames each")
    if any(row["auto_exposure"] for row in capture_ledger):
        raise ValueError("Unexpected auto-exposure enabled in the photometry protocol")

    photometry_rows = []
    for condition, rows in groups.items():
        rgb = [row["mean_rgb"] for row in rows]
        frame_channel_means = [sum(channels) / 3.0 for channels in rgb]
        photometry_rows.append({
            "condition": condition,
            "n_frames": len(rows),
            "light_intensity": statistics.mean(float(row["intensity"]) for row in rows),
            "iso_compensation_ev": statistics.mean(float(row["iso_compensation_ev"]) for row in rows),
            "auto_exposure_off": True,
            "mean_r": statistics.mean(channels[0] for channels in rgb),
            "mean_g": statistics.mean(channels[1] for channels in rgb),
            "mean_b": statistics.mean(channels[2] for channels in rgb),
            "mean_rgb_intensity": statistics.mean(frame_channel_means),
            "sd_rgb_intensity": statistics.stdev(frame_channel_means),
            "renderer_api": ";".join(sorted({row["renderer_api"] for row in rows})),
        })
    return [bunny_row, dragon_row], photometry_rows


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty result table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_quality(evidence_root, path):
    bunny = _read_csv(Path(evidence_root) / "bunny" / "paired_quality_series.csv")
    dragon = [
        row for row in _read_csv(Path(evidence_root) / "dragon" / "quality_curve.csv")
        if row["is_matched_budget"].lower() == "true"
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex="col")
    plot_specs = [
        (axes[0, 0], bunny, "fixed_depth_rmse_mm_mean", "nbpp_depth_rmse_mm_mean", "Bunny", "Depth RMSE (mm)"),
        (axes[1, 0], bunny, "fixed_mask_iou_mean", "nbpp_mask_iou_mean", "Bunny", "Mask IoU"),
        (axes[0, 1], dragon, "depth_rmse_mm_mean", "depth_rmse_mm_mean", "Dragon", "Depth RMSE (mm)"),
        (axes[1, 1], dragon, "mask_iou_mean", "mask_iou_mean", "Dragon", "Mask IoU"),
    ]
    for axis, rows, fixed_key, nbpp_key, object_name, metric in plot_specs:
        for policy, key, label, color in (
            ("fixed", fixed_key, "Fixed schedule", "#2b6cb0"),
            ("nbpp", nbpp_key, "ObjSplat NBP-P", "#168c80"),
        ):
            if object_name == "Bunny":
                x_key = "active_observations"
                y_key = key
                subset = rows
            else:
                x_key = "active_observations"
                subset = [row for row in rows if row["policy"] == ("Fixed" if policy == "fixed" else "NBP-P")]
                y_key = key
            subset = sorted(subset, key=lambda row: int(row[x_key]))
            x_values = [int(row[x_key]) for row in subset]
            y_values = [float(row[y_key]) for row in subset]
            axis.plot(x_values, y_values, marker="o", linewidth=1.4, markersize=3.5, label=label, color=color)
        axis.set_title(object_name + ": " + metric, fontsize=9)
        axis.set_ylabel(metric, fontsize=8)
        axis.grid(True, linewidth=0.45, alpha=0.35)
        axis.tick_params(labelsize=7)
    axes[1, 0].set_xlabel("Active observations", fontsize=8)
    axes[1, 1].set_xlabel("Active observations", fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("Held-out reconstruction metrics at matched observation checkpoints", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_photometry(rows, path):
    labels = {
        "camera_1800": "Camera\n1800",
        "camera_850": "Camera\n850",
        "workcell_1800": "Workcell\n1800",
        "workcell_850": "Workcell\n850",
        "workcell_850_same_ev_pose": "850, same-pose\nexposure control",
        "workcell_850_ev_step": "850 + EV\ncompensation",
    }
    x = list(range(len(rows)))
    means = [row["mean_rgb_intensity"] for row in rows]
    deviations = [row["sd_rgb_intensity"] for row in rows]
    fig, axis = plt.subplots(figsize=(7.2, 3.2))
    axis.bar(x, means, yerr=deviations, capsize=3, color="#2b6cb0", edgecolor="#183a5a", linewidth=0.6)
    axis.set_xticks(x, [labels[row["condition"]] for row in rows], fontsize=7)
    axis.set_ylabel("Mean foreground RGB intensity (0–255)", fontsize=8)
    axis.set_title("Sphere photometric controls in Isaac Sim (8 frames per condition)", fontsize=9)
    axis.grid(axis="y", linewidth=0.45, alpha=0.35)
    axis.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_results(evidence_root=DEFAULT_EVIDENCE, output_root=PROJECT_ROOT):
    """Write derived CSV tables and vector/preview figures under output_root."""
    evidence_root = Path(evidence_root)
    output_root = Path(output_root)
    paired, photometry = build_tables(evidence_root)
    derived = output_root / "experiments" / "evidence" / "derived"
    figures = output_root / "paper" / "figures"
    _write_csv(derived / "matched_budget_results.csv", paired)
    _write_csv(derived / "photometric_summary.csv", photometry)
    _plot_quality(evidence_root, figures / "paired_reconstruction_quality.pdf")
    _plot_photometry(photometry, figures / "photometric_sensitivity.pdf")
    return paired, photometry


if __name__ == "__main__":
    paired_rows, photo_rows = write_results()
    print("Matched-budget policy cases:", len(paired_rows))
    print("Photometric conditions:", len(photo_rows))
    print("Derived CSVs: experiments/evidence/derived/")
    print("Paper figures: paper/figures/")

