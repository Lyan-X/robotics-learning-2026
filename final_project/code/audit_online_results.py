"""Check the recorded gate decisions, causal updates and terminal evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from p22_execution_budget import Predictor


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence
    rows = json.loads((root / "online_summary.json").read_text())
    calibration = json.loads((root / "frozen_calibration.json").read_text())
    assert len(rows) == 6 and len({(r["object"], r["mode"]) for r in rows}) == 6
    report = []
    for row in rows:
        run = row["run_id"]
        events_file = root / (run + "_events.jsonl")
        events = [json.loads(line) for line in events_file.read_text().splitlines()]
        manifest = json.loads((root / (run + "_manifest.json")).read_text())
        quality = json.loads((root / (run + "_quality.json")).read_text())
        assert sha(events_file) == row["provenance_sha256"]["events.jsonl"]
        assert sha(root / (run + "_quality.json")) == row["provenance_sha256"]["quality.json"]
        for name, key in (("manifest", "run_manifest.json"), ("config", "run_config.json"),
                          ("metrics", "metrics.json")):
            assert sha(root / (run + "_" + name + ".json")) == row["provenance_sha256"][key]
        separation = json.loads((root / (run + "_separation.json")).read_text())
        assert len(separation["normalized_min_by_view"]) == 8
        assert min(separation["normalized_min_by_view"]) >= separation["threshold"]
        assert manifest["completion_evidence_valid"] and manifest["stop_reason"] == "execution_budget_prefix_stop"
        assert quality["status"] == "completed" and len(quality["views"]) == 8
        assert quality["source_model_unchanged"] and quality["frozen_official_baseline_unchanged"]
        predictor = Predictor(calibration, row["mode"])
        spent, completed, pending, rejected = 0.0, 0, None, False
        for event in events:
            assert not rejected
            if event["event"] == "admission":
                assert pending is None
                estimate = predictor.predict(event["nominal_sim_s"])
                assert all(close(estimate[k], event[k]) for k in estimate)
                assert close(event["spent_s"], spent) and close(event["remaining_s"], row["cap_s"] - spent)
                assert event["admitted"] == (estimate["forecast_s"] <= row["cap_s"] - spent)
                if event["admitted"]:
                    pending = event
                else:
                    rejected = True
            elif event["event"] == "completion":
                assert pending is not None and event["observation_index"] == pending["observation_index"] + 1
                assert close(event["predicted_nominal_sim_s"], pending["nominal_sim_s"])
                predictor.update(event["actual_nominal_sim_s"], event["measured_sim_s"], event["measured_wall_s"])
                spent += event["measured_wall_s"]
                assert close(spent, event["spent_s"])
                completed += 1
                pending = None
            else:
                raise ValueError("unknown event")
        assert rejected and pending is None and completed == row["active_observations"]
        assert close(spent, row["motion_s"]) and close(max(0, spent - row["cap_s"]), row["overrun_s"])
        assert row["quality"] == quality["aggregate"]
        report.append({"run_id": run, "actions": completed, "motion_s": spent,
                       "overrun_s": row["overrun_s"], "verified": True})
    (root / "audit_online.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Verified", len(report), "online runs and their causal gate decisions")


if __name__ == "__main__":
    main()
