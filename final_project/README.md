# ObjSplat execution-budget study

This repository contains the analysis code and a causal motion-budget
predictor used in the course study. The predictor preserves the upstream
view scoring and route order. It estimates motion wall time from nominal
quintic duration, a calibrated time scale and the previous correction residual.
The risk-aware variant adds an exponentially updated error scale. This is a
soft admission rule and does not guarantee a hard time cap.

## Analysis

Python 3.9 or newer is required. From `final_project/`, the historical replay
can be regenerated from the course evidence package after placing its
`experiments/evidence/raw/execution_budget/` directory at the same path here.

```text
python code/test_p22_execution_budget.py
python code/risk_budget_study.py --project-root .
python code/audit_online_results.py --evidence path/to/online_evidence
python code/analyze_online_forecasts.py --evidence path/to/online_evidence
```

The last command expects the course evidence package's online summary, frozen
calibration, event ledgers, manifests, configuration, metrics and evaluation
reports. The script checks the causal gate decisions and provenance hashes.
The forecast diagnostic summarizes admitted actions and terminal decisions.
The optional plotting scripts use Matplotlib and Pillow. `execution_budget_replay.py`
is the shared historical trace reader.

## Simulation scope

The project-specific Isaac Sim integration and assets are not distributed in
this repository. Online reproduction requires the lab's pinned ActiveScan-RL
P22 integration, the upstream ObjSplat implementation, and the configured GPU
environment. The predictor exposes `admit` and `complete` hooks for the
causal loop. Upstream ObjSplat is at https://github.com/Li-Yuetao/ObjSplat.
The `p22_budget_hooks.patch` file documents the hooks against the pinned lab
integration. It is not a patch against the upstream ObjSplat repository.
The code does not reproduce the complete simulator from this repository alone.


## Risk-weight and repeated-run analysis

The additional analysis scripts in `code/` verify exported run ledgers and
summarize the predeclared three-cap, three-repeat protocol. They do not
launch Isaac Sim. The course evidence package supplies the compact inputs.

```text
python code/risk_sweep.py --project-root . --output path/to/sweep
python code/analyze_repeats.py --evidence path/to/evidence_export --output path/to/analysis --calibration path/to/frozen_calibration.json
python code/make_repeat_figures.py --evidence path/to/evidence_export --analysis path/to/analysis --paper path/to/paper --truth path/to/evidence_export/ground_truth
python code/make_scene_figure.py --scene path/to/scene --evidence path/to/evidence_export --output path/to/paper/figures
```

Repeated runs share a fixed seed and are timing repeats. The margin decision
count compares the observed gate to its point-only alternative on the same
state. It does not simulate the subsequent counterfactual trajectory. The
motion budget excludes sensing, planning and mapping. No hard cap is guaranteed.
