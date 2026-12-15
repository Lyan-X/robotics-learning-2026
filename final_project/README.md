# Analysis code for ObjSplat active reconstruction

This public repository provides analysis code for the course paper **“Execution-Aware Budget Pacing for ObjSplat Active Reconstruction: An Offline FR3 Trace Study.”**

## Scripts

- `code/build_results.py` rebuilds the matched-observation Bunny/Dragon tables and plots, and the simulator photometric diagnostic, from the compact evidence supplied separately in the course artifact.
- `code/execution_budget_replay.py` evaluates nominal, fixed-reserve, adaptive EWMA, and adaptive EWMA with a q75 reserve floor on saved FR3/turntable motion traces. It computes leave-one-complete-run-out action-time predictions and retrospective route-prefix admission under motion-time caps. It does not start Isaac Sim, execute an early stop, or replan.

## Requirements and use

Python 3.9 or newer and the package in `code/requirements.txt` are required. To replay from the course artifact, extract its project-shaped evidence under the expected paths (in particular, `experiments/evidence/raw/execution_budget/motion_traces.csv`) and run from the `final_project` root:

```powershell
python -m venv .venv
.venv\\Scripts\\python.exe -m pip install -r code/requirements.txt
.venv\\Scripts\\python.exe code/execution_budget_replay.py
```

The budget script writes prediction/replay tables under `experiments/evidence/derived/execution_budget_pacing/` and vector figures under `paper/figures/`. The full frozen traces and provenance are not included in this public code repository.

## Reported offline result

The current replay uses four saved routes (108 completed motion actions). Adaptive EWMA has 1.130 s mean absolute action-time error and one overrun among 12 retrospective budget scenarios. Adding a q75 correction-reserve floor yields zero observed replay overruns but admits the same mean number of actions as the fixed-q75 baseline. These route-prefix scenarios are dependent counterfactuals, not independent trials. The study does not demonstrate a hard-cap guarantee, online planner improvement, or reconstruction-quality gain.

## Scope

This repository contains analysis code only. It does not contain private motion traces, detailed run metadata, robot trajectories, project-specific Isaac Sim integration, or simulator assets, and cannot rerun the Isaac Sim experiments from scratch. Upstream ObjSplat is at https://github.com/Li-Yuetao/ObjSplat.
