# ObjSplat course analysis

The course paper studies execution-aware budget admission on saved FR3/turntable simulation traces. The accompanying course artifact contains the frozen inputs. This repository contains analysis code.

From the project directory, install Python 3.9 or newer and the dependencies in code/requirements.txt. Extract the course artifact's evidence into the matching paths, then run

```powershell
python code/build_results.py
python code/execution_budget_replay.py
python code/analyze_residual_correlation.py
python code/build_visual_evidence.py
```

The budget replay compares fixed, adaptive and previous-residual forecasts using leave-one-run-out calibration. The previous-residual comparison is exploratory. It has 0.960 s pooled MAE and zero overruns in 12 dependent retrospective scenarios. No online stopping or replanning was performed.

The visual script uses archived simulator images and camera positions. Optional extraction requires the original simulator output directory and the argument --extract-root. The project-specific simulator integration and full run outputs are not included here. Upstream ObjSplat is at https://github.com/Li-Yuetao/ObjSplat.
