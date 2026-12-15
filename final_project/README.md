# Analysis code for the ObjSplat course evaluation

This public repository provides the Python analysis code accompanying the course paper **“Evaluating ObjSplat for Active Object Reconstruction in Isaac Sim: Matched-Budget Case Comparisons and Photometric Sensitivity.”**

The script `code/build_results.py` rebuilds the paper's derived result tables and plots when used with the frozen evidence files supplied separately in the course submission artifact. Those evidence files are not included in this public code repository. The paper PDF and course artifact provide the reported experimental results and evidence required for grading.

## Requirements and use

Python 3.9 or newer and the package listed in `code/requirements.txt` are required. From the project root, after placing the course evidence archive's `experiments/evidence/raw/` files at the expected path:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r code/requirements.txt
.venv\Scripts\python.exe code/build_results.py
```

The script writes derived tables to `experiments/evidence/derived/` and figures to `paper/figures/`.

## Scope

This repository contains analysis code only. It does not contain private local experiment metadata, provenance records, robot trajectories, project-specific Isaac Sim integration, or simulator assets, and cannot re-run the Isaac Sim experiments from scratch. The paper describes the bounded evaluation, one run per policy per object, its results, and its limitations. The upstream ObjSplat project is at https://github.com/Li-Yuetao/ObjSplat.

