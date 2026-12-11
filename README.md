# Beyond Accuracy: Shared Classification Errors and Label Ambiguity in MNIST

Atefeh Mohammadi Dinani · Machine Learning for Multimedia Applications · University of Messina  
Instructor: Professor Salvatore Serrano

This project investigates how much of the remaining MNIST classification error is plausibly associated with ambiguous images or incorrect labels, and how much appears to depend on the classifier.

Phase 01 covers the repository, environment, central configuration, and smoke tests. The final project proposal defines the research protocol. Fazekas, Barta, and Fórián (2021) is background literature for the later comparison. [Paper DOI](https://doi.org/10.33039/ami.2021.03.015)

## Environment setup

Use 64-bit CPython 3.13 and Git. Run these commands from the repository root in Windows PowerShell. The setup uses the virtual environment directly and works without PowerShell activation.

```powershell
python --version
git --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

On Linux or macOS, use `python3.13 -m venv .venv` and substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`. TensorFlow provides the Keras API used by this project. The Windows setup targets CPU execution. [TensorFlow wheel availability](https://pypi.org/project/tensorflow/2.22.0/#files)

The requirements pin direct dependencies. To record the exact resolved environment for a run, use `python -m pip freeze` with that environment's interpreter.

Phase 01 was verified on Windows x86-64 with CPython 3.13.16 and pip 26.2.1 using the versions in `requirements.txt`. The Jupyter import check used jupyter-core 5.9.1. Git checks used Git for Windows 2.56.0.

## Configuration and layout

All configured paths resolve from the repository root. `configs/config.yaml` sets seed 42, the official MNIST split sizes of 60,000 training and 10,000 held-out images, and a 10,000-image validation subset drawn from the official training split. The planned stratified split leaves 50,000 images for model development and uses identical indices across models. Hyperparameter selection uses validation macro F1. The official test set is reserved for final evaluation.

| Path | Purpose |
| --- | --- |
| `configs/` | Central YAML settings |
| `data/raw/`, `data/processed/` | Local source data and preprocessing artifacts |
| `notebooks/`, `src/` | Exploration notebooks and reusable Python code |
| `tests/` | Environment and configuration smoke tests |
| `models/` | Local fitted models and checkpoints |
| `results/metrics/`, `results/predictions/` | Evaluation tables and aligned predictions |
| `results/figures/`, `results/annotations/` | Figures and human-review records |
| `reports/`, `references/` | Reporting and reference material |

Keep credentials, downloaded datasets, fitted model binaries, virtual environments, and temporary files out of Git. The smoke tests check configuration, directories, and imports using no datasets.
