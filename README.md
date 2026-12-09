# Machine Learning for Autonomous Robots – Exercise Sheet 1

Group 5 solution for Exercise Sheet 1 (WiSe '26/'27, Prof. Dr. Frank Kirchner). Due 17.11.2026.

## Contents

| File | Description |
|---|---|
| `ex01.ipynb` | **Submission notebook**: solved, executed, with outputs and plots |
| `ex01 copy.ipynb` | Original blank exercise template, kept for reference |
| `SOLUTION_NOTES.md` | Detailed explanation of the solution, with links to the lecture slides |
| `main.pdf` | Preprocessing lecture slides |
| `pyproject.toml`, `uv.lock` | Python environment definition |

## Tasks

**Problem 1: Feature Selection (Iris dataset)**
- 1A: absolute Pearson feature–feature / feature–class correlations and CFS merit
- 1B: merit, `frr` and `fcr` table for all 16 feature subsets
- 1C: GreedyCFS (hill climbing). Selects features `[3, 2]`
- 1D: best subset is `[2, 3]` (petal length + width, merit ≈ 0.9618), both for cardinality 2 and overall

**Problem 2: PCA (Olivetti faces)**
- 2A: PCA from scratch (manual covariance, no `np.cov`), reconstructions with 0/5/50/200 components and eigenfaces PC1/PC2/PC10
- 2B: interpretation of the plotted component combinations

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12.

```bash
uv sync                                   # create .venv from uv.lock
.venv/bin/jupyter lab ex01.ipynb          # open the notebook
```

Re-run the whole notebook from a fresh kernel:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace ex01.ipynb
```

The Olivetti faces dataset is downloaded by scikit-learn on first run.

## Submission

Upload `ex01.ipynb` via JupyterHub by 23:59 on 17.11.2026. The notebook must stay precompiled, with all outputs, and with the nbgrader cell metadata unchanged.

## Exercise Sheet 3

Due 15.12.2026. Topics: Gaussian process regression and gradient boosting.

| File | Description |
|---|---|
| `ex03.ipynb` | **Submission notebook**: solved, executed, with outputs and plots |
| `SOLUTION_NOTES_ex03.md` | Explanation of the solution: kernel choice, results tables |
| `ensemble_01_01.png` | Figure 1 of the notebook (gradient boosting diagram) |

**Problem 1: Gaussian Process Regression (OpenML climate, Germany)**
- 1A: table mapping the tutorial's kernels to scikit-learn's (`RBF`, `RationalQuadratic`, `ExpSineSquared`, `WhiteKernel`, …)
- 1B: trend + local periodic + rational quadratic kernel. Train R² = 1.000, test R² = 0.926 (random 80/20 split)
- 1C: forecast of the last 60 months: R² = 0.930, 93 % inside the 95 % interval (monthly climatology baseline: 0.938)

**Problem 2: Gradient Boosting (Lisbon house prices)**
- 2A: Random Forest vs. XGBoost
- 2B: preprocessing: 223 unique rows, 19 features after one-hot encoding
- 2C: five `XGBRegressor` settings. Best test MAE is 112,036 € (defaults); 5 stumps give 243,088 €
- 2D: three trees (root split `AreaNet < 135`) and weight / gain feature importance

XGBoost on macOS needs `libomp`, and `xgboost.plot_tree` needs the Graphviz `dot` program on the `PATH`. On macOS 12,
where Homebrew no longer ships prebuilt packages, both can come from conda-forge, e.g.
`micromamba create -n tools -c conda-forge graphviz llvm-openmp`.

Re-run: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace ex03.ipynb`. Upload `ex03.ipynb` via JupyterHub by 23:59 on 15.12.2026.
