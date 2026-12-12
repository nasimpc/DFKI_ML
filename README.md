# Machine Learning for Autonomous Robots – Exercise Sheets

Group 5 solutions for the exercise sheets (WiSe '26/'27, Prof. Dr. Frank Kirchner).

| Sheet | Notebook | Topic | Due |
|---|---|---|---|
| 1 | `ex01.ipynb` | feature selection, PCA | 17.11.2026 |
| 2 | `ex02.ipynb` | SVMs, gradient descent and linear regression | 01.12.2026 |
| 3 | [ex03.ipynb](ex03.ipynb) | Gaussian process regression and XGBoost | 15.12.2026 |

## Exercise Sheet 3

[Solution notes](SOLUTION_NOTES_ex03.md) explain the seasonal temperature forecast and compare five models for Lisbon house prices. Keep `ensemble_01_01.png` next to the notebook for Figure 1.

Run `uv sync` and ensure Graphviz's `dot` executable is on your PATH. On macOS, `brew install graphviz libomp` supplies Graphviz and the OpenMP runtime for XGBoost. The first run downloads OpenML datasets 40918 and 43660.

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace ex03.ipynb
```

## Exercise Sheet 2

| File | Description |
|---|---|
| `ex02.ipynb` | **Submission notebook**: solved, executed, with outputs and plots (`GROUP_NUMBER = 5`) |
| `SOLUTION_NOTES_ex02.md` | Explanation of the solution, with links to the lecture slides |
| `04_classification2.pdf`, `05_regression1.pdf` | SVM and linear regression lecture slides |

**Exercise 1: Support Vector Machines**
- 1.1–1.2: linear SVM on blobs: effect of C on support vectors and margin, removing (non-)support vectors
- 1.3–1.4: linear vs. RBF kernel on moons, including what happens at `gamma = 0`
- 1.5: 10-fold CV grid search over (C, gamma). Best is C = 2^15, gamma = 2^-5 (0.985)
- 1.6: CV error 0.015 vs. 0.395 on the dataset C rotated by −44° (distribution shift)

**Exercise 2: Gradient Descent and Linear Regression**
- 2.1: gradient descent, plus pen and paper for `ALPHA_G = 1.1` (diverges)
- 2.2: `predict`, `sse`, `dSSEdw`
- 2.3: learning rates, σ̂ ≈ 1.50, α_crit = 0.003364
- 2.4: `mystery_grad` has bug (D), found experimentally

Re-run: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace ex02.ipynb`. Upload `ex02.ipynb` via JupyterHub by 23:59 on 01.12.2026.

## Exercise Sheet 1

### Contents

| File | Description |
|---|---|
| `ex01.ipynb` | **Submission notebook**: solved, executed, with outputs and plots |
| `ex01 copy.ipynb` | Original blank exercise template, kept for reference |
| `SOLUTION_NOTES.md` | Detailed explanation of the solution, with links to the lecture slides |
| `main.pdf` | Preprocessing lecture slides |
| `pyproject.toml`, `uv.lock` | Python environment definition |

### Tasks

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

### Submission (sheet 1)

Upload `ex01.ipynb` via JupyterHub by 23:59 on 17.11.2026. The notebook must stay precompiled, with all outputs, and with the nbgrader cell metadata unchanged.
