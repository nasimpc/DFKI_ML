# Exercise Sheet 3 – Solution Notes

The notebook preserves the original nbgrader metadata and uses seed 42. The reported values come from the saved run.

## Reading guide

- **1A–1C** — Lecture 06 (`06_regression2.pdf`, slides 28–30) describes how covariance between months determines a GP prediction. The periodic term gives months one year apart a high covariance. The short-scale term lets a single unusually hot month have little influence on next year.
- [Peter’s Notes, part 1](https://peterroelants.github.io/posts/gaussian-process-tutorial/) develops GP regression. [Part 2](https://peterroelants.github.io/posts/gaussian-process-kernel-fitting/) fits the CO₂ model and [part 3](https://peterroelants.github.io/posts/gaussian-process-kernels/) explains its components. Compare the [scikit-learn kernel definitions](https://scikit-learn.org/stable/modules/gaussian_process.html#kernels-for-gaussian-processes).
- **2A–2D** — Lecture 07 (`07_ensemble_learning.pdf`, slides 25 and 33–36) covers bagging and sequential error correction. For squared loss the negative gradient is proportional to the residual. The [XGBoost tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) shows how the second derivative and regularisation enter the leaf weights.

---

# Problem 1 – Gaussian Process Regression

Data: German monthly mean temperature from the OpenML climate dataset, **500 months (1972-01 to 2013-08)**. The input is
the decimal year (`year + (month − 0.5) / 12`), so one seasonal cycle has length 1.

## 1A – Kernel table

| Peter's Notes | scikit-learn |
|---|---|
| exponentiated quadratic (RBF, squared exponential) | `ConstantKernel * RBF` |
| rational quadratic | `ConstantKernel * RationalQuadratic` |
| periodic | `ConstantKernel * ExpSineSquared` |
| local periodic = periodic × exponentiated quadratic | `ConstantKernel * ExpSineSquared * RBF` |
| white noise / observation noise σ²I | `WhiteKernel` (or `alpha` of `GaussianProcessRegressor`) |
| amplitude σ² | `ConstantKernel` (sklearn kernels have no amplitude of their own) |
| sum / product of kernels | `+` → `Sum`, `*` → `Product` |
| CO₂ kernel (smooth + local periodic + irregular + noise) | `C*RBF + C*ExpSineSquared*RBF + C*RationalQuadratic + WhiteKernel` |

The formulas and the meaning of the parameters (ℓ, α, p) are the same in both.

## 1B – Kernel combination (random 80/20 split)

`make_kernel()` builds the same structure as the tutorial's CO₂ kernel:

```
trend      = C · RBF(ℓ ≈ 20 y)                               # slow change over decades
seasonal   = C · ExpSineSquared(ℓ, period = 1 y, fixed) · RBF  # yearly cycle, slowly changing shape
irregular  = C · RationalQuadratic(ℓ, α)                     # month-to-month weather anomalies
```

- The **period is fixed to 1 year** because it is known (Kernel Cookbook: don't learn what you know).
- There is **no `WhiteKernel`**, because the task asks for the training set to be modelled *perfectly*. The RQ term learns
  ℓ ≈ 0.009 y (a few days). That reproduces every training point exactly but has almost no effect between them, so it
  works like a noise term while still being part of the kernel.
- The hyperparameters come from maximising the log marginal likelihood (`n_restarts_optimizer=3`, `normalize_y=True`).

| | R² | RMSE |
|---|---|---|
| train (400 months) | 1.0000 | 0.000 °C |
| test (100 months) | **0.9261** | 1.825 °C |

The fitted trend amplitude reaches the lower bound on this split. The seasonal and irregular terms explain most of the variation. The notebook reports optimiser warnings alongside each fit.

## 1C – Extrapolation (last 60 months as test set)

A random split tests *interpolation* and lets the model see future months. A forecast has to be tested on a time-ordered
split: train on 1972-01 to 2008-08 (440 months), test on 2008-09 to 2013-08 (60 months).

| model | R² train | R² test | RMSE test |
|---|---|---|---|
| trend + seasonal + irregular (**final**, = 1B kernel) | 1.0000 | **0.9298** | 1.86 °C |
| trend + seasonal only | 1.0000 | 0.2016 | 6.28 °C |
| baseline: average of each calendar month (climatology) | – | 0.9383 | 1.75 °C |

- **Why the irregular term was needed:** without it, the GP must pass exactly through noisy points. The optimiser then
  makes the local periodic RBF short (≈ 1 year), so the seasonal pattern is forgotten after a year and the forecast falls
  back to the mean. With the RQ term absorbing the weather noise, the seasonal RBF stays at ≈ 1000 years (its upper
  bound) and the cycle carries on.
- **Coverage:** 56/60 test months (93 %) are inside the 95 % interval, a small sample for assessing calibration.
- **Honest assessment:** the score of > 0.9 comes from the seasonality, and climatology does as well (slightly better).
  The GP correctly continues the yearly cycle with a slight trend (ℓ ≈ 62 y), but weather anomalies years ahead cannot be
  predicted from this series alone.

---

# Problem 2 – Gradient Boosting (XGBoost)

## 2A – Random Forest vs. XGBoost

The same model (a tree ensemble) trained differently:

| | Random Forest | XGBoost |
|---|---|---|
| trees | independent, bagging + random features | sequential, each one corrects the current ensemble |
| output | average / vote | sum of trees × learning rate η |
| reduces | variance | bias |
| objective | none (impurity per tree) | loss + Ω(f) = γT + ½λΣw², second-order Taylor expansion |
| more trees | typically stabilises | can overfit → tune η, depth, λ, γ, early stopping |

## 2B – Preprocessing (`housing_split` + `preprocess`)

The raw Lisbon data has 246 rows and 17 columns.

| step | effect |
|---|---|
| drop `Id` | row identifier |
| `drop_duplicates()` | removes 23 repeated listings → **223 rows** |
| drop `AreaGross` | always exactly 2 × `AreaNet` |
| drop constant columns | `Country`, `District`, `Municipality` |
| keep numeric or 3–10 unique values | drops `PropertyType` (2 values) and `Parish` (24 values) |
| strip ARFF quotes | `'As New'` → `As New` (cleaner feature names) |
| `pd.get_dummies` | `Condition` (4) and `PropertySubType` (8) → **19 features** |
| `train_test_split(train_size=0.95)` | **211 train / 12 test** |

`Price_M2` has one value per parish. Its provenance matters. If computed using the validation prices, it would leak target information. The analysis assumes it is available independently at prediction time.

`housing_split` selects columns on training rows and aligns validation dummies to the training columns. It also supplies the feature names for the plots. The CV scores use the fixed training schema.

## 2C – Five parameter settings

| # | parameters | train MAE | 5-fold CV MAE | test MAE |
|---|---|---|---|---|
| 0 | 100 trees, depth 6, η 0.3 (defaults) | 2,959 | 118,969 | **112,036** |
| 1 | 500 trees, depth 3, η 0.05 | 28,439 | 121,072 | 113,479 |
| 2 | 300 trees, depth 4, η 0.05, subsample/colsample 0.8 | 23,704 | **115,675** | 115,328 |
| 3 | 200 trees, depth 8, η 0.1, min_child_weight 3 | 8,384 | 119,181 | 165,856 |
| 4 | 5 trees, depth 1, η 0.05 | 262,962 | 268,270 | 243,088 |

Predicting the mean price gives a test MAE of 279,792. The important parameters are `n_estimators` × `learning_rate`
(how far the ensemble gets from the base score), `max_depth` / `min_child_weight` (tree complexity), and
`subsample` / `colsample_bytree` (randomness against overfitting). Model #4 is the "significantly worse" one: 5 stumps
with η = 0.05 barely move away from the mean.

The task picks the best model by test MAE, which gives #0. With only 12 test houses, #0–#2 are too close to rank confidently, and CV
actually prefers #2. Both numbers are printed so the difference can be seen.

## 2D – Trees and importance

- All three trees have the root split **`AreaNet < 135`**, and the next level is mostly **`Bathrooms`**. Deeper splits
  use `Price_M2`, latitude/longitude, `Condition_New` and `Bedrooms`.
- The leaves are corrections to the base score (545,804 € = mean training price), already scaled by η = 0.3.
- **weight** (number of splits) favours continuous features: `AreaNet` 825, `Latitude` 411, `Bedrooms` 342,
  `Longitude` 337.
- **gain** (average gain per split) favours `Bathrooms`, then `AreaNet`, `Townhouse Dwelling` (only 4 houses!),
  `Price_M2` and `Condition_New`.
- Taking both into account: size, bathrooms, parish price level and location are prominent in the fitted model.

`plot_tree` needs the Graphviz `dot` program, and XGBoost on macOS needs `libomp` (see the README).

---

## Running it (uv)

```bash
uv sync
.venv/bin/jupyter nbconvert --to notebook --execute --inplace ex03.ipynb   # ~45 s, downloads both OpenML datasets
```
