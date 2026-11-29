# Exercise Sheet 2 – Solution Notes

These notes explain the solution in `ex02.ipynb` (Exercise 1: SVMs, Exercise 2: gradient descent and linear
regression). Slide numbers refer to `04_classification2.pdf` (SVMs) and `05_regression1.pdf` (linear regression).

Only the `# YOUR CODE HERE` / `YOUR ANSWER HERE` placeholders were replaced, and the nbgrader metadata is unchanged.
All data is generated from `GROUP_NUMBER = 5`, which gives:

| Parameter | Value |
|---|---|
| rotation of dataset C (`C_ANGLE_DEG`) | −44° |
| learning rate for 2.1 (`ALPHA_G`) | 1.1 |
| bug in `mystery_grad` (2.4) | (D) bias gradient is always zero |

---

# Exercise 1 – Support Vector Machines

## 1.1 Linear kernel, varying C (data A)

C ∈ {0.001, 0.01, 0.1, 1, 10, 100}. Margin = `2 / np.linalg.norm(clf.coef_)` (slide p. 10).

| C | SVs per class | margin |
|---|---|---|
| 0.001 | 100 / 100 | 7.328 |
| 1 | 11 / 11 | 0.963 |
| 100 | 8 / 9 | 0.824 |

Small C means cheap slack (slide p. 14), so ‖w‖ gets small: a wide margin and many support vectors.

## 1.2 Removing support vectors (C = 1)

| Model | difference to the full model |
|---|---|
| trained on the 22 support vectors only | 5.6e-06 (solver tolerance) |
| trained without SV #13 (α = C) | 1.6e-01 |

Explained with w = Σ αᵢ yᵢ xᵢ and the KKT condition (slides p. 17, 19): inner points have α = 0 and don't
contribute. The removed SV has α = C, so removing it changes w.

## 1.3 Linear kernel on moons (data B)

The training accuracy saturates at about 0.85 (0.855 at C = 100). The moons are not linearly separable.

## 1.4 RBF kernel

γ ∈ {0, 0.001, 0.01, 0.1, 1, 5, 20, 50}, C = 1. The accuracy goes from 0.500 (γ = 0) to 0.995 (γ ≥ 20). The number
of SVs is U-shaped (minimum 45 at γ = 5).
At γ = 0 the kernel is 1 for every pair, so f(x) = Σ αᵢ yᵢ + b = b is constant (Σ αᵢ yᵢ = 0). One class is
predicted everywhere, and the dual objective reduces to Σ αᵢ, so all αᵢ = C and all 200 points are SVs.

## 1.5 Grid search (10-fold CV)

`GridSearchCV` over C = 2⁻⁵…2¹⁵ and γ = 2⁻¹⁵…2³ (step 2² each). Best: C = 2¹⁵, γ = 2⁻⁵, CV accuracy 0.985 ± 0.023.
31 of 110 grid points are within one std of the best. They form a diagonal band in the heatmap (C and γ trade off),
and the next best points have 0.980, only one sample less. So "the best" is not very meaningful.

## 1.6 Test on C

| | error |
|---|---|
| 10-fold CV on B | 0.015 |
| C rotated by −44° | 0.395 |
| C not rotated | 0.005 |

The error-vs-angle plot (0° to −90°) shows that the gap comes from the rotation (distribution shift), not from
overfitting.

---

# Exercise 2 – Gradient Descent and Linear Regression

## 2.1 `gradient_descent`

`x ← x − α ∇f(x)` for `n_iter` steps (slide p. 10), and the path is stored if `return_path=True`.
Pen and paper for α = 1.1: r = 1 − 2α = −1.2, x₃ = −1.728. It zig-zags and diverges. It converges for 0 < α < 1,
and reaches the minimum in one step at α = 0.5.

## 2.2 `predict`, `sse`, `dSSEdw`

`X @ w`, `0.5 * sum((y - Xw)²)` and `Xᵀ(Xw − y)` (slides p. 12, 16). The cell also runs gradient descent
(α = 0.002) and plots the fitted line.

## 2.3 Hyperparameter analysis

| α | ‖w₁₀₀ − w_LS‖ |
|---|---|
| 0.0001 | 3.0e-02 (not converged) |
| 0.001 | 1.1e-05 |
| 0.002 | 7.2e-10 |
| 0.0025 | 4.0e-12 |

w_LS = (−0.7727, −1.1238), SSE = 110.6405, σ̂ = √(2·SSE/(n−2)) = 1.503.
The eigenvalues of XᵀX are 83.98 and 594.45, so α_crit = 2/λ_max = 0.003364. At 1.05·α_crit it diverges (SSE ≈ 7.5e10).
w₀ converges slowly because the eigenvector of λ_min ≈ (−0.98, 0.18) is almost the bias direction.

## 2.4 Buggy gradient

The bug was found by experiment, without reading the cell:
1. The SSE curve plateaus at 113.85 instead of 110.64, and w₀ stays at −0.5.
2. The ratio `mystery_grad / dSSEdw` at random w is exactly [0, 1], which only fits (D).
3. At 1.01·α_crit (between α_crit = 0.003364 and 2/Σx² = 0.003458) the correct gradient diverges and the mystery
   one converges, as (D) predicts.

`test_numerical_gradient_approximation` would have caught it.

---

## Running it (uv)

```bash
uv sync
.venv/bin/jupyter nbconvert --to notebook --execute --inplace ex02.ipynb   # ~30 s
```
