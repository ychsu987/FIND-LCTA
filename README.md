# FIND-LCTA

**Dual-Penalized Latent Class Trajectory Analysis (`FindLCMM`)**

> Simultaneous **latent subpopulation discovery**, **automated functional-form selection** (Adaptive LASSO), and **class-specific random-effects network recovery** (Graphical Lasso) for longitudinal data.

![FindLCMM Joint Discovery: Latent Trajectories and Class-Specific Random-Effects Networks](simulation_outputs/pitch_model_overview.png)
*Example output on a $p = 5$ longitudinal cohort with time-varying covariates: `FindLCMM` jointly discovers each subpopulation's parsimonious polynomial trajectory (top) and its sparse between-person random-effects partial-correlation network derived from $\hat{\boldsymbol{\Theta}}_k = \hat{\boldsymbol{\Sigma}}_k^{-1}$ (bottom).*

---

## Why `FindLCMM`?

Traditional finite mixture trajectory models (such as Group-Based Trajectory Modeling and unpenalized Latent Class Mixed Models) force analysts to manually guess the polynomial degree of every latent subgroup and choose between an arbitrarily diagonal or unconstrained dense random-effects covariance matrix. As the number of random effects $p$ grows, unconstrained LCMMs rapidly become over-parameterized or fail to converge, while diagonal models miss meaningful individual-level couplings.

**`FindLCMM`** resolves both bottlenecks inside a unified **dual-penalized Laird–Ware EM** framework:

* **Automated Functional Form Discovery (Adaptive LASSO + 1-SE `GroupKFold` CV):** Uses an orthogonal Legendre polynomial basis on $[-1, 1]$ with Zou (2006) Adaptive LASSO (`adaptive_gamma=1.0`) and patient-grouped 5-fold cross-validation (`cv_strategy="group"`) to shrink redundant curvature ($t^2, t^3$) and irrelevant covariates to exact `0.0` per latent class without biasing true signals.
* **General-$p$ Random-Effects Network Discovery (Graphical Lasso + Foygel–Drton EBIC):** Recovers sparse, class-specific precision matrices $\hat{\boldsymbol{\Theta}}_k = \hat{\boldsymbol{\Sigma}}_k^{-1}$ for arbitrary $p$ random effects (polynomial slopes and/or time-varying covariates), interpretable as **class-specific between-person Gaussian Graphical Models**.
* **Automated Class Enumeration & Splinter Guardrail:** Compares candidate class counts $K$ via AIC, BIC, and Extended BIC ($\text{EBIC}_{\gamma}$) while rejecting collapsed splinter classes (`min_class_size`).
* **High-Performance Vectorized Backend:** Combines $p \times p$ Woodbury / Matrix Determinant Lemma E-steps and BLUPs, Witten–Friedman–Simon connected-component Graphical Lasso, exact piecewise-linear LARS-Gram CV paths, residual-scaled `K-Means++` smart initialization, and flat unordered multi-core `joblib` sweeps (~1–3s per full $K \in \{2..5\}$ replication).

---

## Monte Carlo Operating-Boundary Validation

Across two-factor Monte Carlo grids varying **model identifiability** ($J_{\min}$, minimum pairwise symmetrized KL divergence) and **class imbalance** ($\text{IR}$ up to $20:1$), `FindLCMM` achieves **100% TPR / 0% FPR** fixed-effects sparsity recovery across all converged regimes, monotonic $\beta$-RMSE reduction, and clean Exact-$K$ recovery even under severe imbalance and $p = 5$ random-effects networks:

| `mean_driven` ($N=1000, T=7, R=50$) | `complex_mixture` ($N=1000, T=7, R=50$) |
| :---: | :---: |
| ![Operating Boundary: Mean-Driven](simulation_outputs/operating_boundary_mean_driven.png) | ![Operating Boundary: Complex Mixture](simulation_outputs/operating_boundary_complex_mixture.png) |
| *Heterogeneous trajectories with diagonal $\boldsymbol{\Sigma}_k$ (2,400 runs)* | *Heterogeneous trajectories + class-specific $\boldsymbol{\Sigma}_k$ (2,400 runs)* |

### High-Dimensional $p = 5$ Sparse Random-Effects Networks ($N=1000, T=12, R=10$)

![Operating Boundary: High-Dim p=5 Sparse Precision Networks](simulation_outputs/operating_boundary_network_p5.png)
*Joint recovery on $p = 5$ random effects (`Intercept`, `Linear Slope`, and 3 time-varying covariates; 10 potential off-diagonal edges per class across 3 distinct precision networks): 100% Exact-$K$, ARI = 0.98–1.00, and 100% TPR / 0% FPR across all cells up to $\text{IR}=15$.*

---

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/ychsu987/FIND-LCTA.git
```

Or install locally in editable mode:

```bash
git clone https://github.com/ychsu987/FIND-LCTA.git
cd FIND-LCTA
pip install -e .
```

*Dependencies*: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn` (`joblib` and `threadpoolctl` are included with `scikit-learn`).

---

## Quick Start

### 1. Generate Synthetic Longitudinal Data (or Load Your Own DataFrame)

`find_lcta` expects a long-format DataFrame with an individual ID column, a time column, an outcome column, and optional covariates (time-invariant or time-varying).

```python
import numpy as np
from find_lcta import (
    FindLCMM,
    build_design_matrices,
    generate_raw_clinical_data,
    select_optimal_k,
)

# 3 true classes on Legendre basis [Intercept, Linear, Quad, Cubic]
betas = [
    np.array([10.0,  0.0, 0.0, 0.0]),  # Class 0: Constant
    np.array([15.0,  4.0, 0.0, 0.0]),  # Class 1: Linear
    np.array([20.0, -3.0, 5.0, 0.0]),  # Class 2: Quadratic
]

# Class-specific random-effects covariance matrices (here p = 2: Intercept & Linear slope)
base_Sigmas = [
    np.array([[5.0,  0.0], [ 0.0, 2.0]]),  # Sparse diagonal
    np.array([[5.0,  2.2], [ 2.2, 2.0]]),  # Positive coupling
    np.array([[5.0, -2.2], [-2.2, 2.0]]),  # Negative coupling
]

df, true_sigmas, true_sigma2 = generate_raw_clinical_data(
    n_patients=500,
    T_length=7,
    betas=betas,
    base_Sigmas=base_Sigmas,
    base_sigma2=1.0,
    target_kl=150.0,
    imbalance_ratio=3.0,
    random_state=42,
)
```

### 2. Build Orthogonal Legendre Design Matrices (General $p$ Random Effects)

`build_design_matrices` supports arbitrary $p$ random effects via `random_effects=p` (first $p$ columns of `X_f`), `"all"`, a full boolean mask, explicit column indices, `random_degree=d`, or `[Intercept, Linear_Time, All_Covariates]`.

```python
X_f, X_r, patient_ids = build_design_matrices(
    df,
    id_col="Individual_ID",
    time_col="Time",
    degree=3,            # Over-specified cubic basis; Adaptive LASSO prunes unused terms
    random_effects=2,    # General p random effects (e.g., 2, 5, "all", or boolean mask)
)
y = df["Observation"].to_numpy()
```

### 3. Fit `FindLCMM` (Fixed $K$ or Automated EBIC Selection)

```python
# Option A: Fit a model with a known number of classes K
model = FindLCMM(
    n_classes=3,
    max_iter=100,
    tol=1e-4,
    cv_stop_iter=15,
    min_class_size=0.03,
    init="kmeans++",
    adaptive_gamma=1.0,   # Zou (2006) Adaptive LASSO (set 0.0 for standard LASSO)
    cv_strategy="group",  # Patient-grouped GroupKFold ('kfold' also supported)
    random_state=42,
)
model.fit(X_f, X_r, y, patient_ids, n_init=5)
model.print_model_summary()

# Option B: Select optimal K automatically across a candidate range via EBIC
df_metrics, best_model, best_k = select_optimal_k(
    X_f,
    X_r,
    y=y,
    patient_ids=patient_ids,
    k_range=range(2, 6),
    criterion="ebic50",   # 'aic', 'bic' / 'ebic0', 'ebic50', 'ebic100'
    n_init=5,
    adaptive_gamma=1.0,
    cv_strategy="group",
    random_state=42,
)
print(df_metrics)
```

### 4. Predict, Inspect, and Visualize

```python
from find_lcta import (
    plot_covariance_heatmaps,
    plot_fitted_trajectories,
    plot_fitting_history,
)

# Patient-level predictions & posterior probabilities (ordered by np.unique(patient_ids))
pred_classes = best_model.predict(X_f, X_r, y, patient_ids)
posterior_probs = best_model.predict_proba(X_f, X_r, y, patient_ids)

# Append hard assignments and class probabilities directly to your DataFrame
df_assigned = best_model.assign_to_dataframe(df, "Individual_ID", X_f, X_r, y)

# Plot trajectories, convergence history, and discovered random-effects matrices
plot_fitted_trajectories(best_model, X_f, X_r, y, patient_ids)
plot_covariance_heatmaps(best_model, feature_names=["Intercept", "Linear Slope"])
plot_fitting_history(best_model)
```

---

## Evaluation & Reproducible Simulation Study

`find_lcta` includes Hungarian label-switching alignment for parameter recovery (fixed-effects RMSE/TPR/FPR, covariance RMSE, and **off-diagonal precision-matrix network edge TPR/FPR/F1**) plus a parallel Monte Carlo sweep runner with incremental CSV checkpointing:

```python
from find_lcta import (
    align_and_evaluate_parameters,
    calculate_matched_f1,
    evaluate_clustering_accuracy,
)

patient_true = df.groupby("Individual_ID")["True_Class"].first().to_numpy()

ari = evaluate_clustering_accuracy(patient_true, pred_classes)
macro_f1, label_mapping = calculate_matched_f1(patient_true, pred_classes)
print(f"ARI: {ari:.3f} | Macro-F1: {macro_f1:.3f}")

if best_k == len(betas):
    recovery = align_and_evaluate_parameters(
        best_model, patient_true, pred_classes, betas, true_sigmas
    )
    print(recovery)  # Includes beta_rmse/tpr/fpr, sigma_rmse, and theta_edge_tpr/fpr/f1
```

To reproduce all Monte Carlo sweeps (`mean_driven`, `complex_mixture`, and `network_p5`), figures, and LaTeX tables, see [simulation_study.ipynb](simulation_study.ipynb) and [findlcmm_methodology_and_validation_summary.md](findlcmm_methodology_and_validation_summary.md).
