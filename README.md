# FIND-LCTA

**Dual-Penalized Latent Class Trajectory Analysis (`FindLCMM`)**

## Key Features
* **Automated Functional Form Discovery (Weighted LASSO):** Embeds 5-fold cross-validated weighted LASSO with the 1-Standard Error (1-SE) rule directly inside the EM loop to shrink unnecessary polynomial curvature (e.g., $t^3$, $t^2$) to exactly `0.0` per latent class.
* **General-$p$ Random-Effects Network Discovery (Graphical Lasso):** Recovers sparse, class-specific random-effects covariance ($\boldsymbol{\Sigma}_k$) and precision ($\boldsymbol{\Theta}_k$) matrices for arbitrary $p$ random effects (polynomial slopes and/or covariates).
* **Scale-Invariant Orthogonal Basis:** Maps time onto $[-1, 1]$ and expands via orthogonal Legendre polynomials (`build_design_matrices`) so linear and higher-order terms are penalized fairly without collinearity collapse.
* **Model Selection & Splinter Guardrail:** Evaluates candidate class counts $K$ via AIC, BIC, and Extended BIC ($\text{EBIC}_{\gamma}$) while rejecting collapsed splinter classes (`min_class_size`).
* **High-Performance Vectorized Backend:** Uses $p \times p$ Woodbury / Matrix Determinant Lemma E-steps and BLUPs, connected-component general-$p$ Graphical Lasso, LARS-Gram weighted LASSO CV, `K-Means++` smart initialization, and flat multi-core `joblib` Monte Carlo sweeps.

---

Traditional finite mixture models (such as Growth Mixture Modeling and unpenalized LCMMs) require analysts to manually pre-specify the polynomial degree of every unobserved subpopulation and choose between an arbitrarily diagonal or dense random-effects covariance matrix. This creates a combinatorial search bottleneck and often leads to misspecification, non-convergence, or over-extraction of spurious classes.

**FIND-LCTA (`FindLCMM`)** automates both structural decisions simultaneously inside a dual-penalized EM framework: provide a maximum candidate polynomial degree and $p$ candidate random effects, and the algorithm discovers each subpopulation's parsimonious mean trajectory and sparse within-class random-effects structure.

| Example Cases | |
| :---: | :---: |
| ![baseline](base.png) | ![Null topology](null.png) |
| *Baseline heterogeneous trajectories* | *Null topology case* |
| ![Misspecification](miss.png) | ![High noise](hn.png) |
| *Misspecification (exponential and sinusoidal curves)* | *Higher noise and smaller sample size* |

---

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/ychsu987/FIND-LCTA.git
```

Or install locally in editable mode from a cloned repository:

```bash
git clone https://github.com/ychsu987/FIND-LCTA.git
cd FIND-LCTA
pip install -e .
```

*Dependencies*: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn` (`joblib` and `threadpoolctl` are included with `scikit-learn`).

---

## Quick Start

### 1. Generate Synthetic Data (or Load Your Longitudinal DataFrame)

`find_lcta` expects a long-format DataFrame with an individual ID column, a time column, an outcome column, and optional covariates.

```python
import numpy as np
from find_lcta import (
    FindLCMM,
    build_design_matrices,
    generate_raw_clinical_data,
    select_optimal_k,
)

# Define 3 true classes on Legendre basis [Intercept, Linear, Quad, Cubic]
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

### 2. Build Orthogonal Legendre Design Matrices

`build_design_matrices` supports arbitrary $p$ random effects via an integer `random_effects=p` (first $p$ columns of `X_f`), `"all"`, a full boolean mask, explicit column indices, `random_degree=d`, or the legacy 3-boolean format `[Intercept, Linear_Time, Covariates]`.

```python
X_f, X_r, patient_ids = build_design_matrices(
    df,
    id_col="Individual_ID",
    time_col="Time",
    degree=3,            # Over-specified cubic basis; LASSO prunes unused terms
    random_effects=2,    # General p random effects (e.g., 2, 4, "all", or boolean mask)
)
y = df["Observation"].to_numpy()
```

### 3. Fit `FindLCMM` (Fixed $K$ or Automated Model Selection)

```python
# Option A: Fit a model with a known number of classes K
model = FindLCMM(
    n_classes=3,
    max_iter=100,
    tol=1e-4,
    cv_stop_iter=15,
    min_class_size=0.03,
    init="kmeans++",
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
    criterion="ebic50",  # Options: 'aic', 'bic' / 'ebic0', 'ebic50', 'ebic100'
    n_init=5,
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

# Patient-level hard labels and posterior probabilities (ordered by np.unique(patient_ids))
pred_classes = best_model.predict(X_f, X_r, y, patient_ids)
posterior_probs = best_model.predict_proba(X_f, X_r, y, patient_ids)

# Or append predictions and class probabilities directly to your DataFrame
df_assigned = best_model.assign_to_dataframe(df, "Individual_ID", X_f, X_r, y)

# Visualize discovered trajectories, convergence, and random-effects networks
plot_fitted_trajectories(best_model, X_f, X_r, y, patient_ids)
plot_covariance_heatmaps(best_model, feature_names=["Intercept", "Linear Slope"])
plot_fitting_history(best_model)
```

---

## Evaluation & Monte Carlo Benchmarking

For simulation studies, `find_lcta` provides label-switching-invariant evaluation metrics (via Hungarian alignment) and a parallelized factorial sweep runner with automatic CSV checkpointing:

```python
from find_lcta import (
    align_and_evaluate_parameters,
    calculate_matched_f1,
    evaluate_clustering_accuracy,
)

patient_true = df.groupby("Individual_ID")["True_Class"].first().to_numpy()

# 1. Clustering accuracy (Adjusted Rand Index & Hungarian-matched Macro-F1)
ari = evaluate_clustering_accuracy(patient_true, pred_classes)
macro_f1, label_mapping = calculate_matched_f1(patient_true, pred_classes)
print(f"ARI: {ari:.3f} | Macro-F1: {macro_f1:.3f}")

# 2. Parameter & sparsity recovery (when best_k == len(betas))
if best_k == len(betas):
    recovery = align_and_evaluate_parameters(
        best_model, patient_true, pred_classes, betas, true_sigmas
    )
    print(recovery)
```

For full two-factor $(J_{\min} \times \text{IR})$ parallel Monte Carlo sweeps, see `run_factorial_sweep` in [src/find_lcta/benchmark.py](src/find_lcta/benchmark.py) and the methodology report in [findlcmm_methodology_and_validation_summary.md](findlcmm_methodology_and_validation_summary.md).
