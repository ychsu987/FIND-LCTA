# Dual-Penalized Latent Class Trajectory Analysis (`FindLCMM`): Methodology and Validation Framework

## 1. Motivation and Research Objective

Conventional Latent Class Mixed Models (LCMMs) and Group-Based Trajectory Models (GBTMs) require analysts to pre-specify a uniform polynomial degree for fixed-effect trajectories and a dense (or arbitrarily restricted) random-effects covariance matrix across all latent subpopulations (Proust-Lima, Philipps, & Liquet, 2017). When subpopulations follow heterogeneous functional forms (e.g., constant vs. linear vs. quadratic) or exhibit distinct within-class correlation structures, standard unpenalized models suffer from over-parameterization, multicollinearity among raw time powers, and degraded class enumeration.

**`FindLCMM`** (implemented in the modular `find_lcta` Python package) addresses these limitations by embedding **dual $L_1$ regularization** directly inside an Expectation-Maximization (EM) framework:

1. **Fixed-Effects Discovery (Weighted LASSO):** Automatically identifies subpopulation-specific functional forms over an orthogonal polynomial basis.
2. **Random-Effects Structure Discovery (Graphical Lasso):** Recovers sparse, class-specific precision matrices for patient-level random effects (Friedman, Hastie, & Tibshirani, 2008).

---

## 2. Statistical Methodology

### 2.1 Model Specification

For subject $i \in \{1, \dots, N\}$ observed across $T_i$ longitudinal time points, let $\mathbf{y}_i \in \mathbb{R}^{T_i}$ denote the outcome vector, $\mathbf{X}_{f,i} \in \mathbb{R}^{T_i \times P}$ the fixed-effects design matrix, and $\mathbf{X}_{r,i} \in \mathbb{R}^{T_i \times Q}$ the random-effects design matrix. Under a $K$-class latent mixture, the marginal density is:

$$p(\mathbf{y}_i \mid \boldsymbol{\Psi}) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}\!\left(\mathbf{y}_i \;\middle|\; \mathbf{X}_{f,i}\boldsymbol{\beta}_k, \; \mathbf{V}_{ik}\right)$$

where $\pi_k > 0$ ($\sum_{k=1}^{K} \pi_k = 1$) are the latent class mixing proportions, $\boldsymbol{\beta}_k \in \mathbb{R}^{P}$ are the class-specific fixed-effect coefficients, and the marginal within-class covariance is:

$$\mathbf{V}_{ik} = \mathbf{X}_{r,i}\boldsymbol{\Sigma}_k \mathbf{X}_{r,i}^{\top} + \sigma_k^2 \mathbf{I}_{T_i}$$

with $\boldsymbol{\Sigma}_k \in \mathbb{R}^{Q \times Q}$ denoting the random-effects covariance matrix (inverse precision $\boldsymbol{\Theta}_k = \boldsymbol{\Sigma}_k^{-1}$) and $\sigma_k^2 > 0$ the class-specific residual variance.

### 2.2 Orthogonal Basis Preprocessing

To prevent severe collinearity among polynomial time terms ($t, t^2, t^3, \dots$) that destabilizes $L_1$ variable selection, time coordinates are mapped onto $[-1, 1]$ and expanded via **orthogonal Legendre polynomials** in `preprocessing.py`. This decouples higher-order trajectory terms from lower-order slopes and intercepts, enabling accurate support recovery without conflating collinear basis columns.

### 2.3 Dual-Penalized EM Estimation Algorithm

Estimation proceeds via a multi-start EM algorithm (`n_init = 5`) with the following core steps:

* **Smart Initialization (`K-Means++` on Patient Curves):** Prior to EM iterations, ridge-regularized per-patient OLS curves are fitted once and standardized. Four of five restarts initialize class assignments via `K-Means++` clustering on these individual trajectory vectors (with the fifth restart retaining a random draw as a safeguard for variance-driven mixtures where class means overlap). Cached Graphical Lasso penalties are reset at the start of every restart.
* **E-Step (Posterior Responsibilities):** Subject-level posterior membership probabilities are computed from the full multivariate longitudinal likelihood:

  $$\gamma_{ik} = \frac{\pi_k \, \mathcal{N}(\mathbf{y}_i \mid \mathbf{X}_{f,i}\boldsymbol{\beta}_k, \mathbf{V}_{ik})}{\sum_{m=1}^{K} \pi_m \, \mathcal{N}(\mathbf{y}_i \mid \mathbf{X}_{f,i}\boldsymbol{\beta}_m, \mathbf{V}_{im})}$$

* **M-Step — Mixing Proportions and Splinter Guardrail:** Class sizes are updated as $\pi_k = \frac{1}{N}\sum_{i=1}^{N} \gamma_{ik}$. If $\min_k \pi_k < \tau_{\min}$ (synchronized at $\tau_{\min} \in [0.02, 0.03]$ across both estimation and model selection), the candidate solution is rejected as a collapsed splinter class.
* **M-Step — Fixed-Effects Selection (Weighted LASSO):** Using observation-level weights derived from $\gamma_{ik}$, 5-fold cross-validated weighted LASSO (`LassoCV`) is applied to all non-intercept features (leaving the intercept unpenalized). During early warm-up iterations ($\text{iter} < 10$), $\lambda_{\min}$ is used for rapid curve separation; from iteration $10$ onward, the stricter **1-SE rule** ($\lambda_{1\text{SE}}$) is enforced to prune spurious higher-order terms.
* **M-Step — Random-Effects Covariance Estimation (BLUP + Graphical Lasso):** Given current $\boldsymbol{\beta}_k$, Empirical Bayes Best Linear Unbiased Predictors (BLUPs) of subject random effects are extracted:

  $$\hat{\mathbf{u}}_{ik} = \boldsymbol{\Sigma}_k \mathbf{X}_{r,i}^{\top} \mathbf{V}_{ik}^{-1} \left(\mathbf{y}_i - \mathbf{X}_{f,i}\boldsymbol{\beta}_k\right)$$

  A posterior-weighted, centered empirical covariance matrix $\mathbf{S}_k$ is computed and stabilized with a global variance floor ($0.01 \cdot \text{Var}(\mathbf{y})$). For $Q > 1$, Graphical Lasso estimates sparse $(\hat{\boldsymbol{\Sigma}}_k, \hat{\boldsymbol{\Theta}}_k)$ with penalty $\alpha_k$ selected by local EBIC over a log-spaced grid during iterations $< 15$ (`cv_stop_iter = 15`), and frozen thereafter to ensure monotone EM convergence.
* **M-Step — Residual Variance:** Updated as the posterior-weighted mean squared residual $\sigma_k^2$, bounded below by the variance floor to prevent likelihood singularities.

### 2.4 Model Selection via Extended BIC ($\text{EBIC}_{\gamma}$)

Across candidate class counts $K \in \{2, 3, 4, 5\}$, models are compared using AIC, BIC, and Extended BIC (Chen & Chen, 2008):

$$\text{EBIC}_{\gamma}(K) = -2 \ell(\hat{\boldsymbol{\Psi}}_K) + \text{df}_K \ln(N) + 2\gamma \ln \binom{P_{\max}(K)}{\text{df}_K}$$

where $\gamma \in \{0.0, 0.5, 1.0\}$ ($\gamma = 0.0$ recovers standard BIC; $\gamma = 0.5$ is the primary proposed criterion). The effective degrees of freedom $\text{df}_K$ explicitly rewards sparsity discovered by both penalties:

$$\text{df}_K = (K - 1) + K + \sum_{k=1}^{K} \left( \left\lVert \hat{\boldsymbol{\beta}}_k \right\rVert_{0} + \frac{1}{2} \left\lVert \hat{\boldsymbol{\Theta}}_k \right\rVert_{0} \right)$$

evaluated using a numerical threshold of $10^{-4}$ for active parameters, with the log-binomial coefficient computed via `gammaln` for numerical stability.

---

## 3. Simulation and Validation Framework

To characterize the operating boundaries of `FindLCMM` rigorously rather than relying on isolated toy examples, we implemented a parallelized two-factor Monte Carlo benchmark (`simulation.py`, `evaluate.py`, `benchmark.py`).

### 3.1 Two-Factor Experimental Design

| Experimental Factor | Levels Tested | Operational Definition |
| :--- | :--- | :--- |
| **Factor A: Model Identifiability ($J_{\min}$)** | $\{50, 100, 150, 200, 250\}$ | Minimum pairwise symmetrized Kullback-Leibler (Jeffreys) divergence across latent classes, analytically calibrated via variance scaling so distributional overlap is strictly controlled. |
| **Factor B: Class Imbalance ($\text{IR}$ / Entropy $E$)** | $\text{IR} \in \{1, 3, 6, 10, 15\}$ ($E \in [0.62, 1.00]$) | Geometric ratio between largest and smallest class probabilities; at $\text{IR} = 15$ ($K=3$), proportions are $75.5\% / 19.5\% / 5.0\%$ ($N_{\min} \approx 25$ patients at $N = 500$). |

### 3.2 Benchmark Scenarios

1. **`mean_driven` (Fixed-Effects Isolation):** $K_{\text{true}} = 3$ distinct polynomial trajectories (Constant, Linear, Quadratic) sharing a homogeneous diagonal random-effects covariance $\boldsymbol{\Sigma}_k = \text{diag}(5.0, 2.0)$. Isolates LASSO functional-form recovery and clustering accuracy.
2. **`complex_mixture` (Joint LASSO + Graphical Lasso Stress Test):** $K_{\text{true}} = 3$ distinct polynomial trajectories paired with class-specific covariance networks (sparse diagonal, positively correlated, and negatively correlated intercept-slope structures). Jointly tests fixed-effects sparsity and covariance network recovery.
3. **`variance_driven` (Planned Extension):** Identical mean trajectories separated solely by covariance structure. Because uniform variance scaling cancels in $\mathbf{V}_i^{-1}\mathbf{V}_j$ when $\boldsymbol{\mu}_i = \boldsymbol{\mu}_j$, this regime is evaluated separately via a 1D sweep over $\text{IR}$ or $N$ at fixed covariance separation rather than $J_{\min}$ rescaling.

### 3.3 Evaluation Metrics and Label-Switching Protocol

Each $(J_{\min}, \text{IR})$ cell is replicated $R$ times with independent, deterministic seeds (`base_seed + kl_i * 10000 + ir_i * 1000 + rep_idx`) executed in parallel via `joblib` with single-threaded BLAS (`threadpoolctl`) and automatic per-cell CSV checkpointing.

To resolve finite-mixture label switching without inflating error metrics, estimated classes are aligned to ground truth using the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) on the subject-level confusion matrix prior to evaluating parameter recovery.

* **Class Enumeration:** Exact-$K$ recovery rate ($\% \, \text{of replications with } \hat{K} = K_{\text{true}}$), under-/over-extraction distribution, and sensitivity across $\text{AIC}$, $\text{BIC}$, $\text{EBIC}_{0.5}$, and $\text{EBIC}_{1.0}$.
* **Clustering Accuracy:** Adjusted Rand Index (ARI) and Hungarian-matched Macro/Weighted F1.
* **Parameter Recovery (Conditional on $\hat{K} = K_{\text{true}}$):** Aligned $\boldsymbol{\beta}$-RMSE and $\boldsymbol{\Sigma}$-RMSE.
* **Sparsity / Support Recovery (Conditional on $\hat{K} = K_{\text{true}}$):** Fixed-effects True Positive Rate (TPR) and False Positive Rate (FPR), plus covariance support TPR/FPR.

---

## 4. Preliminary Pilot Validation Results ($N = 500, T = 7, R = 5$)

Pilot runs across the full $5 \times 5$ factorial grid ($125$ independent datasets per scenario) verified the end-to-end validity of the estimation and evaluation pipeline:

| Metric | `mean_driven` Pilot ($R = 5$) | `complex_mixture` Pilot ($R = 5$) | Interpretation |
| :--- | :--- | :--- | :--- |
| **Clustering Accuracy (ARI)** | $0.88 \text{ to } 1.00$ | $0.87 \text{ to } 1.00$ | Near-perfect subject assignment across almost the entire grid, including $\text{IR} = 15$. |
| **Fixed-Effects Sparsity** | $100\%$ TPR / $0\%$ FPR in $24/25$ cells ($83\%$ TPR at $J_{\min}=50, \text{IR}=15$) | $100\%$ TPR / $0\%$ FPR in $24/25$ cells ($67\%$ TPR at $J_{\min}=50, \text{IR}=15$) | Orthogonal Legendre basis + 1-SE LASSO eliminates false polynomial terms cleanly. |
| **$\boldsymbol{\beta}$-RMSE Trend** | Monotonic decrease: $1.12\text{--}1.71$ ($J_{\min}=50$) $\rightarrow$ $0.52\text{--}0.68$ ($J_{\min}=250$) | Monotonic decrease: $1.19\text{--}1.87$ ($J_{\min}=50$) $\rightarrow$ $0.59\text{--}0.75$ ($J_{\min}=250$) | Confirms consistent estimation and proper Hungarian label alignment. |
| **Exact-$K$ Operating Boundary** | Strong through $\text{IR} = 1\text{--}6$; degrades under extreme imbalance ($\text{IR} = 10\text{--}15$) | $60\%\text{--}100\%$ for $\text{IR} = 1\text{--}6$; degrades to $20\%\text{--}60\%$ at $\text{IR} = 10\text{--}15$ | Identifies a clear, realistic operating boundary where small minority classes ($N_{\min} \approx 25$) challenge enumeration. |

---

## 5. Discussion and Next Steps

1. **Scaling Monte Carlo Precision ($R = 5 \rightarrow R = 30\text{--}50$):** At $R = 5$, each replication shifts Exact-$K$ rates by $\pm 20\%$ and produces occasional `NaN` standard deviations when only a single run recovers $K_{\text{true}}$ in the hardest corner ($J_{\min}=50, \text{IR}=15$). Scaling to $R = 30\text{--}50$ using the parallelized checkpoint runner will smooth the operating-boundary surfaces for publication.
2. **Evaluating Graphical Lasso Specificity ($\boldsymbol{\Sigma}$-FPR vs. $\boldsymbol{\Sigma}$-TPR):** Because diagonal variances are bounded away from zero by the variance floor, $\boldsymbol{\Sigma}$-TPR is trivially $100\%$ when true $\boldsymbol{\Sigma}_k$ is diagonal (`mean_driven`). Reporting **off-diagonal $\boldsymbol{\Sigma}$-FPR** alongside $\boldsymbol{\Sigma}$-TPR and extending experiments to higher-dimensional random effects ($Q \ge 3$) will more sharply demonstrate Graphical Lasso's value.
3. **Comparative Baselines:** Benchmarking `FindLCMM` head-to-head against standard unpenalized LCMMs (e.g., R `lcmm::hlme`) and LASSO-only ablations (without Graphical Lasso) on the same synthetic cohorts will directly quantify gains in $\boldsymbol{\beta}$-RMSE, $\boldsymbol{\Sigma}$-RMSE, and Exact-$K$ recovery.
4. **Hyperparameter and Guardrail Sensitivity:** Examining the interaction between the splinter-class threshold $\tau_{\min}$ and minority class prevalence ($\text{IR} = 15$ yields a $5\%$ true class) is critical to ensure practical guidelines for applied clinical datasets where rare, high-risk patient trajectories are of primary interest.

---

## References

* Chen, J., & Chen, Z. (2008). Extended Bayesian information criteria for model selection with large model spaces. *Biometrika*, 95(3), 759–771