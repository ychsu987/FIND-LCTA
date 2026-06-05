# FIND-LCTA

**Form Identification and Number Discovery for Latent Class Trajectory Analysis**

<!-- [![PyPI version](https://badge.fury.io/py/find-lcta.svg)](https://badge.fury.io/py/find-lcta)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/) -->


## Key Features
* **Automated Functional Form Discovery:** Never manually test polynomial combinations again. The algorithm mathematically shrinks unnecessary curvature (e.g., $t^3$, $t^2$) to exactly `0.0`, isolating stable, linear, and complex groups seamlessly.
* **Resistance to Over-Extraction:** The 1-SE statistical pruning mechanism starves fake classes of data, naturally resisting the over-fitting of sample noise.
* **Scale-Invariant Penalization:** Utilizes bounded Legendre polynomial spaces to ensure linear and high-order features are penalized fairly.
* **Highly Optimized:** Features a fully vectorized backend for rapid EM convergence on large longitudinal datasets.


Traditional finite mixture models (such as Growth Mixture Modeling) require researchers to manually guess the mathematical shape (linear, quadratic, cubic) of every unobserved sub-population. This creates a massive combinatorial bottleneck, leading to structural misspecification, severe convergence failures, and the over-extraction of spurious classes.

**FIND-LCTA** bypasses this bottleneck by automating the structural modeling process. By embedding a 1-Standard Error (1-SE) LASSO penalty and Legendre orthogonal transformations directly into the Expectation-Maximization (EM) pipeline, this framework achieves simultaneous **latent class assignment and functional form discovery**. 

Simply provide a maximum candidate polynomial degree, and the algorithm will automatically prune redundant higher-order terms, revealing the true, parsimonious trajectory equation for every latent class.


| Example case  |  |
| :---: | :---: |
| ![baseline](base.png) | ![Null topology](null.png) |
| *example case* | *Null topology case* |
| ![Misspecification](miss.png) | ![High noise](hn.png) |
| *Misspecification (one cureve is exponential and the other is sin function)* | *Enlarge noise and smaller sample  from baseline* |



## Installation

Install the package directly from PyPI:

```bash
pip install git+[https://github.com/ychsu987/FIND-LCTA.git@v1.0](https://github.com/ychsu987/FIND-LCTA.git@v1.0)
```

*Dependencies*: numpy, pandas, scikit-learn, scipy, matplotlib


## Quick Start

1. Formatting your Data
FIND-LCTA expects your features (X) to be a 2D array containing the [Individual_ID, Time] and your target (y) to be a 1D array of the longitudinal observations.

```Python
import numpy as np
import pandas as pd
from find_lcta import LatentTrajectoryLASSO


# Example dataframe format
# df = pd.DataFrame({'ID': [...], 'Time': [...], 'Observation': [...]})

X = df[['ID', 'Time']].values
y = df['Observation'].values
```

2. Fitting the Model
Initialize the model with an over-specified polynomial degree (e.g., max_degree=3). The algorithm will discover if the actual classes only require a linear or quadratic fit.

```Python
# Initialize the FIND-LCTA framework
model = LatentTrajectoryLASSO(
    n_components=3,      # Maximum number of hypothesized classes
    max_degree=3,        # Provide cubic flexibility
    cv=5,                # 5-Fold cross validation for the 1-SE rule
    n_init=5,            # Number of random starts to avoid local minima
    random_state=42
)

# Fit the model
model.fit(X, y)

# Print a diagnostic summary of the discovered topologies
model.summary()
```

3. Predicting and Visualizing
The model includes built-in vectorized prediction and plotting utilities.

```Python
# Extract the hard class assignments and individual IDs
labels, unique_ids = model.predict(X, y)

# Extract the soft posterior probabilities (Gamma)
probabilities, unique_ids = model.predict_proba(X, y)

# Plot the automatically discovered structural curves
model.plot_trajectories(title="Discovered Latent Trajectories")
```
## Advanced Evaluation Metrics

For methodological research and simulation studies, the package includes specialized evaluation functions robust to unbalanced classes and unsupervised label-switching.

```Python
from find_lcta import calculate_matched_f1, simulate_likelihood_ratio_test

# 1. Macro-Averaged F1 Score (via Hungarian Algorithm alignment)
f1_score, label_mapping = calculate_matched_f1(y_true=true_labels, y_pred=model.labels_)
print(f"Optimal F1 Score: {f1_score:.3f}")

# 2. Simulation Likelihood Ratio Test (LRT)
# Tests if the L1 shrinkage significantly deviates from true generating parameters
chi2_stat, p_value = simulate_likelihood_ratio_test(
    model=model, 
    X=X, 
    y=y, 
    true_params=true_theta
)
```