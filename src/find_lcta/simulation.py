import numpy as np
import pandas as pd
from scipy.linalg import inv
from scipy.optimize import brentq
from numpy.polynomial.legendre import legval


def compute_imbalance_metrics(probs):
    """Return Normalized Shannon Entropy E, Imbalance Ratio IR, and min class share."""
    p = np.asarray(probs, dtype=float)
    p = p / np.sum(p)
    K = len(p)
    p_pos = p[p > 0]
    entropy = -np.sum(p_pos * np.log(p_pos)) / np.log(K) if K > 1 else 1.0
    ir = float(np.max(p) / np.min(p)) if np.min(p) > 0 else np.inf
    return {
        "normalized_entropy": float(entropy),
        "imbalance_ratio": ir,
        "min_prop": float(np.min(p)),
    }

def resolve_class_probs(
    K,
    class_probs=None,
    target_entropy=None,
    imbalance_ratio=None,
    imbalance_profile="geometric",
):
    """
    Resolves class proportions from one of:
    - class_probs: Explicit list/array of probabilities of length K.
    - target_entropy: Normalized Shannon Entropy in (0, 1] (1.0 = balanced).
    - imbalance_ratio: Max-to-min class proportion ratio >= 1.0 (1.0 = balanced).

    imbalance_profile (used when K >= 3 with target_entropy or imbalance_ratio):
    - 'geometric': Smooth exponential decay p_k ∝ exp(-lambda * k) (e.g., 70/20/10).
    - 'dominant' : One majority class, K-1 equal minority classes (e.g., 70/15/15).
    - 'minority' : One rare minority class, K-1 equal majority classes (e.g., 45/45/10).
    """
    specified = sum(x is not None for x in (class_probs, target_entropy, imbalance_ratio))
    if specified > 1:
        raise ValueError(
            "Specify only one of `class_probs`, `target_entropy`, or `imbalance_ratio`."
        )

    # Default: perfectly balanced
    if specified == 0:
        return np.full(K, 1.0 / K)

    # Mode 1: Explicit probabilities
    if class_probs is not None:
        probs = np.asarray(class_probs, dtype=float)
        if len(probs) != K:
            raise ValueError(f"`class_probs` length ({len(probs)}) must match K ({K}).")
        if np.any(probs < 0) or np.sum(probs) <= 0:
            raise ValueError("`class_probs` must be non-negative with positive sum.")
        return probs / np.sum(probs)

    if K == 1:
        return np.array([1.0])

    valid_profiles = ("geometric", "dominant", "minority")
    if imbalance_profile not in valid_profiles:
        raise ValueError(f"`imbalance_profile` must be one of {valid_profiles}.")

    # Mode 2: Target Imbalance Ratio (p_max / p_min)
    if imbalance_ratio is not None:
        if imbalance_ratio < 1.0:
            raise ValueError("`imbalance_ratio` must be >= 1.0.")
        if np.isclose(imbalance_ratio, 1.0):
            return np.full(K, 1.0 / K)

        if imbalance_profile == "geometric":
            r = imbalance_ratio ** (-1.0 / (K - 1))
            raw = r ** np.arange(K)
            return raw / np.sum(raw)
        elif imbalance_profile == "dominant":
            raw = np.ones(K)
            raw[0] = imbalance_ratio
            return raw / np.sum(raw)
        else:  # 'minority'
            raw = np.full(K, float(imbalance_ratio))
            raw[-1] = 1.0
            return raw / np.sum(raw)

    # Mode 3: Target Normalized Shannon Entropy in (0, 1]
    if not (0.0 < target_entropy <= 1.0):
        raise ValueError("`target_entropy` must be in (0.0, 1.0].")
    if np.isclose(target_entropy, 1.0):
        return np.full(K, 1.0 / K)

    def _entropy(p):
        p_pos = p[p > 0]
        return -np.sum(p_pos * np.log(p_pos)) / np.log(K)

    if imbalance_profile == "geometric":
        def _probs_from_lam(lam):
            weights = np.exp(-lam * np.arange(K))
            return weights / np.sum(weights)

        # Dynamically bracket the root for very low target entropies
        hi = 10.0
        while _entropy(_probs_from_lam(hi)) > target_entropy and hi < 1e4:
            hi *= 2.0
        lam_star = brentq(lambda l: _entropy(_probs_from_lam(l)) - target_entropy, 0.0, hi)
        return _probs_from_lam(lam_star)

    elif imbalance_profile == "dominant":
        def _probs_from_pmax(p_max):
            p_rest = (1.0 - p_max) / (K - 1)
            return np.array([p_max] + [p_rest] * (K - 1))

        p_max_star = brentq(
            lambda pm: _entropy(_probs_from_pmax(pm)) - target_entropy,
            1.0 / K,
            1.0 - 1e-12,
        )
        return _probs_from_pmax(p_max_star)

    else:  # 'minority'
        min_achievable = np.log(K - 1) / np.log(K) if K > 2 else 0.0
        if target_entropy <= min_achievable:
            raise ValueError(
                f"With K={K} and profile='minority', minimum achievable normalized entropy "
                f"is {min_achievable:.4f}. Use profile='geometric' or 'dominant' for lower entropy."
            )

        def _probs_from_pmin(p_min):
            p_maj = (1.0 - p_min) / (K - 1)
            return np.array([p_maj] * (K - 1) + [p_min])

        p_min_star = brentq(
            lambda pm: _entropy(_probs_from_pmin(pm)) - target_entropy,
            1e-12,
            1.0 / K,
        )
        return _probs_from_pmin(p_min_star)


def generate_raw_clinical_data(
    n_patients,
    T_length,
    betas,
    base_Sigmas,
    base_sigma2,
    target_kl,
    class_probs=None,
    target_entropy=None,
    imbalance_ratio=None,
    imbalance_profile="geometric",
    n_covariates=0,
    random_state=42,
    return_metadata=False,
):
    """
    Generates longitudinal data scaled to hit a specific minimum Symmetrized KL Divergence
    and class imbalance level (via `class_probs`, `target_entropy`, or `imbalance_ratio`).

    Parameters:
    - n_patients: Total number of individuals.
    - T_length: Number of timepoints per individual.
    - betas: List of fixed-effect arrays for each latent class.
    - base_Sigmas: List of baseline covariance matrices for each class.
    - base_sigma2: Baseline residual variance.
    - target_kl: Exact minimum pairwise Symmetrized KL Divergence to enforce.
    - class_probs: Explicit list of class probabilities (mutually exclusive with metrics below).
    - target_entropy: Target Normalized Shannon Entropy in (0, 1] (1.0 = balanced).
    - imbalance_ratio: Target max-to-min class proportion ratio >= 1.0.
    - imbalance_profile: Shape of imbalance for K >= 3 ('geometric', 'dominant', 'minority').
    - n_covariates: Number of additional clinical covariates to include (default=0).
    - random_state: Seed for reproducibility.
    - return_metadata: If True, also returns a dict with resolved probabilities and metrics.
    """
    rng = np.random.default_rng(random_state)
    K = len(betas)
    I = np.eye(T_length)

    # 0. Resolve class probabilities from user specification
    resolved_probs = resolve_class_probs(
        K=K,
        class_probs=class_probs,
        target_entropy=target_entropy,
        imbalance_ratio=imbalance_ratio,
        imbalance_profile=imbalance_profile,
    )
    theo_metrics = compute_imbalance_metrics(resolved_probs)

    # 1. Build the Raw DataFrame Structure
    ids = np.repeat(np.arange(1, n_patients + 1), T_length)
    raw_time = np.linspace(-1, 1, T_length)
    times = np.tile(raw_time, n_patients)

    df_raw = pd.DataFrame({
        "Individual_ID": ids,
        "Time": times,
        "Observation": 0.0,
        "True_Class": -1,
    })

    for c in range(n_covariates):
        cov_name = f"Covariate_{c+1}"
        cov_vals = rng.normal(loc=25.0, scale=3.0, size=n_patients)
        df_raw[cov_name] = np.repeat(cov_vals, T_length)

    # 2. Construct Mathematical Base (Patient 1) for KL Bottleneck Calculation
    degree = len(betas[0]) - n_covariates - 1
    X_f_base = np.column_stack([legval(raw_time, [0] * d + [1]) for d in range(degree + 1)])

    if n_covariates > 0:
        X_f_base = np.column_stack([X_f_base, np.full((T_length, n_covariates), 25.0)])

    Q_random = base_Sigmas[0].shape[0]
    X_r_base = np.column_stack([legval(raw_time, [0] * d + [1]) for d in range(Q_random)])

    mus_base = [X_f_base.dot(b) for b in betas]
    Vs_base = [X_r_base.dot(Sig).dot(X_r_base.T) + base_sigma2 * I for Sig in base_Sigmas]

    # 3. Calculate exact KL scaling factor (c) so min_{i<j} KL(i, j) == target_kl
    # Since KL(c) = D_var + (1/c) * D_mean decreases with c, enforcing a floor of target_kl
    # across all pairs requires taking the MINIMUM c across pairs.
    if K > 1:
        bottleneck_c = np.inf
        for i in range(K):
            for j in range(i + 1, K):
                V_i_inv = inv(Vs_base[i])
                V_j_inv = inv(Vs_base[j])

                D_var = 0.5 * (
                    np.trace(V_i_inv.dot(Vs_base[j]))
                    + np.trace(V_j_inv.dot(Vs_base[i]))
                    - 2 * T_length
                )
                mu_diff = mus_base[i] - mus_base[j]
                D_mean = 0.5 * mu_diff.T.dot(V_i_inv + V_j_inv).dot(mu_diff)
                if D_mean <= 1e-12:
                    if D_var < target_kl:
                        raise ValueError(
                            f"Pair ({i}, {j}) has identical means (D_mean=0) and fixed D_var={D_var:.2f} < target_kl={target_kl}."
                        )
                    continue # Purely variance-separated pair is unaffected by uniform scaling c

                if target_kl <= D_var:
                    raise ValueError(
                        f"Target KL ({target_kl}) is <= baseline structural variance diff ({D_var:.2f}) "
                        f"for pair ({i}, {j})."
                    )

                c = D_mean / (target_kl - D_var)
                if c < bottleneck_c:
                    bottleneck_c = c
    else:
        bottleneck_c = 1.0

    final_Sigmas = [Sig * bottleneck_c for Sig in base_Sigmas]
    final_sigma2 = base_sigma2 * bottleneck_c

    # 4. Generate the True Observations directly into the DataFrame
    classes = rng.choice(K, size=n_patients, p=resolved_probs)

    for i_idx, pid in enumerate(range(1, n_patients + 1)):
        assigned_k = classes[i_idx]
        p_mask = df_raw["Individual_ID"] == pid

        X_f_i = np.column_stack([legval(raw_time, [0] * d + [1]) for d in range(degree + 1)])
        if n_covariates > 0:
            cov_data = df_raw.loc[p_mask, [f"Covariate_{c+1}" for c in range(n_covariates)]].values
            X_f_i = np.column_stack([X_f_i, cov_data])

        mu_i = X_f_i.dot(betas[assigned_k])
        V_i = X_r_base.dot(final_Sigmas[assigned_k]).dot(X_r_base.T) + final_sigma2 * I

        df_raw.loc[p_mask, "Observation"] = rng.multivariate_normal(mean=mu_i, cov=V_i)
        df_raw.loc[p_mask, "True_Class"] = assigned_k

    # Compute realized sample proportions for logging
    counts = np.bincount(classes, minlength=K)
    realized_probs = counts / n_patients
    realized_metrics = compute_imbalance_metrics(realized_probs)

    probs_str = ", ".join([f"{p:.1%}" for p in resolved_probs])
    real_str = ", ".join([f"{p:.1%}" for p in realized_probs])

    print("=== Synthetic Data Generated ===")
    print(f"Target Min KL  : {target_kl:.2f} | Noise Multiplier: {bottleneck_c:.2f}x | N={n_patients}, T={T_length}")
    print(f"Target Probs   : [{probs_str}] (Entropy={theo_metrics['normalized_entropy']:.3f}, IR={theo_metrics['imbalance_ratio']:.2f})")
    print(f"Realized Probs : [{real_str}] (Entropy={realized_metrics['normalized_entropy']:.3f}, IR={realized_metrics['imbalance_ratio']:.2f})")

    if return_metadata:
        metadata = {
            "target_kl": target_kl,
            "noise_multiplier": float(bottleneck_c),
            "target_probs": resolved_probs,
            "realized_probs": realized_probs,
            "target_entropy": theo_metrics["normalized_entropy"],
            "realized_entropy": realized_metrics["normalized_entropy"],
            "target_ir": theo_metrics["imbalance_ratio"],
            "realized_ir": realized_metrics["imbalance_ratio"],
        }
        return df_raw, final_Sigmas, final_sigma2, metadata

    return df_raw, final_Sigmas, final_sigma2