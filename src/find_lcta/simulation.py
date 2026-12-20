import numpy as np
import pandas as pd
from numpy.polynomial.legendre import legvander
from scipy.linalg import inv
from scipy.optimize import brentq

from .preprocessing import _resolve_random_effects_matrix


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

    if specified == 0:
        return np.full(K, 1.0 / K)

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


def _cov_factor(mat):
    """Return L such that L @ L.T == mat (handles SPD and PSD covariance matrices)."""
    try:
        return np.linalg.cholesky(mat)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(mat)
        return eigvecs * np.sqrt(np.maximum(eigvals, 0.0))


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
    time_varying_covariates=False,
    random_effects=None,
    random_state=42,
    return_metadata=False,
    verbose=True,
):
    """
    Generates longitudinal data scaled to hit a specific minimum Symmetrized KL Divergence
    and class imbalance level (via `class_probs`, `target_entropy`, or `imbalance_ratio`).
    Supports arbitrary p random effects (polynomial basis terms and/or patient covariates).
    """
    rng = np.random.default_rng(random_state)
    betas_arr = [np.asarray(b, dtype=np.float64) for b in betas]
    K = len(betas_arr)
    I_T = np.eye(T_length, dtype=np.float64)

    # 0. Resolve class probabilities from user specification
    resolved_probs = resolve_class_probs(
        K=K,
        class_probs=class_probs,
        target_entropy=target_entropy,
        imbalance_ratio=imbalance_ratio,
        imbalance_profile=imbalance_profile,
    )
    theo_metrics = compute_imbalance_metrics(resolved_probs)

    # 1. Pre-build longitudinal coordinates and patient-level covariates
    ids = np.repeat(np.arange(1, n_patients + 1), T_length)
    raw_time = np.linspace(-1.0, 1.0, T_length)
    times = np.tile(raw_time, n_patients)

    if n_covariates > 0:
        if time_varying_covariates:
            # Standardized time-varying covariates N(0, 1) per visit -> linearly independent of random intercept
            cov_obs = rng.normal(loc=0.0, scale=1.0, size=(n_patients * T_length, n_covariates))
            cov_patient = None
        else:
            # Legacy time-invariant patient covariates N(25, 3)
            cov_patient = np.column_stack(
                [rng.normal(loc=25.0, scale=3.0, size=n_patients) for _ in range(n_covariates)]
            )
            cov_obs = np.repeat(cov_patient, T_length, axis=0)
    else:
        cov_patient = None
        cov_obs = None

    # 2. Construct Mathematical Base for KL Bottleneck Calculation
    degree = len(betas_arr[0]) - n_covariates - 1
    Q_random = base_Sigmas[0].shape[0]
    max_poly_deg = max(degree, Q_random - 1 if random_effects is None else degree, 0)
    vander_base = legvander(raw_time, max_poly_deg)

    X_f_time = vander_base[:, : degree + 1]  # (T, degree + 1)
    if n_covariates > 0:
        if time_varying_covariates:
            # Representative orthogonal unit-variance reference columns for KL calibration
            cov_mean_base = np.zeros((T_length, n_covariates), dtype=np.float64)
            # Use unit-norm sinusoidal reference waves so X_r_base @ Sig @ X_r_base.T reflects covariate variance
            t_idx = np.arange(T_length, dtype=np.float64)
            cov_ref_re = np.column_stack(
                [np.cos((c + 1) * np.pi * (t_idx + 0.5) / T_length) * np.sqrt(2.0) for c in range(n_covariates)]
            )
            X_f_base = np.column_stack([X_f_time, cov_mean_base])
            X_f_base_for_re = np.column_stack([X_f_time, cov_ref_re])
        else:
            cov_mean_base = np.full((T_length, n_covariates), 25.0, dtype=np.float64)
            X_f_base = np.column_stack([X_f_time, cov_mean_base])
            X_f_base_for_re = X_f_base
    else:
        cov_mean_base = None
        X_f_base = X_f_time
        X_f_base_for_re = X_f_time

    if random_effects is None:
        # Default: first Q_random Legendre polynomials (or fixed basis columns if Q_random > degree+1 with covariates)
        if Q_random <= max_poly_deg + 1 and (n_covariates == 0 or Q_random <= degree + 1):
            X_r_base = vander_base[:, :Q_random]
            uses_cov_random = False
        elif Q_random <= X_f_base.shape[1]:
            X_r_base = X_f_base[:, :Q_random]
            uses_cov_random = n_covariates > 0 and Q_random > degree + 1
        else:
            X_r_base = vander_base[:, :Q_random]
            uses_cov_random = False
    else:
        cov_for_re = X_f_base_for_re[:, degree + 1 :] if n_covariates > 0 else None
        X_r_base = _resolve_random_effects_matrix(
            X_f=X_f_base_for_re,
            intercept=X_f_time[:, 0:1],
            X_poly=X_f_time[:, 1:] if degree >= 1 else np.empty((T_length, 0)),
            covariates=cov_for_re,
            degree=degree,
            random_effects=random_effects,
            random_degree=None,
        )
        if X_r_base.shape[1] != Q_random:
            raise ValueError(
                f"`random_effects` produced {X_r_base.shape[1]} columns, "
                f"but `base_Sigmas` has dimension Q={Q_random}."
            )
        uses_cov_random = n_covariates > 0 and not np.array_equal(
            X_r_base,
            _resolve_random_effects_matrix(
                X_f=np.column_stack([X_f_time, np.zeros_like(cov_for_re)]),
                intercept=X_f_time[:, 0:1],
                X_poly=X_f_time[:, 1:] if degree >= 1 else np.empty((T_length, 0)),
                covariates=np.zeros_like(cov_for_re),
                degree=degree,
                random_effects=random_effects,
                random_degree=None,
            ),
        )

    mus_base = [X_f_base @ b for b in betas_arr]
    Vs_base = [X_r_base @ Sig @ X_r_base.T + base_sigma2 * I_T for Sig in base_Sigmas]

    # 3. Calculate exact KL scaling factor (c) so min_{i<j} KL(i, j) == target_kl
    if K > 1:
        bottleneck_c = np.inf
        V_invs = [inv(V_b) for V_b in Vs_base]
        for i in range(K):
            V_i_inv = V_invs[i]
            for j in range(i + 1, K):
                V_j_inv = V_invs[j]

                D_var = 0.5 * (
                    np.trace(V_i_inv @ Vs_base[j])
                    + np.trace(V_j_inv @ Vs_base[i])
                    - 2.0 * T_length
                )
                mu_diff = mus_base[i] - mus_base[j]
                D_mean = 0.5 * float(mu_diff.T @ (V_i_inv + V_j_inv) @ mu_diff)
                if D_mean <= 1e-12:
                    if D_var < target_kl:
                        raise ValueError(
                            f"Pair ({i}, {j}) has identical means (D_mean=0) and fixed D_var={D_var:.2f} < target_kl={target_kl}."
                        )
                    continue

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

    final_Sigmas = [np.asarray(Sig, dtype=np.float64) * bottleneck_c for Sig in base_Sigmas]
    final_sigma2 = float(base_sigma2 * bottleneck_c)

    # 4. Vectorized Trajectory Sampling (zero per-patient Pandas .loc loops)
    classes = rng.choice(K, size=n_patients, p=resolved_probs)
    obs_2d = np.empty((n_patients, T_length), dtype=np.float64)

    if uses_cov_random:
        # Build full observation-level X_r (n_patients * T_length, Q_random) once
        X_f_obs = np.column_stack(
            [np.tile(X_f_time, (n_patients, 1)), cov_obs]
        )
        X_r_obs = _resolve_random_effects_matrix(
            X_f=X_f_obs,
            intercept=X_f_obs[:, 0:1],
            X_poly=X_f_obs[:, 1 : degree + 1] if degree >= 1 else np.empty((len(X_f_obs), 0)),
            covariates=cov_obs,
            degree=degree,
            random_effects=random_effects if random_effects is not None else Q_random,
            random_degree=None,
        ).reshape(n_patients, T_length, Q_random)
    else:
        X_r_obs = None

    sqrt_sigma2 = np.sqrt(max(final_sigma2, 0.0))

    for k in range(K):
        mask_k = classes == k
        n_k = int(np.sum(mask_k))
        if n_k == 0:
            continue

        b_k = betas_arr[k]
        mu_time_k = X_f_time @ b_k[: degree + 1]  # (T,)
        if n_covariates > 0:
            if time_varying_covariates:
                cov_k_3d = cov_obs.reshape(n_patients, T_length, n_covariates)[mask_k]
                mu_k = mu_time_k[None, :] + np.einsum("ntc,c->nt", cov_k_3d, b_k[degree + 1 :])
            else:
                cov_shift_k = cov_patient[mask_k] @ b_k[degree + 1 :]  # (n_k,)
                mu_k = mu_time_k[None, :] + cov_shift_k[:, None]
        else:
            mu_k = mu_time_k[None, :]

        if not uses_cov_random:
            # Shared V_k across all patients in class k -> single T x T Cholesky factor
            V_k = X_r_base @ final_Sigmas[k] @ X_r_base.T + final_sigma2 * I_T
            L_Vk = _cov_factor(V_k)
            noise_k = rng.standard_normal((n_k, T_length)) @ L_Vk.T
            obs_2d[mask_k] = mu_k + noise_k
        else:
            # Patient-specific random covariates: sample u_i ~ N(0, Sigma_k) + eps_i ~ N(0, sigma2 I_T)
            if Q_random > 0:
                L_Sig_k = _cov_factor(final_Sigmas[k])
                u_k = rng.standard_normal((n_k, Q_random)) @ L_Sig_k.T  # (n_k, Q)
                re_shift = np.einsum("ntq,nq->nt", X_r_obs[mask_k], u_k)
            else:
                re_shift = 0.0
            eps_k = rng.standard_normal((n_k, T_length)) * sqrt_sigma2
            obs_2d[mask_k] = mu_k + re_shift + eps_k

    data_dict = {
        "Individual_ID": ids,
        "Time": times,
        "Observation": obs_2d.ravel(),
        "True_Class": np.repeat(classes, T_length),
    }
    if n_covariates > 0:
        for c in range(n_covariates):
            data_dict[f"Covariate_{c + 1}"] = cov_obs[:, c]

    df_raw = pd.DataFrame(data_dict)

    # Compute realized sample proportions for logging / metadata
    counts = np.bincount(classes, minlength=K)
    realized_probs = counts / n_patients
    realized_metrics = compute_imbalance_metrics(realized_probs)

    if verbose:
        probs_str = ", ".join([f"{p:.1%}" for p in resolved_probs])
        real_str = ", ".join([f"{p:.1%}" for p in realized_probs])
        print("=== Synthetic Data Generated ===")
        print(
            f"Target Min KL  : {target_kl:.2f} | Noise Multiplier: {bottleneck_c:.2f}x | N={n_patients}, T={T_length}"
        )
        print(
            f"Target Probs   : [{probs_str}] (Entropy={theo_metrics['normalized_entropy']:.3f}, IR={theo_metrics['imbalance_ratio']:.2f})"
        )
        print(
            f"Realized Probs : [{real_str}] (Entropy={realized_metrics['normalized_entropy']:.3f}, IR={realized_metrics['imbalance_ratio']:.2f})"
        )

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
