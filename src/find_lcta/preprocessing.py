import numpy as np
from numpy.polynomial.legendre import legvander


def _resolve_random_effects_matrix(X_f, intercept, X_poly, covariates, degree, random_effects, random_degree):
    """
    Resolves the random-effects design matrix X_r for general p random effects
    while preserving 100% backward compatibility with the legacy 3-boolean
    [Intercept, Linear_Time, All_Covariates] specification.
    """
    n_obs, n_fixed = X_f.shape

    if random_effects is None and random_degree is None:
        # Legacy default: [Intercept, Linear_Time (if degree >= 1), All_Covariates]
        cols = [intercept]
        if degree >= 1:
            cols.append(X_poly[:, 0:1])
        if covariates is not None:
            cols.append(covariates)
        return np.column_stack(cols)

    if random_effects is None and random_degree is not None:
        if random_degree < 0 or random_degree > degree:
            raise ValueError(f"`random_degree` ({random_degree}) must be in [0, degree={degree}].")
        cols = [intercept]
        if random_degree >= 1:
            cols.append(X_poly[:, :random_degree])
        if covariates is not None:
            cols.append(covariates)
        return np.column_stack(cols)

    if isinstance(random_effects, bool) or isinstance(random_effects, np.bool_):
        return X_f.copy() if bool(random_effects) else np.empty((n_obs, 0))

    if isinstance(random_effects, str):
        if random_effects.lower() == "all":
            return X_f.copy()
        raise ValueError(f"Unsupported string `random_effects={random_effects!r}`. Use 'all', an int p, or a mask.")

    if isinstance(random_effects, (int, np.integer)):
        p = int(random_effects)
        if p < 0 or p > n_fixed:
            raise ValueError(
                f"Requested p={p} random effects, which exceeds available fixed-effect basis columns ({n_fixed})."
            )
        return X_f[:, :p].copy() if p > 0 else np.empty((n_obs, 0))

    re_seq = list(random_effects)
    if len(re_seq) == 0:
        return np.empty((n_obs, 0))

    all_bool = all(isinstance(x, (bool, np.bool_)) for x in re_seq)
    if all_bool:
        # Direct full-basis boolean mask of length n_fixed (general p random effects)
        is_ambiguous_multi_cov = (
            len(re_seq) == 3
            and covariates is not None
            and covariates.shape[1] > 1
            and n_fixed == 3
        )
        if len(re_seq) == n_fixed and not is_ambiguous_multi_cov:
            mask = np.asarray(re_seq, dtype=bool)
            return X_f[:, mask].copy() if np.any(mask) else np.empty((n_obs, 0))

        # Legacy <=3 boolean shorthand: [Intercept, Linear_Time (or up to random_degree), All_Covariates]
        if len(re_seq) <= 3:
            cols = []
            if len(re_seq) > 0 and re_seq[0]:
                cols.append(intercept)
            if len(re_seq) > 1 and re_seq[1] and degree >= 1:
                poly_deg = 1 if random_degree is None else min(max(int(random_degree), 1), degree)
                cols.append(X_poly[:, :poly_deg])
            if len(re_seq) > 2 and re_seq[2] and covariates is not None:
                cols.append(covariates)
            return np.column_stack(cols) if cols else np.empty((n_obs, 0))

        raise ValueError(
            f"Boolean `random_effects` length ({len(re_seq)}) must either match `X_f.shape[1]` ({n_fixed}) "
            f"or use the legacy 3-element [Intercept, Time, Covariates] format."
        )

    # Integer column index list into X_f (e.g., [0, 1, 2, 4])
    if all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in re_seq):
        idx = np.asarray(re_seq, dtype=int)
        if np.any(idx < 0) or np.any(idx >= n_fixed):
            raise ValueError(f"Random-effect column indices {re_seq} out of bounds for X_f with {n_fixed} columns.")
        return X_f[:, idx].copy()

    raise ValueError(
        "Unsupported `random_effects` specification. Pass an int `p` (first p basis columns), "
        "'all', a boolean mask of length `X_f.shape[1]`, integer column indices, or legacy `[bool, bool, bool]`."
    )


def build_design_matrices(
    df,
    id_col="Individual_ID",
    time_col="Time",
    covariate_cols=None,
    degree=3,
    random_effects=None,
    random_degree=None,
):
    """
    Builds Fixed (X_f) and Random (X_r) design matrices using
    Orthogonal Legendre Polynomials to prevent LASSO collinearity collapse.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw longitudinal data.
    id_col : str, default='Individual_ID'
        Name of the patient ID column.
    time_col : str, default='Time'
        Name of the time column.
    covariate_cols : list of str, optional
        Column names for additional fixed/random effects (e.g., ['Covariate_1']).
    degree : int, default=3
        Maximum fixed-effect polynomial degree (1=Linear, 2=Quad, 3=Cubic, ...).
    random_effects : None, int, 'all', list of bool, or list of int, optional
        Specification for p random effects:
        - None (default): [Intercept, Linear_Time (or up to `random_degree`), All_Covariates].
        - int `p`: Selects the first `p` columns of `X_f` (e.g., `p=4` -> Intercept, Linear, Quad, Cubic).
        - 'all' or True: Includes all columns of `X_f` as random effects.
        - list of bool of length `X_f.shape[1]`: Column-wise mask over `[Intercept, Poly_1..d, Cov_1..c]`.
        - list of int: Explicit column indices into `X_f`.
        - legacy 3-element bool list `[Intercept, Linear_Time, All_Covariates]`.
    random_degree : int, optional
        Polynomial degree for random time slopes when `random_effects` is None or uses the 3-bool format.
    """
    patient_ids = df[id_col].to_numpy()
    time = df[time_col].to_numpy(dtype=float)

    # 1. Map Time to [-1, 1] (Required for Legendre Orthogonality)
    t_min = float(np.min(time))
    t_max = float(np.max(time))
    if t_min == t_max:
        t_max = t_min + 1e-5
    t_mapped = 2.0 * (time - t_min) / (t_max - t_min) - 1.0

    # 2. Generate Orthogonal Polynomials up to the target degree
    X_poly = legvander(t_mapped, degree)[:, 1:] if degree >= 1 else np.empty((len(time), 0))

    # 3. Build Fixed Effects Matrix (X_f)
    n_obs = df.shape[0]
    intercept = np.ones((n_obs, 1), dtype=float)

    if covariate_cols is not None and len(covariate_cols) > 0:
        covariates = df[covariate_cols].to_numpy(dtype=float)
        if covariates.ndim == 1:
            covariates = covariates[:, None]
        X_f = np.column_stack((intercept, X_poly, covariates))
    else:
        covariates = None
        X_f = np.column_stack((intercept, X_poly)) if degree >= 1 else intercept.copy()

    # 4. Build Random Effects Matrix (X_r) supporting general p random effects
    X_r = _resolve_random_effects_matrix(
        X_f=X_f,
        intercept=intercept,
        X_poly=X_poly,
        covariates=covariates,
        degree=degree,
        random_effects=random_effects,
        random_degree=random_degree,
    )

    return X_f, X_r, patient_ids
