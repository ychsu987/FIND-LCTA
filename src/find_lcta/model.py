from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.special as sc
from scipy import linalg
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans
from sklearn.covariance import graphical_lasso
from sklearn.linear_model import Lasso, LassoCV, lars_path_gram
from sklearn.model_selection import GroupKFold, KFold

try:
    from sklearn.linear_model._least_angle import _lars_path_solver
except ImportError:
    _lars_path_solver = None


_LOG_2PI = float(np.log(2.0 * np.pi))


def _gram_lasso_cd(Q, q, alpha, w_init=None, tol=1e-6, max_iter=1000):
    """
    Pure-NumPy cyclic coordinate descent for the Gram-form Lasso problem:
        min_w 0.5 * w^T Q w - q^T w + alpha * ||w||_1
    Version-independent across all scikit-learn releases.
    """
    d = len(q)
    w = np.zeros(d, dtype=np.float64) if w_init is None else np.array(w_init, dtype=np.float64, copy=True)
    diag_Q = np.diag(Q)
    Qw = Q @ w if w_init is not None else np.zeros(d, dtype=np.float64)
    alpha_f = float(alpha)

    for _ in range(max_iter):
        max_dw = 0.0
        w_max = 0.0
        for j in range(d):
            q_jj = float(diag_Q[j])
            if q_jj <= 1e-15:
                continue
            old_wj = float(w[j])
            r_j = float(q[j]) - float(Qw[j]) + q_jj * old_wj
            if r_j > alpha_f:
                new_wj = (r_j - alpha_f) / q_jj
            elif r_j < -alpha_f:
                new_wj = (r_j + alpha_f) / q_jj
            else:
                new_wj = 0.0

            diff = new_wj - old_wj
            if diff != 0.0:
                w[j] = new_wj
                Qw += diff * Q[:, j]
                adiff = abs(diff)
                if adiff > max_dw:
                    max_dw = adiff
            aw = abs(new_wj)
            if aw > w_max:
                w_max = aw

        if max_dw <= tol * max(w_max, 1.0):
            break

    return w


@dataclass
class _FoldBlock:
    """Compact patient-aggregated sufficient statistics for one CV fold."""
    n_rows: int
    uids: np.ndarray          # (M_f,) unique patient indices in this fold
    counts: np.ndarray        # (M_f,) float observation count per patient in this fold
    sum_X: np.ndarray         # (M_f, d)
    sum_y: np.ndarray         # (M_f,)
    sum_XX: np.ndarray        # (M_f, d, d)
    sum_Xy: np.ndarray        # (M_f, d)
    sum_yy: np.ndarray        # (M_f,)


@dataclass
class _PanelCache:
    """
    Precomputed longitudinal panel index and sufficient statistics for O(N * p^2)
    Woodbury E-step/BLUP and O(N * d^2) 5-fold weighted LASSO CV.
    Can be shared across candidate K fits on the same dataset.
    """
    unique_patients: np.ndarray
    N_patients: int
    N_obs: int
    P_fixed: int
    Q_random: int
    auto_variance_floor: float
    # Patient grouping (sorted by unique_patients)
    is_sorted_contiguous: bool
    sort_order: np.ndarray | None
    inv_idx: np.ndarray              # (N_obs,) maps original row -> patient index 0..N-1
    sorted_inv_idx: np.ndarray       # (N_obs,) maps sorted row -> patient index 0..N-1
    row_starts: np.ndarray           # (N_patients,) start index in sorted arrays
    counts: np.ndarray               # (N_patients,) T_i per patient
    is_balanced: bool
    T_balanced: int
    # Sorted arrays for fast contiguous reduceat / reshape
    X_f_sorted: np.ndarray
    X_r_sorted: np.ndarray
    y_sorted: np.ndarray
    # Random-effects Gram matrices G_i = X_{r,i}^T X_{r,i}
    is_shared_Xr: bool
    G_shared: np.ndarray | None      # (Q, Q) if shared across all patients
    G_patients: np.ndarray | None    # (N_patients, Q, Q) if patient-specific
    # Precomputed standardized per-patient OLS betas for K-Means++ initialization
    patient_betas_scaled: np.ndarray # (N_patients, P_fixed)
    # Precomputed 5-fold CV blocks for weighted LASSO on X_fixed[:, 1:]
    fold_blocks: list[_FoldBlock]
    cv_strategy: str = "group"


def _build_panel_cache(X_fixed, X_random, y, patient_ids, cv_folds=5, cv_strategy="group"):
    if cv_strategy not in ("group", "kfold"):
        raise ValueError(f"`cv_strategy` must be 'group' or 'kfold', got {cv_strategy!r}.")
    X_fixed = np.asarray(X_fixed, dtype=np.float64)
    X_random = np.asarray(X_random, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    patient_ids_arr = np.asarray(patient_ids)

    unique_patients, inv_idx, counts = np.unique(
        patient_ids_arr, return_inverse=True, return_counts=True
    )
    N_patients = len(unique_patients)
    N_obs = len(y)
    P_fixed = X_fixed.shape[1]
    Q_random = X_random.shape[1]
    auto_variance_floor = float(0.01 * np.var(y))

    is_sorted_contiguous = bool(N_obs <= 1 or np.all(inv_idx[:-1] <= inv_idx[1:]))
    if is_sorted_contiguous:
        sort_order = None
        sorted_inv_idx = inv_idx
        X_f_sorted = X_fixed
        X_r_sorted = X_random
        y_sorted = y
    else:
        sort_order = np.argsort(inv_idx, kind="stable")
        sorted_inv_idx = inv_idx[sort_order]
        X_f_sorted = X_fixed[sort_order]
        X_r_sorted = X_random[sort_order]
        y_sorted = y[sort_order]

    row_starts = np.empty(N_patients, dtype=np.intp)
    if N_patients > 0:
        row_starts[0] = 0
        if N_patients > 1:
            np.cumsum(counts[:-1], out=row_starts[1:])

    T0 = int(counts[0]) if N_patients > 0 else 0
    is_balanced = bool(N_patients > 0 and np.all(counts == T0))
    T_balanced = T0 if is_balanced else -1

    # Random-effects Gram structure (general Q_random = p >= 0)
    is_shared_Xr = False
    G_shared = None
    G_patients = None

    if Q_random > 0:
        if is_balanced:
            X_r_3d = X_r_sorted.reshape(N_patients, T_balanced, Q_random)
            if np.array_equal(X_r_3d, np.broadcast_to(X_r_3d[0:1], X_r_3d.shape)):
                is_shared_Xr = True
                X_r0 = X_r_3d[0]
                G_shared = X_r0.T @ X_r0
            else:
                G_patients = np.einsum("ntq,ntp->nqp", X_r_3d, X_r_3d)
        else:
            Xr_outer = X_r_sorted[:, :, None] * X_r_sorted[:, None, :]
            G_patients = np.add.reduceat(Xr_outer, row_starts, axis=0)

    # Vectorized per-patient ridge-regularized OLS curves for K-Means++ smart init
    reg_eye = 1e-3 * np.eye(P_fixed, dtype=np.float64)
    if is_balanced:
        X_f_3d = X_f_sorted.reshape(N_patients, T_balanced, P_fixed)
        y_2d = y_sorted.reshape(N_patients, T_balanced)
        if np.array_equal(X_f_3d, np.broadcast_to(X_f_3d[0:1], X_f_3d.shape)):
            X_f0 = X_f_3d[0]
            proj = np.linalg.solve(X_f0.T @ X_f0 + reg_eye, X_f0.T)  # (P, T)
            patient_betas = y_2d @ proj.T
        else:
            XtX = np.einsum("ntp,ntq->npq", X_f_3d, X_f_3d) + reg_eye[None, :, :]
            Xty = np.einsum("ntp,nt->np", X_f_3d, y_2d)
            patient_betas = np.linalg.solve(XtX, Xty[:, :, None])[:, :, 0]
    else:
        Xf_outer = X_f_sorted[:, :, None] * X_f_sorted[:, None, :]
        XtX = np.add.reduceat(Xf_outer, row_starts, axis=0) + reg_eye[None, :, :]
        Xty = np.add.reduceat(X_f_sorted * y_sorted[:, None], row_starts, axis=0)
        patient_betas = np.linalg.solve(XtX, Xty[:, :, None])[:, :, 0]

    pb_std = np.std(patient_betas, axis=0)
    pb_std[pb_std < 1e-8] = 1.0
    patient_betas_scaled = (patient_betas - np.mean(patient_betas, axis=0)) / pb_std

    # Precompute 5-fold CV patient-aggregated sufficient statistics on X_fixed[:, 1:]
    X_feat = X_fixed[:, 1:]
    d = X_feat.shape[1]
    fold_blocks: list[_FoldBlock] = []

    if d > 0 and N_obs >= 2:
        if cv_strategy == "group" and N_patients >= 2:
            n_splits = min(cv_folds, N_patients)
            splitter = GroupKFold(n_splits=n_splits)
            splits = splitter.split(X_feat, y, groups=inv_idx)
        elif N_obs >= cv_folds:
            splitter = KFold(n_splits=cv_folds, shuffle=False)
            splits = splitter.split(X_feat)
        else:
            splits = ()

        for _, test_idx in splits:
            Xf_te = X_feat[test_idx]
            y_te = y[test_idx]
            inv_te = inv_idx[test_idx]

            # Group rows within this test fold by patient index
            if len(inv_te) <= 1 or np.all(inv_te[:-1] <= inv_te[1:]):
                inv_te_s = inv_te
                Xf_te_s = Xf_te
                y_te_s = y_te
            else:
                ord_te = np.argsort(inv_te, kind="stable")
                inv_te_s = inv_te[ord_te]
                Xf_te_s = Xf_te[ord_te]
                y_te_s = y_te[ord_te]

            change = np.empty(len(inv_te_s), dtype=bool)
            change[0] = True
            if len(inv_te_s) > 1:
                change[1:] = inv_te_s[1:] != inv_te_s[:-1]
            starts_f = np.flatnonzero(change)
            uids_f = inv_te_s[starts_f]
            counts_f = np.diff(np.append(starts_f, len(inv_te_s))).astype(np.float64)

            sum_X_f = np.add.reduceat(Xf_te_s, starts_f, axis=0)
            sum_y_f = np.add.reduceat(y_te_s, starts_f, axis=0)
            XX_te = Xf_te_s[:, :, None] * Xf_te_s[:, None, :]
            sum_XX_f = np.add.reduceat(XX_te, starts_f, axis=0)
            sum_Xy_f = np.add.reduceat(Xf_te_s * y_te_s[:, None], starts_f, axis=0)
            sum_yy_f = np.add.reduceat(y_te_s * y_te_s, starts_f, axis=0)

            fold_blocks.append(
                _FoldBlock(
                    n_rows=len(test_idx),
                    uids=uids_f,
                    counts=counts_f,
                    sum_X=sum_X_f,
                    sum_y=sum_y_f,
                    sum_XX=sum_XX_f,
                    sum_Xy=sum_Xy_f,
                    sum_yy=sum_yy_f,
                )
            )

    return _PanelCache(
        unique_patients=unique_patients,
        N_patients=N_patients,
        N_obs=N_obs,
        P_fixed=P_fixed,
        Q_random=Q_random,
        auto_variance_floor=auto_variance_floor,
        is_sorted_contiguous=is_sorted_contiguous,
        sort_order=sort_order,
        inv_idx=inv_idx,
        sorted_inv_idx=sorted_inv_idx,
        row_starts=row_starts,
        counts=counts,
        is_balanced=is_balanced,
        T_balanced=T_balanced,
        X_f_sorted=X_f_sorted,
        X_r_sorted=X_r_sorted,
        y_sorted=y_sorted,
        is_shared_Xr=is_shared_Xr,
        G_shared=G_shared,
        G_patients=G_patients,
        patient_betas_scaled=patient_betas_scaled,
        fold_blocks=fold_blocks,
        cv_strategy=cv_strategy,
    )


def _canonicalize_partition(labels):
    """Map cluster assignment vector to a canonical label permutation by first appearance."""
    mapping = {}
    out = np.empty(len(labels), dtype=np.int32)
    next_id = 0
    for idx, val in enumerate(labels):
        v = int(val)
        cid = mapping.get(v)
        if cid is None:
            cid = next_id
            mapping[v] = cid
            next_id += 1
        out[idx] = cid
    return out.tobytes()


def _psd_factor(Sigma_k):
    """Return factor L_k (Q x Q) such that Sigma_k == L_k @ L_k.T."""
    try:
        return np.linalg.cholesky(Sigma_k)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(Sigma_k)
        return eigvecs * np.sqrt(np.maximum(eigvals, 0.0))


def _connected_components_adj(adj):
    """Find connected components of a small symmetric p x p boolean adjacency matrix."""
    p = adj.shape[0]
    visited = np.zeros(p, dtype=bool)
    comps = []
    for start in range(p):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        comp = [start]
        while stack:
            u = stack.pop()
            neighbors = np.flatnonzero(adj[u] & ~visited)
            if len(neighbors) > 0:
                visited[neighbors] = True
                comp.extend(neighbors.tolist())
                stack.extend(neighbors.tolist())
        if len(comp) > 1:
            comp.sort()
        comps.append(comp)
    return comps


def _glasso_cd_block(emp_cov, alpha, cov_init=None, tol=1e-4, enet_tol=1e-5, max_iter=100):
    """
    Fast warm-started Graphical Lasso block coordinate descent using compiled Cython
    `enet_coordinate_descent_gram` on an irreducible connected component of size p >= 3.
    """
    p = emp_cov.shape[0]
    eps = np.finfo(np.float64).eps

    if cov_init is None:
        covariance_ = emp_cov * 0.95
        covariance_.flat[:: p + 1] = emp_cov.flat[:: p + 1]
    else:
        covariance_ = cov_init.copy()
        covariance_.flat[:: p + 1] = emp_cov.flat[:: p + 1]

    precision_ = linalg.pinvh(covariance_)
    indices = np.arange(p)
    sub_covariance = np.copy(covariance_[1:, 1:], order="C")
    cd_max_iter = max(20, max_iter)

    for _ in range(max_iter):
        for idx in range(p):
            if idx > 0:
                di = idx - 1
                sub_covariance[di] = covariance_[di][indices != idx]
                sub_covariance[:, di] = covariance_[:, di][indices != idx]
            else:
                sub_covariance[:] = covariance_[1:, 1:]

            row = np.ascontiguousarray(emp_cov[idx, indices != idx])
            coefs_init = -(precision_[indices != idx, idx] / (precision_[idx, idx] + 1000.0 * eps))
            with np.errstate(over="raise", invalid="ignore"):
                coefs = _gram_lasso_cd(
                    Q=sub_covariance,
                    q=row,
                    alpha=float(alpha),
                    w_init=coefs_init,
                    tol=enet_tol,
                    max_iter=cd_max_iter,
                )

            denom = covariance_[idx, idx] - float(np.dot(covariance_[indices != idx, idx], coefs))
            if denom <= eps:
                raise FloatingPointError("Non-SPD intermediate block in Graphical Lasso.")
            p_ii = 1.0 / denom
            precision_[idx, idx] = p_ii
            off_p = -p_ii * coefs
            precision_[indices != idx, idx] = off_p
            precision_[idx, indices != idx] = off_p
            cov_col = sub_covariance @ coefs
            covariance_[idx, indices != idx] = cov_col
            covariance_[indices != idx, idx] = cov_col

        if not np.isfinite(precision_.sum()):
            raise FloatingPointError("Non-finite precision matrix in Graphical Lasso.")

        off_l1 = np.abs(precision_).sum() - np.abs(np.diag(precision_)).sum()
        d_gap = float(np.sum(emp_cov * precision_) - p + alpha * off_l1)
        if abs(d_gap) < tol:
            break

    return covariance_, precision_


def _solve_general_glasso(S, alpha, warm_cov=None, tol=1e-4, max_iter=100):
    """
    Exact & fast Graphical Lasso solver for arbitrary dimension p >= 1 using
    Witten-Friedman-Simon (2011) connected-components decomposition:
    - p == 1 or isolated 1x1 components: closed-form O(1)
    - 2x2 components (including full p == 2): exact KKT soft-thresholding closed-form O(1)
    - Irreducible components of size c >= 3: warm-started Cython block coordinate descent
    """
    p = S.shape[0]
    diag_S = np.diag(S)

    if p == 1:
        cov = S.copy()
        prec = np.array([[1.0 / max(float(S[0, 0]), 1e-12)]], dtype=np.float64)
        return cov, prec

    if p == 2:
        s00 = float(S[0, 0])
        s11 = float(S[1, 1])
        s01 = float(S[0, 1])
        abs_s01 = abs(s01)
        if abs_s01 <= alpha:
            cov = np.array([[s00, 0.0], [0.0, s11]], dtype=np.float64)
            prec = np.array([[1.0 / s00, 0.0], [0.0, 1.0 / s11]], dtype=np.float64)
        else:
            c01 = np.copysign(abs_s01 - alpha, s01)
            det = max(s00 * s11 - c01 * c01, 1e-15)
            inv_det = 1.0 / det
            cov = np.array([[s00, c01], [c01, s11]], dtype=np.float64)
            prec = np.array([[s11 * inv_det, -c01 * inv_det], [-c01 * inv_det, s00 * inv_det]], dtype=np.float64)
        return cov, prec

    # General p >= 3: screen off-diagonal entries at alpha
    adj = np.abs(S) > alpha
    np.fill_diagonal(adj, False)

    if not np.any(adj):
        cov = np.diag(diag_S)
        prec = np.diag(1.0 / np.maximum(diag_S, 1e-15))
        return cov, prec

    comps = _connected_components_adj(adj)
    if len(comps) == 1 and len(comps[0]) == p:
        return _glasso_cd_block(S, alpha=alpha, cov_init=warm_cov, tol=tol, max_iter=max_iter)

    cov = np.zeros((p, p), dtype=np.float64)
    prec = np.zeros((p, p), dtype=np.float64)

    for comp in comps:
        c_len = len(comp)
        if c_len == 1:
            i = comp[0]
            s_ii = float(S[i, i])
            cov[i, i] = s_ii
            prec[i, i] = 1.0 / max(s_ii, 1e-15)
        elif c_len == 2:
            i, j = comp[0], comp[1]
            s_ii = float(S[i, i])
            s_jj = float(S[j, j])
            s_ij = float(S[i, j])
            c_ij = np.copysign(abs(s_ij) - alpha, s_ij)
            det = max(s_ii * s_jj - c_ij * c_ij, 1e-15)
            inv_det = 1.0 / det
            cov[i, i] = s_ii
            cov[j, j] = s_jj
            cov[i, j] = cov[j, i] = c_ij
            prec[i, i] = s_jj * inv_det
            prec[j, j] = s_ii * inv_det
            prec[i, j] = prec[j, i] = -c_ij * inv_det
        else:
            idx = np.ix_(comp, comp)
            sub_S = S[idx]
            sub_warm = warm_cov[idx] if warm_cov is not None else None
            sub_cov, sub_prec = _glasso_cd_block(
                sub_S, alpha=alpha, cov_init=sub_warm, tol=tol, max_iter=max_iter
            )
            cov[idx] = sub_cov
            prec[idx] = sub_prec

    return cov, prec


def _interp_lasso_knots(knot_alphas, knot_coefs, target_alphas):
    """
    Evaluate exact piecewise-linear LARS-Lasso solution path `(knot_alphas, knot_coefs)`
    across all descending `target_alphas` in one vectorized O(d * A) step.
    """
    ka_asc = knot_alphas[::-1]
    kc_asc = knot_coefs[:, ::-1]
    m = len(ka_asc)
    if m == 1:
        out = np.repeat(kc_asc, len(target_alphas), axis=1)
        out[:, target_alphas >= knot_alphas[0]] = 0.0
        return out

    idx = np.searchsorted(ka_asc, target_alphas, side="right")
    idx = np.clip(idx, 1, m - 1)
    a_lo = ka_asc[idx - 1]
    a_hi = ka_asc[idx]
    denom = np.where(a_hi > a_lo, a_hi - a_lo, 1.0)
    t = np.clip((target_alphas - a_lo) / denom, 0.0, 1.0)
    c_lo = kc_asc[:, idx - 1]
    c_hi = kc_asc[:, idx]
    out = c_lo + (c_hi - c_lo) * t[None, :]
    out[:, target_alphas >= knot_alphas[0]] = 0.0
    return out


def _adaptive_scales(Q_norm, q_norm, gamma, eps=1e-4):
    """
    Compute normalized inverse-penalty scaling factors s_j = (|beta_ols_j| + eps)^gamma
    for Adaptive LASSO (Zou, 2006) via change of variables beta_j = s_j * beta_tilde_j.
    Normalized so max(s) == 1.0 for numerical conditioning.
    """
    d = len(q_norm)
    reg = 1e-6 * np.eye(d, dtype=np.float64)
    try:
        beta_init = np.linalg.solve(Q_norm + reg, q_norm)
    except np.linalg.LinAlgError:
        beta_init = np.linalg.pinv(Q_norm + reg) @ q_norm
    s = np.power(np.abs(beta_init) + float(eps), float(gamma))
    s_max = float(np.max(s))
    if s_max > 1e-12:
        return s / s_max
    return np.ones(d, dtype=np.float64)


def _fast_weighted_lasso_cv(
    cache: _PanelCache,
    gamma_k: np.ndarray,
    use_1se: bool,
    adaptive_gamma: float = 0.0,
    adaptive_eps: float = 1e-4,
    eps=1e-3,
    n_alphas=100,
    tol=1e-4,
    max_iter=1000,
):
    """
    Exact O(N * d^2) patient-weighted 5-fold (Adaptive) LassoCV + 1-SE refit using
    precomputed per-fold sufficient statistics, exact piecewise-linear LARS-Lasso
    Gram paths across folds, and pure-NumPy Gram coordinate descent final refit.
    When `adaptive_gamma > 0`, applies Zou (2006) Adaptive LASSO weights per fold
    without train-validation leakage.
    """
    d = cache.P_fixed - 1
    n_folds = len(cache.fold_blocks)
    if d == 0:
        w_obs = gamma_k[cache.sorted_inv_idx]
        w_sum = float(np.sum(w_obs))
        if w_sum <= 1e-15:
            return np.zeros(1, dtype=np.float64)
        return np.array([float(np.dot(w_obs, cache.y_sorted) / w_sum)], dtype=np.float64)

    if n_folds == 0:
        return None

    W_f = np.empty(n_folds, dtype=np.float64)
    sx_f = np.empty((n_folds, d), dtype=np.float64)
    sy_f = np.empty((n_folds, d), dtype=np.float64)[:, 0].copy()
    Sxx_f = np.empty((n_folds, d, d), dtype=np.float64)
    Sxy_f = np.empty((n_folds, d), dtype=np.float64)
    Syy_f = np.empty(n_folds, dtype=np.float64)
    n_rows_f = np.empty(n_folds, dtype=np.intp)

    for f, blk in enumerate(cache.fold_blocks):
        n_rows_f[f] = blk.n_rows
        w_u = gamma_k[blk.uids]
        W_f[f] = float(np.dot(w_u, blk.counts))
        sx_f[f] = w_u @ blk.sum_X
        sy_f[f] = float(np.dot(w_u, blk.sum_y))
        Sxx_f[f] = np.tensordot(w_u, blk.sum_XX, axes=(0, 0))
        Sxy_f[f] = w_u @ blk.sum_Xy
        Syy_f[f] = float(np.dot(w_u, blk.sum_yy))

    W_tot = float(np.sum(W_f))
    if W_tot <= 1e-100 or np.any(W_f <= 1e-100) or np.any((W_tot - W_f) <= 1e-100):
        return None

    sx_tot = np.sum(sx_f, axis=0)
    sy_tot = float(np.sum(sy_f))
    Sxx_tot = np.sum(Sxx_f, axis=0)
    Sxy_tot = np.sum(Sxy_f, axis=0)
    Syy_tot = float(np.sum(Syy_f))

    mx_tot = sx_tot / W_tot
    my_tot = sy_tot / W_tot
    inv_W_tot = 1.0 / W_tot
    Q_full_norm = Sxx_tot * inv_W_tot - np.outer(mx_tot, mx_tot)
    q_full_norm = Sxy_tot * inv_W_tot - mx_tot * my_tot

    use_adaptive = adaptive_gamma is not None and float(adaptive_gamma) > 0.0
    if use_adaptive:
        s_full = _adaptive_scales(Q_full_norm, q_full_norm, adaptive_gamma, eps=adaptive_eps)
        alpha_max = float(np.max(np.abs(s_full * q_full_norm)))
    else:
        s_full = None
        # Exact _alpha_grid parity with scikit-learn LassoCV
        Xyw = Sxy_tot - mx_tot * sy_tot
        alpha_max = float(np.max(np.abs(Xyw))) / W_tot

    f_res = float(np.finfo(np.float64).resolution)
    if alpha_max <= f_res:
        out = np.zeros(d + 1, dtype=np.float64)
        out[0] = my_tot
        return out

    alphas = np.geomspace(alpha_max, alpha_max * eps, num=n_alphas)
    alpha_min = float(alphas[-1])
    f_eps = float(np.finfo(np.float64).eps)

    mse_folds = np.empty((n_folds, n_alphas), dtype=np.float64)
    use_lars = d <= 24

    for f in range(n_folds):
        W_tr = W_tot - W_f[f]
        inv_W_tr = 1.0 / W_tr

        mx_tr = (sx_tot - sx_f[f]) * inv_W_tr
        my_tr = (sy_tot - sy_f[f]) * inv_W_tr

        Q_tr_norm = (Sxx_tot - Sxx_f[f]) * inv_W_tr - np.outer(mx_tr, mx_tr)
        q_tr_norm = (Sxy_tot - Sxy_f[f]) * inv_W_tr - mx_tr * my_tr

        if use_adaptive:
            s_tr = _adaptive_scales(Q_tr_norm, q_tr_norm, adaptive_gamma, eps=adaptive_eps)
            Q_solve = Q_tr_norm * np.outer(s_tr, s_tr)
            q_solve = q_tr_norm * s_tr
        else:
            s_tr = None
            Q_solve = Q_tr_norm
            q_solve = q_tr_norm

        coefs_path = None
        if use_lars:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if _lars_path_solver is not None:
                        ka, _, kc, _ = _lars_path_solver(
                            X=None,
                            y=None,
                            Xy=q_solve.copy(),
                            Gram=Q_solve.copy(),
                            n_samples=1,
                            max_iter=5 * d + 5,
                            alpha_min=alpha_min,
                            method="lasso",
                            copy_X=False,
                            eps=f_eps,
                            copy_Gram=False,
                            verbose=0,
                            return_path=True,
                            return_n_iter=True,
                            positive=False,
                        )
                    else:
                        ka, _, kc = lars_path_gram(
                            Xy=q_solve.copy(),
                            Gram=Q_solve.copy(),
                            n_samples=1,
                            max_iter=5 * d + 5,
                            alpha_min=alpha_min,
                            method="lasso",
                            eps=f_eps,
                            copy_Gram=False,
                            return_path=True,
                        )
                if len(ka) >= 1 and ka[-1] <= alpha_min * (1.0 + 1e-6) and np.all(np.isfinite(kc)):
                    coefs_path = _interp_lasso_knots(ka, kc, alphas)
            except Exception:
                coefs_path = None

        if coefs_path is None:
            # Pure-NumPy warm-started Gram coordinate-descent fallback (version-independent)
            w_cur = np.zeros(d, dtype=np.float64)
            coefs_path = np.empty((d, n_alphas), dtype=np.float64)
            for a_idx in range(n_alphas):
                w_cur = _gram_lasso_cd(
                    Q=Q_solve,
                    q=q_solve,
                    alpha=float(alphas[a_idx]),
                    w_init=w_cur,
                    tol=tol,
                    max_iter=max_iter,
                )
                coefs_path[:, a_idx] = w_cur

        if s_tr is not None:
            coefs_path = coefs_path * s_tr[:, None]

        # Vectorized weighted validation MSE across all 100 alphas simultaneously
        inv_W_te = 1.0 / W_f[f]
        mx_te = sx_f[f] * inv_W_te
        my_te = sy_f[f] * inv_W_te
        Q_te_norm = Sxx_f[f] * inv_W_te - np.outer(mx_te, mx_te)
        q_te_norm = Sxy_f[f] * inv_W_te - mx_te * my_te
        yy_te_norm = float(Syy_f[f] * inv_W_te - my_te * my_te)

        dmx = mx_te - mx_tr
        dmy = my_te - my_tr
        quad_term = np.sum(coefs_path * (Q_te_norm @ coefs_path), axis=0)
        lin_term = -2.0 * (q_te_norm @ coefs_path)
        shift_term = (dmx @ coefs_path - dmy) ** 2
        mse_folds[f] = np.maximum(yy_te_norm + lin_term + quad_term + shift_term, 0.0)

    mean_mse = np.mean(mse_folds, axis=0)
    min_idx = int(np.argmin(mean_mse))

    if not use_1se:
        target_alpha = float(alphas[min_idx])
    else:
        se_mse = float(np.std(mse_folds[:, min_idx]) / np.sqrt(n_folds))
        threshold = float(mean_mse[min_idx]) + se_mse
        idx_1se = int(np.flatnonzero(mean_mse <= threshold)[0])
        target_alpha = float(alphas[idx_1se])

    # Single final refit on full dataset Gram matrix at target_alpha (pure-NumPy, version-independent)
    if s_full is not None:
        Q_final = Q_full_norm * np.outer(s_full, s_full)
        q_final = q_full_norm * s_full
        coef_tilde = _gram_lasso_cd(
            Q=Q_final,
            q=q_final,
            alpha=target_alpha,
            w_init=None,
            tol=min(tol, 1e-6),
            max_iter=max_iter,
        )
        coef_final = coef_tilde * s_full
    else:
        coef_final = _gram_lasso_cd(
            Q=Q_full_norm,
            q=q_full_norm,
            alpha=target_alpha,
            w_init=None,
            tol=min(tol, 1e-6),
            max_iter=max_iter,
        )
    intercept = float(my_tot - np.dot(mx_tot, coef_final))
    out = np.empty(d + 1, dtype=np.float64)
    out[0] = intercept
    out[1:] = coef_final
    return out


class FindLCMM(BaseEstimator, ClusterMixin):
    """
    Functional Form Identification in Latent Class Mixed Models (FindLCMM).

    Jointly discovers the subpopulation-specific functional form (fixed effects)
    via L1 penalization and the within-class covariance structure (general p
    random effects) via Graphical Lasso.
    """

    def __init__(
        self,
        n_classes=3,
        max_iter=100,
        tol=1e-4,
        cv_stop_iter=15,
        min_class_size=0.03,
        init="kmeans++",
        adaptive_gamma=1.0,
        cv_strategy="group",
        random_state=None,
    ):
        self.n_classes = n_classes
        self.max_iter = max_iter
        self.tol = tol
        self.cv_stop_iter = cv_stop_iter
        self.min_class_size = min_class_size
        self.init = init
        self.adaptive_gamma = adaptive_gamma
        self.cv_strategy = cv_strategy
        self.random_state = random_state

        # Model Parameters
        self.pi = None
        self.beta = None
        self.Sigma = None
        self.Theta = None
        self.sigma2 = None
        self.frozen_alphas = {}

    def fit(self, X_fixed, X_random, y, patient_ids, n_init=5, _panel_cache=None):
        cache = (
            _panel_cache
            if (_panel_cache is not None and _panel_cache.cv_strategy == self.cv_strategy)
            else _build_panel_cache(
                X_fixed, X_random, y, patient_ids, cv_folds=5, cv_strategy=self.cv_strategy
            )
        )

        self.unique_patients = cache.unique_patients
        self.N_patients = cache.N_patients
        self.N_obs = cache.N_obs
        self.auto_variance_floor_ = cache.auto_variance_floor

        P_fixed = cache.P_fixed
        Q_random = cache.Q_random

        best_ll = -np.inf
        best_state = None
        seen_partitions = set()

        reg_init_eye = 1e-4 * np.eye(P_fixed, dtype=np.float64)
        total_var_y = float(np.var(cache.y_sorted))

        # Multi-start loop to prevent dead-ends from unlucky initialization seeds
        for attempt in range(n_init):
            try:
                current_seed = (self.random_state + attempt) if self.random_state is not None else None
                np.random.seed(current_seed)

                # Reset cached Graphical Lasso penalties and parameters at every restart
                self.frozen_alphas = {}
                self.beta = np.zeros((self.n_classes, P_fixed), dtype=np.float64)
                self.Sigma = np.array([np.eye(Q_random, dtype=np.float64) for _ in range(self.n_classes)])
                self.Theta = np.array([np.eye(Q_random, dtype=np.float64) for _ in range(self.n_classes)])
                self.sigma2 = np.zeros(self.n_classes, dtype=np.float64)
                self.pi = np.full(self.n_classes, 1.0 / self.n_classes, dtype=np.float64)

                # 1. Smart Initialization: K-Means++ on per-patient curves (last attempt random safeguard)
                use_kmeans = (
                    self.init == "kmeans++"
                    and self.N_patients >= self.n_classes
                    and (n_init == 1 or attempt < n_init - 1)
                )
                if use_kmeans:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        km = KMeans(
                            n_clusters=self.n_classes,
                            init="k-means++",
                            n_init=1,
                            max_iter=100,
                            random_state=current_seed,
                        )
                        initial_assignments = km.fit_predict(cache.patient_betas_scaled)
                else:
                    initial_assignments = np.random.randint(0, self.n_classes, size=self.N_patients)

                # Skip exact duplicate initial partitions (EM body is deterministic given initial partition)
                part_key = _canonicalize_partition(initial_assignments)
                if part_key in seen_partitions:
                    continue
                seen_partitions.add(part_key)

                # Initial class-wise OLS beta, residual variance, and scale-matched Sigma
                obs_assign = initial_assignments[cache.sorted_inv_idx]
                init_var_floor = min(1e-4, max(self.auto_variance_floor_, 1e-8))
                for k in range(self.n_classes):
                    mask_k = obs_assign == k
                    if not np.any(mask_k):
                        X_k = cache.X_f_sorted
                        y_k = cache.y_sorted
                    else:
                        X_k = cache.X_f_sorted[mask_k]
                        y_k = cache.y_sorted[mask_k]

                    try:
                        self.beta[k] = np.linalg.solve(X_k.T @ X_k + reg_init_eye, X_k.T @ y_k)
                    except np.linalg.LinAlgError:
                        self.beta[k] = np.linalg.pinv(X_k.T @ X_k + reg_init_eye) @ (X_k.T @ y_k)

                    res_k = y_k - X_k @ self.beta[k]
                    res_var_k = float(np.mean(res_k * res_k))
                    scale_k = max(res_var_k if res_var_k > 1e-6 else total_var_y, init_var_floor)
                    self.sigma2[k] = max(0.5 * scale_k, init_var_floor)
                    if Q_random > 0:
                        re_scale_k = max(0.5 * scale_k / Q_random, init_var_floor)
                        self.Sigma[k] = re_scale_k * np.eye(Q_random, dtype=np.float64)
                        self.Theta[k] = (1.0 / re_scale_k) * np.eye(Q_random, dtype=np.float64)

                log_likelihoods = []

                # 2. Vectorized EM Loop: warm-up (alpha_min) -> guaranteed pruning phase (1-SE + Adaptive LASSO)
                in_pruning_phase = False
                pruning_iters = 0
                gamma, _ = self._e_step_and_ll_cached(cache)
                for iteration in range(self.max_iter):
                    if iteration >= 10:
                        in_pruning_phase = True

                    self._m_step_cached(
                        cache, X_fixed, y, gamma, iteration, use_pruning=in_pruning_phase
                    )
                    gamma, ll = self._e_step_and_ll_cached(cache)
                    log_likelihoods.append(ll)

                    if in_pruning_phase:
                        pruning_iters += 1

                    if iteration > 0 and abs(ll - log_likelihoods[-2]) < self.tol:
                        if not in_pruning_phase:
                            # Warm-up converged early (e.g., via K-Means++); enter pruning phase now
                            in_pruning_phase = True
                            continue
                        if pruning_iters >= 2:
                            break

                # 3. Store the best successful run
                if log_likelihoods and log_likelihoods[-1] > best_ll:
                    best_ll = log_likelihoods[-1]
                    best_state = {
                        "pi": self.pi.copy(),
                        "beta": self.beta.copy(),
                        "Sigma": self.Sigma.copy(),
                        "Theta": self.Theta.copy(),
                        "sigma2": self.sigma2.copy(),
                        "ll": best_ll,
                        "history": log_likelihoods,
                    }

            except ValueError:
                # Silently catch splinter class triggers and retry
                continue

        # 4. Final Verification
        if best_state is None:
            raise ValueError(
                f"All {n_init} initializations failed. Model K={self.n_classes} inherently over-extracts."
            )

        self.pi = best_state["pi"]
        self.beta = best_state["beta"]
        self.Sigma = best_state["Sigma"]
        self.Theta = best_state["Theta"]
        self.sigma2 = best_state["sigma2"]
        self.final_log_likelihood_ = best_state["ll"]
        self.log_likelihood_history_ = best_state["history"]

        return self

    def _compute_log_densities_cached(self, cache: _PanelCache):
        """
        Vectorized multivariate normal log-density matrix of shape (N_patients, n_classes)
        using the Woodbury identity & Matrix Determinant Lemma for general p random effects.
        """
        N = cache.N_patients
        K = self.n_classes
        Q = cache.Q_random
        counts = cache.counts

        # All class residuals at once: (N_obs, K)
        res_all = cache.y_sorted[:, None] - cache.X_f_sorted @ self.beta.T

        if cache.is_balanced:
            T = cache.T_balanced
            res_3d = res_all.reshape(N, T, K)
            norm2_res = np.sum(res_3d * res_3d, axis=1)  # (N, K)
            if Q > 0:
                if cache.is_shared_Xr:
                    X_r0 = cache.X_r_sorted[:T]  # (T, Q)
                    # w_all[i, q, k] = sum_t X_r0[t, q] * res_3d[i, t, k]
                    w_all = np.einsum("tq,ntk->nqk", X_r0, res_3d)
                else:
                    X_r_3d = cache.X_r_sorted.reshape(N, T, Q)
                    w_all = np.einsum("ntq,ntk->nqk", X_r_3d, res_3d)
        else:
            norm2_res = np.add.reduceat(res_all * res_all, cache.row_starts, axis=0)  # (N, K)
            if Q > 0:
                # Flatten (Q, K) -> Q*K for a single contiguous reduceat call
                Xr_res = (cache.X_r_sorted[:, :, None] * res_all[:, None, :]).reshape(cache.N_obs, Q * K)
                w_all = np.add.reduceat(Xr_res, cache.row_starts, axis=0).reshape(N, Q, K)

        log_pdf = np.empty((N, K), dtype=np.float64)
        const_term = counts * _LOG_2PI
        I_Q = np.eye(Q, dtype=np.float64) if Q > 0 else None

        for k in range(K):
            s2 = max(float(self.sigma2[k]), 1e-15)
            log_s2 = np.log(s2)

            if Q == 0:
                log_det = counts * log_s2
                quad = norm2_res[:, k] / s2
                log_pdf[:, k] = -0.5 * (const_term + log_det + quad)
                continue

            L_k = _psd_factor(self.Sigma[k])  # (Q, Q)
            # z_k = w_ik^T @ L_k -> shape (N, Q)
            z_k = w_all[:, :, k] @ L_k

            if cache.is_shared_Xr:
                C_k = s2 * I_Q + L_k.T @ cache.G_shared @ L_k  # (Q, Q)
                chol_C = np.linalg.cholesky(C_k)
                # Solve chol_C @ V^T = z_k^T -> V has shape (N, Q)
                v_k = linalg.solve_triangular(chol_C, z_k.T, lower=True, check_finite=False).T
                log_det_C = 2.0 * float(np.sum(np.log(np.diag(chol_C))))
                log_det = (counts - Q) * log_s2 + log_det_C
            else:
                # Batched (N, Q, Q) Woodbury system for irregular / random-covariate panels
                C_k = (L_k.T @ cache.G_patients) @ L_k + s2 * I_Q[None, :, :]
                chol_C = np.linalg.cholesky(C_k)
                v_k = np.linalg.solve(chol_C, z_k[:, :, None])[:, :, 0]
                diag_chol = np.diagonal(chol_C, axis1=-2, axis2=-1)
                log_det_C = 2.0 * np.sum(np.log(diag_chol), axis=-1)
                log_det = (counts - Q) * log_s2 + log_det_C

            v_norm2 = np.sum(v_k * v_k, axis=1)
            quad = np.maximum(norm2_res[:, k] - v_norm2, 0.0) / s2
            log_pdf[:, k] = -0.5 * (const_term + log_det + quad)

        return log_pdf

    def _e_step_and_ll_cached(self, cache: _PanelCache):
        """
        Single-pass log-domain E-step returning both posterior responsibilities `gamma`
        and exact observed marginal log-likelihood `ll`.
        """
        log_pdf = self._compute_log_densities_cached(cache)
        log_pi = np.log(np.maximum(self.pi, 1e-300))
        log_joint = log_pdf + log_pi[None, :]

        log_marg = sc.logsumexp(log_joint, axis=1)
        gamma = np.exp(log_joint - log_marg[:, None])
        # Exact log-domain equivalent of legacy `np.log(patient_marg_lik + 1e-10)`
        ll = float(np.sum(np.logaddexp(log_marg, np.log(1e-10))))
        return gamma, ll

    def _e_step(self, X_fixed, X_random, y, patient_ids=None):
        if patient_ids is None and hasattr(self, "patient_indices"):
            # Backward compatibility if called directly after manual patient_indices setup
            pids = np.empty(len(y), dtype=self.unique_patients.dtype)
            for pid, idx in self.patient_indices.items():
                pids[idx] = pid
            cache = _build_panel_cache(X_fixed, X_random, y, pids)
        else:
            raise ValueError("Use `predict_proba(X_fixed, X_random, y, patient_ids)` for external calls.")
        gamma, _ = self._e_step_and_ll_cached(cache)
        return gamma

    def _m_step_cached(self, cache: _PanelCache, X_fixed, y, gamma, current_iter, use_pruning=None):
        N_k = gamma.sum(axis=0)
        self.pi = N_k / self.N_patients

        # THE GATEKEEPER: Check for splinter classes immediately
        if np.min(self.pi) < self.min_class_size:
            raise ValueError(f"Splinter class detected (Size: {np.min(self.pi):.1%}). EM loop collapsed.")

        Q = cache.Q_random
        I_Q = np.eye(Q, dtype=np.float64) if Q > 0 else None
        use_1se = (current_iter >= 10) if use_pruning is None else bool(use_pruning)
        eff_adaptive_gamma = float(self.adaptive_gamma) if (use_1se and self.adaptive_gamma) else 0.0

        for k in range(self.n_classes):
            gamma_k = gamma[:, k]

            # 1. FIXED EFFECTS PENALIZATION (Fast Gram-based 5-fold Adaptive LassoCV + 1-SE)
            beta_k = _fast_weighted_lasso_cv(
                cache,
                gamma_k,
                use_1se=use_1se,
                adaptive_gamma=eff_adaptive_gamma,
            )
            if beta_k is None:
                # Fallback for ultra-degenerate fold weights
                obs_weights_orig = gamma_k[cache.inv_idx]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    X_features = X_fixed[:, 1:]
                    lasso_cv = LassoCV(cv=5, fit_intercept=True)
                    lasso_cv.fit(X_features, y, sample_weight=obs_weights_orig)
                    if not use_1se:
                        beta_k = np.concatenate(([lasso_cv.intercept_], lasso_cv.coef_))
                    else:
                        mse_path = lasso_cv.mse_path_
                        mean_mse = np.mean(mse_path, axis=1)
                        se_mse = np.std(mse_path, axis=1) / np.sqrt(lasso_cv.cv)
                        min_idx = int(np.argmin(mean_mse))
                        threshold = mean_mse[min_idx] + se_mse[min_idx]
                        idx_1se = int(np.where(mean_mse <= threshold)[0][0])
                        alpha_1se = lasso_cv.alphas_[idx_1se]
                        strict_lasso = Lasso(alpha=alpha_1se, fit_intercept=True)
                        strict_lasso.fit(X_features, y, sample_weight=obs_weights_orig)
                        beta_k = np.concatenate(([strict_lasso.intercept_], strict_lasso.coef_))

            self.beta[k] = beta_k

            # Residuals in sorted contiguous patient order
            residuals_sorted = cache.y_sorted - cache.X_f_sorted @ beta_k
            obs_weights_sorted = gamma_k[cache.sorted_inv_idx]

            # 2. VECTORIZED EMPIRICAL RANDOM EFFECTS (Exact Laird-Ware LMM EM: BLUP + Posterior Covariance)
            var_floor = min(1e-4, max(self.auto_variance_floor_, 1e-8))
            w_obs_sum = float(np.sum(obs_weights_sorted))

            if Q > 0:
                s2 = max(float(self.sigma2[k]), 1e-15)
                L_k = _psd_factor(self.Sigma[k])

                if cache.is_balanced:
                    T = cache.T_balanced
                    res_2d = residuals_sorted.reshape(cache.N_patients, T)
                    if cache.is_shared_Xr:
                        X_r0 = cache.X_r_sorted[:T]
                        w_k = res_2d @ X_r0  # (N, Q)
                    else:
                        X_r_3d = cache.X_r_sorted.reshape(cache.N_patients, T, Q)
                        w_k = np.einsum("ntq,nt->nq", X_r_3d, res_2d)
                else:
                    w_k = np.add.reduceat(
                        cache.X_r_sorted * residuals_sorted[:, None], cache.row_starts, axis=0
                    )

                z_k = w_k @ L_k  # (N, Q)
                w_sum_k = float(N_k[k]) + 1e-10

                if cache.is_shared_Xr:
                    C_k = s2 * I_Q + L_k.T @ cache.G_shared @ L_k
                    chol_C = np.linalg.cholesky(C_k)
                    C_inv = linalg.cho_solve((chol_C, True), I_Q, check_finite=False)
                    h_k = z_k @ C_inv.T
                    u_empirical = h_k @ L_k.T  # (N, Q)

                    S_post = s2 * (L_k @ C_inv @ L_k.T)
                    cond_res_2d = res_2d - u_empirical @ X_r0.T
                    tr_GW = max(s2 * (Q - s2 * float(np.trace(C_inv))), 0.0)
                    rss_i = np.sum(cond_res_2d * cond_res_2d, axis=1) + tr_GW
                else:
                    C_k = (L_k.T @ cache.G_patients) @ L_k + s2 * I_Q[None, :, :]
                    C_inv = np.linalg.inv(C_k)
                    h_k = np.einsum("nqp,np->nq", C_inv, z_k)
                    u_empirical = h_k @ L_k.T  # (N, Q)

                    W_post = s2 * ((L_k @ C_inv) @ L_k.T)
                    S_post = np.tensordot(gamma_k, W_post, axes=(0, 0)) / w_sum_k
                    tr_GW = np.maximum(s2 * (Q - s2 * np.trace(C_inv, axis1=1, axis2=2)), 0.0)
                    if cache.is_balanced:
                        cond_res_2d = res_2d - np.einsum("ntq,nq->nt", X_r_3d, u_empirical)
                        rss_res_i = np.sum(cond_res_2d * cond_res_2d, axis=1)
                    else:
                        u_obs = u_empirical[cache.sorted_inv_idx]
                        cond_res = residuals_sorted - np.sum(cache.X_r_sorted * u_obs, axis=1)
                        rss_res_i = np.add.reduceat(cond_res * cond_res, cache.row_starts, axis=0)
                    rss_i = rss_res_i + tr_GW

                u_mean = (gamma_k @ u_empirical) / w_sum_k
                u_centered = u_empirical - u_mean[None, :]
                S_emp = ((u_centered * gamma_k[:, None]).T @ u_centered) / w_sum_k
                S_k = S_emp + S_post + var_floor * I_Q

                # 3. GENERAL-p RANDOM EFFECTS PENALIZATION (Graphical Lasso + Foygel-Drton EBIC)
                if Q == 1:
                    self.Sigma[k] = S_k
                    self.Theta[k] = np.array([[1.0 / max(float(S_k[0, 0]), 1e-15)]], dtype=np.float64)
                else:
                    alpha_k, cov_k, prec_k = self._select_or_solve_glasso(
                        S_k, float(N_k[k]), k, current_iter
                    )
                    self.Sigma[k] = cov_k
                    self.Theta[k] = prec_k

                # 4. Exact conditional residual variance update
                if w_obs_sum > 1e-15:
                    s2_new = float(np.dot(gamma_k, rss_i) / w_obs_sum)
                else:
                    s2_new = float(np.mean(residuals_sorted * residuals_sorted))
                self.sigma2[k] = max(s2_new, var_floor)
            else:
                if w_obs_sum > 1e-15:
                    s2_new = float(np.dot(obs_weights_sorted, residuals_sorted * residuals_sorted) / w_obs_sum)
                else:
                    s2_new = float(np.mean(residuals_sorted * residuals_sorted))
                self.sigma2[k] = max(s2_new, var_floor)

    def _select_or_solve_glasso(self, S_k, effective_N, class_idx, current_iter):
        """
        General-p Graphical Lasso penalty selection & estimation using Foygel & Drton (2010)
        EBIC (gamma=0.5) over a scale-adaptive alpha grid:
            EBIC(Theta) = N_k * (tr(S_k Theta) - log|Theta|) + |E| * (log(N_k) + 4 * 0.5 * log(p))
        - During `current_iter < cv_stop_iter`: sweeps decreasing alpha grid with warm starts
          and connected-component screening, returning `(best_alpha, best_cov, best_prec)` directly.
        - Thereafter: solves once at the frozen `alpha_k`.
        """
        p = S_k.shape[0]
        eff_N = max(float(effective_N), 2.0)
        log_eff_N = float(np.log(eff_N))
        edge_penalty = log_eff_N + 2.0 * float(np.log(max(p, 2)))

        if current_iter < self.cv_stop_iter:
            diag_S = np.diag(S_k)
            off_S = S_k - np.diag(diag_S)
            off_max = float(np.max(np.abs(off_S)))

            if off_max <= 1e-12:
                self.frozen_alphas[class_idx] = 1.0
                return 1.0, np.diag(diag_S), np.diag(1.0 / np.maximum(diag_S, 1e-15))

            # Scale-adaptive log-spaced grid from full-diagonal (off_max*1.05) down to 1% of off_max
            alphas = np.geomspace(off_max * 1.05, off_max * 1e-2, 12)

            # Fast fully-vectorized exact KKT evaluation for p == 2 across all grid alphas
            if p == 2:
                s00 = float(S_k[0, 0])
                s11 = float(S_k[1, 1])
                s01 = float(S_k[0, 1])
                abs_s01 = abs(s01)

                c01 = np.sign(s01) * np.maximum(abs_s01 - alphas, 0.0)
                dets = np.maximum(s00 * s11 - c01 * c01, 1e-15)
                log_dets = -np.log(dets)
                traces = (2.0 * s00 * s11 - 2.0 * s01 * c01) / dets
                n_offdiag = np.where(np.abs(c01) > 1e-8, 1.0, 0.0)
                ebics = eff_N * (traces - log_dets) + n_offdiag * edge_penalty

                best_idx = int(np.argmin(ebics))
                best_alpha = float(alphas[best_idx])
                best_cov, best_prec = _solve_general_glasso(S_k, best_alpha)
                self.frozen_alphas[class_idx] = best_alpha
                return best_alpha, best_cov, best_prec

            # General p >= 3: sweep descending (warm-started from sparser solutions)
            tri_i, tri_j = np.triu_indices(p, k=1)
            best_ebic = np.inf
            best_alpha = float(alphas[0])
            best_cov = None
            best_prec = None
            warm_cov = None

            for alpha in alphas:
                try:
                    cov, prec = _solve_general_glasso(S_k, float(alpha), warm_cov=warm_cov)
                    warm_cov = cov
                    sign, log_det = np.linalg.slogdet(prec)
                    if sign <= 0 or not np.isfinite(log_det):
                        continue
                    trace_S_Theta = float(np.sum(S_k * prec))
                    n_offdiag = int(np.sum(np.abs(prec[tri_i, tri_j]) > 1e-4))
                    ebic = eff_N * (trace_S_Theta - float(log_det)) + n_offdiag * edge_penalty
                    if ebic < best_ebic:
                        best_ebic = ebic
                        best_alpha = float(alpha)
                        best_cov = cov
                        best_prec = prec
                except Exception:
                    continue

            self.frozen_alphas[class_idx] = best_alpha
            if best_cov is not None:
                return best_alpha, best_cov, best_prec

            return best_alpha, S_k.copy(), np.linalg.pinv(S_k)

        # Frozen alpha regime (current_iter >= cv_stop_iter)
        alpha_k = float(self.frozen_alphas.get(class_idx, 0.01))
        try:
            cov_k, prec_k = _solve_general_glasso(S_k, alpha_k)
            return alpha_k, cov_k, prec_k
        except Exception:
            try:
                cov_k, prec_k = graphical_lasso(emp_cov=S_k, alpha=alpha_k, max_iter=100)
                return alpha_k, cov_k, prec_k
            except Exception:
                return alpha_k, S_k.copy(), np.linalg.pinv(S_k)

    def _get_glasso_penalty(self, S_k, effective_N, class_idx, current_iter):
        alpha_k, _, _ = self._select_or_solve_glasso(S_k, effective_N, class_idx, current_iter)
        return alpha_k

    def _compute_log_likelihood(self, X_fixed, X_random, y, patient_ids=None):
        """Calculates the observed marginal log-likelihood."""
        if patient_ids is None:
            raise ValueError("Provide `patient_ids` or call `score(X_fixed, X_random, y, patient_ids)`.")
        cache = _build_panel_cache(X_fixed, X_random, y, patient_ids)
        _, ll = self._e_step_and_ll_cached(cache)
        return ll

    def predict_proba(self, X_fixed, X_random, y, patient_ids):
        """
        Calculates the posterior probabilities of latent class membership for each individual
        (ordered by `np.unique(patient_ids)`).
        """
        cache = _build_panel_cache(X_fixed, X_random, y, patient_ids)
        gamma, _ = self._e_step_and_ll_cached(cache)
        return gamma

    def predict(self, X_fixed, X_random, y, patient_ids):
        """
        Assigns each patient to the latent class with the highest posterior probability.
        Returns a 1D array of class labels for each unique patient.
        """
        probabilities = self.predict_proba(X_fixed, X_random, y, patient_ids)
        return np.argmax(probabilities, axis=1)

    def score(self, X_fixed=None, X_random=None, y=None, patient_ids=None):
        """
        Computes the observed marginal log-likelihood of the given longitudinal data.
        """
        if X_fixed is None and X_random is None and y is None and patient_ids is None:
            if not hasattr(self, "final_log_likelihood_"):
                raise ValueError("Model is not fitted yet, or training log-likelihood was not saved.")
            return self.final_log_likelihood_

        cache = _build_panel_cache(X_fixed, X_random, y, patient_ids)
        _, ll = self._e_step_and_ll_cached(cache)
        return ll

    def _calculate_degrees_of_freedom(self):
        df = 0.0
        # Tax 1: The mixing proportions (K - 1 parameters)
        df += self.n_classes - 1
        # Tax 2: The residual variances (K parameters)
        df += self.n_classes

        Q = self.Sigma.shape[1] if self.Sigma is not None and self.Sigma.ndim == 3 else 0
        for k in range(self.n_classes):
            # Tax 3: Surviving Fixed Effects
            df += float(np.sum(np.abs(self.beta[k]) > 1e-4))
            # Tax 4: Surviving Random Effects
            if Q > 0:
                prec = np.linalg.pinv(self.Sigma[k])
                n_edges = float(np.sum(np.abs(prec) > 1e-4)) / 2.0
                df += n_edges

        return df

    def aic(self):
        """Calculates the Akaike Information Criterion."""
        if not hasattr(self, "final_log_likelihood_"):
            raise ValueError("Model must be fitted before calculating AIC.")

        df = self._calculate_degrees_of_freedom()
        return -2.0 * self.final_log_likelihood_ + 2.0 * df

    def bic(self):
        """Calculates the Bayesian Information Criterion."""
        if not hasattr(self, "final_log_likelihood_"):
            raise ValueError("Model must be fitted before calculating BIC.")

        df = self._calculate_degrees_of_freedom()
        return -2.0 * self.final_log_likelihood_ + df * np.log(self.N_patients)

    def ebic(self, gamma=0.5):
        """Calculates the Extended Bayesian Information Criterion."""
        if not hasattr(self, "final_log_likelihood_"):
            raise ValueError("Model must be fitted before calculating EBIC.")

        df = self._calculate_degrees_of_freedom()

        P_fixed_max = self.beta.shape[1] * self.n_classes
        Q_random = self.Sigma.shape[1] if self.Sigma is not None and self.Sigma.ndim == 3 else 0
        P_random_max = ((Q_random * (Q_random + 1)) / 2.0) * self.n_classes
        P_total_max = P_fixed_max + P_random_max + self.n_classes + (self.n_classes - 1)

        log_comb = (
            sc.gammaln(P_total_max + 1.0)
            - sc.gammaln(df + 1.0)
            - sc.gammaln(max(P_total_max - df, 0.0) + 1.0)
        )
        combinatorial_penalty = 2.0 * gamma * log_comb

        return -2.0 * self.final_log_likelihood_ + df * np.log(self.N_patients) + combinatorial_penalty

    def get_coefficients(self):
        """
        Returns a dictionary of the fitted, sparse parameters for all latent classes.
        """
        if self.beta is None:
            raise ValueError("Model is not fitted.")

        return {
            "class_proportions": self.pi,
            "fixed_effects_beta": self.beta,
            "random_effects_covariance": self.Sigma,
            "random_effects_precision": self.Theta,
            "residual_variance": self.sigma2,
        }

    def assign_to_dataframe(self, df, id_column, X_fixed, X_random, y):
        """
        Takes a pandas DataFrame, evaluates the model, and appends the hard
        class prediction and probabilities as new columns.
        """
        df_out = df.copy()
        patient_ids = df_out[id_column].to_numpy()

        cache = _build_panel_cache(X_fixed, X_random, y, patient_ids)
        probs, _ = self._e_step_and_ll_cached(cache)
        hard_classes = np.argmax(probs, axis=1)

        df_out["predicted_class"] = hard_classes[cache.inv_idx]
        for k in range(self.n_classes):
            df_out[f"prob_class_{k}"] = probs[cache.inv_idx, k]

        return df_out

    def print_model_summary(self, fixed_names=None, random_names=None):
        """
        Prints the complete structural equation of the model, explicitly separating
        the fixed population effects from the random patient-level variances.
        """
        if self.beta is None:
            print("Model has not been fitted yet.")
            return

        Q_random = self.Sigma[0].shape[0] if self.Sigma is not None and len(self.Sigma) > 0 else 0
        if random_names is None:
            if Q_random == 1:
                random_names = ["Intercept Variance"]
            elif Q_random == 3:
                random_names = ["Intercept", "Linear Time", "Covariate"]
            else:
                random_names = [f"RE_{i}" for i in range(Q_random)]

        for k in range(self.n_classes):
            print("\n==================================================")
            print(f"               LATENT CLASS {k} ({(self.pi[k] * 100):.1f}%)")
            print("==================================================")

            beta_k = self.beta[k]
            intercept = beta_k[0] if len(beta_k) > 0 else 0.0
            linear = beta_k[1] if len(beta_k) > 1 else 0.0
            quad = beta_k[2] if len(beta_k) > 2 else 0.0
            cubic = beta_k[3] if len(beta_k) > 3 else 0.0

            covariates_str = ""
            if len(beta_k) > 4:
                for i, coef in enumerate(beta_k[4:]):
                    name = fixed_names[i] if fixed_names and i < len(fixed_names) else f"Covariate_{i + 1}"
                    covariates_str += f" + {coef:.2f}*{name}"

            print("[FIXED EFFECTS] - Population Mean Trajectory")
            print(f"y = {intercept:.2f} + {linear:.2f}t + {quad:.2f}t^2 + {cubic:.2f}t^3{covariates_str}")

            if Q_random > 0:
                print("\n[RANDOM EFFECTS] - Patient-Level Variance Matrix (Sigma)")
                sigma_k = self.Sigma[k]
                header = "          " + "".join([f"{name:>15}" for name in random_names])
                print(header)

                for i in range(sigma_k.shape[0]):
                    row_str = f"{random_names[i]:<10}"
                    for j in range(sigma_k.shape[1]):
                        val = sigma_k[i, j]
                        if abs(val) < 1e-4:
                            val = 0.0
                        row_str += f"{val:>15.2f}"
                    print(row_str)

            print(f"\n[RESIDUAL] Unexplained Error Variance: {self.sigma2[k]:.2f}")
