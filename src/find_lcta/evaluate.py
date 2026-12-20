import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .model import FindLCMM, _build_panel_cache


def select_optimal_k(
    X_fixed,
    X_random,
    y,
    patient_ids,
    k_range=range(2, 6),
    gammas=[0.0, 0.5, 1.0],
    criterion="ebic50",
    min_class_size=0.03,
    verbose=True,
    **model_kwargs,
):
    """
    Evaluates latent classes across a range of K.
    Selects the ultimate best model based on the pre-specified criterion.
    Shares precomputed panel sufficient statistics across all candidate K fits.
    """
    results = []
    all_fitted_models = {}

    criterion_map = {
        "aic": "AIC",
        "bic": "EBIC_gamma_0.0",
        "ebic0": "EBIC_gamma_0.0",
        "ebic50": "EBIC_gamma_0.5",
        "ebic100": "EBIC_gamma_1.0",
    }

    criterion_key = criterion.lower()
    if criterion_key not in criterion_map:
        raise ValueError(f"Criterion must be one of: {list(criterion_map.keys())}")

    target_col = criterion_map[criterion_key]
    n_init = model_kwargs.pop("n_init", 5)
    cv_strategy = model_kwargs.get("cv_strategy", "group")

    # Precompute patient grouping, Gram matrices, and 5-fold CV blocks once across all K
    panel_cache = _build_panel_cache(
        X_fixed, X_random, y, patient_ids, cv_folds=5, cv_strategy=cv_strategy
    )

    for k in k_range:
        if verbose:
            print(f"\n--- Evaluating K = {k} ---")

        model = FindLCMM(n_classes=k, min_class_size=min_class_size, **model_kwargs)

        try:
            model.fit(
                X_fixed,
                X_random,
                y,
                patient_ids,
                n_init=n_init,
                _panel_cache=panel_cache,
            )

            min_class_proportion = float(np.min(model.pi))
            if min_class_proportion < min_class_size:
                if verbose:
                    print(
                        f"    [Rejected] K={k} extracted a splinter class (Size: {min_class_proportion:.1%})"
                    )
                continue

            all_fitted_models[k] = model
            df = model._calculate_degrees_of_freedom()
            ll = model.final_log_likelihood_

            metrics = {
                "K": k,
                "Log_Likelihood": ll,
                "Effective_DF": df,
                "Min_Class_Size": min_class_proportion,
                "AIC": 2.0 * df - 2.0 * ll,
            }

            for gamma in gammas:
                metrics[f"EBIC_gamma_{gamma}"] = model.ebic(gamma=gamma)

            results.append(metrics)
            if verbose:
                print(f"    Success: LL={ll:.2f}, DF={df}")

        except Exception as e:
            if verbose:
                print(f"    [Failed] K={k} encountered an error: {e}")

    df_results = pd.DataFrame(results)

    if df_results.empty:
        raise ValueError("All K evaluations failed. No models survived.")

    best_k = df_results.loc[df_results[target_col].idxmin(), "K"]
    best_model = all_fitted_models[best_k]

    if verbose:
        print("\n=======================================================")
        print(f" WINNER SELECTED: K = {best_k} (Criterion: {criterion.upper()})")
        print("=======================================================")

    return df_results, best_model, best_k


def evaluate_clustering_accuracy(true_classes, predicted_classes):
    """
    Evaluates how accurately the model assigned individuals to their true latent classes
    using the Adjusted Rand Index (ARI).
    """
    return adjusted_rand_score(true_classes, predicted_classes)


def evaluate_parameter_recovery(
    true_beta,
    est_beta,
    true_sigma=None,
    est_sigma=None,
    est_theta=None,
    tol=1e-4,
):
    """
    Evaluates numerical accuracy, fixed-effect sparsity recovery, covariance recovery,
    and off-diagonal precision-matrix (Theta) network edge recovery.
    Uses `tol` (default 1e-4, matching `FindLCMM._calculate_degrees_of_freedom`) to
    distinguish active parameters from numerical zero dust.
    """
    metrics = {}

    metrics["beta_rmse"] = np.sqrt(np.mean((true_beta - est_beta) ** 2))

    true_zeros = np.abs(true_beta) <= tol
    true_non_zeros = ~true_zeros
    est_non_zeros = np.abs(est_beta) > tol

    if np.sum(true_non_zeros) > 0:
        metrics["beta_tpr"] = np.sum(true_non_zeros & est_non_zeros) / np.sum(true_non_zeros)

    if np.sum(true_zeros) > 0:
        metrics["beta_fpr"] = np.sum(true_zeros & est_non_zeros) / np.sum(true_zeros)

    if true_sigma is not None and est_sigma is not None:
        metrics["sigma_rmse"] = np.sqrt(np.mean((true_sigma - est_sigma) ** 2))

        true_cov_zeros = np.abs(true_sigma) <= tol
        true_cov_non_zeros = ~true_cov_zeros
        est_cov_non_zeros = np.abs(est_sigma) > tol

        if np.sum(true_cov_non_zeros) > 0:
            metrics["sigma_tpr"] = np.sum(true_cov_non_zeros & est_cov_non_zeros) / np.sum(
                true_cov_non_zeros
            )
        if np.sum(true_cov_zeros) > 0:
            metrics["sigma_fpr"] = np.sum(true_cov_zeros & est_cov_non_zeros) / np.sum(
                true_cov_zeros
            )

        # Off-diagonal precision matrix (Theta = Sigma^{-1}) network edge recovery
        true_sigma_arr = np.asarray(true_sigma, dtype=float)
        est_sigma_arr = np.asarray(est_sigma, dtype=float)
        if true_sigma_arr.ndim == 3 and true_sigma_arr.shape[1] >= 2:
            K_s, Q_s, _ = true_sigma_arr.shape
            tri_i, tri_j = np.triu_indices(Q_s, k=1)
            tp = fp = fn = tn = 0
            for k in range(K_s):
                true_th_k = np.linalg.pinv(true_sigma_arr[k])
                est_th_k = (
                    np.asarray(est_theta[k], dtype=float)
                    if est_theta is not None
                    else np.linalg.pinv(est_sigma_arr[k])
                )
                true_edges = np.abs(true_th_k[tri_i, tri_j]) > tol
                est_edges = np.abs(est_th_k[tri_i, tri_j]) > tol
                tp += int(np.sum(true_edges & est_edges))
                fp += int(np.sum((~true_edges) & est_edges))
                fn += int(np.sum(true_edges & (~est_edges)))
                tn += int(np.sum((~true_edges) & (~est_edges)))

            if (tp + fn) > 0:
                metrics["theta_edge_tpr"] = tp / (tp + fn)
            if (fp + tn) > 0:
                metrics["theta_edge_fpr"] = fp / (fp + tn)
            if (2 * tp + fp + fn) > 0:
                metrics["theta_edge_f1"] = (2.0 * tp) / (2.0 * tp + fp + fn)

    return metrics


def align_and_evaluate_parameters(model, patient_true, pred_cls, true_betas, true_sigmas=None, tol=1e-4):
    """
    Aligns estimated latent class parameters to ground-truth class order via
    Hungarian matching on the patient-level confusion matrix, then evaluates
    parameter and sparsity recovery.
    """
    true_beta_arr = np.asarray(true_betas, dtype=float)
    K = len(true_beta_arr)

    if model.n_classes != K:
        raise ValueError(
            f"Cannot align parameters: model has K={model.n_classes}, "
            f"but ground truth has K={K}."
        )

    cm = confusion_matrix(patient_true, pred_cls, labels=np.arange(K))
    true_ind, pred_ind = linear_sum_assignment(-cm)

    est_beta_aligned = np.zeros_like(model.beta, dtype=float)
    for true_k, pred_k in zip(true_ind, pred_ind):
        est_beta_aligned[true_k] = model.beta[pred_k]

    if true_sigmas is not None and getattr(model, "Sigma", None) is not None:
        true_sigma_arr = np.asarray(true_sigmas, dtype=float)
        est_sigma_aligned = np.zeros_like(model.Sigma, dtype=float)
        for true_k, pred_k in zip(true_ind, pred_ind):
            est_sigma_aligned[true_k] = model.Sigma[pred_k]

        if getattr(model, "Theta", None) is not None:
            est_theta_aligned = np.zeros_like(model.Theta, dtype=float)
            for true_k, pred_k in zip(true_ind, pred_ind):
                est_theta_aligned[true_k] = model.Theta[pred_k]
        else:
            est_theta_aligned = None
    else:
        true_sigma_arr = None
        est_sigma_aligned = None
        est_theta_aligned = None

    metrics = evaluate_parameter_recovery(
        true_beta_arr,
        est_beta_aligned,
        true_sigma_arr,
        est_sigma_aligned,
        est_theta=est_theta_aligned,
        tol=tol,
    )
    metrics["label_mapping"] = {int(p): int(t) for t, p in zip(true_ind, pred_ind)}
    return metrics


def calculate_matched_f1(y_true, y_pred, verbose=True):
    """
    Calculates the Macro F1 score for clustering results by first
    aligning predicted labels to true labels using the Hungarian algorithm.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    labels_true = np.unique(y_true_arr)
    labels_pred = np.unique(y_pred_arr)
    all_labels = np.union1d(labels_true, labels_pred)

    cm_full = confusion_matrix(y_true_arr, y_pred_arr, labels=all_labels)
    true_pos = np.searchsorted(all_labels, labels_true)
    pred_pos = np.searchsorted(all_labels, labels_pred)
    overlap = cm_full[np.ix_(true_pos, pred_pos)]

    n_classes = max(len(labels_true), len(labels_pred))
    cost_matrix = np.zeros((n_classes, n_classes), dtype=np.float64)
    cost_matrix[: len(labels_true), : len(labels_pred)] = -overlap

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    label_mapping = {
        labels_pred[c]: labels_true[r]
        for r, c in zip(row_ind, col_ind)
        if c < len(labels_pred) and r < len(labels_true)
    }

    y_pred_aligned = np.array([label_mapping.get(val, -1) for val in y_pred_arr])
    f1 = f1_score(y_true_arr, y_pred_aligned, average="macro")
    if verbose:
        print(classification_report(y_true_arr, y_pred_aligned))

    return f1, label_mapping
