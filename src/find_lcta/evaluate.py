import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report,adjusted_rand_score, confusion_matrix
from scipy.optimize import linear_sum_assignment


# src/find_lcta/evaluate.py
from .model import FindLCMM

def select_optimal_k(X_fixed, X_random, y, patient_ids, k_range=range(2, 6), gammas=[0.0, 0.5, 1.0], criterion='ebic50', min_class_size=0.03, **model_kwargs):
    """
    Evaluates latent classes across a range of K.
    Selects the ultimate best model based on the pre-specified criterion.
    """
    results = []
    all_fitted_models = {} 
    
    # 1. Map user-friendly arguments to exact DataFrame columns
    criterion_map = {
        'aic': 'AIC',
        'bic': 'EBIC_gamma_0.0',     # EBIC with gamma=0 is exactly standard BIC
        'ebic0': 'EBIC_gamma_0.0',
        'ebic50': 'EBIC_gamma_0.5',
        'ebic100': 'EBIC_gamma_1.0'
    }
    
    criterion_key = criterion.lower()
    if criterion_key not in criterion_map:
        raise ValueError(f"Criterion must be one of: {list(criterion_map.keys())}")
        
    target_col = criterion_map[criterion_key]

    for k in k_range:
        print(f"\n--- Evaluating K = {k} ---")
        
        model = FindLCMM(n_classes=k, min_class_size=min_class_size, **model_kwargs)
        
        try:
            model.fit(X_fixed, X_random, y, patient_ids)
            
            # Final safeguard for splinters that survived the loop
            min_class_proportion = np.min(model.pi)
            if min_class_proportion < min_class_size:
                print(f"    [Rejected] K={k} extracted a splinter class (Size: {min_class_proportion:.1%})")
                continue
                
            all_fitted_models[k] = model
            df = model._calculate_degrees_of_freedom()
            ll = model.final_log_likelihood_
            
            # 2. Store base metrics including standard AIC
            metrics = {
                'K': k,
                'Log_Likelihood': ll,
                'Effective_DF': df,
                'Min_Class_Size': min_class_proportion,
                'AIC': 2 * df - 2 * ll  # Standard AIC formula
            }
            
            # 3. Calculate EBIC for every gamma in our grid
            for gamma in gammas:
                metrics[f'EBIC_gamma_{gamma}'] = model.ebic(gamma=gamma)
                
            results.append(metrics)
            print(f"    Success: LL={ll:.2f}, DF={df}")
            
        except Exception as e:
            # Catches the ValueError thrown by the n_init loop if all attempts fail
            print(f"    [Failed] K={k} encountered an error: {e}")

    # Convert results to a clean DataFrame
    df_results = pd.DataFrame(results)
    
    if df_results.empty:
        raise ValueError("All K evaluations failed. No models survived.")
        
    # 4. Select the ultimate winner based on the chosen criterion
    best_k = df_results.loc[df_results[target_col].idxmin(), 'K']
    best_model = all_fitted_models[best_k]
    
    print(f"\n=======================================================")
    print(f" WINNER SELECTED: K = {best_k} (Criterion: {criterion.upper()})")
    print(f"=======================================================")
            
    return df_results, best_model, best_k

# --- How to run it ---
# df_metrics, fitted_models, optimal_k_dict = select_optimal_k(X_f, X_r, y, p_ids, k_range=[2,3,4,5])
# print(df_metrics)
# print("Optimal K chosen by each Gamma:", optimal_k_dict)

def evaluate_clustering_accuracy(true_classes, predicted_classes):
    """
    Evaluates how accurately the model assigned individuals to their true latent classes.
    
    Uses the Adjusted Rand Index (ARI) to account for label permutation 
    (e.g., the model calling Class 1 "Class 3", which is mathematically equivalent).
    
    Parameters:
    -----------
    true_classes : array-like
        The ground truth class labels from the simulation.
    predicted_classes : array-like
        The hard class assignments output by model.predict().
        
    Returns:
    --------
    ari_score : float
        1.0 indicates perfect matching; 0.0 indicates random assignment.
    """
    ari = adjusted_rand_score(true_classes, predicted_classes)
    return ari

def evaluate_parameter_recovery(true_beta, est_beta, true_sigma=None, est_sigma=None):
    """
    Evaluates both the numerical accuracy and the sparsity recovery of the parameters.
    
    Parameters:
    -----------
    true_beta, est_beta : arrays
        The ground truth and estimated fixed effects coefficients.
    true_sigma, est_sigma : arrays, optional
        The ground truth and estimated random effects covariance matrices.
        
    Returns:
    --------
    metrics : dict
        Contains RMSE and Sparsity True Positive/False Positive rates.
    """
    metrics = {}
    
    # 1. Fixed Effects (Beta) Numerical Error
    metrics['beta_rmse'] = np.sqrt(np.mean((true_beta - est_beta)**2))
    
    # 2. Fixed Effects (Beta) Sparsity Recovery
    # Did it correctly identify true zeros and true non-zeros?
    true_zeros = (true_beta == 0)
    est_zeros = (est_beta == 0)
    
    true_non_zeros = (true_beta != 0)
    est_non_zeros = (est_beta != 0)
    
    # True Positive Rate (Sensitivity): % of true signals correctly kept
    if np.sum(true_non_zeros) > 0:
        tpr = np.sum(true_non_zeros & est_non_zeros) / np.sum(true_non_zeros)
        metrics['beta_tpr'] = tpr
    
    # False Positive Rate: % of true noise terms mistakenly kept
    if np.sum(true_zeros) > 0:
        fpr = np.sum(true_zeros & est_non_zeros) / np.sum(true_zeros)
        metrics['beta_fpr'] = fpr
        
    # 3. Random Effects (Sigma) Evaluation (if provided)
    if true_sigma is not None and est_sigma is not None:
        metrics['sigma_rmse'] = np.sqrt(np.mean((true_sigma - est_sigma)**2))
        
        true_cov_zeros = (true_sigma == 0)
        est_cov_zeros = (est_sigma == 0)
        true_cov_non_zeros = (true_sigma != 0)
        est_cov_non_zeros = (est_sigma != 0)
        
        if np.sum(true_cov_non_zeros) > 0:
            metrics['sigma_tpr'] = np.sum(true_cov_non_zeros & est_cov_non_zeros) / np.sum(true_cov_non_zeros)
        if np.sum(true_cov_zeros) > 0:
            metrics['sigma_fpr'] = np.sum(true_cov_zeros & est_cov_non_zeros) / np.sum(true_cov_zeros)
            
    return metrics

def align_and_evaluate_parameters(model, patient_true, pred_cls, true_betas, true_sigmas=None):
    """
    Aligns estimated latent class parameters to ground-truth class order via
    Hungarian matching on the patient-level confusion matrix, then evaluates
    parameter and sparsity recovery.

    Parameters
    ----------
    model : FindLCMM
        Fitted model instance with `n_classes`, `beta`, and optional `Sigma`.
    patient_true : array-like of shape (n_patients,)
        Ground-truth latent class labels per patient (0 .. K-1).
    pred_cls : array-like of shape (n_patients,)
        Predicted latent class labels per patient (0 .. K-1).
    true_betas : array-like of shape (K, P_fixed)
        Ground-truth fixed-effect coefficient matrix/list.
    true_sigmas : array-like of shape (K, Q_random, Q_random), optional
        Ground-truth random-effect covariance matrices.

    Returns
    -------
    dict
        Output dictionary from `evaluate_parameter_recovery`, plus
        `'label_mapping'` (`{pred_k: true_k}`) for inspection.
    """
    true_beta_arr = np.asarray(true_betas, dtype=float)
    K = len(true_beta_arr)

    if model.n_classes != K:
        raise ValueError(
            f"Cannot align parameters: model has K={model.n_classes}, "
            f"but ground truth has K={K}."
        )

    # Confusion matrix: rows = true class, cols = predicted class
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
    else:
        true_sigma_arr = None
        est_sigma_aligned = None

    metrics = evaluate_parameter_recovery(
        true_beta_arr,
        est_beta_aligned,
        true_sigma_arr,
        est_sigma_aligned,
    )
    metrics["label_mapping"] = {int(p): int(t) for t, p in zip(true_ind, pred_ind)}
    return metrics

def calculate_matched_f1(y_true, y_pred):
    """
    Calculates the Macro F1 score for clustering results by first 
    aligning predicted labels to true labels using the Hungarian algorithm.
    """
    # 1. Find all unique labels
    labels_true = np.unique(y_true)
    labels_pred = np.unique(y_pred)
    
    n_classes = max(len(labels_true), len(labels_pred))
    
    # 2. Build a cost matrix (we want to maximize overlap, so we minimize negative overlap)
    cost_matrix = np.zeros((n_classes, n_classes))
    for i, t_label in enumerate(labels_true):
        for j, p_label in enumerate(labels_pred):
            # Count how many individuals share this true and predicted label
            overlap = np.sum((y_true == t_label) & (y_pred == p_label))
            cost_matrix[i, j] = -overlap  # Negative because the algorithm minimizes cost
            
    # 3. Apply the Hungarian Algorithm to find the optimal 1-to-1 mapping
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Create a dictionary to map the predicted labels to their true counterparts
    label_mapping = {labels_pred[c]: labels_true[r] for r, c in zip(row_ind, col_ind) if c < len(labels_pred) and r < len(labels_true)}
    
    # 4. Translate the predicted labels
    y_pred_aligned = np.array([label_mapping.get(val, -1) for val in y_pred])
    
    # 5. Calculate the Macro F1 Score
    # Macro averages the F1 score across all classes equally, which is punishing 
    # if the model fails on the tiny, rare cubic class!
    f1 = f1_score(y_true, y_pred_aligned, average='macro')
    print(classification_report(y_true, y_pred_aligned))
    
    return f1, label_mapping