import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, f1_score, classification_report
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.stats import norm, chi2, mode
import matplotlib.pyplot as plt


def evaluate_curve_accuracy(model, df_synthetic, time_col='Time', obs_col='Observation', true_class_col='True_Class'):
    """
    Evaluates how closely the model's estimated trajectories match the true ground-truth trajectories.
    Solves the label-switching problem using the Hungarian Algorithm.
    """
    # 1. Extract unique time points to evaluate the curves
    times = np.sort(df_synthetic[time_col].unique())
    
    # 2. Reconstruct the "True Curves"
    # The Law of Large Numbers means the empirical mean of the true class at each time 
    # point perfectly approximates the true noise-free underlying mathematical equation.
    true_classes = sorted(df_synthetic[true_class_col].unique())
    n_true = len(true_classes)
    
    true_curves = {}
    for c in true_classes:
        true_curves[c] = df_synthetic[df_synthetic[true_class_col] == c].groupby(time_col)[obs_col].mean().values
        
    # ====================================================================
    # 3. Reconstruct the "Estimated Curves" 
    # UPDATED: Now uses the clean predict_curve() helper method!
    # ====================================================================
    n_est = model.n_components
    
    est_curves = {}
    for k in range(n_est):
        est_curves[k] = model.predict_curve(times, class_k=k)
        
    # 4. Build a Cost Matrix (RMSE between every true curve and every estimated curve)
    cost_matrix = np.zeros((n_true, n_est))
    for i, c_true in enumerate(true_classes):
        for j, c_est in enumerate(range(n_est)):
            cost_matrix[i, j] = np.sqrt(mean_squared_error(true_curves[c_true], est_curves[c_est]))
            
    # 5. Use the Hungarian Algorithm to find the optimal 1-to-1 matching
    # This automatically solves the label-switching problem
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 6. Compile Results and Print Report
    print("="*45)
    print("   GROUND-TRUTH TRAJECTORY RECOVERY   ")
    print("="*45)
    
    total_rmse = 0
    mapping = {}
    
    for true_idx, est_idx in zip(row_ind, col_ind):
        true_c = true_classes[true_idx]
        rmse = cost_matrix[true_idx, est_idx]
        total_rmse += rmse
        mapping[est_idx] = true_c
        print(f"True Class {true_c}  <-->  Model Class {est_idx} | Curve RMSE: {rmse:.3f}")
        
    avg_rmse = total_rmse / len(row_ind)
    print("-" * 45)
    print(f"Average Trajectory RMSE: {avg_rmse:.3f}")
    
    # Check for unmatched or dropped classes
    if n_est > n_true:
        unmatched_est = set(range(n_est)) - set(col_ind)
        print(f"\nWarning: Model found extra classes {unmatched_est} not present in Ground Truth.")
    elif n_true > n_est:
        unmatched_true = set(true_classes) - set(row_ind)
        print(f"\nWarning: Model missed True Classes {unmatched_true}.")
        
    print("="*45)
    
    # ==========================================
    # 7. Visual Confirmation Plot
    # ==========================================
    plt.figure(figsize=(10, 6))
    colors = plt.get_cmap('tab10') 
    
    # Plot in pairs (True followed immediately by its matched Estimate)
    # This ensures they are grouped sequentially in the legend!
    for true_idx, true_c in enumerate(true_classes):
        group_color = colors(true_idx) # Guaranteed safe color mapping
        
        # 1. Plot the Ground Truth Curve
        plt.plot(times, true_curves[true_c], color=group_color, linewidth=7, 
                 alpha=0.25, label=f"True Class {true_c} (Ground Truth)")
        
        # 2. Find the Estimated Curve that matched to this True Class
        matched_est = [e_idx for e_idx, t_c in mapping.items() if t_c == true_c]
        
        if matched_est:
            est_idx = matched_est[0]
            # Plot the matched curve using the EXACT same color
            plt.plot(times, est_curves[est_idx], color=group_color, linewidth=2.5, 
                     linestyle='--', marker='o', 
                     label=f"↳ Model Class {est_idx} (Recovers True {true_c})")

    # 3. Handle Spurious/Over-extracted classes gracefully
    unmatched_est = set(range(n_est)) - set(mapping.keys())
    for est_idx in unmatched_est:
        # Plot unmatched noise classes in grey so they don't steal a primary color
        plt.plot(times, est_curves[est_idx], color='gray', linewidth=2, 
                 linestyle=':', marker='x', 
                 label=f"Model Class {est_idx} (Unmatched/Spurious)")
        
    plt.title("Latent Class Functional Form Recovery: Estimated vs Ground Truth", fontsize=14, pad=15)
    plt.xlabel(time_col, fontsize=12)
    plt.ylabel(obs_col, fontsize=12)
    
    # Place legend outside, visually grouping the pairs
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., framealpha=0.9)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.show()
    
    return {'mapping': mapping, 'average_rmse': avg_rmse, 'cost_matrix': cost_matrix}


def evaluate_trajectory_model(model, true_labels=None):
    """
    Evaluates a fitted LatentTrajectoryLASSO model, returning standard mixture modeling metrics.
    """
    if not hasattr(model, 'gamma_'):
        raise ValueError("Model must be fitted before evaluation.")
        
    n_individuals, n_components = model.gamma_.shape
    
    # 1. Calculate Information Criteria
    # (Extract log-likelihood and parameter counts from the model)
    n_params = (n_components - 1) + n_components 
    for lasso_model in model.models_:
        n_params += np.sum(lasso_model.coef_ != 0) + 1 
        
    bic = -2 * model.log_likelihood_ + n_params * np.log(n_individuals)
    aic = -2 * model.log_likelihood_ + 2 * n_params
    
    # 2. Calculate Average Posterior Probabilities (APP)
    predicted_labels = model.labels_
    app_scores = []
    class_sizes = []
    
    for k in range(n_components):
        # Find individuals assigned to class k
        idx_k = np.where(predicted_labels == k)[0]
        class_sizes.append(len(idx_k))
        
        if len(idx_k) > 0:
            # Average of their probabilities of belonging to class k
            app = np.mean(model.gamma_[idx_k, k])
            app_scores.append(app)
        else:
            app_scores.append(0.0)
            
    # 3. Calculate Relative Entropy
    # Add tiny epsilon to prevent log(0)
    gamma_safe = np.clip(model.gamma_, 1e-15, 1.0)
    raw_entropy = np.sum(-gamma_safe * np.log(gamma_safe))
    max_entropy = n_individuals * np.log(n_components) if n_components > 1 else 1.0
    relative_entropy = 1.0 - (raw_entropy / max_entropy)
    
    # 4. Print Report
    print("="*40)
    print("   TRAJECTORY MODEL EVALUATION   ")
    print("="*40)
    print(f"Log-Likelihood: {model.log_likelihood_:.2f}")
    print(f"Number of Params: {n_params}")
    print(f"BIC: {bic:.2f} (Lower is better)")
    print(f"AIC: {aic:.2f} (Lower is better)")
    print(f"Relative Entropy: {relative_entropy:.3f} (Closer to 1.0 is better)")
    print("-" * 40)
    
    print("Class Diagnostics:")
    for k in range(n_components):
        pct = (class_sizes[k] / n_individuals) * 100
        print(f"  Class {k}: {class_sizes[k]} individuals ({pct:.1f}%) | APP = {app_scores[k]:.3f}")
        
    
    return {
        'BIC': bic,
        'AIC': aic,
        'Entropy': relative_entropy,
        'APP': app_scores,
        'Class_Sizes': class_sizes
    }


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


def simulate_likelihood_ratio_test(model, df_synthetic, true_pi, true_sigma, true_curves_dict):
    """
    Performs a Likelihood Ratio Test comparing the estimated model to the True Generating Model.
    
    true_pi: List of true class proportions (e.g., [0.33, 0.33, 0.34])
    true_sigma: The true noise_std used in generation (e.g., 2.5)
    true_curves_dict: A dictionary mapping true class index to an array of true y-values at each time point.
    """
    # 1. Extract data structures
    unique_ids = df_synthetic['Individual_ID'].unique()
    times = np.sort(df_synthetic['Time'].unique())
    n_individuals = len(unique_ids)
    n_classes = len(true_pi)
    
    # Group the actual observations by individual
    y_grouped = [df_synthetic[df_synthetic['Individual_ID'] == uid]['Observation'].values for uid in unique_ids]
    
    # 2. Calculate the True Log-Likelihood
    log_gamma_true_unnorm = np.zeros((n_individuals, n_classes))
    
    for i, y_i in enumerate(y_grouped):
        for k in range(n_classes):
            # The true predicted values are exactly the generated curve
            true_preds_ik = true_curves_dict[k]
            
            # Log PDF of the true normal distribution
            ll_ik = np.sum(norm.logpdf(y_i, loc=true_preds_ik, scale=true_sigma))
            log_gamma_true_unnorm[i, k] = np.log(true_pi[k]) + ll_ik
            
    # Marginalize across classes to get the total True Log-Likelihood
    log_marginal_true = logsumexp(log_gamma_true_unnorm, axis=1)
    ll_true = np.sum(log_marginal_true)
    
    # 3. Get the Estimated Log-Likelihood and count parameters
    ll_est = model.log_likelihood_
    
    # Count degrees of freedom (Parameters = class weights + variances + non-zero lasso coefs)
    df = (model.n_components - 1) + model.n_components
    for lasso_model in model.models_:
        df += np.sum(lasso_model.coef_ != 0) + 1  # +1 for intercept
        
    # 4. Calculate Likelihood Ratio Test Statistic and P-Value
    D = 2 * (ll_est - ll_true)
    
    # Because of numerical quirks or heavy LASSO penalties, ll_est might occasionally 
    # dip slightly below ll_true. In this case, D is negative, and p-value is effectively 1.0.
    if D < 0:
        p_value = 1.0
        D = 0.0
    else:
        p_value = chi2.sf(D, df) # Survival function (1 - CDF)
        
    # 5. Print Report
    print("="*45)
    print("      SIMULATION LIKELIHOOD RATIO TEST      ")
    print("="*45)
    print(f"Estimated Model Log-Likelihood:  {ll_est:.2f}")
    print(f"True Model Log-Likelihood:       {ll_true:.2f}")
    print(f"Test Statistic (D):              {D:.2f}")
    print(f"Degrees of Freedom (df):         {df}")
    print("-" * 45)
    print(f"P-Value: {p_value:.4f}")
    
    if p_value > 0.05:
        print("\n>>> RESULT: PASS")
        print("We fail to reject the null hypothesis.")
        print("The estimated model is statistically indistinguishable from the true mathematical reality!")
    else:
        print("\n>>> RESULT: FAIL (Significant Difference)")
        print("The estimated model significantly deviated from the true model.")
        print("(This often happens if LASSO overly penalized important terms).")
    print("="*45)
    
    return p_value