import numpy as np
from scipy.stats import multivariate_normal
from sklearn.linear_model import LassoCV, Lasso

from sklearn.covariance import graphical_lasso
import warnings
from sklearn.base import BaseEstimator, ClusterMixin

class FindLCMM(BaseEstimator, ClusterMixin):
    """
    Functional Form Identification in Latent Class Mixed Models (FindLCMM).
    
    Jointly discovers the subpopulation-specific functional form (fixed effects)
    via L1 penalization and the within-class covariance structure (random effects)
    via Graphical Lasso.
    """
    def __init__(self, n_classes=3, max_iter=100, tol=1e-4, cv_stop_iter=15, min_class_size=0.03, random_state=None):
        self.n_classes = n_classes
        self.max_iter = max_iter
        self.tol = tol
        self.cv_stop_iter = cv_stop_iter
        self.min_class_size = min_class_size
        self.random_state = random_state
        
        # Model Parameters
        self.pi = None      
        self.beta = None    
        self.Sigma = None   
        self.Theta = None   
        self.sigma2 = None  
        self.frozen_alphas = {}

    def fit(self, X_fixed, X_random, y, patient_ids, n_init=5):
        import copy
        self.unique_patients = np.unique(patient_ids)
        self.N_patients = len(self.unique_patients)
        self.N_obs = len(y)
        
        # Global variance floor
        self.auto_variance_floor_ = 0.01 * np.var(y)
        
        P_fixed = X_fixed.shape[1]
        Q_random = X_random.shape[1]
        
        # Map observations to patient indices for fast lookup
        self.patient_indices = {
            pid: np.where(patient_ids == pid)[0] 
            for pid in self.unique_patients
        }
        
        best_ll = -np.inf
        best_state = None
        
        # Precompute per-patient OLS trajectory coefficients once (for K-Means++ init)
        patient_betas = np.zeros((self.N_patients, P_fixed))
        reg_eye = 1e-3 * np.eye(P_fixed)
        for i_idx, pid in enumerate(self.unique_patients):
            idx = self.patient_indices[pid]
            X_i = X_fixed[idx]
            y_i = y[idx]
            patient_betas[i_idx] = np.linalg.pinv(X_i.T @ X_i + reg_eye) @ X_i.T @ y_i

        # Standardize features so intercept scale doesn't dominate slope/quadratic terms
        pb_std = np.std(patient_betas, axis=0)
        pb_std[pb_std < 1e-8] = 1.0
        patient_betas_scaled = (patient_betas - np.mean(patient_betas, axis=0)) / pb_std

        best_ll = -np.inf
        best_state = None


        # Multi-start loop to prevent dead-ends from unlucky initialization seeds
        for attempt in range(n_init):
            try:
                # Shift seed for every attempt
                current_seed = (self.random_state + attempt) if self.random_state is not None else None
                np.random.seed(current_seed)
                
                # Reset parameter matrices for this attempt
                self.beta = np.zeros((self.n_classes, P_fixed))
                self.Sigma = np.array([np.eye(Q_random) for _ in range(self.n_classes)])
                self.Theta = np.array([np.eye(Q_random) for _ in range(self.n_classes)])
                self.sigma2 = np.zeros(self.n_classes)
                self.pi = np.ones(self.n_classes) / self.n_classes
                
                # 1. Randomly assign each patient to a starting class
                initial_assignments = np.random.randint(0, self.n_classes, size=self.N_patients)
                
                for k in range(self.n_classes):
                    assigned_pids = self.unique_patients[initial_assignments == k]
                    if len(assigned_pids) == 0:
                        assigned_pids = self.unique_patients
                        
                    idx_k = np.concatenate([self.patient_indices[pid] for pid in assigned_pids])
                    X_k = X_fixed[idx_k]
                    y_k = y[idx_k]
                    
                    try:
                        self.beta[k] = np.linalg.pinv(X_k.T @ X_k + 1e-4 * np.eye(P_fixed)) @ X_k.T @ y_k
                    except np.linalg.LinAlgError:
                        self.beta[k] = np.zeros(P_fixed)
                        
                    var_k = np.var(y_k)
                    self.sigma2[k] = var_k if var_k > 1e-4 else np.var(y)

                    # Apply the floor cleanly
                    self.sigma2[k] = max(self.sigma2[k], self.auto_variance_floor_)

                log_likelihoods = []
                
                # 2. Run the EM Loop
                for iteration in range(self.max_iter):
                    gamma = self._e_step(X_fixed, X_random, y)
                    self._m_step(X_fixed, X_random, y, gamma, iteration)
                    
                    ll = self._compute_log_likelihood(X_fixed, X_random, y)
                    log_likelihoods.append(ll)
                    
                    if iteration > 0 and abs(ll - log_likelihoods[-2]) < self.tol:
                        break
                
                # 3. Store the best successful run
                if log_likelihoods[-1] > best_ll:
                    best_ll = log_likelihoods[-1]
                    best_state = {
                        'pi': copy.deepcopy(self.pi),
                        'beta': copy.deepcopy(self.beta),
                        'Sigma': copy.deepcopy(self.Sigma),
                        'Theta': copy.deepcopy(self.Theta),
                        'sigma2': copy.deepcopy(self.sigma2),
                        'll': best_ll,
                        'history': log_likelihoods
                    }
                    
            except ValueError:
                # Silently catch splinter class triggers and retry
                continue
                
        # 4. Final Verification
        if best_state is None:
            raise ValueError(f"All {n_init} initializations failed. Model K={self.n_classes} inherently over-extracts.")
            
        # Restore parameters from the optimal run
        self.pi = best_state['pi']
        self.beta = best_state['beta']
        self.Sigma = best_state['Sigma']
        self.Theta = best_state['Theta']
        self.sigma2 = best_state['sigma2']
        self.final_log_likelihood_ = best_state['ll']
        self.log_likelihood_history_ = best_state['history']
        
        return self

    def _e_step(self, X_fixed, X_random, y):
        gamma = np.zeros((self.N_patients, self.n_classes))
        
        for k in range(self.n_classes):
            for i_idx, pid in enumerate(self.unique_patients):
                idx = self.patient_indices[pid]
                
                y_i = y[idx]
                X_f_i = X_fixed[idx]
                X_r_i = X_random[idx]
                
                mu_i = X_f_i.dot(self.beta[k])
                V_i = X_r_i.dot(self.Sigma[k]).dot(X_r_i.T) + self.sigma2[k] * np.eye(len(idx))
                
                try:
                    likelihood = multivariate_normal.pdf(y_i, mean=mu_i, cov=V_i, allow_singular=True)
                except np.linalg.LinAlgError:
                    likelihood = 1e-10 
                    
                gamma[i_idx, k] = self.pi[k] * likelihood
                
        gamma_sum = gamma.sum(axis=1, keepdims=True)
        gamma = np.divide(gamma, gamma_sum, out=np.zeros_like(gamma), where=gamma_sum!=0)
        return gamma

    def _m_step(self, X_fixed, X_random, y, gamma, current_iter):
        N_k = gamma.sum(axis=0)
        self.pi = N_k / self.N_patients

        # THE GATEKEEPER: Check for splinter classes immediately
        if np.min(self.pi) < self.min_class_size:
            raise ValueError(f"Splinter class detected (Size: {np.min(self.pi):.1%}). EM loop collapsed.")
        
        for k in range(self.n_classes):
            obs_weights = np.zeros(self.N_obs)
            for i_idx, pid in enumerate(self.unique_patients):
                idx = self.patient_indices[pid]
                obs_weights[idx] = gamma[i_idx, k]
                
            # 1. FIXED EFFECTS PENALIZATION
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                X_features = X_fixed[:, 1:]
                lasso_cv = LassoCV(cv=5, fit_intercept=True)
                lasso_cv.fit(X_features, y, sample_weight=obs_weights)
                
                if current_iter < 10:
                    self.beta[k] = np.concatenate(([lasso_cv.intercept_], lasso_cv.coef_))
                else:
                    mse_path = lasso_cv.mse_path_
                    mean_mse = np.mean(mse_path, axis=1)
                    se_mse = np.std(mse_path, axis=1) / np.sqrt(lasso_cv.cv)
                    
                    min_idx = np.argmin(mean_mse)
                    threshold = mean_mse[min_idx] + se_mse[min_idx]
                    
                    valid_indices = np.where(mean_mse <= threshold)[0]
                    idx_1se = valid_indices[0] 
                    alpha_1se = lasso_cv.alphas_[idx_1se]
                    
                    strict_lasso = Lasso(alpha=alpha_1se, fit_intercept=True)
                    strict_lasso.fit(X_features, y, sample_weight=obs_weights)
                    
                    self.beta[k] = np.concatenate(([strict_lasso.intercept_], strict_lasso.coef_))
            
            # 2. EXTRACT EMPIRICAL RANDOM EFFECTS (BLUP)
            residuals = y - X_fixed.dot(self.beta[k])
            Q_random = X_random.shape[1]
            u_empirical = np.zeros((self.N_patients, Q_random))
            
            for i_idx, pid in enumerate(self.unique_patients):
                idx = self.patient_indices[pid]
                X_r_i = X_random[idx]
                res_i = residuals[idx]
                
                V_i = X_r_i.dot(self.Sigma[k]).dot(X_r_i.T) + self.sigma2[k] * np.eye(len(idx))
                V_i_inv = np.linalg.pinv(V_i)
                
                u_empirical[i_idx] = self.Sigma[k].dot(X_r_i.T).dot(V_i_inv).dot(res_i)
                
            u_mean = np.average(u_empirical, axis=0, weights=gamma[:, k])
            u_centered = u_empirical - u_mean
            
            S_k = np.zeros((Q_random, Q_random))
            for i_idx in range(self.N_patients):
                u_vec = u_centered[i_idx].reshape(-1, 1)
                S_k += gamma[i_idx, k] * (u_vec @ u_vec.T)
            
            S_k /= (N_k[k] + 1e-10)
            
            # STABILIZE: Add the variance floor directly to the empirical matrix
            S_k += self.auto_variance_floor_ * np.eye(Q_random)

            # 3. RANDOM EFFECTS PENALIZATION
            if Q_random == 1:
                self.Sigma[k] = S_k
                self.Theta[k] = np.linalg.pinv(S_k)
            else:
                alpha_k = self._get_glasso_penalty(S_k, N_k[k], k, current_iter)
                try:
                    covariance_k, precision_k = graphical_lasso(emp_cov=S_k, alpha=alpha_k, max_iter=100)
                    self.Sigma[k] = covariance_k
                    self.Theta[k] = precision_k
                except Exception:
                    # Generic catch-all to prevent pipeline crashes on bad networks
                    self.Sigma[k] = S_k
                    self.Theta[k] = np.linalg.pinv(S_k)
                
            # Update residual variance and strictly enforce the floor
            self.sigma2[k] = np.average(residuals**2, weights=obs_weights)
            self.sigma2[k] = max(self.sigma2[k], self.auto_variance_floor_)

    def _get_glasso_penalty(self, S_k, effective_N, class_idx, current_iter):
        if current_iter < self.cv_stop_iter:
            alphas = np.logspace(-3, 0, 10)
            best_ebic = np.inf
            best_alpha = alphas[0]
            
            for alpha in alphas:
                try:
                    cov, prec = graphical_lasso(S_k, alpha=alpha)
                    log_det = np.log(np.linalg.det(prec) + 1e-10)
                    trace_S_Theta = np.trace(S_k.dot(prec))
                    n_edges = np.sum(prec != 0) / 2
                    
                    # GUARD: Prevent log(0)
                    ebic = -2 * (log_det - trace_S_Theta) + n_edges * np.log(effective_N + 1e-10)
                    if ebic < best_ebic:
                        best_ebic = ebic
                        best_alpha = alpha
                except:
                    continue
                    
            self.frozen_alphas[class_idx] = best_alpha
            return best_alpha
        else:
            return self.frozen_alphas.get(class_idx, 0.01)

    def _compute_log_likelihood(self, X_fixed, X_random, y):
        """
        Calculates the observed marginal log-likelihood for convergence checking.
        """
        ll = 0.0
        for pid in self.unique_patients:
            idx = self.patient_indices[pid]
            y_i = y[idx]
            X_f_i = X_fixed[idx]
            X_r_i = X_random[idx]
            
            patient_marg_lik = 0.0
            for k in range(self.n_classes):
                mu_i = X_f_i.dot(self.beta[k])
                V_i = X_r_i.dot(self.Sigma[k]).dot(X_r_i.T) + self.sigma2[k] * np.eye(len(idx))
                
                try:
                    lik = multivariate_normal.pdf(y_i, mean=mu_i, cov=V_i, allow_singular=True)
                except np.linalg.LinAlgError:
                    lik = 1e-10
                    
                patient_marg_lik += self.pi[k] * lik
                
            ll += np.log(patient_marg_lik + 1e-10)
            
        return ll

    def predict_proba(self, X_fixed, X_random, y, patient_ids):
        """
        Calculates the posterior probabilities of latent class membership for each individual.
        
        Evaluates the marginal likelihood of a patient's entire longitudinal trajectory 
        belonging to each subpopulation, utilizing the fitted fixed-effects functional forms 
        and the sparse random-effects covariance structures.
        
        Parameters:
        -----------
        X_fixed : array-like, shape (N_obs, P)
            The standardized fixed-effects design matrix.
        X_random : array-like, shape (N_obs, Q)
            The unscaled random-effects design matrix.
        y : array-like, shape (N_obs,)
            The continuous longitudinal response variable.
        patient_ids : array-like, shape (N_obs,)
            The grouping variable mapping each observation to an individual.
            
        Returns:
        --------
        probabilities : ndarray, shape (N_patients, n_classes)
            The posterior probability of each patient belonging to each latent class.
        """
        unique_pids = np.unique(patient_ids)
        N_patients = len(unique_pids)
        gamma = np.zeros((N_patients, self.n_classes))
        
        for i_idx, pid in enumerate(unique_pids):
            # Dynamically locate the rows for this specific patient
            idx = np.where(patient_ids == pid)[0]
            
            y_i = y[idx]
            X_f_i = X_fixed[idx]
            X_r_i = X_random[idx]
            
            for k in range(self.n_classes):
                mu_i = X_f_i.dot(self.beta[k])
                V_i = X_r_i.dot(self.Sigma[k]).dot(X_r_i.T) + self.sigma2[k] * np.eye(len(idx))
                
                try:
                    likelihood = multivariate_normal.pdf(y_i, mean=mu_i, cov=V_i, allow_singular=True)
                except np.linalg.LinAlgError:
                    likelihood = 1e-10 
                    
                gamma[i_idx, k] = self.pi[k] * likelihood
                
        # Normalize to create proper probabilities summing to 1
        gamma_sum = gamma.sum(axis=1, keepdims=True)
        probabilities = np.divide(gamma, gamma_sum, out=np.zeros_like(gamma), where=gamma_sum!=0)
        
        return probabilities

    def predict(self, X_fixed, X_random, y, patient_ids):
        """
        Assigns each patient to the latent class with the highest posterior probability.
        Returns a 1D array of class labels for each unique patient.
        """
        probabilities = self.predict_proba(X_fixed, X_random, y, patient_ids)
        # Returns the index (class) of the maximum probability for each patient
        return np.argmax(probabilities, axis=1)

    def score(self, X_fixed=None, X_random=None, y=None, patient_ids=None):
        """
        Computes the observed marginal log-likelihood of the given longitudinal data.
        
        If no input arrays are provided, this method defaults to returning the final 
        log-likelihood of the fitted training dataset. This metric is the primary 
        basis for calculating information criteria (e.g., BIC, AIC) for model selection.
        
        Parameters:
        -----------
        X_fixed : array-like, shape (N_obs, P), optional
            The standardized fixed-effects design matrix for new/test data.
        X_random : array-like, shape (N_obs, Q), optional
            The unscaled random-effects design matrix for new/test data.
        y : array-like, shape (N_obs,), optional
            The continuous longitudinal response variable for new/test data.
        patient_ids : array-like, shape (N_obs,), optional
            The grouping variable for new/test data.
            
        Returns:
        --------
        log_likelihood : float
            The calculated marginal log-likelihood of the model.
        """
        # If no new data is provided, return the saved training log-likelihood
        if X_fixed is None and X_random is None and y is None and patient_ids is None:
            if not hasattr(self, 'final_log_likelihood_'):
                raise ValueError("Model is not fitted yet, or training log-likelihood was not saved.")
            return self.final_log_likelihood_
            
        # Calculate log-likelihood for the new/provided data
        unique_pids = np.unique(patient_ids)
        ll = 0.0
        
        for pid in unique_pids:
            idx = np.where(patient_ids == pid)[0]
            y_i = y[idx]
            X_f_i = X_fixed[idx]
            X_r_i = X_random[idx]
            
            patient_marg_lik = 0.0
            
            for k in range(self.n_classes):
                mu_i = X_f_i.dot(self.beta[k])
                V_i = X_r_i.dot(self.Sigma[k]).dot(X_r_i.T) + self.sigma2[k] * np.eye(len(idx))
                
                try:
                    lik = multivariate_normal.pdf(y_i, mean=mu_i, cov=V_i, allow_singular=True)
                except np.linalg.LinAlgError:
                    lik = 1e-10
                    
                # Weight by the class mixing proportion (pi)
                patient_marg_lik += self.pi[k] * lik
                
            ll += np.log(patient_marg_lik + 1e-10)
            
        return ll
    
    def _calculate_degrees_of_freedom(self):
        df = 0
        
        # Tax 1: The mixing proportions (K - 1 parameters)
        df += (self.n_classes - 1)
        
        # Tax 2: The residual variances (K parameters)
        df += self.n_classes
        
        for k in range(self.n_classes):
            # Tax 3: Surviving Fixed Effects
            df += np.sum(np.abs(self.beta[k]) > 1e-4)
            
            # Tax 4: Surviving Random Effects (Upper triangle of Sigma)
            Q = self.Sigma[k].shape[0]
            prec = np.linalg.pinv(self.Sigma[k])
            n_edges = np.sum(np.abs(prec) > 1e-4) / 2
            df += n_edges
            
        return df

    def aic(self):
        """Calculates the Akaike Information Criterion."""
        if not hasattr(self, 'final_log_likelihood_'):
            raise ValueError("Model must be fitted before calculating AIC.")
            
        df = self._calculate_degrees_of_freedom()
        # AIC = -2 * LL + 2 * df
        return -2 * self.final_log_likelihood_ + 2 * df

    def bic(self):
        """Calculates the Bayesian Information Criterion."""
        if not hasattr(self, 'final_log_likelihood_'):
            raise ValueError("Model must be fitted before calculating BIC.")
        
        df = self._calculate_degrees_of_freedom()
        # BIC = -2 * LL + df * ln(N)
        return -2 * self.final_log_likelihood_ + df * np.log(self.N_patients)

    def ebic(self, gamma=0.5):
        """Calculates the Extended Bayesian Information Criterion."""
        if not hasattr(self, 'final_log_likelihood_'):
            raise ValueError("Model must be fitted before calculating EBIC.")
            
        df = self._calculate_degrees_of_freedom()
        
        # Calculate the maximum possible parameters (if no sparsity was applied)
        P_fixed_max = self.beta.shape[1] * self.n_classes
        Q_random = self.Sigma.shape[1]
        P_random_max = ((Q_random * (Q_random + 1)) / 2) * self.n_classes
        P_total_max = P_fixed_max + P_random_max + self.n_classes + (self.n_classes - 1)
        
        # EBIC = BIC + 2 * gamma * ln(P_total_max choose df)
        # Using Stirling's approximation for the combinatorial term to prevent overflow
        import scipy.special as sc
        combinatorial_penalty = 2 * gamma * sc.gammaln(P_total_max + 1) - \
                                sc.gammaln(df + 1) - \
                                sc.gammaln(P_total_max - df + 1)
                                
        return self.bic() + combinatorial_penalty
    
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
            "residual_variance": self.sigma2
        }
    
    def assign_to_dataframe(self, df, id_column, X_fixed, X_random, y):
        """
        Takes a pandas DataFrame, evaluates the model, and appends the hard 
        class prediction and probabilities as new columns.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            The original longitudinal dataframe.
        id_column : str
            The column name representing the patient IDs.
        """
        import pandas as pd
        
        df_out = df.copy()
        patient_ids = df_out[id_column].values
        
        # Get patient-level predictions
        unique_pids = np.unique(patient_ids)
        hard_classes = self.predict(X_fixed, X_random, y, patient_ids)
        probs = self.predict_proba(X_fixed, X_random, y, patient_ids)
        
        # Create mapping dictionaries
        class_map = dict(zip(unique_pids, hard_classes))
        prob_maps = {k: dict(zip(unique_pids, probs[:, k])) for k in range(self.n_classes)}
        
        # Broadcast predictions back to observation-level rows
        df_out['predicted_class'] = df_out[id_column].map(class_map)
        
        for k in range(self.n_classes):
            df_out[f'prob_class_{k}'] = df_out[id_column].map(prob_maps[k])
            
        return df_out

    def print_model_summary(self, fixed_names=None, random_names=None):
        """
        Prints the complete structural equation of the model, explicitly separating
        the fixed population effects from the random patient-level variances.
        """
        if self.beta is None:
            print("Model has not been fitted yet.")
            return
            
        # Default naming if none provided
        if random_names is None:
            Q_random = self.Sigma[0].shape[0]
            if Q_random == 1:
                random_names = ["Intercept Variance"]
            elif Q_random == 3:
                random_names = ["Intercept", "Linear Time", "Covariate"]
            else:
                random_names = [f"RE_{i}" for i in range(Q_random)]

        for k in range(self.n_classes):
            print(f"\n==================================================")
            print(f"               LATENT CLASS {k} ({(self.pi[k]*100):.1f}%)")
            print(f"==================================================")
            
            # --- 1. FIXED EFFECTS (The Average Curve) ---
            beta_k = self.beta[k]
            intercept = beta_k[0] if len(beta_k) > 0 else 0.0
            linear = beta_k[1] if len(beta_k) > 1 else 0.0
            quad = beta_k[2] if len(beta_k) > 2 else 0.0
            cubic = beta_k[3] if len(beta_k) > 3 else 0.0
            
            covariates_str = ""
            if len(beta_k) > 4:
                for i, coef in enumerate(beta_k[4:]):
                    name = fixed_names[i] if fixed_names else f"Covariate_{i+1}"
                    covariates_str += f" + {coef:.2f}*{name}"
                    
            print("[FIXED EFFECTS] - Population Mean Trajectory")
            print(f"y = {intercept:.2f} + {linear:.2f}t + {quad:.2f}t^2 + {cubic:.2f}t^3{covariates_str}")
            
            # --- 2. RANDOM EFFECTS (The Patient-Level Variance) ---
            print("\n[RANDOM EFFECTS] - Patient-Level Variance Matrix (Sigma)")
            sigma_k = self.Sigma[k]
            
            # Print the matrix with row/column labels for clarity
            header = "          " + "".join([f"{name:>15}" for name in random_names])
            print(header)
            
            for i in range(sigma_k.shape[0]):
                row_str = f"{random_names[i]:<10}"
                for j in range(sigma_k.shape[1]):
                    # If off-diagonal is essentially 0 (due to Graphical Lasso), print 0.00
                    val = sigma_k[i, j]
                    if abs(val) < 1e-4: val = 0.0
                    row_str += f"{val:>15.2f}"
                print(row_str)
                
            print(f"\n[RESIDUAL] Unexplained Error Variance: {self.sigma2[k]:.2f}")