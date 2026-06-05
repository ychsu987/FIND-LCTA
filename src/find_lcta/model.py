import numpy as np
from numpy.polynomial.legendre import legvander
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm, chi2, mode
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import mean_squared_error, f1_score, classification_report
from sklearn.linear_model import LassoCV, Lasso


class LatentTrajectoryLASSO(BaseEstimator, ClusterMixin):
    def __init__(self, n_components=2, max_degree=3, alphas=np.logspace(-5, 5, 200).tolist(), cv=5, max_iter=100, tol=1e-4, random_state=None, verbose=0, poly_type='minmax', min_class_fraction=0.05,n_init=10):
        self.n_components = n_components 
        self.max_degree = max_degree     
        self.alphas = alphas             
        self.cv = cv                     
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose
        self.poly_type = poly_type       
        self.min_class_fraction = min_class_fraction # Min % of individuals a class must have
        self.n_init = n_init

    def _create_polynomial_features(self, times):
        """
        Creates scaled polynomial features for the LASSO model.
        Does not use artificial penalty weights, relying on the 1-SE rule 
        for statistically sound pruning.
        """
        # Save bounds during fit for consistent scaling during predict
        t_min = getattr(self, 't_min_', np.min(times))
        t_max = getattr(self, 't_max_', np.max(times))
        if t_max == t_min:
            t_max = t_min + 1e-5
            
        if self.poly_type == 'minmax':
            t_scaled = (times - t_min) / (t_max - t_min)
            X_poly = np.column_stack([t_scaled ** d for d in range(1, self.max_degree + 1)])
            
        elif self.poly_type == 'ortho':
            # Map time exactly into the [-1, 1] domain required by Legendre polynomials
            t_mapped = 2.0 * (times - t_min) / (t_max - t_min) - 1.0
            # legvander generates [1, t, t^2, t^3...]. We slice [:, 1:] to remove the 
            # column of 1s, since Scikit-Learn handles the intercept separately.
            X_poly = legvander(t_mapped, self.max_degree)[:, 1:]
            
        elif self.poly_type == 'standard':
            X_poly = np.column_stack([times ** d for d in range(1, self.max_degree + 1)])
            
        else:
            raise ValueError("poly_type must be 'ortho', 'minmax', or 'standard'")
            
        return X_poly


    def fit(self, X, y):
        # =======================================================
        # 1. INPUT PARSING & SAFEGUARDS
        # =======================================================
        if isinstance(self.alphas, np.ndarray):
            self.alphas = self.alphas.tolist()
            
        y = np.asarray(y).ravel() 
        ids = X[:, 0]
        times = X[:, 1]
        
        self.t_min_ = np.min(times)
        self.t_max_ = np.max(times)
        if self.t_max_ == self.t_min_:
            self.t_max_ = self.t_min_ + 1e-5 
            
        unique_ids, id_to_i_map = np.unique(ids, return_inverse=True)
        n_individuals = len(unique_ids)
        
        # Uses Adaptive Penalty Weights if you implemented Solution 1,
        # otherwise uses standard polynomial feature generation.
        X_poly = self._create_polynomial_features(times)

        best_log_likelihood = -np.inf
        best_state = None
        
        rng = np.random.default_rng(self.random_state)

        if self.verbose > 0:
            print(f"Starting fitting process: {self.n_components} classes, {self.n_init} random starts.")

        # =======================================================
        # 2. MULTIPLE RANDOM STARTS LOOP
        # =======================================================
        for init_run in range(self.n_init):
            
            gamma = rng.dirichlet(np.ones(self.n_components), size=n_individuals)
            pi = np.mean(gamma, axis=0)
            sigma = np.ones(self.n_components) * np.std(y) 
            
            # We initialize an empty list for models, they will be built using the 1-SE rule
            models = [None] * self.n_components
            
            history = {'log_likelihood': [], 'coefs': {k: [] for k in range(self.n_components)}}
            ll_old = -np.inf
            ll_current = -np.inf
            run_collapsed = False

            # =======================================================
            # 3. EM ALGORITHM
            # =======================================================
            for iteration in range(self.max_iter):
                # --- M-STEP ---
                for k in range(self.n_components):
                    obs_weights = gamma[id_to_i_map, k]
                    active_mask = obs_weights > 1e-5
                
                    if np.sum(active_mask) > self.cv: 
                        X_active = X_poly[active_mask]
                        y_active = y[active_mask]
                        weights_active = obs_weights[active_mask]
                        
                        # ----------------------------------------------------
                        # STATISTICAL PRUNING: THE 1-SE RULE
                        # ----------------------------------------------------
                        # Step A: Run Cross-Validation to get the full error path
                        cv_model = LassoCV(alphas=self.alphas, cv=self.cv, fit_intercept=True)
                        cv_model.fit(X_active, y_active, sample_weight=weights_active)
                        
                        # Step B: Calculate Mean MSE and Standard Error per alpha
                        mean_mse = np.mean(cv_model.mse_path_, axis=1)
                        se_mse = np.std(cv_model.mse_path_, axis=1) / np.sqrt(self.cv)
                        
                        # Step C: Find absolute minimum MSE and set the 1-SE threshold
                        idx_min = np.argmin(mean_mse)
                        threshold_mse = mean_mse[idx_min] + se_mse[idx_min]
                        
                        # Step D: Find the largest alpha (strongest penalty / simplest model) 
                        # that successfully stays under the threshold
                        valid_mask = mean_mse <= threshold_mse
                        valid_alphas = cv_model.alphas_[valid_mask]
                        alpha_1se = np.max(valid_alphas)
                        
                        # Step E: Instantiate and fit the final mathematically pure model
                        final_model = Lasso(alpha=alpha_1se, fit_intercept=True)
                        final_model.fit(X_active, y_active, sample_weight=weights_active)
                        models[k] = final_model
                        # ----------------------------------------------------
                        
                        preds = models[k].predict(X_poly)
                        residuals_sq = (y - preds) ** 2
                        variance = np.sum(obs_weights * residuals_sq) / np.sum(obs_weights)
                        sigma[k] = max(1e-5, np.sqrt(variance))
                    else:
                        run_collapsed = True
                        break
                            
                if run_collapsed:
                    break
                
                # --- E-STEP ---
                log_gamma_unnorm = np.zeros((n_individuals, self.n_components))
                
                for k in range(self.n_components):
                    # 1. Predict all observations at once
                    preds_all = models[k].predict(X_poly)
                    
                    # 2. Compute normal logpdf for all observations simultaneously
                    ll_obs = norm.logpdf(y, loc=preds_all, scale=sigma[k])
                    
                    # 3. Sum the log-likelihoods for each individual instantly using bincount
                    ll_indiv = np.bincount(id_to_i_map, weights=ll_obs)
                    
                    # 4. Add the class prior probability
                    log_gamma_unnorm[:, k] = np.log(pi[k]) + ll_indiv

                log_marginal = logsumexp(log_gamma_unnorm, axis=1)
                ll_current = np.sum(log_marginal)
                gamma = np.exp(log_gamma_unnorm - log_marginal[:, np.newaxis])
                
                pi = np.clip(np.mean(gamma, axis=0), 1e-10, 1.0)
                pi /= np.sum(pi)

                # --- Record History ---
                history['log_likelihood'].append(ll_current)
                for k in range(self.n_components):
                    current_coefs = np.concatenate(([models[k].intercept_], models[k].coef_))
                    history['coefs'][k].append(current_coefs)

                # --- Check Convergence ---
                delta_ll = ll_current - ll_old
                if abs(delta_ll) < self.tol and iteration > 0:
                    break
                    
                ll_old = ll_current

            # =======================================================
            # 4. EVALUATE THIS RANDOM START
            # =======================================================
            if self.verbose > 1:
                status = "Collapsed" if run_collapsed else f"Converged (LL: {ll_current:.2f})"
                print(f"  -> Run {init_run + 1}/{self.n_init}: {status}")

            if not run_collapsed and ll_current > best_log_likelihood:
                best_log_likelihood = ll_current
                best_state = {
                    'gamma_': gamma,
                    'pi_': pi,
                    'sigma_': sigma,
                    'models_': models,
                    'history_': history,
                    'log_likelihood_': ll_current
                }

        # =======================================================
        # 5. FINALIZE ESTIMATOR
        # =======================================================
        if best_state is None:
            raise ValueError(
                f"All {self.n_init} random starts collapsed! The data likely does not support "
                f"k={self.n_components} distinct classes. Try reducing n_components."
            )
            
        self.gamma_ = best_state['gamma_']
        self.pi_ = best_state['pi_']
        self.sigma_ = best_state['sigma_']
        self.models_ = best_state['models_']
        self.history_ = best_state['history_']
        self.log_likelihood_ = best_state['log_likelihood_']
        
        self.labels_ = np.argmax(self.gamma_, axis=1)
        self.unique_ids_ = unique_ids
        
        if self.verbose > 0:
            print(f"Fitting complete. Best Log-Likelihood achieved: {self.log_likelihood_:.4f}")
            
        return self

    def predict_proba(self, X, y):
        """
        Calculates the posterior probabilities of class membership for individuals 
        based on their observed longitudinal trajectories.
        
        Parameters:
        X (ndarray): 2D array of shape (n_samples, 2) containing [Individual_ID, Time]
        y (ndarray): 1D array of shape (n_samples,) containing the longitudinal observations
        
        Returns:
        gamma (ndarray): The posterior probabilities of shape (n_unique_individuals, n_components)
        unique_ids (ndarray): The corresponding ID for each row in gamma
        """
        y = np.asarray(y).ravel()
        ids = X[:, 0]
        times = X[:, 1]
        
        # 1. Map observations to individuals
        unique_ids, id_to_i_map = np.unique(ids, return_inverse=True)
        n_individuals = len(unique_ids)
        
        # 2. Transform the times using the fitted Legendre boundaries
        X_poly = self._create_polynomial_features(times)
        
        log_gamma_unnorm = np.zeros((n_individuals, self.n_components))
        
        # 3. Vectorized Likelihood Calculation (Exactly like the E-Step)
        for k in range(self.n_components):
            # Predict the curve values for all time points using Class k's equation
            preds_all = self.models_[k].predict(X_poly)
            
            # Calculate the Gaussian log-density for every observation
            ll_obs = norm.logpdf(y, loc=preds_all, scale=self.sigma_[k])
            
            # Sum the log-likelihoods for each individual instantly
            ll_indiv = np.bincount(id_to_i_map, weights=ll_obs)
            
            # Add the prior class probability
            log_gamma_unnorm[:, k] = np.log(self.pi_[k]) + ll_indiv

        # 4. Normalize the probabilities safely to prevent underflow
        log_marginal = logsumexp(log_gamma_unnorm, axis=1)
        gamma = np.exp(log_gamma_unnorm - log_marginal[:, np.newaxis])
        
        return gamma, unique_ids

    def predict(self, X, y):
        """
        Predicts the hard class assignment (0, 1, 2...) for individuals 
        based on their observed longitudinal trajectories.
        
        Returns:
        labels (ndarray): 1D array of assigned class integers
        unique_ids (ndarray): The corresponding ID for each label
        """
        # Calculate the probabilities using the function above
        gamma, unique_ids = self.predict_proba(X, y)
        
        # Select the class with the highest posterior probability
        labels = np.argmax(gamma, axis=1)
        
        return labels, unique_ids

    def score(self, X=None, y=None):
        """
        Returns the log-likelihood of the given data.
        If X and y are not provided, returns the log-likelihood of the fitted training data.
        """
        # 1. Fallback to training Log-Likelihood if no new data is provided
        if X is None and y is None:
            if not hasattr(self, 'log_likelihood_'):
                raise ValueError("Model has not been fitted yet.")
            return self.log_likelihood_
            
        # 2. Guard against incomplete data inputs
        if X is None or y is None:
            raise ValueError("Both X and y must be provided to evaluate new data.")
        
        # 2. Parse new unseen data
        y = np.asarray(y).ravel()
        ids = X[:, 0]
        times = X[:, 1]
        
        unique_ids = np.unique(ids)
        n_individuals = len(unique_ids)
        id_to_indices = {uid: np.where(ids == uid)[0] for uid in unique_ids}
        
        # Create polynomial features using the time boundaries learned during fit()
        X_poly = self._create_polynomial_features(times)
        
        log_gamma_unnorm = np.zeros((n_individuals, self.n_components))
        
        # 3. Calculate the Log-Likelihood for the new data
        for i, uid in enumerate(unique_ids):
            idx = id_to_indices[uid]
            y_i = y[idx]
            X_poly_i = X_poly[idx]
            
            for k in range(self.n_components):
                # Predict using the frozen, fitted LASSO models
                preds_ik = self.models_[k].predict(X_poly_i)
                
                # Calculate probability of these observations given the class variance
                ll_ik = np.sum(norm.logpdf(y_i, loc=preds_ik, scale=self.sigma_[k]))
                
                # Weight by the fitted class probabilities (pi)
                log_gamma_unnorm[i, k] = np.log(self.pi_[k]) + ll_ik
                
        # Marginalize across classes to get the total log-likelihood
        log_marginal = logsumexp(log_gamma_unnorm, axis=1)
        total_log_likelihood = np.sum(log_marginal)
        
        return total_log_likelihood
    
    def _n_parameters(self):
        """
        Calculates the effective degrees of freedom (number of estimated parameters).
        Accounts for LASSO shrinkage by only counting non-zero coefficients.
        """
        if not hasattr(self, 'models_'):
            raise ValueError("Model must be fitted first.")
            
        # 1. Class weights (k - 1, since they must sum to 1)
        # 2. Class variances (k)
        n_params = (self.n_components - 1) + self.n_components 
        
        # 3. Model coefficients (Intercept + non-zero slopes for each class)
        for model in self.models_:
            # Count the intercept (+1) and strictly non-zero LASSO coefficients
            n_params += np.sum(model.coef_ != 0) + 1 
            
        return n_params

    def bic(self):
        """
        Bayesian Information Criterion (BIC).
        Lower is better. Heavily penalizes overly complex models.
        """
        # In longitudinal models, the penalty 'n' is the number of distinct individuals, 
        # not the total number of observations, because repeated measures are not independent.
        n_individuals = len(self.unique_ids_)
        p = self._n_parameters()
        
        return -2 * self.log_likelihood_ + p * np.log(n_individuals)

    def aic(self):
        """
        Akaike Information Criterion (AIC).
        Lower is better. Penalizes complexity less strictly than BIC.
        """
        p = self._n_parameters()
        
        return -2 * self.log_likelihood_ + 2 * p
    
    def get_coefficients(self):
        """
        Returns a Pandas DataFrame showing the LASSO-selected equations for each class.
        """
        import pandas as pd
        if not hasattr(self, 'models_'):
            raise ValueError("Model must be fitted first.")
            
        coef_data = []
        for k in range(self.n_components):
            row = {'Class': k, 'Weight (pi)': self.pi_[k], 'Intercept': self.models_[k].intercept_}
            
            # Map coefficients to their polynomial degree
            for degree, coef in enumerate(self.models_[k].coef_, start=1):
                row[f't^{degree}'] = coef
                
            coef_data.append(row)
            
        df_coefs = pd.DataFrame(coef_data)
        df_coefs.set_index('Class', inplace=True)
        return df_coefs.round(4)
    
    def assign_to_dataframe(self, df, id_col='Individual_ID'):
        """
        Attaches the predicted 'Latent_Class' and probabilities back to the user's Pandas DataFrame.
        """
        if not hasattr(self, 'labels_'):
            raise ValueError("Model must be fitted first.")
            
        df_out = df.copy()
        
        # Create a mapping from ID to hard label
        label_map = dict(zip(self.unique_ids_, self.labels_))
        df_out['Latent_Class'] = df_out[id_col].map(label_map)
        
        # Add soft probabilities
        for k in range(self.n_components):
            prob_map = dict(zip(self.unique_ids_, self.gamma_[:, k]))
            df_out[f'Prob_Class_{k}'] = df_out[id_col].map(prob_map)
            
        return df_out

    def predict_curve(self, times, class_k):
        """
        Generates the pure predicted trajectory curve (y-hat) for a specific latent 
        class, independent of patient data. Useful for visualizing the structural equations.
        
        Parameters:
        times (ndarray): 1D array of time points to plot
        class_k (int): The index of the latent class
        
        Returns:
        y_pred (ndarray): The smooth predicted curve values
        """
        times = np.asarray(times)
        
        # Transform the continuous time array using the model's fitted polynomial basis
        X_poly = self._create_polynomial_features(times)
        
        # Output the pure regularized polynomial curve
        y_pred = self.models_[class_k].predict(X_poly)
        
        return y_pred