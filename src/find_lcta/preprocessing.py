import numpy as np
from numpy.polynomial.legendre import legvander

def build_design_matrices(df, id_col='Individual_ID', time_col='Time', covariate_cols=None, degree=3, random_effects=[True, True, True]):
    """
    Builds Fixed (X_f) and Random (X_r) design matrices using 
    Orthogonal Legendre Polynomials to prevent LASSO collinearity collapse.
    
    Parameters:
    - df: Pandas DataFrame containing the raw longitudinal data.
    - id_col: Name of the patient ID column.
    - time_col: Name of the time column.
    - covariate_cols: List of column names for additional fixed effects (e.g., ['Covariate_1']).
    - degree: Integer representing the maximum polynomial degree (1=Linear, 2=Quad, 3=Cubic).
    - random_effects: Boolean list [Intercept, Linear_Time, Covariates].
    """
    patient_ids = df[id_col].values
    time = df[time_col].values
    
    # 1. Map Time to exactly [-1, 1] (Required for Legendre Orthogonality)
    t_min, t_max = np.min(time), np.max(time)
    if t_min == t_max:
        t_max = t_min + 1e-5
    t_mapped = 2.0 * (time - t_min) / (t_max - t_min) - 1.0
    
    # 2. Generate Orthogonal Polynomials up to the target degree
    # legvander generates [Intercept, Linear, Quad, Cubic...]
    # We slice [:, 1:] to remove the intercept (we will add it manually next)
    X_poly = legvander(t_mapped, degree)[:, 1:]
    
    # 3. Build Fixed Effects Matrix (X_f)
    n_obs = df.shape[0]
    intercept = np.ones((n_obs, 1))
    
    if covariate_cols is not None and len(covariate_cols) > 0:
        covariates = df[covariate_cols].values
        X_f = np.column_stack((intercept, X_poly, covariates))
    else:
        covariates = None
        X_f = np.column_stack((intercept, X_poly))
        
    # 4. Build Random Effects Matrix (X_r)
    X_r_cols = []
    
    if len(random_effects) > 0 and random_effects[0]: 
        # Random Intercept
        X_r_cols.append(intercept)
        
    if len(random_effects) > 1 and random_effects[1] and degree >= 1: 
        # Random Linear Time Slope (Index 0 in X_poly)
        X_r_cols.append(X_poly[:, 0:1]) 
        
    if len(random_effects) > 2 and random_effects[2] and covariates is not None:
        # Random Covariate Effect
        X_r_cols.append(covariates)
        
    X_r = np.column_stack(X_r_cols) if X_r_cols else np.empty((n_obs, 0))
    
    return X_f, X_r, patient_ids