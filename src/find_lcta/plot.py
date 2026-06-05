import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, f1_score, classification_report
import matplotlib.pyplot as plt



def plot_fitting_history(self, figsize_per_row=(10, 3)):
        """
        Plots the EM algorithm's convergence history.
        Shows the overall Log-Likelihood and the step-by-step coefficient 
        updates for every latent class.
        """
        
        if not hasattr(self, 'history_'):
            raise ValueError("Model must be fitted first.")
            
        n_iters = len(self.history_['log_likelihood'])
        iterations = np.arange(1, n_iters + 1)
        
        # Calculate figure size dynamically (1 row for LL + 1 row per class)
        total_rows = self.n_components + 1
        fig, axes = plt.subplots(total_rows, 1, figsize=(figsize_per_row[0], figsize_per_row[1] * total_rows))
        
        # If there's only 1 row (which shouldn't happen, but for safety), wrap axes in array
        if total_rows == 1:
            axes = [axes]
            
        # ==========================================
        # 1. Plot Overall Log-Likelihood Convergence
        # ==========================================
        axes[0].plot(iterations, self.history_['log_likelihood'], marker='o', color='black', linewidth=2)
        axes[0].set_title("EM Algorithm Convergence: Overall Log-Likelihood", fontsize=12, fontweight='bold')
        axes[0].set_ylabel("Log-Likelihood")
        axes[0].grid(True, linestyle='--', alpha=0.6)
        
        # Only label the x-axis on the bottom plot to keep it clean, 
        # unless you want it on all. Let's put it on all for readability.
        axes[0].set_xlabel("EM Iteration")
        
        # ==========================================
        # 2. Plot Coefficient Convergence per Class
        # ==========================================
        for k in range(self.n_components):
            ax = axes[k + 1]
            
            # Convert list of arrays into a 2D numpy array (shape: n_iters x n_features)
            coef_array = np.array(self.history_['coefs'][k])
            n_features = coef_array.shape[1]
            
            for f in range(n_features):
                # The first feature (index 0) is the intercept, the rest are polynomial degrees
                label = "Intercept" if f == 0 else f"t^{f}"
                linestyle = '-' if f == 0 else '--' # Emphasize intercept with solid line
                
                ax.plot(iterations, coef_array[:, f], label=label, marker='.', linestyle=linestyle)
                
            ax.set_title(f"Class {k} Parameter Convergence", fontsize=12, fontweight='bold')
            ax.set_ylabel("Coefficient Value")
            ax.set_xlabel("EM Iteration")
            
            # Place legend outside the plot so it doesn't cover the lines
            ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
            ax.grid(True, linestyle='--', alpha=0.6)
            
        plt.tight_layout()
        plt.show()


def plot_trajectories(df, id_col='Individual_ID', time_col='Time', obs_col='Observation', class_col='True_Class', n_samples_per_class=20, title="Latent Trajectories"):
    """
    Plots longitudinal trajectory data. 
    Draws faint individual lines and thick average lines per class.
    """
    plt.figure(figsize=(10, 6))
    
    # Identify unique classes and set up colors
    classes = sorted(df[class_col].unique())
    colors = plt.cm.get_cmap('tab10', len(classes))
    
    for idx, c in enumerate(classes):
        class_data = df[df[class_col] == c]
        unique_ids = class_data[id_col].unique()
        
        # 1. Plot individual "spaghetti" lines (sample to avoid visual clutter)
        if n_samples_per_class and n_samples_per_class < len(unique_ids):
            # Use a fixed random seed for consistent plotting if replotted
            rng = np.random.default_rng(42) 
            sample_ids = rng.choice(unique_ids, n_samples_per_class, replace=False)
        else:
            sample_ids = unique_ids
            
        # Add a dummy plot for the individual legend entry (so it only shows up once)
        # plt.plot([], [], color=colors(idx), alpha=0.2, label=f'Class {c} Individuals' if idx==0 else "")
        
        for uid in sample_ids:
            user_data = class_data[class_data[id_col] == uid]
            plt.plot(user_data[time_col], user_data[obs_col], color=colors(idx), alpha=0.15, linewidth=1)
        
        # 2. Plot the thick average line for the class
        mean_data = class_data.groupby(time_col)[obs_col].mean().reset_index()
        plt.plot(mean_data[time_col], mean_data[obs_col], color=colors(idx),  linewidth=3.5, marker='o', markersize=6,  label=f'Class {c} Average')

    plt.title(title, fontsize=14, pad=10)
    plt.xlabel(time_col, fontsize=12)
    plt.ylabel(obs_col, fontsize=12)
    
    # Move legend outside the plot if there are many classes
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout() # Adjust layout so legend doesn't get cut off
    plt.show()


def plot_predicted_trajectories(df, model, id_col='Individual_ID', time_col='Time', 
                                obs_col='Observation', n_samples_per_class=20, 
                                title="Model-Estimated Trajectories vs. Real Data"):
    """
    Plots longitudinal data colored by predicted class, overlaid with 
    the polynomial trajectory explicitly estimated by the fitted model coefficients.
    """
    # 1. Get predictions using the updated predict(X, y) method
    X_input = df[[id_col, time_col]].values
    y_input = df[obs_col].values
    
    # Extract hard assignments and the unique IDs they belong to
    labels, unique_ids = model.predict(X_input, y_input)
    
    # Create a fast mapping dictionary: { ID : Predicted_Class }
    id_to_label = dict(zip(unique_ids, labels))
    
    df_plot = df.copy()
    # Map the class labels back to every observation row based on the ID
    df_plot['Predicted_Class'] = df_plot[id_col].map(id_to_label)
    
    plt.figure(figsize=(10, 6))
    
    # Use standard matplotlib colormap (updated for newer matplotlib versions)
    colors = plt.get_cmap('tab10')
    
    # 2. Generate a smooth time axis for the solid regression lines
    t_min, t_max = df_plot[time_col].min(), df_plot[time_col].max()
    t_smooth = np.linspace(t_min, t_max, 100)
    
    for k in range(model.n_components):
        class_data = df_plot[df_plot['Predicted_Class'] == k]
        
        # Guard in case a class ends up completely empty during EM
        if class_data.empty:
            continue 
            
        unique_ids_class = class_data[id_col].unique()
        
        # 3. Plot individual "spaghetti" lines for the predicted class
        if n_samples_per_class and n_samples_per_class < len(unique_ids_class):
            rng = np.random.default_rng(42) 
            sample_ids = rng.choice(unique_ids_class, n_samples_per_class, replace=False)
        else:
            sample_ids = unique_ids_class
            
        # Dummy plot just to get the individual lines into the legend once
        plt.plot([], [], color=colors(k), alpha=0.2, label=f'Class {k} Individuals')
        
        for uid in sample_ids:
            user_data = class_data[class_data[id_col] == uid]
            plt.plot(user_data[time_col], user_data[obs_col], color=colors(k), alpha=0.15, linewidth=1)
        
        # 4. Plot the model's estimated trajectory
        # Utilizing the new helper method to generate the pure mathematical curve
        y_pred_smooth = model.predict_curve(t_smooth, class_k=k)
        
        # Plot the thick solid line representing the model's polynomial equation
        plt.plot(t_smooth, y_pred_smooth, color=colors(k), linewidth=4.5, 
                 linestyle='-', marker='', label=f'Class {k} Estimated Trajectory')

    plt.title(title, fontsize=14, pad=10)
    plt.xlabel(time_col, fontsize=12)
    plt.ylabel(obs_col, fontsize=12)
    
    # Place legend outside the plot so it doesn't obscure the lines
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout() 
    plt.show()