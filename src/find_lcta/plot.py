import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def _plot_trajectories_from_df(
    df,
    time_col="Time",
    obs_col="Observation",
    id_col="Individual_ID",
    class_col="predicted_class",
    fitted_col=None,
    n_samples_per_class=30,
    title="Fitted Model: Predicted Subpopulation Trajectories",
    class_label_prefix="Predicted Class",
    ax=None,
    show=True,
):
    """Internal helper to render individual spaghetti trajectories and class-level curves."""
    if class_col not in df.columns:
        raise ValueError(
            f"Column '{class_col}' not found in DataFrame. "
            "Run `model.assign_to_dataframe()` first, or pass "
            "`(model, X_fixed, X_random, y, patient_ids)` directly."
        )

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    classes = sorted(df[class_col].dropna().unique())
    rng = np.random.default_rng(42)

    for k in classes:
        k_int = int(k)
        color = f"C{k_int % 10}"
        class_data = df[df[class_col] == k]
        unique_ids = class_data[id_col].unique()

        # Subsample individual patients to prevent visual clutter
        if n_samples_per_class and len(unique_ids) > n_samples_per_class:
            sample_ids = rng.choice(unique_ids, n_samples_per_class, replace=False)
        else:
            sample_ids = unique_ids

        # 1. Individual patient trajectories (faded spaghetti lines)
        for uid in sample_ids:
            patient_data = class_data[class_data[id_col] == uid].sort_values(by=time_col)
            ax.plot(
                patient_data[time_col],
                patient_data[obs_col],
                color=color,
                alpha=0.14,
                linewidth=0.9,
            )

        # 2. Class-level curves
        emp_mean = class_data.groupby(time_col)[obs_col].mean().sort_index()

        if fitted_col is not None and fitted_col in class_data.columns:
            # Bold solid line: parametric LASSO-penalized population trajectory
            fit_mean = class_data.groupby(time_col)[fitted_col].mean().sort_index()
            ax.plot(
                fit_mean.index,
                fit_mean.values,
                color=color,
                linewidth=3.5,
                marker="o",
                markersize=5,
                label=f"{class_label_prefix} {k_int} — LASSO Fit (n={len(unique_ids)})",
            )
            # Subtle dashed overlay: empirical class mean for goodness-of-fit comparison
            ax.plot(
                emp_mean.index,
                emp_mean.values,
                color=color,
                linewidth=1.5,
                linestyle="--",
                alpha=0.75,
            )
        else:
            ax.plot(
                emp_mean.index,
                emp_mean.values,
                color=color,
                linewidth=3.5,
                marker="o",
                markersize=5,
                label=f"{class_label_prefix} {k_int} (n={len(unique_ids)})",
            )

    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Longitudinal Observation", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    if created_fig:
        plt.tight_layout()
        if show:
            plt.show()
    return fig, ax


def plot_fitted_trajectories(
    data_or_model,
    X_fixed=None,
    X_random=None,
    y=None,
    patient_ids=None,
    *,
    time_values=None,
    time_col="Time",
    obs_col="Observation",
    id_col="Individual_ID",
    class_col="predicted_class",
    n_samples_per_class=30,
    ax=None,
    show=True,
):
    """
    Plots predicted subpopulation trajectories from a fitted FindLCMM model.

    Supports two calling conventions:
    1. Fitted model + design matrices (overlays parametric LASSO curve vs. empirical mean):
       `plot_fitted_trajectories(model, X_fixed, X_random, y, patient_ids)`
    2. Pre-assigned DataFrame (backward-compatible):
       `plot_fitted_trajectories(df, time_col='Time', obs_col='Observation', ...)`
    """
    # --- Mode 1: DataFrame input (fully backward-compatible, incl. positional args) ---
    if isinstance(data_or_model, pd.DataFrame):
        if isinstance(X_fixed, str):
            time_col = X_fixed
        if isinstance(X_random, str):
            obs_col = X_random
        if isinstance(y, str):
            id_col = y
        if isinstance(patient_ids, str):
            class_col = patient_ids

        return _plot_trajectories_from_df(
            df=data_or_model,
            time_col=time_col,
            obs_col=obs_col,
            id_col=id_col,
            class_col=class_col,
            fitted_col=None,
            n_samples_per_class=n_samples_per_class,
            title="Fitted Model: Predicted Subpopulation Trajectories",
            class_label_prefix="Predicted Class",
            ax=ax,
            show=show,
        )

    # --- Mode 2: Fitted FindLCMM model + design matrices ---
    model = data_or_model
    if any(arg is None for arg in (X_fixed, X_random, y, patient_ids)):
        raise ValueError(
            "When passing a fitted model as the first argument, you must also pass "
            "`X_fixed`, `X_random`, `y`, and `patient_ids`."
        )

    X_f = np.asarray(X_fixed, dtype=float)
    X_r = np.asarray(X_random, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    pids = np.asarray(patient_ids)

    # Predict latent classes and broadcast patient-level labels to observation rows
    pred_classes = np.asarray(model.predict(X_f, X_r, y_arr, pids))
    unique_pids = np.unique(pids)

    if len(pred_classes) == len(y_arr):
        obs_classes = pred_classes.astype(int)
    elif len(pred_classes) == len(unique_pids):
        pid_to_class = dict(zip(unique_pids, pred_classes.astype(int)))
        obs_classes = np.array([pid_to_class[p] for p in pids], dtype=int)
    else:
        raise ValueError(
            f"Unexpected prediction length from model.predict(): got {len(pred_classes)}, "
            f"expected {len(unique_pids)} (patients) or {len(y_arr)} (observations)."
        )

    # Determine x-axis time coordinates: explicit array > linear Legendre column > visit index
    if time_values is not None:
        t_axis = np.asarray(time_values, dtype=float)
    elif X_f.shape[1] > 1:
        t_axis = X_f[:, 1]
    else:
        t_axis = pd.Series(pids).groupby(pids).cumcount().to_numpy(dtype=float)

    # Evaluate LASSO-penalized fixed-effect curves (X_f @ beta_k) for each predicted class
    fitted_col = None
    y_fitted = None
    if getattr(model, "beta", None) is not None:
        y_fitted = np.zeros_like(y_arr, dtype=float)
        for k in np.unique(obs_classes):
            mask = obs_classes == k
            y_fitted[mask] = X_f[mask] @ model.beta[int(k)]
        fitted_col = "_lasso_fitted"

    df_plot = pd.DataFrame({
        id_col: pids,
        time_col: t_axis,
        obs_col: y_arr,
        class_col: obs_classes,
    })
    if fitted_col is not None:
        df_plot[fitted_col] = y_fitted

    return _plot_trajectories_from_df(
        df=df_plot,
        time_col=time_col,
        obs_col=obs_col,
        id_col=id_col,
        class_col=class_col,
        fitted_col=fitted_col,
        n_samples_per_class=n_samples_per_class,
        title="Fitted Model: LASSO Trajectories (Solid) vs. Empirical Means (Dashed)",
        class_label_prefix="Predicted Class",
        ax=ax,
        show=show,
    )


def plot_synthetic_data(
    df,
    time_col="Time",
    obs_col="Observation",
    class_col="True_Class",
    id_col="Individual_ID",
    n_samples_per_class=30,
    ax=None,
    show=True,
):
    """
    Plots raw synthetic longitudinal data, showing individual patient
    trajectories and the empirical mean curve for each true latent class.
    """
    return _plot_trajectories_from_df(
        df=df,
        time_col=time_col,
        obs_col=obs_col,
        id_col=id_col,
        class_col=class_col,
        fitted_col=None,
        n_samples_per_class=n_samples_per_class,
        title="Ground Truth: Synthetic Subpopulation Trajectories",
        class_label_prefix="True Class",
        ax=ax,
        show=show,
    )


def plot_fitting_history(model, ax=None, show=True):
    """
    Plots the marginal log-likelihood history across EM iterations to diagnose
    algorithm convergence and penalty stability.
    """
    if not hasattr(model, "log_likelihood_history_") or not model.log_likelihood_history_:
        raise ValueError("Model is not fitted or history was not saved. Call .fit() first.")

    history = model.log_likelihood_history_
    iterations = np.arange(1, len(history) + 1)

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    ax.plot(
        iterations,
        history,
        marker="o",
        markersize=4,
        color="b",
        linewidth=2,
        label="Marginal Log-Likelihood",
    )

    cv_stop = getattr(model, "cv_stop_iter", None)
    if cv_stop is not None and len(history) >= cv_stop:
        ax.axvline(
            x=cv_stop,
            color="r",
            linestyle="--",
            alpha=0.7,
            label=f"Alpha Frozen (Iter {cv_stop})",
        )

    ax.set_xlabel("EM Iteration", fontsize=12)
    ax.set_ylabel("Marginal Log-Likelihood", fontsize=12)
    ax.set_title("FindLCMM: Convergence History", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    if created_fig:
        plt.tight_layout()
        if show:
            plt.show()
    return fig, ax


def plot_covariance_heatmaps(model, feature_names=None, show=True):
    """
    Plots the sparse Random Effects covariance matrices (Sigma) discovered
    by the Graphical Lasso penalization for each latent class.
    """
    if getattr(model, "Sigma", None) is None:
        raise ValueError("Model is not fitted. Call .fit() first.")

    n_classes = model.n_classes
    Q_random = model.Sigma[0].shape[0]

    if feature_names is None:
        feature_names = [f"RE {i}" for i in range(Q_random)]

    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4))
    if n_classes == 1:
        axes = [axes]

    vmin = np.min([np.min(model.Sigma[k]) for k in range(n_classes)])
    vmax = np.max([np.max(model.Sigma[k]) for k in range(n_classes)])

    for k in range(n_classes):
        sns.heatmap(
            model.Sigma[k],
            annot=True,
            fmt=".3f",
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
            center=0,
            ax=axes[k],
            xticklabels=feature_names,
            yticklabels=feature_names,
            cbar=(k == n_classes - 1),
        )
        axes[k].set_title(f"Class {k}\nRandom Effects Covariance")

    plt.tight_layout()
    if show:
        plt.show()
    return fig, axes


def plot_coefficient_forest(model, fixed_names, random_mapping=None, show=True):
    """
    Creates a Forest Plot visual regression table for the FindLCMM model.

    Fixed effects (LASSO estimates) are plotted as dots. If a random effect
    variance exists for that feature, whiskers represent the 95% population
    heterogeneity range (Fixed Effect +/- 1.96 * RE_StdDev).
    """
    if getattr(model, "beta", None) is None:
        raise ValueError("Model is not fitted. Call .fit() first.")

    n_classes = model.n_classes
    P_fixed = len(fixed_names)
    if len(model.beta[0]) != P_fixed:
        raise ValueError(
            f"Length of `fixed_names` ({P_fixed}) must match number of fixed effects ({len(model.beta[0])})."
        )

    fig, axes = plt.subplots(1, n_classes, figsize=(4 * n_classes, 6), sharey=True)
    if n_classes == 1:
        axes = [axes]

    for k in range(n_classes):
        ax = axes[k]
        beta_k = model.beta[k]
        color = f"C{k % 10}"

        y_positions = np.arange(P_fixed)[::-1]
        ax.plot(beta_k, y_positions, "o", color=color, markersize=8, label="Fixed Effect (Mean)")
        ax.axvline(x=0, color="black", linestyle="--", alpha=0.5)

        if random_mapping is not None and getattr(model, "Sigma", None) is not None:
            re_std = np.sqrt(np.maximum(np.diag(model.Sigma[k]), 0.0))
            added_spread_label = False

            for re_idx, fixed_name in random_mapping.items():
                if fixed_name in fixed_names and re_idx < len(re_std):
                    fixed_idx = fixed_names.index(fixed_name)
                    y_pos = y_positions[fixed_idx]
                    mean_val = beta_k[fixed_idx]
                    spread = 1.96 * re_std[re_idx]

                    ax.hlines(
                        y=y_pos,
                        xmin=mean_val - spread,
                        xmax=mean_val + spread,
                        color=color,
                        alpha=0.4,
                        linewidth=3,
                        zorder=0,
                        label="95% Pop Spread" if not added_spread_label else "",
                    )
                    added_spread_label = True

        ax.set_yticks(y_positions)
        ax.set_yticklabels(fixed_names)
        ax.set_title(f"Class {k}")
        ax.set_xlabel("Coefficient Value")
        ax.grid(True, alpha=0.2)

        if k == 0 and random_mapping is not None:
            ax.legend(loc="upper left", fontsize="small")

    plt.suptitle("FindLCMM: Fixed Effects & Population Heterogeneity", fontsize=14, y=1.02)
    plt.tight_layout()
    if show:
        plt.show()
    return fig, axes

def build_pivot(df, value_col, ir_order, kl_order):
    piv = df.pivot(index="ir_target", columns="kl_target", values=value_col)
    return piv.reindex(index=ir_order, columns=kl_order)
