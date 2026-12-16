import io
import time
import warnings
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from threadpoolctl import threadpool_limits

from find_lcta.simulation import (
    compute_imbalance_metrics,
    resolve_class_probs,
    generate_raw_clinical_data,
)
from find_lcta.preprocessing import build_design_matrices
from find_lcta.evaluate import (
    select_optimal_k,
    evaluate_clustering_accuracy,
    align_and_evaluate_parameters,
    calculate_matched_f1,
)


def extract_best_model_and_k(df_metrics, best_models, optimal_ks):
    """
    Unpacks `select_optimal_k` outputs (supports both scalar and gamma-dict conventions)
    and extracts the winning K under AIC, BIC (EBIC_0.0), EBIC_0.5, and EBIC_1.0.
    """
    if isinstance(best_models, dict):
        gamma_key = 0.5 if 0.5 in best_models else next(iter(best_models.keys()))
        model = best_models[gamma_key]
    else:
        model = best_models

    if isinstance(optimal_ks, dict):
        gamma_key = 0.5 if 0.5 in optimal_ks else next(iter(optimal_ks.keys()))
        k_hat = int(optimal_ks[gamma_key])
    elif optimal_ks is not None and not pd.isna(optimal_ks):
        k_hat = int(optimal_ks)
    else:
        k_hat = np.nan

    criterion_ks = {}
    if df_metrics is not None and not df_metrics.empty:
        for col, label in [
            ("AIC", "k_aic"),
            ("EBIC_gamma_0.0", "k_bic"),
            ("EBIC_gamma_0.5", "k_ebic05"),
            ("EBIC_gamma_1.0", "k_ebic10"),
        ]:
            if col in df_metrics.columns:
                criterion_ks[label] = int(df_metrics.loc[df_metrics[col].idxmin(), "K"])

    return model, k_hat, criterion_ks


def run_single_replication(kl_val, ir_val, rep_idx, config, scenario):
    """
    Worker function executed in parallel by joblib.
    Runs one Monte Carlo replication for a single (KL, IR, rep) tuple.
    """
    warnings.filterwarnings("ignore")

    K_true = len(scenario["betas"])
    probs = resolve_class_probs(
        K=K_true,
        imbalance_ratio=ir_val,
        imbalance_profile=config.get("imbalance_profile", "geometric"),
    )
    theo_imb = compute_imbalance_metrics(probs)

    kl_i = config["kl_grid"].index(kl_val)
    ir_i = config["ir_grid"].index(ir_val)
    seed = int(config["base_seed"] + kl_i * 10000 + ir_i * 1000 + rep_idx)

    record = {
        "scenario": config["scenario_name"],
        "kl_target": float(kl_val),
        "ir_target": float(ir_val),
        "entropy_target": theo_imb["normalized_entropy"],
        "min_prop_target": theo_imb["min_prop"],
        "rep": int(rep_idx),
        "seed": seed,
        "true_k": K_true,
        "converged": False,
        "selected_k": np.nan,
        "k_correct": 0.0,
        "k_aic_correct": np.nan,
        "k_bic_correct": np.nan,
        "k_ebic05_correct": np.nan,
        "k_ebic10_correct": np.nan,
        "ari": np.nan,
        "macro_f1": np.nan,
        "beta_rmse": np.nan,
        "beta_tpr": np.nan,
        "beta_fpr": np.nan,
        "sigma_rmse": np.nan,
        "sigma_tpr": np.nan,
        "realized_min_prop": np.nan,
        "elapsed_sec": np.nan,
        "error_msg": "",
    }

    t0 = time.perf_counter()
    select_kwargs = dict(config.get("select_kwargs", {}))

    try:
        # Limit BLAS/OpenMP threads to 1 inside each parallel worker to avoid contention
        with threadpool_limits(limits=1), contextlib.redirect_stdout(io.StringIO()):
            # 1. Generate raw synthetic longitudinal data
            df_raw, true_sigmas, _ = generate_raw_clinical_data(
                n_patients=config["n_patients"],
                T_length=config["T_length"],
                n_covariates=scenario.get("n_covariates", 0),
                betas=scenario["betas"],
                base_Sigmas=scenario["base_Sigmas"],
                base_sigma2=scenario["base_sigma2"],
                target_kl=kl_val,
                class_probs=probs,
                random_state=seed,
            )

            patient_true = df_raw.groupby("Individual_ID")["True_Class"].first().values
            counts = np.bincount(patient_true, minlength=K_true)
            record["realized_min_prop"] = float(counts.min() / len(patient_true))

            # 2. Construct orthogonal Legendre design matrices
            X_f, X_r, pids = build_design_matrices(
                df=df_raw,
                id_col="Individual_ID",
                time_col="Time",
                covariate_cols=scenario.get("covariate_cols"),
                degree=scenario["degree"],
                random_effects=scenario["random_effects"],
            )
            y = df_raw["Observation"].values

            # 3. Model selection across candidate K values
            df_metrics, best_models, optimal_ks = select_optimal_k(
                X_f,
                X_r,
                y=y,
                patient_ids=pids,
                k_range=config["k_range"],
                criterion=config["criterion"],
                **select_kwargs,
            )

            model, k_hat, crit_ks = extract_best_model_and_k(
                df_metrics, best_models, optimal_ks
            )

            if model is None or pd.isna(k_hat):
                raise RuntimeError("No valid candidate K survived fitting/guardrails.")

            record["converged"] = True
            record["selected_k"] = k_hat
            record["k_correct"] = float(k_hat == K_true)

            for crit_key, out_col in [
                ("k_aic", "k_aic_correct"),
                ("k_bic", "k_bic_correct"),
                ("k_ebic05", "k_ebic05_correct"),
                ("k_ebic10", "k_ebic10_correct"),
            ]:
                if crit_key in crit_ks:
                    record[out_col] = float(crit_ks[crit_key] == K_true)

            # 4. Unconditional clustering accuracy (ARI)
            pred_cls = model.predict(X_f, X_r, y, pids)
            record["ari"] = float(evaluate_clustering_accuracy(patient_true, pred_cls))

            # 5. Conditional Macro-F1 & parameter recovery (given exact K recovery)
            if k_hat == K_true:
                f1_val, _ = calculate_matched_f1(patient_true, pred_cls)
                record["macro_f1"] = float(f1_val)

                rec = align_and_evaluate_parameters(
                    model, patient_true, pred_cls, scenario["betas"], true_sigmas
                )
                record["beta_rmse"] = float(rec.get("beta_rmse", np.nan))
                record["beta_tpr"] = float(rec.get("beta_tpr", np.nan))
                record["beta_fpr"] = float(rec.get("beta_fpr", np.nan))
                record["sigma_rmse"] = float(rec.get("sigma_rmse", np.nan))
                record["sigma_tpr"] = float(rec.get("sigma_tpr", np.nan))

    except Exception as exc:
        record["error_msg"] = f"{type(exc).__name__}: {exc}"

    record["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return record


def summarize_mc_results(df_raw_results):
    """Aggregate replication-level Monte Carlo logs into cell-level mean and SD metrics."""
    return (
        df_raw_results
        .groupby(["ir_target", "kl_target"], as_index=False)
        .agg(
            n_reps=("rep", "count"),
            entropy=("entropy_target", "first"),
            converged_pct=("converged", lambda s: s.mean() * 100.0),
            k_acc_pct=("k_correct", lambda s: s.mean() * 100.0),
            k_aic_pct=("k_aic_correct", lambda s: s.mean() * 100.0),
            k_bic_pct=("k_bic_correct", lambda s: s.mean() * 100.0),
            k_ebic05_pct=("k_ebic05_correct", lambda s: s.mean() * 100.0),
            k_ebic10_pct=("k_ebic10_correct", lambda s: s.mean() * 100.0),
            ari_mean=("ari", "mean"),
            ari_sd=("ari", "std"),
            f1_mean=("macro_f1", "mean"),
            f1_sd=("macro_f1", "std"),
            beta_rmse_mean=("beta_rmse", "mean"),
            beta_rmse_sd=("beta_rmse", "std"),
            beta_tpr_pct=("beta_tpr", lambda s: s.mean() * 100.0),
            beta_fpr_pct=("beta_fpr", lambda s: s.mean() * 100.0),
            sigma_rmse_mean=("sigma_rmse", "mean"),
            sigma_tpr_pct=("sigma_tpr", lambda s: s.mean() * 100.0),
        )
    )


def run_factorial_sweep(
    config,
    scenario,
    n_jobs=-1,
    backend="loky",
    verbose=True,
):
    """
    Executes the full (KL x IR) factorial Monte Carlo sweep in parallel using joblib,
    with incremental CSV checkpointing after every grid cell.

    Parameters
    ----------
    config : dict
        Master simulation configuration dictionary (SIM_CONFIG).
    scenario : dict
        Ground-truth scenario dictionary (SCENARIO).
    n_jobs : int, default=-1
        Number of parallel worker processes (-1 uses all available cores; -2 leaves 1 core free).
    backend : str, default='loky'
        Joblib parallel backend ('loky' is safest across macOS/Linux/Windows).
    verbose : bool, default=True
        Print live per-cell progress table.

    Returns
    -------
    df_raw_results : pd.DataFrame
        Replication-level raw logs.
    df_summary : pd.DataFrame
        Cell-level aggregated summary table.
    """
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_csv_path = output_dir / f"mc_raw_{config['scenario_name']}.csv"
    summary_csv_path = output_dir / f"mc_summary_{config['scenario_name']}.csv"

    if config.get("resume_from_checkpoint", True) and raw_csv_path.exists():
        df_raw_results = pd.read_csv(raw_csv_path)
        completed_keys = set(
            zip(
                df_raw_results["kl_target"].astype(float),
                df_raw_results["ir_target"].astype(float),
                df_raw_results["rep"].astype(int),
            )
        )
        if verbose:
            print(f"Resumed {len(df_raw_results)} completed replications from {raw_csv_path}")
    else:
        df_raw_results = pd.DataFrame()
        completed_keys = set()

    total_cells = len(config["kl_grid"]) * len(config["ir_grid"])
    effective_workers = effective_n_jobs(n_jobs)
    sweep_start = time.perf_counter()

    if verbose:
        print(
            f"Starting parallel sweep ({config['scenario_name']}) | "
            f"Cells: {total_cells} | Reps/Cell: {config['n_replications']} | Workers: {effective_workers}"
        )
        print(f"{'Cell':<8} {'KL':>6} {'IR':>6} {'Conv':>6} {'K-Acc':>8} {'ARI':>8} {'B-RMSE':>8} {'Time(s)':>8}")
        print("-" * 66)

    cell_counter = 0

    # Reuse a single worker pool across all cells to eliminate process-respawn overhead
    with Parallel(n_jobs=n_jobs, backend=backend) as parallel:
        for ir_val in config["ir_grid"]:
            for kl_val in config["kl_grid"]:
                cell_counter += 1
                t_cell = time.perf_counter()

                pending_reps = [
                    rep_idx
                    for rep_idx in range(config["n_replications"])
                    if (float(kl_val), float(ir_val), int(rep_idx)) not in completed_keys
                ]

                if pending_reps:
                    cell_records = parallel(
                        delayed(run_single_replication)(kl_val, ir_val, rep_idx, config, scenario)
                        for rep_idx in pending_reps
                    )
                    df_raw_results = pd.concat(
                        [df_raw_results, pd.DataFrame(cell_records)],
                        ignore_index=True,
                    )
                    df_raw_results.to_csv(raw_csv_path, index=False)

                if verbose:
                    cell_df = df_raw_results[
                        (df_raw_results["kl_target"] == float(kl_val))
                        & (df_raw_results["ir_target"] == float(ir_val))
                    ]
                    conv_rate = cell_df["converged"].mean() * 100.0
                    k_acc = cell_df["k_correct"].mean() * 100.0
                    ari_mean = cell_df["ari"].mean()
                    b_rmse = cell_df["beta_rmse"].mean()
                    dt_cell = time.perf_counter() - t_cell

                    print(
                        f"{cell_counter:>2}/{total_cells:<5} "
                        f"{kl_val:>6.1f} {ir_val:>6.1f} "
                        f"{conv_rate:>5.0f}% {k_acc:>7.1f}% "
                        f"{ari_mean:>8.3f} {b_rmse:>8.2f} {dt_cell:>8.1f}"
                    )

    df_summary = summarize_mc_results(df_raw_results)
    df_summary.to_csv(summary_csv_path, index=False)

    if verbose:
        print("-" * 66)
        print(
            f"Sweep complete in {(time.perf_counter() - sweep_start) / 60:.2f} min.\n"
            f"Raw logs : {raw_csv_path}\n"
            f"Summary  : {summary_csv_path}"
        )

    return df_raw_results, df_summary