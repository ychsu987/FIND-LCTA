from __future__ import annotations

import inspect
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from threadpoolctl import threadpool_limits

from find_lcta.evaluate import (
    align_and_evaluate_parameters,
    calculate_matched_f1,
    evaluate_clustering_accuracy,
    select_optimal_k,
)
from find_lcta.preprocessing import build_design_matrices
from find_lcta.simulation import (
    compute_imbalance_metrics,
    generate_raw_clinical_data,
    resolve_class_probs,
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
        "sigma_fpr": np.nan,
        "theta_edge_tpr": np.nan,
        "theta_edge_fpr": np.nan,
        "theta_edge_f1": np.nan,
        "realized_min_prop": np.nan,
        "elapsed_sec": np.nan,
        "error_msg": "",
    }

    t0 = time.perf_counter()
    select_kwargs = dict(config.get("select_kwargs", {}))

    try:
        # Limit BLAS/OpenMP threads to 1 inside each parallel worker to avoid contention
        with threadpool_limits(limits=1):
            # 1. Generate synthetic longitudinal data (supports general p random effects)
            df_raw, true_sigmas, _ = generate_raw_clinical_data(
                n_patients=config["n_patients"],
                T_length=config["T_length"],
                n_covariates=scenario.get("n_covariates", 0),
                time_varying_covariates=scenario.get("time_varying_covariates", False),
                betas=scenario["betas"],
                base_Sigmas=scenario["base_Sigmas"],
                base_sigma2=scenario["base_sigma2"],
                target_kl=kl_val,
                class_probs=probs,
                random_effects=scenario.get("random_effects"),
                random_state=seed,
                verbose=False,
            )

            T_len = int(config["T_length"])
            raw_ids = df_raw["Individual_ID"].to_numpy()
            raw_true_cls = df_raw["True_Class"].to_numpy()
            if len(raw_true_cls) == int(config["n_patients"]) * T_len and np.all(
                raw_ids[::T_len] == np.arange(1, int(config["n_patients"]) + 1)
            ):
                patient_true = raw_true_cls[::T_len]
            else:
                _, first_idx = np.unique(raw_ids, return_index=True)
                patient_true = raw_true_cls[first_idx]

            counts = np.bincount(patient_true, minlength=K_true)
            record["realized_min_prop"] = float(counts.min() / len(patient_true))

            # 2. Construct orthogonal Legendre design matrices
            X_f, X_r, pids = build_design_matrices(
                df=df_raw,
                id_col="Individual_ID",
                time_col="Time",
                covariate_cols=scenario.get("covariate_cols"),
                degree=scenario["degree"],
                random_effects=scenario.get("random_effects"),
                random_degree=scenario.get("random_degree"),
            )
            y = df_raw["Observation"].to_numpy(dtype=np.float64)

            # 3. Model selection across candidate K values (silent inside worker)
            df_metrics, best_models, optimal_ks = select_optimal_k(
                X_f,
                X_r,
                y=y,
                patient_ids=pids,
                k_range=config["k_range"],
                criterion=config["criterion"],
                verbose=False,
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
                f1_val, _ = calculate_matched_f1(patient_true, pred_cls, verbose=False)
                record["macro_f1"] = float(f1_val)

                rec = align_and_evaluate_parameters(
                    model, patient_true, pred_cls, scenario["betas"], true_sigmas
                )
                record["beta_rmse"] = float(rec.get("beta_rmse", np.nan))
                record["beta_tpr"] = float(rec.get("beta_tpr", np.nan))
                record["beta_fpr"] = float(rec.get("beta_fpr", np.nan))
                record["sigma_rmse"] = float(rec.get("sigma_rmse", np.nan))
                record["sigma_tpr"] = float(rec.get("sigma_tpr", np.nan))
                record["sigma_fpr"] = float(rec.get("sigma_fpr", np.nan))
                record["theta_edge_tpr"] = float(rec.get("theta_edge_tpr", np.nan))
                record["theta_edge_fpr"] = float(rec.get("theta_edge_fpr", np.nan))
                record["theta_edge_f1"] = float(rec.get("theta_edge_f1", np.nan))

    except Exception as exc:
        record["error_msg"] = f"{type(exc).__name__}: {exc}"

    record["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return record


def summarize_mc_results(df_raw_results):
    """Aggregate replication-level Monte Carlo logs into cell-level mean and SD metrics."""
    agg_spec = dict(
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
    for col, out_name, scale in [
        ("sigma_fpr", "sigma_fpr_pct", 100.0),
        ("theta_edge_tpr", "theta_edge_tpr_pct", 100.0),
        ("theta_edge_fpr", "theta_edge_fpr_pct", 100.0),
        ("theta_edge_f1", "theta_edge_f1_mean", 1.0),
    ]:
        if col in df_raw_results.columns:
            agg_spec[out_name] = (col, (lambda s, sc=scale: s.mean() * sc))
    return df_raw_results.groupby(["ir_target", "kl_target"], as_index=False).agg(**agg_spec)


def _print_cell_row(idx_1based, total_cells, kl_val, ir_val, cell_records, dt_cell):
    n = len(cell_records)
    if n == 0:
        return
    conv_rate = float(np.mean([r["converged"] for r in cell_records])) * 100.0
    k_acc = float(np.mean([r["k_correct"] for r in cell_records])) * 100.0
    aris = [r["ari"] for r in cell_records if not pd.isna(r["ari"])]
    b_rmses = [r["beta_rmse"] for r in cell_records if not pd.isna(r["beta_rmse"])]
    ari_mean = float(np.mean(aris)) if aris else np.nan
    b_rmse = float(np.mean(b_rmses)) if b_rmses else np.nan
    print(
        f"{idx_1based:>2}/{total_cells:<5} "
        f"{kl_val:>6.1f} {ir_val:>6.1f} "
        f"{conv_rate:>5.0f}% {k_acc:>7.1f}% "
        f"{ari_mean:>8.3f} {b_rmse:>8.2f} {dt_cell:>8.2f}"
    )


def run_factorial_sweep(
    config,
    scenario,
    n_jobs=-1,
    backend="loky",
    verbose=True,
):
    """
    Executes the full (KL x IR) factorial Monte Carlo sweep in parallel using a single
    flat task queue (`return_as="generator_unordered"`) so all CPU workers remain 100%
    saturated without per-cell straggler barriers, while preserving incremental CSV
    checkpointing as grid cells complete.
    """
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_csv_path = output_dir / f"mc_raw_{config['scenario_name']}.csv"
    summary_csv_path = output_dir / f"mc_summary_{config['scenario_name']}.csv"

    n_reps_target = int(config["n_replications"])
    cells = [
        (float(ir_val), float(kl_val))
        for ir_val in config["ir_grid"]
        for kl_val in config["kl_grid"]
    ]
    total_cells = len(cells)

    records_by_cell: dict[tuple[float, float], list[dict]] = {c: [] for c in cells}
    all_records: list[dict] = []
    completed_keys = set()

    if config.get("resume_from_checkpoint", True) and raw_csv_path.exists():
        df_prev = pd.read_csv(raw_csv_path)
        all_records = df_prev.to_dict("records")
        for rec in all_records:
            key3 = (float(rec["kl_target"]), float(rec["ir_target"]), int(rec["rep"]))
            completed_keys.add(key3)
            cell_key = (float(rec["ir_target"]), float(rec["kl_target"]))
            if cell_key in records_by_cell:
                records_by_cell[cell_key].append(rec)
        if verbose:
            print(f"Resumed {len(all_records)} completed replications from {raw_csv_path}")

    effective_workers = effective_n_jobs(n_jobs)
    sweep_start = time.perf_counter()

    if verbose:
        print(
            f"Starting parallel sweep ({config['scenario_name']}) | "
            f"Cells: {total_cells} | Reps/Cell: {n_reps_target} | Workers: {effective_workers}"
        )
        print(
            f"{'Cell':<8} {'KL':>6} {'IR':>6} {'Conv':>6} {'K-Acc':>8} {'ARI':>8} {'B-RMSE':>8} {'Time(s)':>8}"
        )
        print("-" * 66)

    pending_tasks = []
    for ir_val, kl_val in cells:
        for rep_idx in range(n_reps_target):
            if (kl_val, ir_val, rep_idx) not in completed_keys:
                pending_tasks.append((kl_val, ir_val, rep_idx))

    cell_reported = set()
    # Report cells that were already complete in the resumed checkpoint
    for idx0, cell_key in enumerate(cells):
        if len(records_by_cell[cell_key]) >= n_reps_target:
            cell_reported.add(cell_key)
            if verbose:
                ir_v, kl_v = cell_key
                _print_cell_row(idx0 + 1, total_cells, kl_v, ir_v, records_by_cell[cell_key], 0.0)

    if pending_tasks:
        cell_index_map = {cell_key: idx0 + 1 for idx0, cell_key in enumerate(cells)}
        last_checkpoint_time = time.perf_counter()
        unsaved_count = 0

        supports_return_as = "return_as" in inspect.signature(Parallel.__init__).parameters
        if supports_return_as:
            parallel_runner = Parallel(
                n_jobs=n_jobs,
                backend=backend,
                return_as="generator_unordered",
            )
            stream = parallel_runner(
                delayed(run_single_replication)(kl_v, ir_v, rep_i, config, scenario)
                for kl_v, ir_v, rep_i in pending_tasks
            )
        else:
            stream = Parallel(n_jobs=n_jobs, backend=backend)(
                delayed(run_single_replication)(kl_v, ir_v, rep_i, config, scenario)
                for kl_v, ir_v, rep_i in pending_tasks
            )

        for rec in stream:
            all_records.append(rec)
            unsaved_count += 1
            cell_key = (float(rec["ir_target"]), float(rec["kl_target"]))
            cell_list = records_by_cell[cell_key]
            cell_list.append(rec)

            cell_just_finished = (
                cell_key not in cell_reported and len(cell_list) >= n_reps_target
            )
            now = time.perf_counter()

            if cell_just_finished:
                cell_reported.add(cell_key)
                if verbose:
                    ir_v, kl_v = cell_key
                    mean_rep_sec = float(
                        np.mean([r.get("elapsed_sec", 0.0) for r in cell_list])
                    )
                    _print_cell_row(
                        cell_index_map[cell_key],
                        total_cells,
                        kl_v,
                        ir_v,
                        cell_list,
                        mean_rep_sec,
                    )

            # Incremental crash-safe checkpoint on every completed cell or every 15s
            if cell_just_finished or (unsaved_count >= max(effective_workers, 8) and (now - last_checkpoint_time) >= 15.0):
                pd.DataFrame(all_records).to_csv(raw_csv_path, index=False)
                unsaved_count = 0
                last_checkpoint_time = now

        if unsaved_count > 0:
            pd.DataFrame(all_records).to_csv(raw_csv_path, index=False)

    # Sort final DataFrame deterministically by (ir_target, kl_target, rep)
    df_raw_results = pd.DataFrame(all_records)
    if not df_raw_results.empty:
        df_raw_results = (
            df_raw_results
            .sort_values(["ir_target", "kl_target", "rep"], kind="stable")
            .reset_index(drop=True)
        )
        df_raw_results.to_csv(raw_csv_path, index=False)

    df_summary = summarize_mc_results(df_raw_results) if not df_raw_results.empty else pd.DataFrame()
    df_summary.to_csv(summary_csv_path, index=False)

    if verbose:
        print("-" * 66)
        print(
            f"Sweep complete in {(time.perf_counter() - sweep_start) / 60:.2f} min.\n"
            f"Raw logs : {raw_csv_path}\n"
            f"Summary  : {summary_csv_path}"
        )

    return df_raw_results, df_summary
