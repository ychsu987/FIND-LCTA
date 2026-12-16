"""
find_lcta: Dual-Penalized Latent Class Trajectory Analysis (FindLCMM).
"""

from .model import FindLCMM
from .preprocessing import build_design_matrices
from .simulation import (
    compute_imbalance_metrics,
    resolve_class_probs,
    generate_raw_clinical_data,
)
from .evaluate import (
    select_optimal_k,
    evaluate_clustering_accuracy,
    evaluate_parameter_recovery,
    align_and_evaluate_parameters,
    calculate_matched_f1,
)
from .benchmark import (
    extract_best_model_and_k,
    run_single_replication,
    summarize_mc_results,
    run_factorial_sweep,
)
from .plot import (
    plot_fitted_trajectories,
    plot_synthetic_data,
    plot_fitting_history,
    plot_covariance_heatmaps,
    plot_coefficient_forest,
    build_pivot,
)

__version__ = "0.1.0"

__all__ = [
    # Core model
    "FindLCMM",
    # Preprocessing
    "build_design_matrices",
    # Simulation
    "compute_imbalance_metrics",
    "resolve_class_probs",
    "generate_raw_clinical_data",
    # Evaluation
    "select_optimal_k",
    "evaluate_clustering_accuracy",
    "evaluate_parameter_recovery",
    "align_and_evaluate_parameters",
    "calculate_matched_f1",
    # Benchmarking
    "extract_best_model_and_k",
    "run_single_replication",
    "summarize_mc_results",
    "run_factorial_sweep",
    # Visualization
    "plot_fitted_trajectories",
    "plot_synthetic_data",
    "plot_fitting_history",
    "plot_covariance_heatmaps",
    "plot_coefficient_forest",
    "build_pivot",
]