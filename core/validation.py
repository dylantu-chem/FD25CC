"""Leakage-safe nested cross-validation for paperV5 delta-learning models."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from core.constants import DEFAULT_CV_SEED, DEFAULT_CV_SPLITS
from core.data import load_int_list
from core.metrics import (
    FOLD_STANDARD_DEVIATION_DDOF,
    aggregate_outer_folds,
    regression_metrics,
)
from core.partial_ridge import PartialRidgeRegression, prepare_ridge_training


def paper_cv_exclusions(
    rare_struids_path: Path,
    h2_struid: int,
    available_struids: Sequence[int],
) -> list[int]:
    """Validate the paperV5 exclusion of 12 rare-GCN0 molecules plus H2."""

    rare = load_int_list(rare_struids_path, "rare-GCN0 struid list")
    if len(rare) != 12:
        raise ValueError(
            f"paperV5 expects 12 rare-GCN0 molecules before adding H2; got {len(rare)}"
        )
    h2 = int(h2_struid)
    if h2 in rare:
        raise ValueError("H2 struid is already present in the rare-GCN0 list")
    exclusions = sorted([*rare, h2])
    available = {int(struid) for struid in available_struids}
    missing = sorted(set(exclusions) - available)
    if missing:
        raise ValueError(f"CV exclusion struids are absent from the main table: {missing}")
    if len(exclusions) != 13:
        raise ValueError("paperV5 CV must exclude exactly 13 unique molecules")
    return exclusions


def exclude_struids(
    x,
    residual_target,
    lower_level_energy,
    struids: Sequence[int],
    excluded_struids: Iterable[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return aligned arrays after applying an explicit structure-ID exclusion."""

    x_array, residual_array, energy_array, struid_array = _validated_dataset(
        x, residual_target, lower_level_energy, struids
    )
    excluded = {int(struid) for struid in excluded_struids}
    keep_mask = ~np.isin(struid_array, list(excluded))
    if not np.any(keep_mask):
        raise ValueError("CV exclusions remove every sample")
    return (
        x_array[keep_mask],
        residual_array[keep_mask],
        energy_array[keep_mask],
        struid_array[keep_mask],
        keep_mask,
    )


def _validated_dataset(x, residual_target, lower_level_energy, struids):
    x_array = np.asarray(x, dtype=float)
    residual_array = np.asarray(residual_target, dtype=float).reshape(-1)
    energy_array = np.asarray(lower_level_energy, dtype=float).reshape(-1)
    struid_array = np.asarray(struids, dtype=int).reshape(-1)
    if x_array.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {x_array.shape}")
    n_samples = x_array.shape[0]
    if not (
        n_samples == residual_array.size == energy_array.size == struid_array.size
    ):
        raise ValueError(
            "X, residual target, lower-level energy and struids must be aligned"
        )
    if n_samples < 2:
        raise ValueError("at least two samples are required")
    if np.unique(struid_array).size != n_samples:
        raise ValueError("struids must be unique")
    if not np.isfinite(x_array).all() or not np.isfinite(residual_array).all():
        raise ValueError("X and residual target must contain only finite numeric values")
    if not np.isfinite(energy_array).all():
        raise ValueError("lower-level energy must contain only finite numeric values")
    return x_array, residual_array, energy_array, struid_array


def _validated_alpha_grid(alphas: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(alpha) for alpha in alphas)
    if not values:
        raise ValueError("alpha_grid must contain at least one value")
    if len(values) != len(set(values)):
        raise ValueError("alpha_grid must not contain duplicate values")
    if any(not np.isfinite(alpha) or alpha < 0.0 for alpha in values):
        raise ValueError("all alpha values must be finite and non-negative")
    return values


def make_kfold_splits(
    n_samples: int,
    *,
    n_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_CV_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create a deterministic shuffled K-fold partition."""

    if not isinstance(n_splits, (int, np.integer)) or not 2 <= n_splits <= n_samples:
        raise ValueError(f"n_splits must be in [2, {n_samples}], got {n_splits!r}")
    splitter = KFold(
        n_splits=int(n_splits),
        shuffle=True,
        random_state=int(random_state),
    )
    return list(splitter.split(np.arange(n_samples)))


def select_alpha_cv(
    x,
    residual_target,
    regularized_feature_indices: Sequence[int],
    alpha_grid: Sequence[float],
    *,
    n_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_CV_SEED,
) -> dict:
    """Select alpha by residual MAE with fold-local preprocessing."""

    x_array = np.asarray(x, dtype=float)
    residual_array = np.asarray(residual_target, dtype=float).reshape(-1)
    if x_array.ndim != 2 or x_array.shape[0] != residual_array.size:
        raise ValueError(
            "X and residual target must be an aligned two-dimensional matrix "
            "and vector"
        )
    if not np.isfinite(x_array).all() or not np.isfinite(residual_array).all():
        raise ValueError("X and residual target must contain only finite numeric values")
    alphas = _validated_alpha_grid(alpha_grid)
    splits = make_kfold_splits(
        x_array.shape[0], n_splits=n_splits, random_state=random_state
    )

    # Reuse only this training fold's scaler/target mean across its alpha grid.
    # Holding one prepared fold at a time avoids a five-fold matrix cache.
    errors = np.empty((len(alphas), len(splits)), dtype=float)
    for fold_index, (train_idx, validation_idx) in enumerate(splits):
        prepared = prepare_ridge_training(x_array[train_idx], residual_array[train_idx])
        validation_x = x_array[validation_idx]
        validation_y = residual_array[validation_idx]
        for alpha_index, alpha in enumerate(alphas):
            model = PartialRidgeRegression(
                reg_features_idx=regularized_feature_indices,
                alpha=alpha,
            )._fit_prepared(prepared)
            prediction = model.predict(validation_x).reshape(-1)
            errors[alpha_index, fold_index] = float(np.mean(np.abs(validation_y - prediction)))
        del model, prepared, validation_x, validation_y

    candidates = []
    for alpha, fold_mae in zip(alphas, errors, strict=True):
        candidates.append(
            {
                "alpha": float(alpha),
                "mean_validation_mae": float(np.mean(fold_mae)),
                "validation_mae_std": float(
                    np.std(fold_mae, ddof=FOLD_STANDARD_DEVIATION_DDOF)
                ),
            }
        )

    selected = min(
        candidates,
        key=lambda candidate: (
            candidate["mean_validation_mae"],
            candidate["alpha"],
        ),
    )
    return {
        "selection_metric": "mean_validation_mae",
        "metric_target": "high_level_minus_lower_level_residual",
        "tie_breaker": "smallest_alpha",
        "n_splits": int(n_splits),
        "random_state": int(random_state),
        "preprocessing_scope": "fitted independently on each training fold",
        "fold_standard_deviation_ddof": FOLD_STANDARD_DEVIATION_DDOF,
        "candidates": candidates,
        "selected_alpha": float(selected["alpha"]),
        "selected_alpha_at_grid_boundary": selected["alpha"]
        in (min(alphas), max(alphas)),
    }


def run_nested_cv(
    x,
    residual_target,
    lower_level_energy,
    struids: Sequence[int],
    regularized_feature_indices: Sequence[int],
    alpha_grid: Sequence[float],
    *,
    excluded_struids: Sequence[int],
    outer_splits: int = DEFAULT_CV_SPLITS,
    inner_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_CV_SEED,
    verbose: bool = True,
) -> dict:
    """Estimate performance with inner alpha selection and untouched outer folds."""

    x_array, residual_array, energy_array, struid_array = _validated_dataset(
        x, residual_target, lower_level_energy, struids
    )
    alphas = _validated_alpha_grid(alpha_grid)
    outer_partition = make_kfold_splits(
        x_array.shape[0], n_splits=outer_splits, random_state=random_state
    )
    fold_details = []

    for fold_number, (train_idx, test_idx) in enumerate(outer_partition, start=1):
        train_x = x_array[train_idx]
        train_residual = residual_array[train_idx]
        inner_random_state = int(random_state + fold_number)
        alpha_selection = select_alpha_cv(
            train_x,
            train_residual,
            regularized_feature_indices,
            alphas,
            n_splits=inner_splits,
            random_state=inner_random_state,
        )
        selected_alpha = alpha_selection["selected_alpha"]
        model = PartialRidgeRegression(
            reg_features_idx=regularized_feature_indices,
            alpha=selected_alpha,
        ).fit(train_x, train_residual)
        del train_x, train_residual

        test_high = energy_array[test_idx] + residual_array[test_idx]
        test_prediction = energy_array[test_idx] + model.predict(
            x_array[test_idx]
        ).reshape(-1)

        raw_test_metrics = regression_metrics(test_high, energy_array[test_idx])
        delta_test_metrics = regression_metrics(test_high, test_prediction)

        fold = {
            "fold": fold_number,
            "train_size": int(train_idx.size),
            "test_size": int(test_idx.size),
            "inner_alpha_selection": alpha_selection,
            "test_metrics": {
                "raw_model": {
                    key: raw_test_metrics[key] for key in ("mae", "rmse")
                },
                "delta_model": {
                    key: delta_test_metrics[key] for key in ("mae", "rmse")
                },
            },
            "test_struids": struid_array[test_idx].tolist(),
        }
        fold_details.append(fold)
        if verbose:
            test_metrics = fold["test_metrics"]["delta_model"]
            print(
                f"Outer fold {fold_number}: alpha={selected_alpha:g}, "
                f"test MAE={test_metrics['mae']:.4f}, "
                f"test RMSE={test_metrics['rmse']:.4f}"
            )

    return {
        "strategy": "nested_kfold",
        "purpose": "unbiased performance estimation of the complete alpha-selection workflow",
        "sample_count": int(x_array.shape[0]),
        "excluded_struids_before_cv": [int(value) for value in excluded_struids],
        "outer_splits": int(outer_splits),
        "inner_splits": int(inner_splits),
        "outer_random_state": int(random_state),
        "inner_random_states": [
            int(random_state + fold_number)
            for fold_number in range(1, outer_splits + 1)
        ],
        "shuffle": True,
        "alpha_grid": list(alphas),
        "selection_metric": "mean_validation_mae",
        "preprocessing_scope": "scaler and target mean fitted only on the relevant training fold",
        "raw_model_definition": "direct lower-level energy without fitted calibration",
        "fold_standard_deviation_ddof": FOLD_STANDARD_DEVIATION_DDOF,
        "fold_details": fold_details,
        "summary_statistics": aggregate_outer_folds(fold_details),
    }


def build_validation_report(
    x,
    residual_target,
    lower_level_energy,
    struids: Sequence[int],
    regularized_feature_indices: Sequence[int],
    alpha_grid: Sequence[float],
    *,
    task: str,
    target_definition: str,
    prediction_definition: str,
    unit: str = "kcal/mol",
    excluded_struids: Sequence[int],
    outer_splits: int = DEFAULT_CV_SPLITS,
    inner_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_CV_SEED,
    verbose: bool = True,
) -> dict:
    """Build nested performance results and a separate production-alpha search."""

    nested = run_nested_cv(
        x,
        residual_target,
        lower_level_energy,
        struids,
        regularized_feature_indices,
        alpha_grid,
        excluded_struids=excluded_struids,
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        random_state=random_state,
        verbose=verbose,
    )
    production_selection = select_alpha_cv(
        x,
        residual_target,
        regularized_feature_indices,
        alpha_grid,
        n_splits=inner_splits,
        random_state=random_state,
    )
    production_selection["purpose"] = (
        "select alpha for the final model; these validation errors are not the "
        "reported generalization estimate"
    )
    return {
        "task": task,
        "unit": unit,
        "target_definition": target_definition,
        "prediction_definition": prediction_definition,
        "nested_cross_validation": nested,
        "production_alpha_selection": production_selection,
    }
