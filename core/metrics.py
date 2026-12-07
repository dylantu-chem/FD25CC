"""Authoritative regression metrics for the publication workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


FOLD_STANDARD_DEVIATION_DDOF = 1


def _as_finite_vector(values, *, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if vector.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return vector


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Calculate direct MAE, RMSE and R² for aligned observations."""

    observed = _as_finite_vector(y_true, name="y_true")
    predicted = _as_finite_vector(y_pred, name="y_pred")
    if observed.shape != predicted.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got "
            f"{observed.shape} and {predicted.shape}"
        )

    residual = observed - predicted
    sum_squared_residual = float(np.dot(residual, residual))
    centered = observed - float(np.mean(observed))
    total_sum_squares = float(np.dot(centered, centered))
    r2 = (
        0.0
        if total_sum_squares == 0.0
        else 1.0 - sum_squared_residual / total_sum_squares
    )
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "r2": float(r2),
    }


def subset_error_metrics(y_true, y_pred, mask) -> dict[str, float | int] | None:
    """Return MAE/RMSE for a Boolean subset, or ``None`` for an empty subset."""

    subset = np.asarray(mask, dtype=bool).reshape(-1)
    observed = _as_finite_vector(y_true, name="y_true")
    predicted = _as_finite_vector(y_pred, name="y_pred")
    if observed.shape != predicted.shape or observed.shape != subset.shape:
        raise ValueError("y_true, y_pred and mask must have the same length")
    if not np.any(subset):
        return None
    metrics = regression_metrics(observed[subset], predicted[subset])
    return {
        "count": int(np.sum(subset)),
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
    }


def _aggregate_values(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        raise ValueError("at least two folds are required to calculate fold standard deviation")
    if not np.isfinite(array).all():
        raise ValueError("fold metrics contain NaN or infinite values")
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=FOLD_STANDARD_DEVIATION_DDOF)),
    }


def aggregate_outer_folds(fold_details: Sequence[Mapping]) -> dict:
    """Aggregate outer-test MAE/RMSE from nested-CV folds."""

    if len(fold_details) < 2:
        raise ValueError("nested CV requires at least two completed outer folds")

    summary = {
        model_key: {
            metric: _aggregate_values(
                [fold["test_metrics"][model_key][metric] for fold in fold_details]
            )
            for metric in ("mae", "rmse")
        }
        for model_key in ("raw_model", "delta_model")
    }
    raw_mae = summary["raw_model"]["mae"]["mean"]
    delta_mae = summary["delta_model"]["mae"]["mean"]
    summary["mae_improvement_percent"] = (
        0.0 if raw_mae == 0.0 else float((raw_mae - delta_mae) / raw_mae * 100.0)
    )
    return {"test": summary}
