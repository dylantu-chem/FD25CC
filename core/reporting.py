"""Compact, human-readable metric summaries for task outputs."""

from __future__ import annotations

from collections.abc import Mapping


def mae_rmse(metrics: Mapping) -> dict[str, float]:
    """Return the two headline error metrics from a regression metric mapping."""

    return {
        "mae": float(metrics["mae"]),
        "rmse": float(metrics["rmse"]),
    }


def nested_cv_outer_test_summary(validation_report: Mapping) -> dict:
    """Extract the headline outer-test metrics from a nested-CV report."""

    nested = validation_report["nested_cross_validation"]
    metrics = nested["summary_statistics"]["test"]["delta_model"]
    folds = nested["fold_details"]
    return {
        "evaluation_type": "nested_cv_outer_test",
        "sample_count": int(nested["sample_count"]),
        "fold_count": int(nested["outer_splits"]),
        "mae": {
            "mean": float(metrics["mae"]["mean"]),
            "std": float(metrics["mae"]["std"]),
        },
        "rmse": {
            "mean": float(metrics["rmse"]["mean"]),
            "std": float(metrics["rmse"]["std"]),
        },
        "fold_standard_deviation_ddof": int(
            nested["fold_standard_deviation_ddof"]
        ),
        "selected_alpha_by_fold": [
            float(fold["inner_alpha_selection"]["selected_alpha"])
            for fold in folds
        ],
        "any_selected_alpha_at_grid_boundary": any(
            bool(fold["inner_alpha_selection"]["selected_alpha_at_grid_boundary"])
            for fold in folds
        ),
    }


def production_training_fit_summary(
    training_metrics: Mapping,
    validation_report: Mapping,
    *,
    sample_count: int,
) -> dict:
    """Summarize the in-sample fit of the complete-data production model."""

    return {
        "evaluation_type": "in_sample",
        "sample_count": int(sample_count),
        "selected_alpha": float(training_metrics["selected_alpha"]),
        "selected_alpha_at_grid_boundary": bool(
            validation_report["production_alpha_selection"][
                "selected_alpha_at_grid_boundary"
            ]
        ),
        **mae_rmse(training_metrics["delta_model"]),
    }


def nested_fit_metrics_summary(
    task: str,
    validation_report: Mapping,
    training_metrics: Mapping,
    *,
    training_sample_count: int,
    unit: str = "kcal/mol",
) -> dict:
    """Build the common summary used by nested-CV fitting tasks."""

    return {
        "task": task,
        "unit": unit,
        "nested_cv_outer_test": nested_cv_outer_test_summary(validation_report),
        "production_training_fit": production_training_fit_summary(
            training_metrics,
            validation_report,
            sample_count=training_sample_count,
        ),
    }
