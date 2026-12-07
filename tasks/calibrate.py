"""Learn the CCSD(T) minus M06-2X single-point-energy residual."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from core.config import RunConfig
from core.data import (
    load_aligned_features,
    load_gcn1_columns,
    read_main_table,
    validate_numeric_columns,
    write_json,
)
from core.delta import write_model_artifact
from core.metrics import regression_metrics
from core.reporting import mae_rmse


TARGET_DEFINITION = "E_CCSD(T) - E_M062X"
PREDICTION_DEFINITION = "E_M062X + predicted_residual"


def _paths(config: RunConfig) -> dict[str, Path]:
    return {
        "main": config.input_path("fd_main"),
        "gcn1": config.input_path("fd_gcn1"),
        "gcn1_vocabulary": config.input_path("gcn1_vocabulary"),
        "output": config.output_dir("calibrate"),
    }


def required_inputs(config: RunConfig) -> dict[str, Path]:
    paths = _paths(config)
    return {
        "fd_main": paths["main"],
        "fd_gcn1": paths["gcn1"],
        "gcn1_vocabulary": paths["gcn1_vocabulary"],
    }


def dense_input_metadata(config: RunConfig, *, max_dense_mib=1024):
    """Check size using only energy columns and vocabulary, never the GCN1 CSV."""
    paths = _paths(config)
    id_column = config.column("struid")
    high_column = config.column("fd_e_ccsdt")
    lower_column = config.column("fd_e_m062x")
    main = read_main_table(
        paths["main"],
        (high_column, lower_column),
        "FD25CC-E main table",
        id_column=id_column,
        select_columns=True,
    )
    validate_numeric_columns(
        main, (high_column, lower_column), "FD25CC-E molecular energies"
    )
    gcn1_columns = load_gcn1_columns(paths["gcn1_vocabulary"])
    if not np.isfinite(max_dense_mib) or max_dense_mib <= 0:
        raise ValueError("dense calibrate matrix budget must be positive and finite")
    if len(main) * len(gcn1_columns) * 8 > max_dense_mib * 1024**2:
        raise MemoryError("dense calibrate matrix exceeds payload budget; explicitly review sparse implementation or dense resources")
    return paths, main, gcn1_columns


def run(config: RunConfig, *, max_dense_mib=1024) -> dict[str, Path]:
    paths, main, gcn1_columns = dense_input_metadata(config, max_dense_mib=max_dense_mib)
    paths["output"].mkdir(parents=True, exist_ok=True)
    id_column = config.column("struid")
    high_column = config.column("fd_e_ccsdt")
    lower_column = config.column("fd_e_m062x")
    gcn1, feature_columns = load_aligned_features(
        main,
        paths["gcn1"],
        "FD25CC-E GCN1 descriptors",
        expected_columns=gcn1_columns,
        id_column=id_column,
    )
    kcal = config.kcal_per_hartree
    high = main[high_column].to_numpy(dtype=float) * kcal
    lower = main[lower_column].to_numpy(dtype=float) * kcal
    residual = high - lower
    x = gcn1.to_numpy(dtype=float)

    model = LinearRegression().fit(x, residual)
    predicted_residual = model.predict(x)
    return write_results(
        config, main["struid"].to_numpy(dtype=int), high, lower, residual,
        predicted_residual, model, feature_columns,
    )


def write_results(
    config, struids, high, lower, residual, predicted_residual, model,
    feature_columns, *, solver_diagnostics=None,
) -> dict[str, Path]:
    """Keep dense and internal sparse calibration outputs scientifically identical."""
    output_dir = config.output_dir("calibrate")
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction = lower + predicted_residual
    error = prediction - high
    raw_metrics = regression_metrics(high, lower)
    fit_metrics = regression_metrics(high, prediction)
    is_outlier = np.abs(error) > config.outlier_threshold

    predictions_path = output_dir / "training_predictions.csv"
    pd.DataFrame(
        {
            "struid": struids,
            "reference_E_CCSD(T)_kcal_mol": high,
            "baseline_E_M062X_kcal_mol": lower,
            "predicted_E_CCSD(T)_kcal_mol": prediction,
            "error_kcal_mol": error,
        }
    ).to_csv(predictions_path, index=False)

    figure_path = output_dir / "calibration.png"
    plt.figure()
    limits = [
        min(residual.min(), predicted_residual.min()),
        max(residual.max(), predicted_residual.max()),
    ]
    plt.scatter(predicted_residual, residual, alpha=0.5, s=5)
    plt.plot(limits, limits, "k--", lw=2)
    plt.xlabel("Predicted residual (kcal/mol)")
    plt.ylabel("Reference E_CCSD(T) - E_M062X (kcal/mol)")
    plt.title("M06-2X to CCSD(T) residual fit (training set)")
    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close()

    summary = {
        "task": "calibrate",
        "unit": "kcal/mol",
        "target_definition": TARGET_DEFINITION,
        "prediction_definition": PREDICTION_DEFINITION,
        "production_training_fit": {
            "evaluation_type": "in_sample",
            "sample_count": int(len(struids)),
            "model": "ordinary_least_squares",
            **mae_rmse(fit_metrics),
            "outlier_threshold_kcal_mol": config.outlier_threshold,
            "outlier_count": int(np.count_nonzero(is_outlier)),
        },
        "raw_baseline": mae_rmse(raw_metrics),
        "prediction_output": {
            "file": predictions_path.name,
            "scope": "production_model_training_set",
        },
    }
    if solver_diagnostics is not None:
        summary["implementation"] = {
            "experimental": False,
            "backend": "sparse_centered_lsqr",
            **solver_diagnostics,
        }
    outputs = {
        "summary": write_json(output_dir / "summary.json", summary),
        "model": write_model_artifact(
            model,
            feature_columns,
            output_dir,
            task="calibrate",
            model_type="ordinary_least_squares",
            target_definition=TARGET_DEFINITION,
            prediction_definition=PREDICTION_DEFINITION,
        ),
        "predictions": predictions_path,
        "figure": figure_path,
    }
    print(f"Calibrate task completed. Results saved to {output_dir}")
    return outputs
