"""Evaluate transfer of the CCSD(T) minus M06-2X TAE residual."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.config import RunConfig
from core.data import load_fd_exclusions, load_int_list, write_json
from core.delta import (
    load_delta_dataset,
    predict_external_dataset,
    reconstruct_high_level,
    validate_and_fit,
    write_fit_artifacts,
)
from core.metrics import regression_metrics, subset_error_metrics
from core.reporting import mae_rmse, nested_fit_metrics_summary


TARGET_DEFINITION = "TAE_CCM - TAE_M062X"
PREDICTION_DEFINITION = "TAE_M062X + predicted_residual"


def _paths(config: RunConfig) -> dict[str, Path]:
    return {
        "train_main": config.input_path("dl_main"),
        "train_gcn0": config.input_path("dl_gcn0"),
        "train_g0g0": config.input_path("dl_g0g0"),
        "pred_main": config.input_path("fd_main"),
        "pred_gcn0": config.input_path("fd_gcn0"),
        "pred_g0g0": config.input_path("fd_g0g0"),
        "rare": config.input_path("dl_rare_struids"),
        "exclude": config.input_path("fd_exclude_struids"),
        "uncovered": config.input_path("fd_uncovered_struids"),
        "gcn0_vocabulary": config.input_path("gcn0_vocabulary"),
        "g0g0_vocabulary": config.input_path("g0g0_vocabulary"),
        "output": config.output_dir("transfer"),
    }


def required_inputs(config: RunConfig) -> dict[str, Path]:
    paths = _paths(config)
    return {
        "dl_main": paths["train_main"],
        "dl_gcn0": paths["train_gcn0"],
        "dl_g0g0": paths["train_g0g0"],
        "fd_main": paths["pred_main"],
        "fd_gcn0": paths["pred_gcn0"],
        "fd_g0g0": paths["pred_g0g0"],
        "dl_rare_struids": paths["rare"],
        "fd_exclude_struids": paths["exclude"],
        "fd_uncovered_struids": paths["uncovered"],
        "gcn0_vocabulary": paths["gcn0_vocabulary"],
        "g0g0_vocabulary": paths["g0g0_vocabulary"],
    }


def run(config: RunConfig) -> dict[str, Path]:
    paths = _paths(config)
    output_dir = paths["output"]
    output_dir.mkdir(parents=True, exist_ok=True)
    id_column = config.column("struid")
    training = load_delta_dataset(
        main_csv=paths["train_main"],
        gcn0_csv=paths["train_gcn0"],
        g0g0_csv=paths["train_g0g0"],
        gcn0_vocabulary=paths["gcn0_vocabulary"],
        g0g0_vocabulary=paths["g0g0_vocabulary"],
        id_column=id_column,
        label="DL-W1F12 transfer training",
        target_column=config.column("dl_tae_ccm"),
        lower_level_column=config.column("dl_tae_m062x"),
        target_scale=config.kcal_per_hartree,
        lower_level_scale=config.kcal_per_hartree,
    )
    # Finish DL CV before allocating the much larger FD prediction matrix.
    fit = validate_and_fit(
        training,
        task="transfer",
        target_definition=TARGET_DEFINITION,
        prediction_definition=PREDICTION_DEFINITION,
        rare_struids_path=paths["rare"],
        h2_struid=config.h2_struid,
        alpha_grid=config.alpha_grid,
        outer_folds=config.outer_folds,
        inner_folds=config.inner_folds,
        seed=config.seed,
        verbose=False,
    )
    excluded_fd = load_fd_exclusions(paths["exclude"])
    external = predict_external_dataset(
        model=fit.model,
        main_csv=paths["pred_main"],
        gcn0_csv=paths["pred_gcn0"],
        g0g0_csv=paths["pred_g0g0"],
        gcn0_vocabulary=paths["gcn0_vocabulary"],
        g0g0_vocabulary=paths["g0g0_vocabulary"],
        id_column=id_column,
        label="FD25CC-E transfer set",
        lower_level_column=config.column("fd_tae_m062x"),
        lower_level_scale=config.kcal_per_hartree,
        target_column=config.column("fd_tae_ccsdt"),
        target_scale=config.kcal_per_hartree,
        excluded_struids=excluded_fd,
    )
    predicted_residual = external.predicted_residual
    prediction = reconstruct_high_level(external.lower_level, predicted_residual)
    if external.y_true is None:
        raise RuntimeError("transfer task requires external reference energies")
    y_true = external.y_true
    raw_metrics = regression_metrics(y_true, external.lower_level)
    delta_metrics = regression_metrics(y_true, prediction)
    uncovered_set = set(
        load_int_list(paths["uncovered"], "uncovered-GCN0-GCN0 struid list")
    )
    unknown = sorted(uncovered_set - set(external.all_struids))
    if unknown:
        raise ValueError(f"uncovered struids are absent from FD25CC-E: {unknown[:10]}")
    is_uncovered = np.isin(external.struids, list(uncovered_set))
    uncovered_metrics = subset_error_metrics(y_true, prediction, is_uncovered)
    covered_metrics = subset_error_metrics(y_true, prediction, ~is_uncovered)
    error = prediction - y_true
    is_outlier = np.abs(error) > config.outlier_threshold

    predictions_path = output_dir / "external_predictions.csv"
    pd.DataFrame(
        {
            "struid": external.struids,
            "reference_TAE_CCSD(T)_kcal_mol": y_true,
            "baseline_TAE_M062X_kcal_mol": external.lower_level,
            "predicted_TAE_CCSD(T)_kcal_mol": prediction,
            "error_kcal_mol": error,
            "coverage": np.where(is_uncovered, "Uncovered", "Covered"),
        }
    ).to_csv(predictions_path, index=False)

    figure_path = output_dir / "transfer.png"
    plt.figure(figsize=(8, 6))
    plt.scatter(prediction[~is_uncovered], y_true[~is_uncovered], alpha=0.35, s=5, label="Covered")
    plt.scatter(prediction[is_uncovered], y_true[is_uncovered], alpha=0.5, s=5, label="Uncovered")
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "k--", lw=2)
    plt.xlabel("Predicted CCSD(T) TAE (kcal/mol)")
    plt.ylabel("Reference CCSD(T) TAE (kcal/mol)")
    plt.title("M06-2X to CCSD(T) external transfer evaluation")
    plt.legend()
    plt.text(
        0.03,
        0.97,
        f"MAE = {delta_metrics['mae']:.3f} kcal/mol\nRMSE = {delta_metrics['rmse']:.3f} kcal/mol",
        transform=plt.gca().transAxes,
        va="top",
    )
    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close()

    summary = nested_fit_metrics_summary(
        "transfer",
        fit.validation_report,
        fit.training_metrics,
        training_sample_count=training.struids.size,
    )
    summary.update(
        {
            "target_definition": TARGET_DEFINITION,
            "prediction_definition": PREDICTION_DEFINITION,
            "external_test": {
                "evaluation_type": "external_test",
                "dataset": "FD25CC-E",
                "sample_count": int(external.struids.size),
                **mae_rmse(delta_metrics),
                "raw_baseline": mae_rmse(raw_metrics),
                "covered_subset": (
                    {"count": 0, "mae": None, "rmse": None}
                    if covered_metrics is None
                    else covered_metrics
                ),
                "uncovered_subset": (
                    {"count": 0, "mae": None, "rmse": None}
                    if uncovered_metrics is None
                    else uncovered_metrics
                ),
                "outlier_threshold_kcal_mol": config.outlier_threshold,
                "outlier_count": int(np.count_nonzero(is_outlier)),
            },
            "prediction_output": {
                "file": predictions_path.name,
                "scope": "external_test_fd25cc_e",
            },
        }
    )
    outputs = write_fit_artifacts(
        fit,
        training,
        output_dir,
        task="transfer",
        target_definition=TARGET_DEFINITION,
        prediction_definition=PREDICTION_DEFINITION,
    )
    outputs.update(
        {
            "summary": write_json(output_dir / "summary.json", summary),
            "predictions": predictions_path,
            "figure": figure_path,
        }
    )
    print(f"Transfer task completed. Results saved to {output_dir}")
    return outputs
