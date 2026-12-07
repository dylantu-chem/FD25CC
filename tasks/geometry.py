"""Quantify the CC-M to CC-B geometry-protocol difference."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.config import RunConfig
from core.data import write_json
from core.delta import (
    load_delta_dataset,
    reconstruct_high_level,
    validate_and_fit,
    write_fit_artifacts,
)
from core.reporting import nested_fit_metrics_summary


TARGET_DEFINITION = "E_CCB - E_CCM"
PREDICTION_DEFINITION = "E_CCM + predicted_residual"


def _paths(config: RunConfig) -> dict[str, Path]:
    return {
        "main": config.input_path("dl_main"),
        "gcn0": config.input_path("dl_gcn0"),
        "g0g0": config.input_path("dl_g0g0"),
        "rare": config.input_path("dl_rare_struids"),
        "gcn0_vocabulary": config.input_path("gcn0_vocabulary"),
        "g0g0_vocabulary": config.input_path("g0g0_vocabulary"),
        "output": config.output_dir("geometry"),
    }


def required_inputs(config: RunConfig) -> dict[str, Path]:
    paths = _paths(config)
    return {
        "dl_main": paths["main"],
        "dl_gcn0": paths["gcn0"],
        "dl_g0g0": paths["g0g0"],
        "dl_rare_struids": paths["rare"],
        "gcn0_vocabulary": paths["gcn0_vocabulary"],
        "g0g0_vocabulary": paths["g0g0_vocabulary"],
    }


def run(config: RunConfig) -> dict[str, Path]:
    paths = _paths(config)
    output_dir = paths["output"]
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_delta_dataset(
        main_csv=paths["main"],
        gcn0_csv=paths["gcn0"],
        g0g0_csv=paths["g0g0"],
        gcn0_vocabulary=paths["gcn0_vocabulary"],
        g0g0_vocabulary=paths["g0g0_vocabulary"],
        id_column=config.column("struid"),
        label="DL-W1F12 geometry",
        target_column=config.column("dl_e_ccb"),
        lower_level_column=config.column("dl_e_ccm"),
        target_scale=config.kcal_per_hartree,
        lower_level_scale=config.kcal_per_hartree,
    )
    fit = validate_and_fit(
        dataset,
        task="geometry",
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
    predicted_residual = fit.training_predicted_residual
    prediction = reconstruct_high_level(dataset.lower_level, predicted_residual)
    error = prediction - dataset.high_level
    is_outlier = np.abs(error) > config.outlier_threshold

    predictions_path = output_dir / "training_predictions.csv"
    pd.DataFrame(
        {
            "struid": dataset.struids,
            "reference_E_CCB_kcal_mol": dataset.high_level,
            "baseline_E_CCM_kcal_mol": dataset.lower_level,
            "predicted_E_CCB_kcal_mol": prediction,
            "error_kcal_mol": error,
        }
    ).to_csv(predictions_path, index=False)

    figure_path = output_dir / "geometry.png"
    plt.figure(figsize=(8, 6))
    limits = [
        min(dataset.residual_target.min(), predicted_residual.min()),
        max(dataset.residual_target.max(), predicted_residual.max()),
    ]
    plt.scatter(predicted_residual, dataset.residual_target, alpha=0.5, s=5)
    plt.plot(limits, limits, "k--", lw=2)
    plt.xlabel("Predicted residual (kcal/mol)")
    plt.ylabel("Reference E_CCB - E_CCM (kcal/mol)")
    plt.title("CC-M to CC-B residual fit (training set)")
    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close()

    summary = nested_fit_metrics_summary(
        "geometry",
        fit.validation_report,
        fit.training_metrics,
        training_sample_count=dataset.struids.size,
    )
    summary.update(
        {
            "target_definition": TARGET_DEFINITION,
            "prediction_definition": PREDICTION_DEFINITION,
            "prediction_output": {
                "file": predictions_path.name,
                "scope": "production_model_training_set",
            },
        }
    )
    summary["production_training_fit"].update(
        {
            "outlier_threshold_kcal_mol": config.outlier_threshold,
            "outlier_count": int(np.count_nonzero(is_outlier)),
        }
    )
    outputs = write_fit_artifacts(
        fit,
        dataset,
        output_dir,
        task="geometry",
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
    print(f"Geometry task completed. Results saved to {output_dir}")
    return outputs
