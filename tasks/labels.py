"""Fit on all DL references and predict W1-F12 atomization energies for FD."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.config import RunConfig
from core.data import load_fd_exclusions, write_json
from core.delta import (
    load_delta_dataset,
    predict_external_dataset,
    reconstruct_high_level,
    validate_and_fit,
    write_fit_artifacts,
)
from core.reporting import nested_fit_metrics_summary


TARGET_DEFINITION = "TAE_W1-F12 - TAE_CCM"
PREDICTION_DEFINITION = "TAE_CCSD(T) + predicted_residual"


def required_inputs(config: RunConfig) -> dict[str, Path]:
    keys = (
        "dl_main", "dl_gcn0", "dl_g0g0", "fd_main", "fd_gcn0", "fd_g0g0",
        "dl_rare_struids", "fd_exclude_struids", "gcn0_vocabulary", "g0g0_vocabulary",
    )
    return {key: config.input_path(key) for key in keys}


def run(config: RunConfig) -> dict[str, Path]:
    paths = required_inputs(config)
    output_dir = config.output_dir("labels")
    output_dir.mkdir(parents=True, exist_ok=True)
    id_column = config.column("struid")
    training = load_delta_dataset(
        main_csv=paths["dl_main"],
        gcn0_csv=paths["dl_gcn0"],
        g0g0_csv=paths["dl_g0g0"],
        gcn0_vocabulary=paths["gcn0_vocabulary"],
        g0g0_vocabulary=paths["g0g0_vocabulary"],
        id_column=id_column,
        label="DL-W1F12 label training",
        target_column=config.column("dl_tae_w1f12"),
        lower_level_column=config.column("dl_tae_ccm"),
        target_scale=config.kcal_per_hartree,
        lower_level_scale=config.kcal_per_hartree,
    )
    fit = validate_and_fit(
        training,
        task="labels",
        target_definition=TARGET_DEFINITION,
        prediction_definition=PREDICTION_DEFINITION,
        rare_struids_path=paths["dl_rare_struids"],
        h2_struid=config.h2_struid,
        alpha_grid=config.alpha_grid,
        outer_folds=config.outer_folds,
        inner_folds=config.inner_folds,
        seed=config.seed,
        verbose=False,
    )
    # Do not retain the full FD prediction matrix during nested training CV.
    excluded_fd = load_fd_exclusions(paths["fd_exclude_struids"])
    external = predict_external_dataset(
        model=fit.model,
        main_csv=paths["fd_main"],
        gcn0_csv=paths["fd_gcn0"],
        g0g0_csv=paths["fd_g0g0"],
        gcn0_vocabulary=paths["gcn0_vocabulary"],
        g0g0_vocabulary=paths["g0g0_vocabulary"],
        id_column=id_column,
        label="FD25CC-E label set",
        lower_level_column=config.column("fd_tae_ccsdt"),
        lower_level_scale=config.kcal_per_hartree,
        excluded_struids=excluded_fd,
    )
    predicted_residual_kcal = external.predicted_residual
    prediction_kcal = reconstruct_high_level(
        external.lower_level, predicted_residual_kcal
    )
    pd.DataFrame(
        {
            "struid": external.struids,
            "TAE_W1-F12_Pred": prediction_kcal / config.kcal_per_hartree,
        }
    ).to_csv(config.labels_csv, index=False)

    summary = nested_fit_metrics_summary(
        "labels",
        fit.validation_report,
        fit.training_metrics,
        training_sample_count=training.struids.size,
    )
    summary.update(
        {
            "target_definition": TARGET_DEFINITION,
            "prediction_definition": PREDICTION_DEFINITION,
            "prediction_output": {
                "file": config.labels_csv.name,
                "scope": "fd25cc_e_deployment",
                "unit": "hartree",
                "sample_count": int(external.struids.size),
                "excluded_count": int(len(external.excluded_struids)),
                "excluded_struids": list(external.excluded_struids),
            },
        }
    )
    outputs = write_fit_artifacts(
        fit,
        training,
        output_dir,
        task="labels",
        target_definition=TARGET_DEFINITION,
        prediction_definition=PREDICTION_DEFINITION,
    )
    outputs["summary"] = write_json(output_dir / "summary.json", summary)
    outputs["predictions"] = config.labels_csv
    print(f"Labels task completed. Results saved to {output_dir}")
    return outputs
