"""Shared data assembly, validation, and fitting for delta-learning tasks."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
from pathlib import Path
from typing import Sequence

import numpy as np

from core.data import (
    ensure_feature_names,
    load_aligned_features,
    load_g0g0_columns,
    load_gcn0_columns,
    load_feature_matrix_into,
    iter_feature_blocks,
    read_main_table,
    validate_numeric_columns,
    validate_selected_struids,
    write_json,
)
from core.metrics import regression_metrics
from core.execution import cached_training_features
from core.partial_ridge import PartialRidgeRegression
from core.validation import build_validation_report, exclude_struids, paper_cv_exclusions


@dataclass(frozen=True)
class DeltaDataset:
    x: np.ndarray
    residual_target: np.ndarray
    lower_level: np.ndarray
    struids: np.ndarray
    feature_names: tuple[str, ...]
    gcn0_feature_count: int

    @property
    def regularized_feature_indices(self) -> tuple[int, ...]:
        return tuple(range(self.gcn0_feature_count, self.x.shape[1]))

    @property
    def high_level(self) -> np.ndarray:
        return self.lower_level + self.residual_target

    def subset(self, mask) -> "DeltaDataset":
        selected = np.asarray(mask, dtype=bool).reshape(-1)
        if selected.size != self.struids.size or not np.any(selected):
            raise ValueError("subset mask must align with the dataset and retain samples")
        return DeltaDataset(
            x=self.x[selected],
            residual_target=self.residual_target[selected],
            lower_level=self.lower_level[selected],
            struids=self.struids[selected],
            feature_names=self.feature_names,
            gcn0_feature_count=self.gcn0_feature_count,
        )


@dataclass(frozen=True)
class ExternalDataset:
    x: np.ndarray
    lower_level: np.ndarray
    y_true: np.ndarray | None
    struids: np.ndarray
    all_struids: np.ndarray
    excluded_struids: tuple[int, ...]


@dataclass(frozen=True)
class ExternalPrediction:
    predicted_residual: np.ndarray
    lower_level: np.ndarray
    y_true: np.ndarray | None
    struids: np.ndarray
    all_struids: np.ndarray
    excluded_struids: tuple[int, ...]


@dataclass(frozen=True)
class DeltaFitResult:
    model: PartialRidgeRegression
    selected_alpha: float
    validation_report: dict
    training_metrics: dict
    cv_sample_count: int
    excluded_struids: tuple[int, ...]
    training_predicted_residual: np.ndarray


def reconstruct_high_level(lower_level, predicted_residual) -> np.ndarray:
    """Add an aligned predicted residual to its lower-level baseline."""

    lower = np.asarray(lower_level, dtype=float).reshape(-1)
    residual = np.asarray(predicted_residual, dtype=float).reshape(-1)
    if (
        lower.shape != residual.shape
        or not np.isfinite(lower).all()
        or not np.isfinite(residual).all()
    ):
        raise ValueError(
            "lower-level values and predicted residuals must be finite and aligned"
        )
    return lower + residual


def load_delta_dataset(
    *,
    main_csv: Path,
    gcn0_csv: Path,
    g0g0_csv: Path,
    gcn0_vocabulary: Path,
    g0g0_vocabulary: Path,
    id_column: str,
    label: str,
    target_column: str,
    lower_level_column: str,
    target_scale: float,
    lower_level_scale: float,
) -> DeltaDataset:
    required = (target_column, lower_level_column)
    main = read_main_table(
        main_csv, required, f"{label} main table", id_column=id_column, select_columns=True
    )
    validate_numeric_columns(main, required, f"{label} energy columns")
    gcn0_columns = load_gcn0_columns(gcn0_vocabulary)
    g0g0_columns = load_g0g0_columns(g0g0_vocabulary)
    feature_names = (*gcn0_columns, *g0g0_columns)
    ensure_feature_names(feature_names, len(feature_names))
    def assemble():
        # Match the former pandas/column_stack Fortran layout, which also
        # preserves scaler reduction and LAPACK roundoff in frozen fixtures.
        values = np.empty((len(main), len(feature_names)), dtype=np.float64, order="F")
        width0 = len(gcn0_columns)
        load_feature_matrix_into(main, gcn0_csv, f"{label} GCN0 descriptors", gcn0_columns,
                                 id_column=id_column, out=values[:, :width0])
        load_feature_matrix_into(main, g0g0_csv, f"{label} GCN0-GCN0 descriptors", g0g0_columns,
                                 id_column=id_column, out=values[:, width0:])
        return values
    x = cached_training_features((gcn0_csv, g0g0_csv, gcn0_vocabulary, g0g0_vocabulary),
                                 feature_names, main["struid"].to_numpy(dtype=np.int64), id_column, assemble)
    target = main[target_column].to_numpy(dtype=float) * float(target_scale)
    lower = main[lower_level_column].to_numpy(dtype=float) * float(lower_level_scale)
    residual = target - lower
    return DeltaDataset(
        x=x,
        residual_target=residual,
        lower_level=lower,
        struids=main["struid"].to_numpy(dtype=int),
        feature_names=feature_names,
        gcn0_feature_count=len(gcn0_columns),
    )


def load_external_dataset(
    *,
    main_csv: Path,
    gcn0_csv: Path,
    g0g0_csv: Path,
    gcn0_vocabulary: Path,
    g0g0_vocabulary: Path,
    id_column: str,
    label: str,
    lower_level_column: str,
    lower_level_scale: float,
    target_column: str | None = None,
    target_scale: float = 1.0,
    excluded_struids: Sequence[int] = (),
    selected_struids: Sequence[int] | None = None,
    max_matrix_mib: float = 2048,
) -> ExternalDataset:
    main, gcn0_columns, g0g0_columns, feature_names, keep, excluded = _external_metadata(
        main_csv=main_csv, gcn0_vocabulary=gcn0_vocabulary, g0g0_vocabulary=g0g0_vocabulary,
        id_column=id_column, label=label, lower_level_column=lower_level_column,
        target_column=target_column, excluded_struids=excluded_struids, selected_struids=selected_struids,
    )
    output_ids = main.loc[keep, "struid"].to_numpy(dtype=int)
    matrix_bytes = len(output_ids) * len(feature_names) * 8
    if not np.isfinite(max_matrix_mib) or max_matrix_mib <= 0:
        raise ValueError("max_matrix_mib must be positive and finite")
    if matrix_bytes > max_matrix_mib * 1024**2:
        raise MemoryError("external feature matrix exceeds the reviewed payload budget")
    x = np.empty((len(output_ids), len(feature_names)), dtype=float)
    width0 = len(gcn0_columns)
    load_feature_matrix_into(
        main, gcn0_csv, f"{label} GCN0 descriptors", gcn0_columns,
        id_column=id_column, selected_struids=output_ids, out=x[:, :width0],
    )
    load_feature_matrix_into(
        main, g0g0_csv, f"{label} GCN0-GCN0 descriptors", g0g0_columns,
        id_column=id_column, selected_struids=output_ids, out=x[:, width0:],
    )
    lower, target = _external_energies(main, keep, lower_level_column, lower_level_scale, target_column, target_scale)
    return ExternalDataset(x, lower, target, output_ids, main["struid"].to_numpy(dtype=int), excluded)


def _external_metadata(*, main_csv, gcn0_vocabulary, g0g0_vocabulary, id_column, label,
                       lower_level_column, target_column, excluded_struids, selected_struids):
    required = (lower_level_column,) if target_column is None else (
        lower_level_column,
        target_column,
    )
    main = read_main_table(
        main_csv, required, f"{label} main table", id_column=id_column, select_columns=True
    )
    validate_numeric_columns(main, required, f"{label} energy columns")
    gcn0_columns = load_gcn0_columns(gcn0_vocabulary)
    g0g0_columns = load_g0g0_columns(g0g0_vocabulary)
    feature_names = (*gcn0_columns, *g0g0_columns)
    ensure_feature_names(feature_names, len(feature_names))

    excluded = tuple(int(value) for value in excluded_struids)
    unknown = sorted(set(excluded) - set(main["struid"]))
    if unknown:
        raise ValueError(f"excluded struids are absent from {label}: {unknown[:10]}")
    keep = ~main["struid"].isin(excluded).to_numpy()
    if selected_struids is not None:
        selected = validate_selected_struids(selected_struids).tolist()
        unavailable = sorted(set(selected) - set(main.loc[keep, "struid"]))
        if len(selected) != len(set(selected)) or unavailable:
            raise ValueError(f"requested FD structures are duplicated, missing or excluded: {unavailable[:10]}")
        keep &= main["struid"].isin(selected).to_numpy()
    return main, gcn0_columns, g0g0_columns, feature_names, keep, excluded


def _external_energies(main, keep, lower_level_column, lower_level_scale, target_column, target_scale):
    lower = main[lower_level_column].to_numpy(dtype=float)[keep] * float(lower_level_scale)
    target = None
    if target_column is not None:
        target = main[target_column].to_numpy(dtype=float)[keep] * float(target_scale)
    return lower, target


def predict_external_dataset(*, model, main_csv, gcn0_csv, g0g0_csv, gcn0_vocabulary,
                             g0g0_vocabulary, id_column, label, lower_level_column,
                             lower_level_scale, target_column=None, target_scale=1.0,
                             excluded_struids=(), selected_struids=None, chunk_rows=2048,
                             max_buffer_mib=128):
    """Retain only GCN0 and stream G0G0 into complete, bounded prediction blocks.

    Both CSVs may have different arbitrary row/column orders. Using whole
    feature rows preserves the original raw-unit model.predict operation,
    instead of summing separately rounded GCN0 and G0G0 dot products.
    The retained GCN0 block (~45 MiB for 191850 x 31) is not a full FD matrix.
    Numeric-buffer budget is not a process RSS bound.
    """
    main, columns0, columns00, features, keep, excluded = _external_metadata(
        main_csv=main_csv, gcn0_vocabulary=gcn0_vocabulary, g0g0_vocabulary=g0g0_vocabulary,
        id_column=id_column, label=label, lower_level_column=lower_level_column,
        target_column=target_column, excluded_struids=excluded_struids, selected_struids=selected_struids,
    )
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("prediction chunk_rows must be a positive integer")
    if not np.isfinite(max_buffer_mib) or max_buffer_mib <= 0:
        raise ValueError("prediction buffer budget must be positive and finite")
    chunk_rows = min(chunk_rows, max(1, 64 * 1024**2 // (len(features) * 8)))
    ids = main.loc[keep, "struid"].to_numpy(dtype=np.int64)
    # Includes final prediction vector and several simultaneous numeric chunks,
    # but not pandas/Python index objects or native-library startup overhead.
    estimate = 8 * (len(ids) * (len(columns0) + 1) + chunk_rows * (len(features) + 3 * max(len(columns0), len(columns00))))
    if estimate > max_buffer_mib * 1024**2:
        raise MemoryError("external streaming numeric buffers exceed the reviewed budget")
    x0 = np.empty((len(ids), len(columns0)), dtype=np.float64)
    load_feature_matrix_into(main, gcn0_csv, f"{label} GCN0 descriptors", columns0,
                             id_column=id_column, selected_struids=ids, out=x0, chunk_rows=chunk_rows)
    predicted = np.empty(len(ids), dtype=np.float64)
    blocks = iter_feature_blocks(main, g0g0_csv, f"{label} GCN0-GCN0 descriptors", columns00,
                                 id_column=id_column, selected_struids=ids, chunk_rows=chunk_rows)
    with closing(blocks):
        for positions, values in blocks:
            block = np.empty((len(positions), len(features)), dtype=np.float64)
            block[:, :len(columns0)] = x0[positions]
            block[:, len(columns0):] = values
            result = np.asarray(model.predict(block), dtype=np.float64).reshape(-1)
            if result.size != len(positions) or not np.isfinite(result).all():
                raise ValueError("external model prediction must be finite and aligned")
            predicted[positions] = result
            del block, result, values
    lower, target = _external_energies(main, keep, lower_level_column, lower_level_scale, target_column, target_scale)
    return ExternalPrediction(predicted, lower, target, ids, main["struid"].to_numpy(dtype=np.int64), excluded)


def validate_and_fit(
    dataset: DeltaDataset,
    *,
    task: str,
    target_definition: str,
    prediction_definition: str,
    rare_struids_path: Path,
    h2_struid: int,
    alpha_grid: Sequence[float],
    outer_folds: int,
    inner_folds: int,
    seed: int,
    verbose: bool = True,
) -> DeltaFitResult:
    excluded = paper_cv_exclusions(
        rare_struids_path, h2_struid, dataset.struids
    )
    x_cv, residual_cv, lower_cv, struids_cv, _ = exclude_struids(
        dataset.x,
        dataset.residual_target,
        dataset.lower_level,
        dataset.struids,
        excluded,
    )
    if verbose:
        print(
            f"Prepared {dataset.struids.size} molecules; validation uses "
            f"{struids_cv.size} after excluding {len(excluded)}"
        )
    report = build_validation_report(
        x_cv,
        residual_cv,
        lower_cv,
        struids_cv,
        dataset.regularized_feature_indices,
        alpha_grid,
        task=task,
        target_definition=target_definition,
        prediction_definition=prediction_definition,
        excluded_struids=excluded,
        outer_splits=outer_folds,
        inner_splits=inner_folds,
        random_state=seed,
        verbose=verbose,
    )
    selected_alpha = float(report["production_alpha_selection"]["selected_alpha"])
    model = PartialRidgeRegression(
        dataset.regularized_feature_indices, alpha=selected_alpha
    ).fit(dataset.x, dataset.residual_target)
    if verbose:
        print(f"Production alpha selected independently for this task: {selected_alpha:g}")
    predicted_residual = model.predict(dataset.x).reshape(-1)
    predicted_high = reconstruct_high_level(
        dataset.lower_level, predicted_residual
    )
    training_metrics = {
        "selected_alpha": selected_alpha,
        "target_definition": "high_level_minus_lower_level",
        "raw_model": regression_metrics(dataset.high_level, dataset.lower_level),
        "delta_model": regression_metrics(dataset.high_level, predicted_high),
        "residual_fit": regression_metrics(
            dataset.residual_target, predicted_residual
        ),
    }
    return DeltaFitResult(
        model=model,
        selected_alpha=selected_alpha,
        validation_report=report,
        training_metrics=training_metrics,
        cv_sample_count=int(struids_cv.size),
        excluded_struids=tuple(excluded),
        training_predicted_residual=predicted_residual,
    )


def write_model_artifact(
    model,
    feature_names: Sequence[str],
    output_dir: Path,
    *,
    task: str,
    model_type: str,
    target_definition: str,
    prediction_definition: str,
    unit: str = "kcal/mol",
    selected_alpha: float | None = None,
    regularized_feature_indices: Sequence[int] = (),
) -> Path:
    """Write a portable linear-model definition in raw feature units."""

    coefficients = np.asarray(model.coef_, dtype=float).reshape(-1)
    ensure_feature_names(feature_names, coefficients.size)
    intercept = float(np.asarray(model.intercept_, dtype=float).reshape(-1)[0])
    regularized = [int(index) for index in regularized_feature_indices]
    if any(index < 0 or index >= coefficients.size for index in regularized):
        raise ValueError("regularized feature index is outside the model feature range")
    payload = {
        "task": task,
        "model_type": model_type,
        "unit": unit,
        "target_definition": target_definition,
        "prediction_definition": prediction_definition,
        "selected_alpha": None if selected_alpha is None else float(selected_alpha),
        "feature_order": list(feature_names),
        "regularized_feature_indices": regularized,
        "coefficients": coefficients.tolist(),
        "intercept": intercept,
    }
    return write_json(output_dir / "model.json", payload)


def write_fit_artifacts(
    result: DeltaFitResult,
    dataset: DeltaDataset,
    output_dir: Path,
    *,
    task: str,
    target_definition: str,
    prediction_definition: str,
) -> dict[str, Path]:
    """Write the common model and detailed validation files."""

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = write_model_artifact(
        result.model,
        dataset.feature_names,
        output_dir,
        task=task,
        model_type="partial_ridge_regression",
        target_definition=target_definition,
        prediction_definition=prediction_definition,
        selected_alpha=result.selected_alpha,
        regularized_feature_indices=dataset.regularized_feature_indices,
    )
    return {
        "model": model_path,
        "validation": write_json(
            output_dir / "validation.json", result.validation_report
        ),
    }
