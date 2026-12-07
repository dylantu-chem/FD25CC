"""Partially regularized linear regression used by the paperV5 workflows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def _validated_xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float).reshape(-1)
    if x_array.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {x_array.shape}")
    if x_array.shape[0] == 0 or x_array.shape[1] == 0:
        raise ValueError("X must contain at least one sample and one feature")
    if x_array.shape[0] != y_array.size:
        raise ValueError(
            f"X has {x_array.shape[0]} samples but y has {y_array.size} values"
        )
    if not np.isfinite(x_array).all() or not np.isfinite(y_array).all():
        raise ValueError("X and y must contain only finite numeric values")
    return x_array, y_array


def _validated_regularized_indices(
    indices: Sequence[int], n_features: int
) -> np.ndarray:
    raw_indices = list(indices)
    if any(
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        for index in raw_indices
    ):
        raise ValueError("reg_features_idx must contain integer column indices")
    values = np.asarray(raw_indices, dtype=int).reshape(-1)
    if values.size != np.unique(values).size:
        raise ValueError("reg_features_idx must not contain duplicate indices")
    if np.any(values < 0) or np.any(values >= n_features):
        raise ValueError(
            f"reg_features_idx must be between 0 and {n_features - 1}, "
            f"got {values.tolist()}"
        )
    return values


@dataclass(frozen=True)
class PreparedRidgeTraining:
    """One training fold only; reusable across alpha, never across folds."""

    x_scaled: np.ndarray
    y_centered: np.ndarray
    scaler: StandardScaler
    y_mean: float


def prepare_ridge_training(x, y) -> PreparedRidgeTraining:
    x_array, y_array = _validated_xy(x, y)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_array)
    y_mean = float(np.mean(y_array))
    y_centered = y_array - y_mean
    x_scaled.setflags(write=False)
    y_centered.setflags(write=False)
    return PreparedRidgeTraining(x_scaled, y_centered, scaler, y_mean)


class PartialRidgeRegression:
    """Apply L2 regularization only to selected standardized feature columns."""

    def __init__(
        self,
        reg_features_idx: Sequence[int],
        alpha: float,
    ):
        self.reg_features_idx = reg_features_idx
        self.alpha = alpha

    def fit(self, x, y):
        return self._fit_prepared(prepare_ridge_training(x, y))

    def _fit_prepared(self, prepared: PreparedRidgeTraining):
        """Reuse training-local preprocessing, retaining the original LS solver."""
        n_samples, n_features = prepared.x_scaled.shape
        self.reg_features_idx_ = _validated_regularized_indices(
            self.reg_features_idx, n_features
        )
        self.alpha_ = float(self.alpha)
        if not np.isfinite(self.alpha_) or self.alpha_ < 0.0:
            raise ValueError("alpha must be finite and non-negative")

        self.scaler_X = prepared.scaler
        self.y_mean = prepared.y_mean
        # Allocate the augmented system once, without a separate dense penalty.
        x_augmented = np.zeros((n_samples + self.reg_features_idx_.size, n_features))
        x_augmented[:n_samples] = prepared.x_scaled
        if self.reg_features_idx_.size:
            x_augmented[
                n_samples + np.arange(self.reg_features_idx_.size), self.reg_features_idx_
            ] = np.sqrt(self.alpha_)
        y_augmented = np.zeros(n_samples + self.reg_features_idx_.size)
        y_augmented[:n_samples] = prepared.y_centered
        # This augmented buffer is private to this fit and may be reused by
        # sklearn; no caller-owned/prepared data is passed with copy_X=False.
        coefficients_scaled = LinearRegression(fit_intercept=False, copy_X=False).fit(
            x_augmented, y_augmented
        ).coef_

        self.coef_ = (coefficients_scaled / self.scaler_X.scale_).reshape(1, -1)
        self.intercept_ = np.asarray(
            [self.y_mean - float(np.dot(self.coef_[0], self.scaler_X.mean_))]
        )
        self.n_features_in_ = n_features
        return self

    def predict(self, x) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        x_array = np.asarray(x, dtype=float)
        if x_array.ndim != 2 or x_array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have shape (n_samples, {self.n_features_in_}), "
                f"got {x_array.shape}"
            )
        # Keep validation temporaries bounded for full FD prediction matrices.
        result = np.empty((len(x_array), 1), dtype=float)
        for start in range(0, len(x_array), 8192):
            block = x_array[start:start + 8192]
            if not np.isfinite(block).all():
                raise ValueError("X must contain only finite numeric values")
            result[start:start + len(block), 0] = block @ self.coef_[0] + self.intercept_[0]
        return result

    def score(self, x, y) -> float:
        _, y_array = _validated_xy(x, y)
        predicted = self.predict(x).reshape(-1)
        residual_sum_squares = float(np.sum(np.square(y_array - predicted)))
        total_sum_squares = float(np.sum(np.square(y_array - np.mean(y_array))))
        return 0.0 if total_sum_squares == 0.0 else 1.0 - residual_sum_squares / total_sum_squares
