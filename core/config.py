"""Strict configuration for explicit publication-workflow inputs and columns."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from core.constants import (
    CODE_DIR,
    DEFAULT_ALPHA_GRID,
    DEFAULT_CV_SEED,
    DEFAULT_CV_SPLITS,
    H2_STRUID,
)


DEFAULT_CONFIG_PATH = CODE_DIR / "config.json"
DEFAULTS: dict[str, dict[str, Any]] = {
    "paths": {
        "output_root": "./results",
    },
    "inputs": {
        "dl_main": "data/DL-W1F12.csv",
        "dl_gcn0": "prepared/dl_counts/gcn0_str.csv",
        "dl_g0g0": "prepared/dl_counts/G0G0_str.csv",
        "dl_rare_struids": "prepared/dl_rare_struids.json",
        "holdout_train_struids": None,
        "holdout_test_struids": None,
        "fd_main": "prepared/fd_main.csv",
        "fd_gcn0": "prepared/fd_counts/gcn0_str.csv",
        "fd_g0g0": "prepared/fd_counts/G0G0_str.csv",
        "fd_gcn1": "prepared/fd_counts/GCN1_str.csv",
        "fd_exclude_struids": "prepared/fd_exclude_struids.json",
        "fd_uncovered_struids": "prepared/fd_uncovered_struids.json",
        "fd_holdout_pairs": "data/FD_DL_best_pairs.csv",
        "holdout_reference": "data/DL-W1F12.csv",
        "gcn0_vocabulary": "./gcn_lib/GCN0_lib.pkl",
        "g0g0_vocabulary": "./gcn_lib/GCN0_GCN0H_lib.pkl",
        "gcn1_vocabulary": "./gcn_lib/GCN1_lib.json",
    },
    "columns": {
        "struid": "struid",
        "dl_e_ccm": "E_CCM",
        "dl_e_ccb": "E_CCB",
        "dl_tae_m062x": "TAE_M062X",
        "dl_tae_ccm": "TAE_CCM",
        "dl_tae_w1f12": "TAE_W1-F12",
        "fd_e_m062x": "E_M062X",
        "fd_e_ccsdt": "E_CCSD(T)",
        "fd_tae_m062x": "TAE_M062X",
        "fd_tae_ccsdt": "TAE_CCSD(T)",
        "pair_dl_struid": "dl_struid",
        "pair_fd_struid": "best_fd_struid",
        "pair_rmsd_angstrom": "rmsd_heavy_A",
        "pair_status": "status",
        "pair_retained_in_training": "retained_in_holdout_training",
    },
}


def _merge_strict(defaults: Mapping[str, Any], overrides: Mapping[str, Any], prefix=""):
    result = copy.deepcopy(dict(defaults))
    for key, value in overrides.items():
        location = f"{prefix}.{key}" if prefix else key
        if key not in defaults:
            raise ValueError(f"unknown configuration key: {location}")
        default = defaults[key]
        if isinstance(default, Mapping):
            if not isinstance(value, Mapping):
                raise ValueError(f"configuration section {location} must be an object")
            result[key] = _merge_strict(default, value, location)
        else:
            result[key] = value
    return result


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


@dataclass(frozen=True)
class RunConfig:
    values: dict[str, dict[str, Any]]
    source_path: Path | None
    base_dir: Path

    def _resolve_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.base_dir / path).resolve()

    def input_path(self, key: str) -> Path:
        try:
            value = self.values["inputs"][key]
        except KeyError as exc:
            raise ValueError(f"unknown input mapping: {key}") from exc
        return self._resolve_path(value)

    def column(self, key: str) -> str:
        try:
            return str(self.values["columns"][key])
        except KeyError as exc:
            raise ValueError(f"unknown column mapping: {key}") from exc

    @property
    def output_root(self) -> Path:
        return self._resolve_path(self.values["paths"]["output_root"])

    def output_dir(self, task: str) -> Path:
        return self.output_root / task

    @property
    def labels_csv(self) -> Path:
        return self.output_dir("labels") / "FD25CC-E_W1F12.csv"

    @property
    def h2_struid(self) -> int:
        return H2_STRUID

    @property
    def alpha_grid(self) -> tuple[float, ...]:
        return DEFAULT_ALPHA_GRID

    @property
    def outer_folds(self) -> int:
        return DEFAULT_CV_SPLITS

    @property
    def inner_folds(self) -> int:
        return DEFAULT_CV_SPLITS

    @property
    def seed(self) -> int:
        return DEFAULT_CV_SEED

    @property
    def kcal_per_hartree(self) -> float:
        from core.constants import KCAL_PER_HARTREE

        return KCAL_PER_HARTREE

    @property
    def outlier_threshold(self) -> float:
        return 30.0

    @property
    def rmsd_threshold(self) -> float:
        from core.constants import SAME_CONFORMER_RMSD_ANGSTROM

        return SAME_CONFORMER_RMSD_ANGSTROM

    def validation_parameters(self) -> dict[str, Any]:
        return {
            "alpha_grid": list(self.alpha_grid),
            "outer_cv_splits": self.outer_folds,
            "inner_cv_splits": self.inner_folds,
            "cv_seed": self.seed,
            "h2_struid": self.h2_struid,
        }

    def public_parameters(self) -> dict[str, Any]:
        return {
            "columns": dict(self.values["columns"]),
            "validation": self.validation_parameters(),
            "energy_input_unit": "hartree",
            "evaluation_unit": "kcal/mol",
            "kcal_per_hartree": self.kcal_per_hartree,
        }


def load_config(path: Path | str | None = None) -> RunConfig:
    requested = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    source_path: Path | None
    overrides: Mapping[str, Any]
    if requested.is_file():
        source_path = requested.resolve()
        with source_path.open(encoding="utf-8") as handle:
            overrides = json.load(handle)
        if not isinstance(overrides, Mapping):
            raise ValueError("configuration root must be a JSON object")
        base_dir = source_path.parent
    elif path is not None:
        raise FileNotFoundError(f"configuration file not found: {requested.resolve()}")
    else:
        source_path = None
        overrides = {}
        base_dir = CODE_DIR

    values = _merge_strict(DEFAULTS, overrides)
    values["paths"]["output_root"] = _nonempty_string(
        values["paths"]["output_root"], "paths.output_root"
    )
    for key, value in values["inputs"].items():
        if key in ("holdout_train_struids", "holdout_test_struids") and value is None:
            continue
        values["inputs"][key] = _nonempty_string(value, f"inputs.{key}")
    split_paths = [values["inputs"][key] for key in
                   ("holdout_train_struids", "holdout_test_struids")]
    if (split_paths[0] is None) != (split_paths[1] is None):
        raise ValueError("Both legacy holdout split paths must be supplied together")
    for key, value in values["columns"].items():
        values["columns"][key] = _nonempty_string(value, f"columns.{key}")

    id_column = values["columns"]["struid"]
    dl_columns = [
        values["columns"][key]
        for key in (
            "dl_e_ccm",
            "dl_e_ccb",
            "dl_tae_m062x",
            "dl_tae_ccm",
            "dl_tae_w1f12",
        )
    ]
    fd_columns = [
        values["columns"][key]
        for key in (
            "fd_e_m062x",
            "fd_e_ccsdt",
            "fd_tae_m062x",
            "fd_tae_ccsdt",
        )
    ]
    pair_columns = [
        values["columns"][key]
        for key in (
            "pair_dl_struid",
            "pair_fd_struid",
            "pair_rmsd_angstrom",
            "pair_status",
            "pair_retained_in_training",
        )
    ]
    for label, columns in (
        ("DL main-table", [id_column, *dl_columns]),
        ("FD main-table", [id_column, *fd_columns]),
        ("holdout pair", pair_columns),
    ):
        if len(columns) != len(set(columns)):
            raise ValueError(f"{label} column mappings must be unique")

    return RunConfig(values=values, source_path=source_path, base_dir=base_dir)
