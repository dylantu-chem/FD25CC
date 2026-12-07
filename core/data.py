"""Validated data loading and run-metadata helpers for publication workflows."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import pickle
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from core.constants import CODE_DIR, FD_EXCLUDED_STRUIDS


def require_file(path: Path | str, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def _checked_csv_header(path: Path | str, label: str) -> list[str]:
    resolved = require_file(path, label)
    # Check the source header before pandas disambiguates duplicate names.
    with resolved.open(encoding="utf-8-sig", newline="") as handle:
        header = next((row for row in csv.reader(handle) if row), [])
    duplicates = [name for name, count in Counter(header).items() if count > 1]
    if duplicates:
        raise ValueError(f"{label} has duplicate columns: {duplicates}")
    return header


def read_csv_checked(
    path: Path | str,
    label: str,
    required_columns: Iterable[str] = (),
    *,
    usecols: Sequence[str] | None = None,
) -> pd.DataFrame:
    resolved = require_file(path, label)
    header = _checked_csv_header(resolved, label)
    missing = [column for column in required_columns if column not in header]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")
    frame = pd.read_csv(resolved, usecols=usecols)
    if frame.empty:
        raise ValueError(f"{label} is empty: {resolved}")
    duplicate_columns = frame.columns[frame.columns.duplicated()].tolist()
    if duplicate_columns:
        raise ValueError(f"{label} has duplicate columns: {duplicate_columns}")
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")
    return frame


def _normalise_struid(
    frame: pd.DataFrame,
    label: str,
    id_column: str = "struid",
) -> pd.DataFrame:
    if id_column not in frame.columns:
        raise ValueError(f"{label} must contain configured ID column {id_column!r}")
    if id_column != "struid" and "struid" in frame.columns:
        raise ValueError(
            f"{label} contains both configured ID column {id_column!r} and reserved "
            "internal column 'struid'"
        )
    numeric = pd.to_numeric(frame[id_column], errors="coerce")
    if (
        not np.isfinite(numeric).all()
        or not np.all(np.equal(numeric, np.floor(numeric)))
        or (numeric < -(2**63)).any()
        or (numeric >= 2**63).any()
    ):
        raise ValueError(f"{label} contains missing or non-integer structure IDs")
    result = frame.copy()
    result[id_column] = numeric.astype(np.int64)
    if id_column != "struid":
        result = result.rename(columns={id_column: "struid"})
    duplicates = result.loc[result["struid"].duplicated(), "struid"].tolist()
    if duplicates:
        raise ValueError(f"{label} contains duplicate structure IDs: {duplicates[:10]}")
    return result


def read_main_table(
    path: Path | str,
    required_columns: Iterable[str],
    label: str = "main table",
    id_column: str = "struid",
    *,
    select_columns: bool = False,
) -> pd.DataFrame:
    required = (id_column, *required_columns)
    if select_columns and id_column != "struid" and "struid" in _checked_csv_header(path, label):
        raise ValueError(f"{label} contains both configured ID and reserved internal column 'struid'")
    frame = read_csv_checked(path, label, required,
                             usecols=list(dict.fromkeys(required)) if select_columns else None)
    return _normalise_struid(frame, label, id_column)


def _numeric_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    try:
        numeric = frame.apply(pd.to_numeric, errors="raise")
    except Exception as exc:
        raise ValueError(f"{label} contains non-numeric feature values") from exc
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains NaN or infinite feature values")
    return numeric


def load_aligned_features(
    main: pd.DataFrame,
    path: Path | str,
    label: str,
    expected_columns: Sequence[str] | None = None,
    id_column: str = "struid",
) -> tuple[pd.DataFrame, list[str]]:
    """Load an ID-bearing feature table and align it explicitly to main.struid."""

    feature_table = _normalise_struid(
        read_csv_checked(path, label, (id_column,)),
        label,
        id_column,
    )
    main_ids = main["struid"].tolist()
    main_set = set(main_ids)
    feature_set = set(feature_table["struid"].tolist())
    missing = sorted(main_set - feature_set)
    extra = sorted(feature_set - main_set)
    if missing or extra:
        raise ValueError(
            f"{label} struid set differs from main table: "
            f"missing={missing[:10]} (n={len(missing)}), "
            f"extra={extra[:10]} (n={len(extra)})"
        )

    source_feature_columns = [
        column for column in feature_table.columns if column != "struid"
    ]
    if not source_feature_columns:
        raise ValueError(f"{label} contains no feature columns")
    feature_columns = source_feature_columns
    if expected_columns is not None:
        canonical_columns = list(expected_columns)
        source_set = set(source_feature_columns)
        canonical_set = set(canonical_columns)
        missing_columns = [
            column for column in canonical_columns if column not in source_set
        ]
        extra_columns = [
            column for column in source_feature_columns if column not in canonical_set
        ]
        if missing_columns or extra_columns or len(source_feature_columns) != len(
            canonical_columns
        ):
            raise ValueError(
                f"{label} feature labels differ from the canonical vocabulary: "
                f"missing={missing_columns[:10]} (n={len(missing_columns)}), "
                f"extra={extra_columns[:10]} (n={len(extra_columns)}), "
                f"actual_count={len(source_feature_columns)}, "
                f"expected_count={len(canonical_columns)}"
            )
        feature_columns = canonical_columns

    aligned = feature_table.set_index("struid").loc[main_ids, feature_columns]
    aligned = _numeric_frame(aligned, label)
    # Validate one column at a time: GCN1 tables can contain billions of cells.
    for column in aligned.columns:
        counts = aligned[column].to_numpy()
        if np.any(counts < 0) or np.any(counts != np.floor(counts)):
            raise ValueError(f"{label} descriptor counts must be non-negative integers")
    aligned.index.name = "struid"
    return aligned, feature_columns


def validate_selected_struids(values: Sequence[int]) -> np.ndarray:
    """Selection keys are integer IDs, never silently truncated floats/bools."""
    ids = list(values)
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer))
           or not -(2**63) <= int(value) < 2**63 for value in ids):
        raise ValueError("selected structure IDs must be int64 integers")
    result = np.asarray(ids, dtype=np.int64)
    if len(np.unique(result)) != len(result):
        raise ValueError("selected structure IDs must be unique")
    return result


def iter_feature_blocks(
    main: pd.DataFrame,
    path: Path | str,
    label: str,
    expected_columns: Sequence[str],
    *,
    id_column: str = "struid",
    selected_struids: Sequence[int] | None = None,
    chunk_rows: int = 2048,
):
    """Yield selected destination rows and canonical features; validate ALL rows.

    Nonselected/excluded rows still undergo ID, finite-value and count checks.
    No all-source DataFrame or second aligned feature matrix is constructed.
    """
    columns = list(expected_columns)
    header = _checked_csv_header(path, label)
    if (not columns or len(set(columns)) != len(columns) or id_column in columns
            or set(header) != {id_column, *columns} or len(header) != len(columns) + 1):
        raise ValueError(f"{label} feature labels differ from the canonical vocabulary")
    if not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    if len(columns) * 8 > 64 * 1024**2:
        raise ValueError("one descriptor row exceeds the 64 MiB CSV block budget")
    chunk_rows = min(chunk_rows, max(1, (64 * 1024**2) // (8 * len(columns))))
    main_ids = main["struid"].to_numpy(dtype=np.int64)
    output_ids = main_ids if selected_struids is None else validate_selected_struids(selected_struids)
    main_row = {int(value): index for index, value in enumerate(main_ids)}
    if (len(main_row) != len(main_ids) or output_ids.ndim != 1
            or np.unique(output_ids).size != output_ids.size
            or not set(output_ids) <= set(main_ids)):
        raise ValueError("selected descriptor IDs must be unique and present in main")
    selected_row = {int(value): index for index, value in enumerate(output_ids)}
    seen = np.zeros(len(main_ids), dtype=bool)
    with pd.read_csv(path, chunksize=chunk_rows) as reader:
        for chunk in reader:
            if chunk.empty:
                continue
            chunk = _normalise_struid(chunk, label, id_column)
            ids = chunk["struid"].to_numpy(dtype=np.int64)
            try:
                positions = np.asarray([main_row[int(value)] for value in ids], dtype=int)
            except KeyError as exc:
                raise ValueError(f"{label} has extra structure ID {exc.args[0]}") from exc
            if np.any(seen[positions]):
                raise ValueError(f"{label} contains duplicate structure IDs across chunks")
            seen[positions] = True
            try:
                # pandas has already parsed the CSV. Convert once instead of
                # applying to_numeric columnwise and allocating floats twice.
                values = chunk[columns].to_numpy(dtype=np.float64)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{label} contains non-numeric feature values") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"{label} contains NaN or infinite feature values")
            if np.any(values < 0) or np.any(values != np.floor(values)):
                raise ValueError(f"{label} descriptor counts must be non-negative integers")
            destinations = np.asarray([selected_row.get(int(value), -1) for value in ids])
            keep = destinations >= 0
            if np.any(keep):
                yield (destinations, values) if np.all(keep) else (destinations[keep], values[keep])
    if not np.all(seen):
        raise ValueError(f"{label} ID set differs from main: missing {int(np.count_nonzero(~seen))} rows")


def load_feature_matrix_into(
    main: pd.DataFrame, path: Path | str, label: str, expected_columns: Sequence[str], *,
    id_column: str = "struid", selected_struids: Sequence[int] | None = None,
    out: np.ndarray, chunk_rows: int = 2048,
) -> None:
    """Fill one final buffer, sharing complete-input checks with prediction."""
    ids = main["struid"].to_numpy(dtype=np.int64) if selected_struids is None else validate_selected_struids(selected_struids)
    if out.shape != (len(ids), len(expected_columns)) or out.dtype != np.float64 or not out.flags.writeable:
        raise ValueError("output buffer must have the selected shape and writable float64 dtype")
    for positions, values in iter_feature_blocks(
        main, path, label, expected_columns, id_column=id_column,
        selected_struids=ids, chunk_rows=chunk_rows,
    ):
        out[positions] = values


def validate_numeric_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
    label: str,
) -> None:
    numeric = _numeric_frame(frame[list(columns)], label)
    if len(numeric) != len(frame):
        raise ValueError(f"{label} row-count validation failed")


def load_json(path: Path | str, label: str) -> Any:
    resolved = require_file(path, label)
    with resolved.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_int_list(path: Path | str, label: str) -> list[int]:
    data = load_json(path, label)
    if not isinstance(data, list):
        raise ValueError(f"{label} must be a JSON list")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in data):
        raise ValueError(f"{label} must contain JSON integers")
    values = list(data)
    if len(values) != len(set(values)):
        raise ValueError(f"{label} contains duplicate struid values")
    return values


def load_fd_exclusions(path: Path | str) -> list[int]:
    values = load_int_list(path, "FD25CC-E exclusion list")
    if tuple(values) != FD_EXCLUDED_STRUIDS:
        raise ValueError(
            "FD25CC-E exclusion list must contain only the non-predicted NH "
            f"structure: {list(FD_EXCLUDED_STRUIDS)}"
        )
    return values


def load_pickle_list(path: Path | str, label: str) -> list[str]:
    resolved = require_file(path, label)
    with resolved.open("rb") as handle:
        values = pickle.load(handle)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{label} must contain a list of strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} contains duplicate labels")
    return values


def load_gcn0_columns(path: Path | str) -> list[str]:
    values = load_pickle_list(path, "GCN0 vocabulary")
    if not values or values[-1] != "":
        raise ValueError("GCN0 vocabulary must end with the empty-string hydrogen code")
    return [*values[:-1], "H"]


def load_g0g0_columns(path: Path | str) -> list[str]:
    return load_pickle_list(path, "GCN0-GCN0 vocabulary")


def load_gcn1_columns(path: Path | str) -> list[str]:
    path = require_file(path, "GCN1 vocabulary")
    with path.open(encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError("GCN1 vocabulary must contain a list of strings")
    if not values:
        raise ValueError("GCN1 vocabulary is empty")
    values = list(values)
    if values[-1] == "":
        values[-1] = "H"
    if values[-1] != "H":
        raise ValueError("GCN1 vocabulary must end with the hydrogen label H")
    if len(values) != len(set(values)):
        raise ValueError("GCN1 vocabulary contains duplicate labels")
    return values


def ensure_feature_names(feature_names: Sequence[str], n_features: int) -> None:
    if len(feature_names) != n_features:
        raise ValueError(
            f"feature label count ({len(feature_names)}) does not match matrix width "
            f"({n_features})"
        )
    if len(feature_names) != len(set(feature_names)):
        raise ValueError("feature labels are not unique")


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with require_file(path, "hash input").open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: Path | str, value: Any) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(_json_ready(value), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return resolved


def _dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in (
        "numpy",
        "scipy",
        "threadpoolctl",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "rdkit",
        "tqdm",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def write_run_metadata(
    output_dir: Path | str,
    experiment: str,
    inputs: Mapping[str, Path | str],
    parameters: Mapping[str, Any],
    dataset: Mapping[str, Any],
    outputs: Mapping[str, Path | str],
) -> Path:
    """Write the legacy standalone metadata used by mol.py."""

    input_records = {}
    for name, path in inputs.items():
        resolved = require_file(path, f"input '{name}'")
        input_records[name] = {
            "path": str(resolved),
            "size_bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
        }
    output_records = {}
    for name, path in outputs.items():
        resolved = Path(path).expanduser().resolve()
        output_records[name] = {
            "path": str(resolved),
            "exists": resolved.is_file(),
            "sha256": sha256_file(resolved) if resolved.is_file() else None,
        }
    metadata = {
        "experiment": experiment,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": _dependency_versions(),
        "parameters": parameters,
        "dataset": dataset,
        "inputs": input_records,
        "outputs": output_records,
    }
    return write_json(Path(output_dir) / "run_metadata.json", metadata)


def _git_revision(start: Path) -> str | None:
    """Read the checked-out commit without requiring a Git executable."""

    for parent in (start, *start.parents):
        dot_git = parent / ".git"
        if dot_git.is_dir():
            git_dir = dot_git
        elif dot_git.is_file():
            marker = dot_git.read_text(encoding="utf-8").strip()
            if not marker.startswith("gitdir:"):
                continue
            git_dir = Path(marker.removeprefix("gitdir:").strip())
            if not git_dir.is_absolute():
                git_dir = (parent / git_dir).resolve()
        else:
            continue

        head_path = git_dir / "HEAD"
        if not head_path.is_file():
            continue
        head = head_path.read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head or None
        ref_name = head.removeprefix("ref:").strip()
        loose_ref = git_dir / ref_name
        if loose_ref.is_file():
            return loose_ref.read_text(encoding="utf-8").strip() or None
        packed_refs = git_dir / "packed-refs"
        if packed_refs.is_file():
            for line in packed_refs.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith(("#", "^")):
                    continue
                commit, name = line.split(" ", 1)
                if name == ref_name:
                    return commit
        return None
    return None


def _runtime_source_fingerprint(
    tasks: Sequence[str],
    entry_point: str,
) -> dict[str, Any]:
    """Hash the exact workflow source tree used for this invocation."""

    files = [CODE_DIR / entry_point]
    files.extend(sorted((CODE_DIR / "core").glob("*.py")))
    if entry_point == "run.py":
        files.append(CODE_DIR / "tasks" / "__init__.py")
        from tasks import TASK_BY_NAME

        # Resolve the registry's real module, including isolated experiments.
        files.extend(
            CODE_DIR.joinpath(*TASK_BY_NAME[task].module_name.split(".")).with_suffix(".py")
            for task in tasks
        )
        if any(TASK_BY_NAME[task].module_name.startswith("experiments.") for task in tasks):
            files.append(CODE_DIR / "experiments" / "__init__.py")
    files = list({path for path in files if path.is_file()})

    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(CODE_DIR).as_posix()):
        relative = path.relative_to(CODE_DIR).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return {
        "git_commit": _git_revision(CODE_DIR),
        "source_tree_sha256": digest.hexdigest(),
        "source_file_count": len(files),
    }


def write_run_manifest(
    output_root: Path | str,
    *,
    tasks: Sequence[str],
    inputs: Mapping[str, Path | str],
    outputs: Mapping[str, Path | str],
    parameters: Mapping[str, Any],
    entry_point: str = "run.py",
) -> Path:
    """Write one portable provenance manifest for a workflow invocation."""

    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    input_records = {}
    from core.execution import input_record
    fingerprint_cache = {}
    for name, path in sorted(inputs.items()):
        resolved = require_file(path, f"input '{name}'")
        record = input_record(resolved)
        if record is None:
            if resolved not in fingerprint_cache:
                fingerprint_cache[resolved] = {"size_bytes": resolved.stat().st_size,
                                               "sha256": sha256_file(resolved)}
            record = fingerprint_cache[resolved]
        input_records[name] = dict(record)
    output_records = {}
    for name, path in sorted(outputs.items()):
        resolved = require_file(path, f"output '{name}'")
        try:
            relative = str(resolved.relative_to(root))
        except ValueError:
            relative = resolved.name
        output_records[name] = {
            "relative_path": relative,
            "sha256": sha256_file(resolved),
        }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tasks": list(tasks),
        "entry_point": entry_point,
        "code": _runtime_source_fingerprint(tasks, entry_point),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": _dependency_versions(),
        "parameters": parameters,
        "inputs": input_records,
        "outputs": output_records,
    }
    return write_json(root / "manifest.json", manifest)
