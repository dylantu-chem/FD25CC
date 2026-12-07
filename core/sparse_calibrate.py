"""Bounded-memory calibration using the selected publication LSQR algorithm.

Run with: python run.py calibrate -c config.json
The OLS objective/intercept are unchanged; iterative and dense solutions still
require a numerical comparison on the same input before scientific promotion.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lsqr
from threadpoolctl import threadpool_limits

from core.config import load_config
from core.data import load_gcn1_columns, require_file, write_run_manifest
from core.gcn1_package import load_gcn1_package
from tasks.calibrate import required_inputs, write_results


def read_header(path: Path) -> list[str]:
    with require_file(path, "calibration input").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        header = next((row for row in csv.reader(handle) if row), [])
    duplicates = [key for key, count in Counter(header).items() if count > 1]
    if not header or duplicates:
        raise ValueError(f"empty or duplicate columns in {path}: {duplicates[:10]}")
    return header


def parse_ids(values) -> np.ndarray:
    """Parse IDs exactly, including values above float64's integer precision."""
    result = []
    for raw in values:
        try:
            text = str(raw)
            if len(text) > 128:
                raise ValueError("ID token too long")
            value = Decimal(text)
            if (not value.is_finite() or value < -(2**63) or value >= 2**63
                    or value != value.to_integral_value()):
                raise ValueError("invalid ID")
            result.append(int(value))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ValueError(f"invalid integer structure ID: {raw!r}") from exc
    return np.asarray(result, dtype=np.int64)


def load_energies(path, id_column, high_column, low_column):
    columns = [id_column, high_column, low_column]
    header = read_header(path)
    if id_column != "struid" and "struid" in header:
        raise ValueError("main table contains both configured ID and reserved struid columns")
    if len(set(columns)) != 3 or not set(columns) <= set(header):
        raise ValueError("main table must contain distinct configured ID/energy columns")
    # Only these three columns are materialized, never the full main table.
    frame = pd.read_csv(path, usecols=columns, dtype={id_column: str}, nrows=500001)
    if len(frame) > 500000:
        raise ValueError("main table exceeds the reviewed 500000-row internal limit")
    ids = parse_ids(frame[id_column])
    if not ids.size or np.unique(ids).size != ids.size:
        raise ValueError("main table has no rows or duplicate structure IDs")
    energies = frame[[high_column, low_column]].to_numpy(dtype=np.float64)
    if not np.isfinite(energies).all():
        raise ValueError("molecular energies must be finite")
    return ids, energies[:, 0].copy(), energies[:, 1].copy()


def load_sparse_features(
    path, ids, labels, *, id_column="struid", chunk_rows=256,
    max_sparse_mib=512,
):
    """Validate all source rows, then align CSR rows/columns without densifying.

    max_sparse_mib caps the final CSR payload, not process RSS. During stacking
    or reordering up to two CSR payloads coexist, plus a bounded dense CSV chunk.
    """
    if Path(path).suffix.lower() == ".npz":
        return load_gcn1_package(path, ids, labels, max_sparse_mib=max_sparse_mib)
    if not isinstance(chunk_rows, int) or not 1 <= chunk_rows <= 4096:
        raise ValueError("chunk_rows must be an integer in [1, 4096]")
    if not np.isfinite(max_sparse_mib) or max_sparse_mib <= 0:
        raise ValueError("max_sparse_mib must be positive and finite")
    ids = np.asarray(ids, dtype=np.int64)
    labels = list(labels)
    if (ids.ndim != 1 or not ids.size or np.unique(ids).size != ids.size
            or not labels or len(set(labels)) != len(labels) or id_column in labels):
        raise ValueError("IDs and canonical feature labels must be nonempty and unique")
    header = read_header(path)
    if set(header) != {id_column, *labels} or len(header) != len(labels) + 1:
        raise ValueError("descriptor columns differ from the canonical vocabulary/ID")
    # Bound even the transient dense block before allocating it.
    dense_bytes = chunk_rows * len(labels) * 8
    if dense_bytes > 64 * 1024**2:
        raise ValueError("CSV chunk exceeds 64 MiB; reduce chunk_rows")
    row_for_id = {int(value): index for index, value in enumerate(ids)}
    source_row_for_main = np.full(ids.size, -1, dtype=np.int64)
    blocks = []
    row_count = nnz = 0
    limit = int(max_sparse_mib * 1024**2)
    with pd.read_csv(
        path, dtype={id_column: str}, chunksize=chunk_rows,
    ) as reader:
        for chunk in reader:
            if chunk.empty:
                continue
            chunk_ids = parse_ids(chunk[id_column])
            if np.unique(chunk_ids).size != chunk_ids.size:
                raise ValueError("duplicate descriptor structure IDs")
            try:
                positions = np.array([row_for_id[int(v)] for v in chunk_ids])
            except KeyError as exc:
                raise ValueError(f"extra descriptor structure ID: {exc.args[0]}") from exc
            if np.any(source_row_for_main[positions] >= 0):
                raise ValueError("duplicate descriptor structure IDs across chunks")
            source_row_for_main[positions] = np.arange(row_count, row_count + len(chunk))
            values = chunk[labels].to_numpy(dtype=np.float64)
            if (not np.isfinite(values).all() or np.any(values < 0)
                    or np.any(values != np.floor(values)) or np.any(values > 2**53)):
                raise ValueError("descriptor counts must be finite, nonnegative exact integers")
            block = sparse.csr_matrix(values)
            row_count += len(chunk)
            nnz += block.nnz
            # Conservative 64-bit indices, even when SciPy uses int32 indices.
            if nnz * 16 + (ids.size + 1) * 8 > limit:
                raise MemoryError("sparse payload budget exceeded; no automatic budget increase")
            blocks.append(block)
            del values, chunk, block
    if row_count != ids.size or np.any(source_row_for_main < 0):
        raise ValueError("descriptor ID set differs from the main table (missing rows)")
    matrix = sparse.vstack(blocks, format="csr")
    blocks.clear()
    if not np.array_equal(source_row_for_main, np.arange(ids.size)):
        matrix = matrix[source_row_for_main]
    return matrix


def centered_operator(x):
    """Represent X - 1 mean(X) without turning sparse zeros into dense values."""
    mean = np.asarray(x.mean(axis=0)).reshape(-1)

    def matvec(vector):
        vector = np.asarray(vector).reshape(-1)
        return np.asarray(x @ vector).reshape(-1) - float(mean @ vector)

    def rmatvec(vector):
        vector = np.asarray(vector).reshape(-1)
        return np.asarray(x.T @ vector).reshape(-1) - mean * np.sum(vector)

    return LinearOperator(x.shape, matvec=matvec, rmatvec=rmatvec, dtype=np.float64), mean


@dataclass
class SparseOLSModel:
    coef_: np.ndarray
    intercept_: float

    def predict(self, x):
        return np.asarray(x @ self.coef_).reshape(-1) + self.intercept_


def fit_sparse_ols(x, y, *, atol=1e-12, btol=1e-12, max_iter=20000):
    if not sparse.issparse(x) or x.ndim != 2 or min(x.shape) < 1:
        raise ValueError("X must be a nonempty sparse matrix")
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.shape[0] != y.size or not np.isfinite(y).all() or not np.isfinite(x.data).all():
        raise ValueError("X and y must be finite and aligned")
    if (not 0 < atol < 1 or not 0 < btol < 1
            or not isinstance(max_iter, int) or max_iter < 1):
        raise ValueError("positive finite tolerances < 1 and positive max_iter required")
    operator, mean = centered_operator(x)
    target_mean = float(y.mean())
    target = y - target_mean
    started = time.monotonic()
    # No damping/standardization: preserve the original unregularized objective.
    result = lsqr(operator, target, damp=0.0, atol=atol, btol=btol,
                  conlim=1e12, iter_lim=max_iter, show=False)
    coefficient, stop, iterations, r1, r2, anorm, condition, arnorm, xnorm, _ = result
    if stop not in (0, 1, 2, 4, 5):
        raise RuntimeError(f"LSQR did not converge safely: istop={stop}, iterations={iterations}")
    intercept = target_mean - float(mean @ coefficient)
    if not np.isfinite(coefficient).all() or not np.isfinite(intercept):
        raise RuntimeError("LSQR returned nonfinite coefficients/intercept")
    residual = target - operator @ coefficient
    gradient_norm = float(np.linalg.norm(operator.rmatvec(residual)))
    if not np.isfinite([r1, r2, anorm, condition, arnorm, xnorm, gradient_norm]).all():
        raise RuntimeError("nonfinite LSQR convergence diagnostics")
    diagnostics = {
        "solver": "scipy.sparse.linalg.lsqr", "atol": atol, "btol": btol,
        "max_iter": max_iter, "istop": int(stop), "iterations": int(iterations),
        "solver_seconds": time.monotonic() - started,
        "residual_norm": float(r1), "augmented_residual_norm": float(r2),
        "operator_norm_estimate": float(anorm), "condition_estimate": float(condition),
        "solver_normal_residual_estimate": float(arnorm),
        "verified_normal_residual_norm": gradient_norm,
        "coefficient_norm": float(xnorm),
        "objective": "unregularized least squares with fitted intercept",
        "numerical_equivalence_to_dense_reference": "not established for this run",
        "scipy_version": importlib.metadata.version("scipy"),
    }
    return SparseOLSModel(coefficient, intercept), diagnostics


def run(config, *, chunk_rows=256, max_sparse_mib=512,
        atol=1e-12, btol=1e-12, max_iter=20000):
    inputs = required_inputs(config)
    for name, path in inputs.items():
        require_file(path, name)
    ids, high, lower = load_energies(
        inputs["fd_main"], config.column("struid"),
        config.column("fd_e_ccsdt"), config.column("fd_e_m062x"),
    )
    labels = load_gcn1_columns(inputs["gcn1_vocabulary"])
    x = load_sparse_features(
        inputs["fd_gcn1"], ids, labels, id_column=config.column("struid"),
        chunk_rows=chunk_rows, max_sparse_mib=max_sparse_mib,
    )
    high *= config.kcal_per_hartree
    lower *= config.kcal_per_hartree
    residual = high - lower  # same operation order as the dense reference
    model, diagnostics = fit_sparse_ols(x, residual, atol=atol, btol=btol, max_iter=max_iter)
    predicted = model.predict(x)
    diagnostics.update(
        descriptor_input_format="csr_npz" if inputs["fd_gcn1"].suffix.lower() == ".npz" else "csv",
        matrix_shape=list(x.shape), nonzero_count=int(x.nnz), dtype=str(x.dtype),
        csr_payload_bytes=int(x.data.nbytes + x.indices.nbytes + x.indptr.nbytes),
        chunk_rows=chunk_rows, max_sparse_mib=max_sparse_mib,
    )
    del x
    return write_results(config, ids, high, lower, residual, predicted, model, labels,
                         solver_diagnostics=diagnostics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=256)
    parser.add_argument("--max-sparse-mib", type=float, default=512)
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument("--btol", type=float, default=1e-12)
    parser.add_argument("--max-iter", type=int, default=20000)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    # Same fresh-root lock policy as the formal runner; failures retain evidence.
    from run import _claim_output_root
    for name, path in required_inputs(config).items():
        require_file(path, name)
    marker = _claim_output_root(config)
    with threadpool_limits(limits=1):
        outputs = run(
            config, chunk_rows=args.chunk_rows, max_sparse_mib=args.max_sparse_mib,
            atol=args.atol, btol=args.btol, max_iter=args.max_iter,
        )
    code_dir = Path(__file__).resolve().parents[1]
    inputs = {
        **required_inputs(config), "config": config.source_path,
        "calibration_reporting_source": code_dir / "tasks" / "calibrate.py",
        "runner_lock_source": code_dir / "run.py",
        "package_path_safety_source": code_dir / "core" / "path_safety.py",
    }
    write_run_manifest(
        config.output_root, tasks=["calibrate"], inputs=inputs, outputs=outputs,
        parameters={**config.public_parameters(), "calibrate_implementation": "sparse",
                    "execution": {"threads": 1, "chunk_rows": args.chunk_rows,
                                  "max_sparse_mib": args.max_sparse_mib,
                                  "atol": args.atol, "btol": args.btol,
                                  "max_iter": args.max_iter}},
        entry_point="core/sparse_calibrate.py",
    )
    marker.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
