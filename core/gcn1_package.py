"""Internal non-pickle CSR descriptor package with explicit row/column identity."""
from __future__ import annotations

import math
from pathlib import Path
import zipfile

import numpy as np
from scipy import sparse

from core.data import validate_selected_struids
from core.path_safety import check_path

FIELDS = {"data", "indices", "indptr", "shape", "struids", "feature_order"}
METADATA_ALLOWANCE = 32 * 1024**2


def _limit(mib):
    if not np.isfinite(mib) or mib <= 0:
        raise ValueError("sparse payload budget must be finite and positive")
    return int(mib * 1024**2)


def _validate(x, ids, labels, max_sparse_mib):
    if not sparse.isspmatrix_csr(x) or x.ndim != 2 or min(x.shape) < 1:
        raise ValueError("package matrix must be nonempty CSR")
    if (x.data.dtype != np.float64 or x.indices.dtype.kind not in "iu"
            or x.indptr.dtype.kind not in "iu" or len(x.indptr) != x.shape[0] + 1
            or x.indptr[0] != 0 or x.indptr[-1] != len(x.data)
            or len(x.indices) != len(x.data) or np.any(np.diff(x.indptr) < 0)):
        raise ValueError("invalid CSR arrays/dtype")
    if (x.nnz and (x.indices.min() < 0 or x.indices.max() >= x.shape[1])):
        raise ValueError("CSR column index outside vocabulary")
    if (not x.has_canonical_format or not np.isfinite(x.data).all()
            or np.any(x.data <= 0) or np.any(x.data != np.floor(x.data))
            or np.any(x.data > 2**53)):
        raise ValueError("CSR must have unique sorted indices and positive exact counts")
    if x.data.nbytes + x.indices.nbytes + x.indptr.nbytes > _limit(max_sparse_mib):
        raise MemoryError("CSR payload exceeds budget")
    ids = validate_selected_struids(ids)
    labels = list(labels)
    if (len(ids) != x.shape[0] or len(labels) != x.shape[1]
            or any(not isinstance(v, str) or not v for v in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("package row/column identity is invalid")
    text = np.asarray(labels, dtype=np.str_)
    if text.nbytes + ids.nbytes > METADATA_ALLOWANCE:
        raise MemoryError("package identity metadata exceeds budget")
    return ids, text


class _BoundedFile:
    def __init__(self, handle, maximum):
        self.handle, self.maximum = handle, maximum

    def write(self, value):
        if self.handle.tell() + len(value) > self.maximum:
            raise MemoryError("compressed package output exceeds byte budget")
        return self.handle.write(value)

    def __getattr__(self, key):
        return getattr(self.handle, key)


def save_gcn1_package(path, x, ids, labels, *, max_sparse_mib=512, max_file_bytes=None):
    """Exclusive-create one NPZ; never overwrite or store Python objects."""
    path = check_path(path)
    ids, labels = _validate(x, ids, labels, max_sparse_mib)
    maximum = _limit(max_sparse_mib) + METADATA_ALLOWANCE
    if max_file_bytes is not None:
        maximum = min(maximum, int(max_file_bytes))
    if maximum < 1:
        raise MemoryError("no package output budget remains")
    with path.open("xb") as handle:
        np.savez_compressed(
            _BoundedFile(handle, maximum), data=x.data, indices=x.indices,
            indptr=x.indptr, shape=np.asarray(x.shape, dtype=np.int64),
            struids=ids, feature_order=labels,
        )
    return path


def _inspect_archive(path, max_sparse_mib):
    """Check decompressed sizes AND NPY headers before NumPy can allocate."""
    if path.stat().st_size > _limit(max_sparse_mib) + METADATA_ALLOWANCE:
        raise MemoryError("compressed package exceeds byte budget")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != len(FIELDS)
                or {item.filename for item in entries} != {f"{key}.npy" for key in FIELDS}):
            raise ValueError("unexpected or duplicate package fields")
        if sum(item.file_size for item in entries) > _limit(max_sparse_mib) + METADATA_ALLOWANCE:
            raise MemoryError("decompressed package exceeds byte budget")
        for item in entries:
            with archive.open(item) as handle:
                version = np.lib.format.read_magic(handle)
                readers = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}
                if version not in readers:
                    raise ValueError("unsupported NPY header version")
                shape, _, dtype = readers[version](handle, max_header_size=65536)
                if dtype.hasobject or dtype.kind not in "iufU" or any(v < 0 for v in shape):
                    raise ValueError("object/unsupported package array dtype or shape")
                if math.prod(shape) * dtype.itemsize != item.file_size - handle.tell():
                    raise ValueError("NPY shape disagrees with bounded array payload")


def load_gcn1_package(path, expected_ids, expected_labels, *, max_sparse_mib=512):
    path = check_path(path)
    _inspect_archive(path, max_sparse_mib)
    with np.load(path, allow_pickle=False) as bundle:
        shape = bundle["shape"]
        ids, labels = bundle["struids"], bundle["feature_order"]
        values, indices, indptr = bundle["data"], bundle["indices"], bundle["indptr"]
    if (shape.dtype.kind not in "iu" or shape.shape != (2,)
            or np.any(shape <= 0) or ids.dtype != np.int64 or ids.ndim != 1
            or labels.dtype.kind != "U" or labels.ndim != 1
            or values.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1
            or indices.dtype.kind not in "iu" or indptr.dtype.kind not in "iu"):
        raise ValueError("invalid sparse package schema")
    # Validate pointers before giving them to SciPy's native sparse routines.
    if (len(indptr) != int(shape[0]) + 1 or not len(indptr) or indptr[0] != 0
            or indptr[-1] != len(values) or len(indices) != len(values)
            or np.any(indptr > len(values)) or np.any(indptr[1:] < indptr[:-1])):
        raise ValueError("invalid CSR row pointers")
    if len(indices) and (indices.min() < 0 or indices.max() >= shape[1]):
        raise ValueError("CSR column index outside vocabulary")
    x = sparse.csr_matrix((values, indices, indptr), shape=tuple(map(int, shape)), copy=False)
    ids, _ = _validate(x, ids, labels.tolist(), max_sparse_mib)
    if labels.tolist() != list(expected_labels):
        raise ValueError("package feature order differs from canonical vocabulary")
    expected_ids = validate_selected_struids(expected_ids)
    row_for_id = {int(value): index for index, value in enumerate(ids)}
    if len(expected_ids) != len(ids) or set(expected_ids) != set(ids):
        raise ValueError("package ID set differs from main table")
    if not np.array_equal(expected_ids, ids):
        x = x[np.asarray([row_for_id[int(value)] for value in expected_ids])]
    return x
