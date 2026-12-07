"""Invocation-local input snapshots and a small immutable raw-feature cache.

No persistent cache, fitted scaler/model reuse, global file cache, or parallel
execution. Direct task calls work without a session and simply do not cache.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from pathlib import Path

import numpy as np


_CURRENT = ContextVar("fitting_input_session", default=None)


def _stamp(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


class InputSession:
    def __init__(self, inputs, *, cache_mib=64):
        if not np.isfinite(cache_mib) or cache_mib < 0:
            raise ValueError("feature cache budget must be nonnegative and finite")
        self.limit = int(cache_mib * 1024**2)
        self.used = 0
        self.cache = OrderedDict()
        self.files = {}
        by_identity = {}
        for value in inputs.values():
            path = Path(value).expanduser().resolve()
            if path in self.files:
                continue
            if not path.is_file():
                raise FileNotFoundError(f"missing fitting input: {path}")
            before = _stamp(path)
            sha = by_identity.get(before)
            if sha is None:
                sha = _hash(path)
                by_identity[before] = sha
            if _stamp(path) != before:
                raise ValueError(f"input changed during fingerprinting: {path}")
            self.files[path] = (before, sha)

    def record(self, value):
        path = Path(value).expanduser().resolve()
        if path not in self.files:
            raise ValueError(f"input was not declared at invocation start: {path}")
        stamp, sha = self.files[path]
        if _stamp(path) != stamp:
            raise ValueError(f"fitting input changed during invocation: {path}")
        return {"size_bytes": stamp[2], "sha256": sha}

    def unchanged(self):
        for path in self.files:
            self.record(path)

    def features(self, key, sources, estimated_bytes, loader):
        for path in sources:
            self.record(path)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        # Drop old cache before loading, not after temporarily holding both.
        if estimated_bytes <= self.limit:
            while self.cache and self.used + estimated_bytes > self.limit:
                _, old = self.cache.popitem(last=False)
                self.used -= old.nbytes
        else:
            self.cache.clear()
            self.used = 0
        value = loader()
        for path in sources:
            self.record(path)
        if value.nbytes <= self.limit and value.nbytes == estimated_bytes:
            value.setflags(write=False)
            self.cache[key] = value
            self.used += value.nbytes
        return value


@contextmanager
def fitting_session(inputs, *, cache_mib=64):
    session = InputSession(inputs, cache_mib=cache_mib)
    token = _CURRENT.set(session)
    try:
        yield session
        session.unchanged()
    finally:
        session.cache.clear()
        session.used = 0
        _CURRENT.reset(token)


def input_record(path):
    session = _CURRENT.get()
    return None if session is None else session.record(path)


def cached_training_features(paths, labels, ids, id_column, loader):
    session = _CURRENT.get()
    if session is None:
        return loader()
    sources = tuple(Path(path).expanduser().resolve() for path in paths)
    values = np.asarray(ids, dtype=np.int64)
    key = (sources, tuple(labels), values.tobytes(), id_column)
    return session.features(key, sources, values.size * len(labels) * 8, loader)
