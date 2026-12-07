#!/usr/bin/env python3
"""Generate canonical GCN descriptor-count tables from SDF structures."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import stat
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from string import Formatter
from typing import Iterable, Sequence

import pandas as pd
from tqdm import tqdm

if __package__:
    from .GCN import GCN_Encoding
else:  # Direct execution: python gcn/gcn_encoding.py
    from GCN import GCN_Encoding


def _load_pickle_vocabulary(path: Path, label: str) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    with path.open("rb") as handle:
        values = pickle.load(handle)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{label} must contain a list of strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} contains duplicate labels")
    return values


def _load_json_vocabulary(path: Path, label: str) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    with path.open(encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{label} must contain a list of strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} contains duplicate labels")
    return values


def load_vocabularies(gcn_lib_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """Load the exact descriptor order used by the fitted models."""

    gcn0_raw = _load_pickle_vocabulary(gcn_lib_dir / "GCN0_lib.pkl", "GCN0 vocabulary")
    if not gcn0_raw or gcn0_raw[-1] != "":
        raise ValueError("GCN0 vocabulary must end with the empty-string hydrogen code")
    g0g0 = _load_pickle_vocabulary(
        gcn_lib_dir / "GCN0_GCN0H_lib.pkl", "GCN0-GCN0 vocabulary"
    )
    gcn1 = _load_json_vocabulary(gcn_lib_dir / "GCN1_lib.json", "GCN1 vocabulary")
    if not gcn1:
        raise ValueError("GCN1 vocabulary is empty")
    if gcn1[-1] == "":
        gcn1[-1] = "H"
    if gcn1[-1] != "H":
        raise ValueError("GCN1 vocabulary must end with the hydrogen label H")
    return [*gcn0_raw[:-1], "H"], g0g0, gcn1


def load_struids(main_csv: Path) -> list[int]:
    main = pd.read_csv(main_csv, usecols=["struid"])
    if main.empty:
        raise ValueError(f"main table is empty: {main_csv}")
    numeric = pd.to_numeric(main["struid"], errors="coerce")
    if numeric.isna().any() or not (numeric == numeric.astype("int64")).all():
        raise ValueError("main.struid must contain only integer values")
    struids = numeric.astype("int64")
    if struids.duplicated().any():
        duplicates = struids[struids.duplicated()].head(10).tolist()
        raise ValueError(f"main.struid contains duplicates: {duplicates}")
    return struids.tolist()


def _canonical_counts(
    observed: Iterable[str], vocabulary: Sequence[str], *, hydrogen_empty_code: bool
) -> list[int]:
    raw = Counter(observed)
    canonical = Counter()
    for label, count in raw.items():
        canonical["H" if hydrogen_empty_code and label == "" else label] += count
    unknown = sorted(set(canonical) - set(vocabulary))
    if unknown:
        raise ValueError(f"encountered descriptors absent from canonical vocabulary: {unknown[:10]}")
    return [int(canonical[label]) for label in vocabulary]


def _validate_sdf_pattern(pattern: str) -> None:
    fields = [name for _, name, _, _ in Formatter().parse(pattern) if name is not None]
    if not fields or any(name != "struid" for name in fields):
        raise ValueError("--sdf-pattern must use the {struid} field, e.g. '{struid:012d}.sdf'")


def _sdf_for_id(directory: Path, pattern: str, struid: int,
                owners: dict[tuple[int, int], int]) -> Path:
    try:
        filename = pattern.format(struid=struid)
    except (IndexError, KeyError, ValueError, AttributeError) as exc:
        raise ValueError(f"invalid --sdf-pattern {pattern!r} for struid {struid}") from exc
    path = (directory / filename).resolve()
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"SDF file not found for struid {struid}: {path}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"struid {struid}: expected a regular SDF file: {path}")
    # Two names (including hard links) can refer to the same physical file.
    if not info.st_ino:
        raise ValueError(f"struid {struid}: filesystem cannot identify the SDF file: {path}")
    owner = owners.setdefault((info.st_dev, info.st_ino), struid)
    if owner != struid:
        raise ValueError(f"struids {owner} and {struid} refer to the same SDF file: {path}")
    return path


def encode_dataset(
    *,
    main_csv: Path,
    sdf_dir: Path,
    output_dir: Path,
    gcn_lib_dir: Path,
    sdf_pattern: str,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Stream three ID-bearing descriptor matrices in canonical column order."""

    main_csv = main_csv.expanduser().resolve()
    sdf_dir = sdf_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    gcn_lib_dir = gcn_lib_dir.expanduser().resolve()
    if not main_csv.is_file():
        raise FileNotFoundError(f"main table not found: {main_csv}")
    if not sdf_dir.is_dir():
        raise FileNotFoundError(f"SDF directory not found: {sdf_dir}")

    _validate_sdf_pattern(sdf_pattern)
    struids = load_struids(main_csv)
    gcn0_vocab, g0g0_vocab, gcn1_vocab = load_vocabularies(gcn_lib_dir)
    outputs = {
        "gcn0": output_dir / "gcn0_str.csv",
        "g0g0": output_dir / "G0G0_str.csv",
        "gcn1": output_dir / "GCN1_str.csv",
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "output files already exist; pass --overwrite to replace them: "
            + ", ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = {
        key: path.with_name(path.name + f".tmp.{os.getpid()}")
        for key, path in outputs.items()
    }

    try:
        with ExitStack() as stack:
            writers = {}
            for key, path in temporary.items():
                handle = stack.enter_context(path.open("w", newline="", encoding="utf-8"))
                writers[key] = csv.writer(handle)
            writers["gcn0"].writerow(["struid", *gcn0_vocab])
            writers["g0g0"].writerow(["struid", *g0g0_vocab])
            writers["gcn1"].writerow(["struid", *gcn1_vocab])

            owners: dict[tuple[int, int], int] = {}
            for struid in tqdm(struids, desc="GCN encoding", unit="structure"):
                sdf_path = _sdf_for_id(sdf_dir, sdf_pattern, struid, owners)
                try:
                    encoded = GCN_Encoding(str(sdf_path))
                except ValueError as exc:
                    raise ValueError(f"struid {struid}: {exc}") from exc
                writers["gcn0"].writerow(
                    [
                        struid,
                        *_canonical_counts(
                            encoded.GCN0_list, gcn0_vocab, hydrogen_empty_code=True
                        ),
                    ]
                )
                writers["g0g0"].writerow(
                    [
                        struid,
                        *_canonical_counts(
                            encoded.GCN0_GCN0_list,
                            g0g0_vocab,
                            hydrogen_empty_code=False,
                        ),
                    ]
                )
                writers["gcn1"].writerow(
                    [
                        struid,
                        *_canonical_counts(
                            encoded.GCN1_list, gcn1_vocab, hydrogen_empty_code=True
                        ),
                    ]
                )

        for key, path in outputs.items():
            os.replace(temporary[key], path)
    except Exception:
        for path in temporary.values():
            path.unlink(missing_ok=True)
        raise
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate canonical GCN0, GCN0-GCN0, and GCN1 count tables"
    )
    parser.add_argument("--main-csv", type=Path, required=True, help="CSV containing unique struid")
    parser.add_argument("--sdf-dir", type=Path, required=True, help="directory containing SDF files")
    parser.add_argument("--output-dir", type=Path, required=True, help="descriptor output directory")
    parser.add_argument(
        "--gcn-lib-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="canonical vocabulary directory (default: beside this script)",
    )
    parser.add_argument(
        "--sdf-pattern",
        default="{struid}.sdf",
        help="one distinct single-record SDF per ID, e.g. 'fd25cc_{struid:012d}.sdf'",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing descriptor CSVs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    outputs = encode_dataset(
        main_csv=args.main_csv,
        sdf_dir=args.sdf_dir,
        output_dir=args.output_dir,
        gcn_lib_dir=args.gcn_lib_dir,
        sdf_pattern=args.sdf_pattern,
        overwrite=args.overwrite,
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
