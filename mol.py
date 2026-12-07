"""Relative-energy analysis using full FixedH identifiers, retaining stereochemistry."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from core.constants import KCAL_PER_HARTREE

MAX_ROWS = 1_000_000
MAX_FILE_BYTES = 256 * 1024**2


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read_values(path, id_column, value_column, *, fixedh=False):
    """Read only two columns; reject duplicates, nonfinite values and missing IDs."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"Input exceeds 256 MiB: {path}")
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {id_column, value_column} <= set(fields):
            raise ValueError(f"Missing or duplicate CSV columns in {path}")
        for row in reader:
            if len(result) >= MAX_ROWS:
                raise ValueError("Input exceeds one million records")
            raw_id = row[id_column]
            if raw_id is None or not raw_id.isascii() or not raw_id.isdecimal():
                raise ValueError("struid must be a nonnegative decimal integer")
            sid = int(raw_id)
            if sid in result:
                raise ValueError(f"Duplicate struid: {sid}")
            value = row[value_column]
            if fixedh:
                if not value or not value.startswith("InChI=1/") or any(c.isspace() for c in value):
                    raise ValueError(f"Expected nonstandard FixedH InChI for struid {sid}")
                # Keep the entire supplied string, including stereo layers.
                # A string alone cannot prove whether its producer disabled stereo.
            else:
                try:
                    value = float(value)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"Invalid energy for struid {sid}") from error
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite energy for struid {sid}")
            result[sid] = value
    if not result:
        raise ValueError(f"Empty input: {path}")
    return result


def analyse(truth, predictions, identifiers):
    """Truth is Hartree, predictions kcal/mol; references are excluded from MAE."""
    if set(truth) != set(predictions) or set(truth) != set(identifiers):
        raise ValueError("Energy, prediction and FixedH struid sets must match exactly")
    groups = defaultdict(list)
    for sid, key in identifiers.items():
        groups[key].append(sid)
    rows, x_values, y_values = [], [], []
    for key, ids in groups.items():
        if len(ids) < 2:
            continue
        reference = min(ids, key=lambda sid: (truth[sid], sid))
        errors = []
        for sid in ids:
            if sid == reference:
                continue
            x = (truth[sid] - truth[reference]) * KCAL_PER_HARTREE
            y = predictions[sid] - predictions[reference]
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("Nonfinite relative energy")
            x_values.append(x)
            y_values.append(y)
            errors.append(abs(y - x))
        rows.append({
            "group_id": hashlib.sha256(key.encode()).hexdigest(),
            "FixedH_InChI": key,
            "n": len(ids),
            "reference_struid": reference,
            "mae_kcal_mol": statistics.fmean(errors),
        })
    maes = [row["mae_kcal_mol"] for row in rows]
    summary = {
        "unit": "kcal/mol",
        "member_count": len(truth),
        "unique_full_fixedh": len(groups),
        "group_count": len(rows),
        "multistructure_member_count": sum(row["n"] for row in rows),
        "nonreference_comparison_count": len(x_values),
        "mean_group_mae": statistics.fmean(maes) if maes else None,
        "sd_group_mae_ddof1": statistics.stdev(maes) if len(maes) > 1 else None,
        "definition": {
            "grouping": "Full supplied FixedH string; stereochemical layers retained",
            "minimum_group_size": 2,
            "reference": "Minimum CCSD(T) energy; ties resolved by smallest struid",
            "reference_self_zero_included": False,
            "group_weighting": "equal",
            "standard_deviation": "Sample SD across group MAEs, ddof=1; not mean within-group SD",
            "undefined_statistics": "Mean is null with no groups; SD is null with fewer than two groups",
            "gcn_consistency": "Not checked here; use the independently audited FixedH table",
            "evaluation": "Relative energies from production-model predictions; not cross-validation",
        },
    }
    return summary, rows, x_values, y_values

def read_identifier_json(path, value_field):
    """Read released identifiers without altering FixedH or stereochemical layers."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Identifier input exceeds 256 MiB")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    with path.open(encoding="utf-8-sig") as stream:
        records = json.load(stream, object_pairs_hook=unique)
    if not isinstance(records, dict) or not records or len(records) > MAX_ROWS:
        raise ValueError("Identifiers must be a nonempty struid-keyed JSON object")
    result = {}
    for key, record in records.items():
        if not key.isascii() or not key.isdecimal() or int(key) in result:
            raise ValueError("Identifier keys must be unique nonnegative integer IDs")
        value = record.get(value_field) if isinstance(record, dict) else None
        if not isinstance(value, str) or not value.startswith("InChI=1/") or any(c.isspace() for c in value):
            raise ValueError(f"Expected full FixedH InChI for struid {key}")
        result[int(key)] = value
    return result


def plot_relative_energies(path, x_values, y_values):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.scatter(x_values, y_values, s=5, alpha=0.3, color="#2563A6", edgecolors="none", rasterized=True)
    low = min(0.0, min(x_values), min(y_values))
    high = max(max(x_values), max(y_values))
    padding = max((high - low) * 0.035, 0.1)
    limits = (low - padding, high + padding)
    ax.plot(limits, limits, "--", color="#C44E52", label="Identity line")
    ax.set(xlim=limits, ylim=limits, xlabel="CCSD(T) relative energy (kcal/mol)",
           ylabel="Predicted relative energy (kcal/mol)",
           title="Conformer relative energies\nFull FixedH with stereochemistry retained")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-csv", type=Path, required=True, help="Molecular CCSD(T) energies in Hartree")
    parser.add_argument("--predictions-csv", type=Path, required=True, help="Calibrate production predictions in kcal/mol")
    keys = parser.add_mutually_exclusive_group(required=True)
    keys.add_argument("--identifiers-json", type=Path, help="Released struid-keyed identifiers containing FixedH_InChI")
    keys.add_argument("--fixedh-csv", type=Path, help="Legacy audited full FixedH CSV with stereo retained")
    parser.add_argument("--output-dir", type=Path, required=True, help="New, nonexistent output directory")
    parser.add_argument("--main-id-column", default="struid")
    parser.add_argument("--prediction-id-column", default="struid")
    parser.add_argument("--fixedh-id-column", default="struid")
    parser.add_argument("--energy-column", default="E_CCSD(T)")
    parser.add_argument("--prediction-column", default="predicted_E_CCSD(T)_kcal_mol")
    parser.add_argument("--fixedh-column", default="FixedH_InChI")
    parser.add_argument("--no-plot", action="store_true", help="Write statistics and group table only")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    output = args.output_dir.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Output directory must not already exist")
    paths = {
        "main": args.main_csv.expanduser().absolute(),
        "predictions": args.predictions_csv.expanduser().absolute(),
        "fixedh": (args.identifiers_json or args.fixedh_csv).expanduser().absolute(),
    }
    # Check fixed cluster restrictions on POSIX before resolving any symlinks.
    import os
    if os.name == "posix":
        from core.path_safety import check_path
        for path in [*paths.values(), output]:
            check_path(path)
    hashes = {name: fingerprint(path) for name, path in paths.items()}
    truth = read_values(paths["main"], args.main_id_column, args.energy_column)
    predictions = read_values(paths["predictions"], args.prediction_id_column, args.prediction_column)
    keys = (read_identifier_json(paths["fixedh"], args.fixedh_column)
            if args.identifiers_json else
            read_values(paths["fixedh"], args.fixedh_id_column, args.fixedh_column, fixedh=True))
    summary, rows, x_values, y_values = analyse(truth, predictions, keys)
    if any(fingerprint(path) != hashes[name] for name, path in paths.items()):
        raise ValueError("An input changed during analysis")
    summary["inputs"] = {name: {"sha256": hashes[name]} for name in paths}
    summary["columns"] = {
        "main_id": args.main_id_column, "prediction_id": args.prediction_id_column,
        "fixedh_id": args.fixedh_id_column, "energy": args.energy_column,
        "prediction": args.prediction_column, "fixedh": args.fixedh_column,
    }
    summary["kcal_per_hartree"] = KCAL_PER_HARTREE
    output.mkdir(parents=True, exist_ok=False)
    if not args.no_plot and x_values:
        plot_relative_energies(output / "conformer_relative_energies.png", x_values, y_values)
    with (output / "conformer_groups.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group_id", "FixedH_InChI", "n", "reference_struid", "mae_kcal_mol"])
        writer.writeheader()
        writer.writerows(rows)
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Conformer analysis completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
