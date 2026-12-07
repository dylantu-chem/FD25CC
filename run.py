"""Unified entry point for the five publication workflows."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    # Set native startup budgets before importing NumPy/scikit-learn.
    _startup = argparse.ArgumentParser(add_help=False)
    _startup.add_argument("--threads", type=int, default=1)
    _startup_args, _ = _startup.parse_known_args()
    if _startup_args.threads < 1:
        _startup.error("--threads must be positive")
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_name] = str(_startup_args.threads)

from core.config import RunConfig, load_config
from core.data import write_run_manifest
from core.execution import fitting_session
from tasks import RUN_ORDER, TASK_BY_NAME, TASKS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run and verify delta-learning workflows and experiments"
    )
    parser.add_argument(
        "command",
        choices=(*TASK_BY_NAME, "all", "check", "list"),
        help="workflow to run, or a utility command",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="JSON configuration (default: ./config.json when present)",
    )
    parser.add_argument("--threads", type=int, default=1, help="explicit native thread limit (default: 1)")
    parser.add_argument("--feature-cache-mib", type=float, default=64, help="invocation-local raw training feature cache; 0 disables")
    parser.add_argument("--calibrate-implementation", choices=("dense", "sparse"), default="sparse",
                        help="calibration solver: sparse LSQR (publication default) or dense reference OLS")
    parser.add_argument("--max-dense-calibrate-mib", type=float, default=1024,
                        help="dense calibrate matrix payload guard, not total RSS")
    return parser


def _missing_inputs(config: RunConfig, task_name: str) -> list[tuple[str, Path]]:
    module = TASK_BY_NAME[task_name].load()
    return [
        (label, path)
        for label, path in module.required_inputs(config).items()
        if not path.is_file()
    ]


def _print_tasks() -> None:
    for task in TASKS:
        print(f"{task.name:<10} {task.description}")
    print("\nmol.py remains a separate conformer-analysis command.")


def _check(config: RunConfig) -> int:
    failed = False
    for task in TASKS:
        missing = _missing_inputs(config, task.name)
        if missing:
            failed = True
            print(f"[missing] {task.name}")
            for label, path in missing:
                print(f"  {label}: {path}")
        else:
            print(f"[ok]      {task.name}")
    return 1 if failed else 0


def _run_one(config: RunConfig, task_name: str) -> dict[str, Path]:
    missing = _missing_inputs(config, task_name)
    if missing:
        details = "\n".join(f"  {label}: {path}" for label, path in missing)
        raise FileNotFoundError(f"{task_name} is missing required inputs:\n{details}")
    return TASK_BY_NAME[task_name].load().run(config)


def _guard_output_scope(config: RunConfig) -> None:
    """Reject both successful results and partial output from earlier attempts."""

    root = config.output_root
    if root.exists() and (not root.is_dir() or next(root.iterdir(), None) is not None):
        raise ValueError(
            "output_root must be absent or empty. Use a new isolated output_root; "
            "existing results and partial failed runs are never overwritten."
        )


def _logical_inputs(
    config: RunConfig,
    task_names: list[str],
) -> dict[str, Path]:
    selected: dict[str, Path] = {}
    for task_name in task_names:
        required = TASK_BY_NAME[task_name].load().required_inputs(config)
        for logical_name, path in required.items():
            previous = selected.get(logical_name)
            if previous is not None and previous != path:
                raise ValueError(f"input mapping conflict for {logical_name}")
            selected[logical_name] = path
    if config.source_path is not None:
        selected["config"] = config.source_path
    return selected


def _claim_output_root(config: RunConfig) -> Path:
    """Reserve a fresh run; leave the marker on failure to protect partial files."""

    _guard_output_scope(config)
    config.output_root.mkdir(parents=True, exist_ok=True)
    marker = config.output_root / ".run.lock"
    with marker.open("x", encoding="utf-8") as handle:
        handle.write(f"pid={os.getpid()}\n")
    return marker


def _write_manifest(
    config: RunConfig,
    task_names: list[str],
    task_outputs: dict[str, dict[str, Path]],
    *, execution: dict | None = None,
) -> Path:
    outputs = {
        f"{task}.{name}": path
        for task, values in task_outputs.items()
        for name, path in values.items()
    }
    inputs = _logical_inputs(config, task_names)
    if execution and execution["calibrate_implementation"] == "sparse" and "calibrate" in task_names:
        inputs["calibrate_sparse_source"] = Path(__file__).parent / "core" / "sparse_calibrate.py"
        inputs["package_path_safety_source"] = Path(__file__).parent / "core" / "path_safety.py"
    return write_run_manifest(
        config.output_root,
        tasks=task_names,
        inputs=inputs,
        outputs=outputs,
        parameters={**config.public_parameters(), **({"execution": execution} if execution else {})},
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        _print_tasks()
        return 0

    import math
    if (args.threads < 1 or not math.isfinite(args.feature_cache_mib) or args.feature_cache_mib < 0
            or not math.isfinite(args.max_dense_calibrate_mib) or args.max_dense_calibrate_mib <= 0):
        raise ValueError("positive thread/dense budgets and nonnegative finite cache budget required")
    config = load_config(args.config)
    if args.command == "check":
        return _check(config)

    task_names = list(RUN_ORDER) if args.command == "all" else [args.command]
    _guard_output_scope(config)
    # Check every selected task before the first (potentially expensive) fit.
    for task_name in task_names:
        missing = _missing_inputs(config, task_name)
        if missing:
            details = "\n".join(f"  {label}: {path}" for label, path in missing)
            raise FileNotFoundError(f"{task_name} is missing required inputs:\n{details}")
    inputs = _logical_inputs(config, task_names)
    if ("calibrate" in task_names and args.calibrate_implementation == "dense"
            and {"fd_main", "gcn1_vocabulary"} <= inputs.keys()):
        # Avoid hashing a multi-GB dense GCN1 source just to reject its payload.
        TASK_BY_NAME["calibrate"].load().dense_input_metadata(config, max_dense_mib=args.max_dense_calibrate_mib)
    if args.calibrate_implementation == "sparse" and "calibrate" in task_names:
        inputs["calibrate_sparse_source"] = Path(__file__).parent / "core" / "sparse_calibrate.py"
        inputs["package_path_safety_source"] = Path(__file__).parent / "core" / "path_safety.py"
    execution = {"threads": args.threads, "feature_cache_mib": args.feature_cache_mib,
                 "calibrate_implementation": args.calibrate_implementation,
                 "max_dense_calibrate_mib": args.max_dense_calibrate_mib}
    from threadpoolctl import threadpool_limits
    # Hash each physical source once before work; reuse hashes in the manifest,
    # while retaining stat identities to reject input changes before completion.
    with threadpool_limits(limits=args.threads), fitting_session(inputs, cache_mib=args.feature_cache_mib):
        marker = _claim_output_root(config)
        task_outputs = {}
        for task_name in task_names:
            if task_name == "calibrate" and args.calibrate_implementation == "sparse":
                from core.sparse_calibrate import run as sparse_calibrate
                task_outputs[task_name] = sparse_calibrate(config)
            elif task_name == "calibrate" and args.max_dense_calibrate_mib != 1024:
                task_outputs[task_name] = TASK_BY_NAME[task_name].load().run(config, max_dense_mib=args.max_dense_calibrate_mib)
            else:
                task_outputs[task_name] = _run_one(config, task_name)
        manifest = _write_manifest(config, task_names, task_outputs, execution=execution)
    marker.unlink()
    print(f"Run completed. Manifest saved to {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
