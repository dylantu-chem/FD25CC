"""Shared numerical and reproducibility constants for the publication workflows."""

from pathlib import Path


KCAL_PER_HARTREE = 627.509
DEFAULT_ALPHA_GRID = (
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    1e1,
    1e2,
    1e3,
    1e4,
    1e5,
)
DEFAULT_CV_SPLITS = 5
DEFAULT_CV_SEED = 43
H2_STRUID = 3935
FD_EXCLUDED_STRUIDS = (51896664,)
RARE_GCN0_MAX_FREQUENCY = 10
SAME_CONFORMER_RMSD_ANGSTROM = 0.015

CORE_DIR = Path(__file__).resolve().parent
CODE_DIR = CORE_DIR.parent
DEFAULT_GCN_LIB_DIR = CODE_DIR / "gcn_lib"
