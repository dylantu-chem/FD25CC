# FD25CC-E: GCN encoding and energy prediction

Use this code to encode molecular structures, fit energy corrections, and compare predictions with reference energies. It accompanies [FD25CC data release 1.0.0](https://doi.org/10.5281/zenodo.24919310). If you only need the published W1-F12 labels, read `TAE_W1-F12_Pred` in `FD25CC-E_TAE.csv`; no fitting is necessary.

- [Use a trained model](#use-a-trained-model) to predict an energy from descriptor counts and a lower-level energy.
- [Prepare inputs](#prepare-inputs) and [run a fit](#run-a-fit) to reproduce a task and its evaluation.
- [Compare conformer energies](#compare-conformer-energies) using the predictions from `calibrate`.

## Choose a task

[run.py](run.py) is the entry point for the five tasks below. FD denotes the 191,717 equilibrium structures in FD25CC-E; DL denotes the 5,150 reference structures in DL-W1F12. TAE means **electronic total atomization energy**, without zero-point or thermal corrections.

| Task | What the model learns | What you get |
|---|---|---|
| `calibrate` | FD molecular energies: `E_M062X` → `E_CCSD(T)`, using GCN1 counts | Fitted CCSD(T) single-point energies for FD, including the predictions used in the conformer analysis |
| `geometry` | DL molecular energies: `E_CCM` → `E_CCB` | The change in CCSD(T)/cc-pVDZ energy between the M06-2X/cc-pVDZ geometry (M) and the reference geometry (B) |
| `transfer` | DL atomization energies: `TAE_M062X` → `TAE_CCM` | FD predictions from `TAE_M062X`, evaluated against FD `TAE_CCSD(T)` |
| `holdout` | DL atomization energies: `TAE_CCM` → `TAE_W1-F12`, with test records excluded from training | W1-F12 TAE predictions for matched FD structures, evaluated against their DL references |
| `labels` | The same target as `holdout`, fitted on **all** DL records | W1-F12 TAE labels for FD structures, using FD `TAE_CCSD(T)` as the baseline |

The four DL tasks use GCN0 and GCN0–GCN0 counts. `holdout` and `labels` use the same FD baseline but **different fitted coefficients**: use `labels` to reproduce the published labels. These are model predictions, not direct W1-F12 calculations.

## Use a trained model

Download `coefficient.zip` from the matching Zenodo data record and unpack it. Choose `coefficient_<task>.json` from the task names above. Each JSON file maps descriptor names to coefficients `w[j]` and stores the intercept as `b`. Apply the coefficients directly to **raw counts** `n[j]`; match by descriptor name, not by position. A known zero count may be omitted; an unrecognized descriptor is not a zero.

~~~text
target_kcal_mol = 627.509 × (higher_Hartree − lower_Hartree)
correction_kcal_mol = b + Σ w[j] × n[j]
predicted_higher_Hartree = lower_Hartree + correction_kcal_mol / 627.509
~~~

**Example: water (FD structure 46).** Run this example in the directory containing `coefficient_labels.json`. It needs only the Python standard library. Water has one O02 environment, two H atoms and two H–O02 bonds (label `HO02`). The result can be checked against `TAE_W1-F12_Pred` for structure 46.

~~~python
import json
from pathlib import Path

w = json.loads(Path("coefficient_labels.json").read_text(encoding="utf-8"))
counts = {"O02": 1, "H": 2, "HO02": 2}
correction = w["b"] + sum(w[name] * n for name, n in counts.items())
tae_ccsdt = 0.33239391415999364  # Hartree, FD25CC-E_TAE.csv, struid 46
print(f"{tae_ccsdt + correction / 627.509:.12f}")  # 0.370581575510 Hartree
~~~

The coefficient files reproduce final-model predictions, not the models fitted in individual folds. To inspect fold-specific scores, run the corresponding fit and read `validation.json`.

## Prepare inputs

**Environment.** In a fresh Python 3.12 environment on Linux or WSL, run the following from the repository root. [requirements-reproduce.txt](requirements-reproduce.txt) lists the reference fitting environment; [requirements.txt](requirements.txt) gives broader version ranges. Results may differ slightly between numerical libraries.

~~~bash
python -m pip install -r requirements-reproduce.txt
cp config.example.json config.json
python run.py list
~~~

**Configuration.** In your copy of [config.example.json](config.example.json), set `inputs` to your file locations and `paths.output_root` to a new or empty directory. Relative paths start at the directory containing `config.json`. With the example unchanged, place the extracted Zenodo files and the standalone pair CSV in `data/`. Use `prepared/` for the FD energy table, the three ID lists and the encoder's `fd_counts/` and `dl_counts/` directories. `gcn_lib/` comes with the code; `results/` is created by the fit. These directories are relative to `config.json`, not required names. If you rename source columns, update `columns`; the defaults already match the released energy and pair tables.

### Energy tables

| Configuration key | Input |
|---|---|
| `dl_main` | Use `DL-W1F12.csv` directly. The tasks read `struid`, `E_CCM`, `E_CCB`, `TAE_M062X`, `TAE_CCM` and `TAE_W1-F12`. |
| `fd_main` | Prepare one row per **equilibrium** structure. Extract `struid`, `E_M062X` and `E_CCSD(T)` from each XYZ block's comment line in `FD25CC-E.xyz`. Join `TAE_M062X` and `TAE_CCSD(T)` from `FD25CC-E_TAE.csv` by `struid`. |
| `holdout_reference` | Use the same `DL-W1F12.csv`; the holdout reference column is `TAE_W1-F12`. |

Supply all energy columns in **Hartree**. Join files within each dataset by integer `struid`; use the pair table, not numerical ID equality, to match FD to DL. Keep the published **DL main-table row order** to reproduce the shuffled CV folds. Descriptor-table rows may be reordered because they are read by ID.

### Descriptor counts

Prepare one SDF per structure from `FD25CC-E.xyz` (FD) or `DL-W1F12_M.xyz` (DL). XYZ-to-SDF conversion is not included: the SDF must explicitly represent hydrogen atoms and their bonds and preserve the molecular connectivity. The encoder reads this graph; it does not reconstruct or verify a reference graph from coordinates.

[gcn_encoding.py](gcn_encoding.py) reads a CSV with a column named `struid`. For example, if your prepared FD table is `prepared/fd_main.csv` and your files are named like `fd25cc_000000000046.sdf`:

~~~bash
python gcn_encoding.py --main-csv prepared/fd_main.csv --sdf-dir sdf/fd \
  --sdf-pattern 'fd25cc_{struid:012d}.sdf' --output-dir prepared/fd_counts
~~~

For DL, use `--main-csv data/DL-W1F12.csv --sdf-dir sdf/dl --output-dir prepared/dl_counts` and the filename pattern of your DL files. Include the `{struid}` field in the pattern (zero-padding is allowed). Each ID must point to a **distinct file containing exactly one readable molecular record**. Empty or multi-record files and two IDs pointing to the same file, including via links, stop the run without replacing existing tables. Equal counts from distinct conformers are valid.

| Configuration keys | Encoder output to use |
|---|---|
| `fd_gcn0`, `dl_gcn0` | The respective dataset's `gcn0_str.csv`: 31 GCN0 count columns |
| `fd_g0g0`, `dl_g0g0` | `G0G0_str.csv`: 320 GCN0–GCN0 count columns |
| `fd_gcn1` | FD's `GCN1_str.csv`: 13,332 columns including H. The example reads the encoder's CSV directly and builds the sparse matrix in memory. The paper used a precomputed CSR `.npz` file; both input formats use the same default solver. No DL GCN1 input is needed for fitting. |
| `gcn0_vocabulary`, `g0g0_vocabulary`, `gcn1_vocabulary` | Use the files in [gcn_lib/](gcn_lib/) in their supplied order. The two pickle files should be loaded only from a trusted source. |

Each count table contains the ID and nonnegative integer counts. Check a known structure before encoding the full collection; the water example gives the expected GCN0 and bond counts. Allow at least 5.1 GB of disk space for the FD GCN1 CSV alone. Calibration reads it in chunks.

<details>
<summary>Optional: use a sparse GCN1 file instead of CSV</summary>

Calibration accepts a CSR `.npz` with `data` (positive integer counts stored as float64), `indices`, `indptr`, `shape`, `struids` (int64 row IDs) and `feature_order` (canonical Unicode labels). A plain SciPy `save_npz` file lacks the last two arrays. Use a local Linux/WSL path with no directory component named `storage`; the NPZ reader does not accept native Windows drive paths.

</details>

### Exclusions, descriptor coverage and matched pairs

To reproduce the five tasks on release 1.0.0, save these three UTF-8 JSON arrays of integer IDs in `prepared/`, each named after its configuration key (e.g. `dl_rare_struids.json`):

| Configuration key | Array contents |
|---|---|
| `dl_rare_struids` | `[238,3392,4079,4196,4560,4570,4583,4654,4697,4706,4712,4951]`. The code handles DL H₂ (3935) separately; do not add it here. |
| `fd_exclude_struids` | `[51896664]` (NH). NH remains in calibration but receives no W1-F12 label, leaving 191,716 labels. |
| `fd_uncovered_struids` | IDs with `Coverage_flag` equal to `Uncovered` in `FD25CC-E_TAE.csv` (24,466 including NH). This marks FD structures containing a GCN0–GCN0 type absent from **all 5,150 DL records**; it is not a GCN1 coverage flag. |

For `holdout`, set `fd_holdout_pairs` to the standalone `FD_DL_best_pairs.csv`. The program derives the split from the three published columns. You do not need separate training/test lists, alignment calculations or RMSD values.

- `dl_struid` and `best_fd_struid` identify a matched pair.
- In `retained_in_holdout_training`, `false` selects the 1,661 test pairs. The 37 matched DL records flagged `true` stay in training. All other DL records, including H₂, are also in training (3,489 total).

The supplied pairs have identical full Standard InChI and heavy-atom RMSD ≤ 0.015 Å without reflection. The fit checks that the training set retains all GCN0 and GCN0–GCN0 types observed in DL and that paired test structures have identical count vectors.

## Run a fit

~~~bash
python run.py check -c config.json
python run.py all -c config.json
~~~

`check` tests whether the files for all five tasks exist; it does not validate their contents. To run a single task, replace `all` with its name, e.g. `python run.py geometry -c config.json`. Choose a fresh `output_root` for each fit invocation. The default is one native thread; see `python run.py --help` for resource options.

**Read `<task>/summary.json` first.** Use `production_training_fit` for in-sample fit errors and `nested_cv_outer_test` for outer-fold performance (`geometry`, `transfer`, `labels`). For FD transfer performance or matched-pair holdout performance, use the respective task's `external_test`.

| Output under `output_root` | Contents |
|---|---|
| `calibrate/training_predictions.csv`, `geometry/training_predictions.csv` | Per-structure in-sample predictions |
| `transfer/external_predictions.csv`, `holdout/holdout_predictions.csv` | FD predictions, reference values and errors in kcal/mol; transfer also reports Covered/Uncovered |
| `labels/FD25CC-E_W1F12.csv` | Predicted `TAE_W1-F12_Pred` in **Hartree**, indexed by FD `struid` |
| `<task>/model.json`, `<task>/validation.json` | Fitted parameters and, except for calibrate, validation details |
| `manifest.json` | Run settings, package versions and file fingerprints |

Calibrate, geometry and transfer also produce diagnostic plots.

<details>
<summary>How fitting and cross-validation differ by task</summary>

- **Calibrate:** `python run.py calibrate -c config.json` fits ordinary least squares with an intercept and no regularization, using LSQR on the sparse GCN1 count matrix by default. The reported MAE and RMSE are training errors, not cross-validation scores.
- **Geometry, transfer and labels:** standardize features on each training fold and penalize only the GCN0–GCN0 coefficients (L2). Within each of five outer training sets, five inner folds select α by the lowest mean absolute error (MAE) among the eleven powers of ten from 10⁻⁵ to 10⁵; ties use the smaller α. The outer seed is 43; inner seeds are 44–48. MAE and root mean squared error (RMSE) are summarized across the five outer tests by their means and sample standard deviations (`ddof=1`). The 12 rare DL records and H₂ are excluded from CV, leaving 5,137 structures. The final model selects α separately on these structures, then refits on all 5,150.
- **Holdout:** uses the same partially penalized model. It selects α on 3,478 eligible training structures, refits on all 3,489 training structures, then evaluates the 1,661 pairs once.

</details>

## Compare conformer energies

After `calibrate`, run [mol.py](mol.py) with the FD table, **molecular energy** predictions (not TAE labels) and the released identifiers. For the example output root `results`:

~~~bash
python mol.py --main-csv prepared/fd_main.csv \
  --predictions-csv results/calibrate/training_predictions.csv \
  --identifiers-json data/FD25CC-E_Identifiers.json --output-dir conformer_results
~~~

The inputs must contain the same unique structure IDs. Choose an output directory that does **not** yet exist. The program groups structures by the full `FixedH_InChI`, retaining stereochemistry. In each group with at least two structures, the lowest CCSD(T) energy defines the reference (tie: smallest `struid`). Its own zero error is excluded. `summary.json` reports the equally weighted mean of the group MAEs and their **between-group sample standard deviation**. See `conformer_groups.csv` for individual groups and `conformer_relative_energies.png` for the plot. This analysis neither changes the fitting splits nor filters groups by GCN consistency.

## Code, citation and licence

[GCN.py](GCN.py) defines the descriptors. Each workflow is in [tasks/](tasks/): see [labels.py](tasks/labels.py) for full-DL training and FD label generation, and [holdout.py](tasks/holdout.py) for the matched split, support checks and test evaluation; [core/](core/) contains the input, fitting, validation and reporting routines they share. `mol.py` runs separately from `run.py all`.

To cite the software, use Jianing Tu, *FD25CC-E: GCN encoding and energy prediction*, version 1.0.0. Machine-readable citation metadata are available in [CITATION.cff](CITATION.cff).

The project code, GCN implementation and descriptor vocabularies are licensed under the [MIT License](LICENSE). Dependencies retain their own licences. When using the data or trained coefficients, cite the matching Zenodo dataset version and the associated article. See the data README for data licences and upstream attribution.
