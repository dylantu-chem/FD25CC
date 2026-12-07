"""Evaluate W1-F12 predictions on matched FD structures withheld from DL training."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from core.config import RunConfig
from core.data import (load_fd_exclusions, load_int_list, read_csv_checked,
                       read_main_table, validate_numeric_columns, write_json)
from core.delta import (load_delta_dataset, load_external_dataset,
                        reconstruct_high_level, write_model_artifact)
from core.metrics import regression_metrics
from core.reporting import mae_rmse
from core.partial_ridge import PartialRidgeRegression
from core.validation import paper_cv_exclusions, select_alpha_cv

TARGET_DEFINITION = "TAE_W1-F12 - TAE_CCM"
PREDICTION_DEFINITION = "TAE_CCSD(T) + predicted_residual"


def required_inputs(config: RunConfig) -> dict[str, Path]:
    keys = ('holdout_train_struids', 'holdout_test_struids', 'fd_holdout_pairs',
            'dl_main', 'dl_gcn0', 'dl_g0g0', 'dl_rare_struids', 'fd_main',
            'fd_gcn0', 'fd_g0g0', 'fd_exclude_struids', 'holdout_reference',
            'gcn0_vocabulary', 'g0g0_vocabulary')
    return {key: config.input_path(key) for key in keys
            if config.values["inputs"][key] is not None}


def load_holdout_split(train_path, test_path, available_ids):
    """Require an explicit, nonempty, complete and disjoint DL partition."""
    train = set(load_int_list(train_path, 'holdout training DL IDs'))
    test = set(load_int_list(test_path, 'holdout test DL IDs'))
    available = set(map(int, available_ids))
    if not train or not test:
        raise ValueError('holdout training and test sets must both be nonempty')
    if train & test:
        raise ValueError('holdout training and test IDs overlap')
    if train | test != available:
        raise ValueError('holdout split must partition the complete DL dataset')
    return train, test


def _load_pairs(path, test_ids, threshold, config):
    public = read_csv_checked(path, 'matched-conformer table')
    retained_column = config.column('pair_retained_in_training')
    if retained_column in public.columns:
        pairs = read_public_holdout_pairs(path, config)
        expected = set(pairs.loc[~pairs['retained_in_holdout_training'], 'dl_struid'])
        if expected != set(test_ids):
            raise ValueError('public pair flags must identify every test DL ID exactly')
        return (pairs.loc[~pairs['retained_in_holdout_training'],
                          ['dl_struid', 'best_fd_struid']]
                .sort_values('dl_struid').reset_index(drop=True))
    columns = {'dl_struid': config.column('pair_dl_struid'),
               'best_fd_struid': config.column('pair_fd_struid'),
               'rmsd_heavy_A': config.column('pair_rmsd_angstrom'),
               'status': config.column('pair_status')}
    pairs = read_csv_checked(path, 'matched-conformer table', columns.values())
    pairs = pairs.rename(columns={value: key for key, value in columns.items()})
    pairs = pairs[pairs['status'] == 'ok'].copy()
    for column in ('dl_struid', 'best_fd_struid', 'rmsd_heavy_A'):
        pairs[column] = pd.to_numeric(pairs[column], errors='raise')
    if not np.isfinite(pairs[['dl_struid', 'best_fd_struid', 'rmsd_heavy_A']]).all().all():
        raise ValueError('matched-conformer table contains NaN or infinite values')
    for column in ('dl_struid', 'best_fd_struid'):
        values = pairs[column]
        if ((values != np.floor(values)).any() or (values < -(2**63)).any()
                or (values >= 2**63).any()):
            raise ValueError('matched-conformer table must contain integer IDs')
        pairs[column] = values.astype(np.int64)
    if (pairs['rmsd_heavy_A'] < 0).any():
        raise ValueError('matched-conformer RMSD must be non-negative')
    pairs = pairs[(pairs['rmsd_heavy_A'] <= threshold)
                  & pairs['dl_struid'].isin(test_ids)].copy()
    if pairs['dl_struid'].duplicated().any():
        raise ValueError('matched-conformer table contains duplicate DL structure IDs')
    if pairs['best_fd_struid'].duplicated().any():
        raise ValueError('matched-conformer table contains duplicate FD structure IDs')
    if set(pairs['dl_struid']) != set(test_ids):
        raise ValueError('pair map must contain exactly one valid pair for every test DL ID')
    return pairs[['dl_struid', 'best_fd_struid', 'rmsd_heavy_A']].sort_values('dl_struid').reset_index(drop=True)


def read_public_holdout_pairs(path, config):
    """Read audited identity/partition flags; do not invent or recompute RMSD."""
    columns = {key: config.column(role) for key, role in (
        ('dl_struid', 'pair_dl_struid'), ('best_fd_struid', 'pair_fd_struid'),
        ('retained_in_holdout_training', 'pair_retained_in_training'))}
    pairs = read_csv_checked(path, 'public matched-conformer table', columns.values())
    pairs = pairs[list(columns.values())].rename(columns={v: k for k, v in columns.items()})
    for column in ('dl_struid', 'best_fd_struid'):
        raw = pairs[column].astype(str)
        if not raw.str.fullmatch(r'[0-9]+').all():
            raise ValueError('public matched-conformer IDs must be nonnegative integers')
        ids = raw.map(int)
        if (ids >= 2**63).any() or ids.duplicated().any():
            raise ValueError('public matched-conformer IDs must be unique int64 values')
        pairs[column] = ids.astype(np.int64)
    flags = pairs['retained_in_holdout_training'].astype(str).str.lower()
    if not flags.isin(['true', 'false']).all():
        raise ValueError('retained_in_holdout_training must contain true or false')
    pairs['retained_in_holdout_training'] = flags.eq('true')
    return pairs


def public_holdout_split(path, available_ids, config):
    pairs = read_public_holdout_pairs(path, config)
    available = set(map(int, available_ids))
    if not set(pairs['dl_struid']) <= available:
        raise ValueError('public pair map contains IDs outside the complete DL dataset')
    if config.h2_struid in set(pairs['dl_struid']):
        raise ValueError('H2 must not be in the heavy-atom pair map')
    test = set(pairs.loc[~pairs['retained_in_holdout_training'], 'dl_struid'])
    train = available - test
    if not train or not test:
        raise ValueError('holdout training and test sets must both be nonempty')
    return train, test


def validate_training_support(full_x, train_x, gcn0_count):
    """Every descriptor present in full DL remains represented in training."""
    full = (full_x > 0).any(axis=0)
    train = (train_x > 0).any(axis=0)
    if not np.array_equal(full, train):
        raise ValueError('holdout training lost full-DL descriptor support')
    return train, {'gcn0_full': int(full[:gcn0_count].sum()),
                   'gcn0_train': int(train[:gcn0_count].sum()),
                   'g0g0_full': int(full[gcn0_count:].sum()),
                   'g0g0_train': int(train[gcn0_count:].sum())}


def _holdout_metrics(y_true, y_pred):
    observed = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if observed.size == 0 or observed.shape != predicted.shape:
        raise ValueError('holdout metric arrays must be non-empty and aligned')
    error = predicted-observed
    return {'n': int(observed.size), **regression_metrics(observed, predicted),
            'max_abs_err': float(np.max(np.abs(error))), 'mean_err': float(np.mean(error))}


def run(config: RunConfig) -> dict[str, Path]:
    p = required_inputs(config)
    output = config.output_dir("holdout")
    full = load_delta_dataset(
        main_csv=p['dl_main'], gcn0_csv=p['dl_gcn0'], g0g0_csv=p['dl_g0g0'],
        gcn0_vocabulary=p['gcn0_vocabulary'], g0g0_vocabulary=p['g0g0_vocabulary'],
        id_column=config.column('struid'), label="DL-W1F12 holdout training",
        target_column=config.column('dl_tae_w1f12'),
        lower_level_column=config.column("dl_tae_ccm"),
        target_scale=config.kcal_per_hartree, lower_level_scale=config.kcal_per_hartree)
    if 'holdout_train_struids' in p:
        train_ids, test_ids = load_holdout_split(p['holdout_train_struids'], p['holdout_test_struids'], full.struids)
    else:
        train_ids, test_ids = public_holdout_split(p['fd_holdout_pairs'], full.struids, config)
    pairs = _load_pairs(p['fd_holdout_pairs'], test_ids, config.rmsd_threshold, config)
    training = full.subset(np.isin(full.struids, list(train_ids)))
    gcn0_count = int(min(full.regularized_feature_indices))
    support, coverage = validate_training_support(full.x, training.x, gcn0_count)
    exclusions = paper_cv_exclusions(p['dl_rare_struids'], config.h2_struid, full.struids)
    effective = sorted(set(exclusions) & train_ids)
    alpha_data = training.subset(~np.isin(training.struids, effective))
    selection = select_alpha_cv(alpha_data.x, alpha_data.residual_target,
        alpha_data.regularized_feature_indices, config.alpha_grid,
        n_splits=config.inner_folds, random_state=config.seed)
    selection.update(purpose='select alpha on reduced DL training only; external test never used',
        holdout_deleted_before_selection=len(test_ids),
        special_struids_excluded_from_selection=effective,
        selection_sample_count=int(len(alpha_data.struids)))
    selected = float(selection['selected_alpha'])
    model = PartialRidgeRegression(training.regularized_feature_indices, alpha=selected).fit(training.x, training.residual_target)
    external = load_external_dataset(
        main_csv=p['fd_main'], gcn0_csv=p['fd_gcn0'], g0g0_csv=p['fd_g0g0'],
        gcn0_vocabulary=p['gcn0_vocabulary'], g0g0_vocabulary=p['g0g0_vocabulary'],
        id_column=config.column('struid'), label="FD25CC-E holdout set",
        lower_level_column=config.column("fd_tae_ccsdt"),
        lower_level_scale=config.kcal_per_hartree,
        excluded_struids=load_fd_exclusions(p['fd_exclude_struids']),
        selected_struids=pairs['best_fd_struid'].tolist(), max_matrix_mib=16)
    positions = {int(sid): i for i, sid in enumerate(external.struids)}
    missing = set(pairs['best_fd_struid'])-set(positions)
    if missing:
        raise ValueError(f'matched FD structures are missing or excluded: {sorted(missing)[:10]}')
    order = [positions[int(sid)] for sid in pairs['best_fd_struid']]
    x, baseline = external.x[order], external.lower_level[order]
    dl_positions = {int(sid): i for i, sid in enumerate(full.struids)}
    dl_order = [dl_positions[int(sid)] for sid in pairs['dl_struid']]
    mismatch = np.any(x != full.x[dl_order], axis=1)
    unseen = np.any(x[:, ~support] > 0, axis=1)
    if mismatch.any() or unseen.any():
        raise ValueError('holdout pairs have inconsistent or unsupported descriptors')
    reference_column = config.column('dl_tae_w1f12')
    reference = read_main_table(p['holdout_reference'], (reference_column,),
        'holdout W1-F12 reference', id_column=config.column('struid'), select_columns=True)
    validate_numeric_columns(reference, (reference_column,), 'holdout W1-F12 reference')
    reference = reference.set_index('struid')
    if not test_ids <= set(reference.index):
        raise ValueError('reference TAE values are missing')
    truth = np.array([float(reference.loc[int(sid), reference_column]) for sid in pairs['dl_struid']])*config.kcal_per_hartree
    if not np.allclose(truth, full.high_level[dl_order], rtol=0, atol=1e-10):
        raise ValueError('holdout reference differs from DL main table or units')
    prediction = reconstruct_high_level(baseline, model.predict(x).reshape(-1))
    metrics, raw = _holdout_metrics(truth, prediction), _holdout_metrics(truth, baseline)
    output.mkdir(parents=True, exist_ok=True)
    detail = pairs.copy()
    detail['reference_TAE_W1-F12_kcal_mol'] = truth
    detail["baseline_TAE_CCSD(T)_kcal_mol"] = baseline
    detail['predicted_TAE_W1-F12_kcal_mol'] = prediction
    detail['error_kcal_mol'] = prediction-truth
    detail['fd_vs_dl_descriptor_mismatch'] = mismatch
    detail['fd_has_unseen_training_descriptor'] = unseen
    predictions_path = output/'holdout_predictions.csv'
    detail.to_csv(predictions_path, index=False)
    summary = {'task': "holdout", 'unit': 'kcal/mol',
        'target_definition': TARGET_DEFINITION, 'prediction_definition': PREDICTION_DEFINITION,
        'external_test': {'evaluation_type': 'external_holdout', 'sample_count': metrics['n'],
                         **mae_rmse(metrics), 'max_absolute_error': metrics['max_abs_err'], 'mean_error': metrics['mean_err']},
        'raw_baseline': mae_rmse(raw),
        'production_model': {'selected_alpha': selected, 'training_sample_count': len(train_ids),
                             'alpha_selection_sample_count': len(alpha_data.struids)},
        'holdout_protocol': {'test_count': len(test_ids), 'training_test_disjoint': True,
                             'training_support_equals_full_DL': True, 'coverage': coverage,
                             'rmsd_threshold_angstrom_inclusive': config.rmsd_threshold, 'reflect': False},
        'prediction_output': {'file': predictions_path.name, 'scope': 'external_matched_conformer_holdout'}}
    outputs = {'summary': write_json(output/'summary.json', summary),
        'model': write_model_artifact(model, full.feature_names, output, task="holdout",
            model_type='partial_ridge_regression', target_definition=TARGET_DEFINITION,
            prediction_definition=PREDICTION_DEFINITION, selected_alpha=selected,
            regularized_feature_indices=full.regularized_feature_indices),
        'validation': write_json(output/'validation.json', {'task': "holdout", 'unit': 'kcal/mol',
            'target_definition': TARGET_DEFINITION, 'prediction_definition': PREDICTION_DEFINITION,
            'alpha_selection': selection, 'coverage': coverage,
            'split': {'training_count': len(train_ids), 'test_count': len(test_ids),
                      'training_test_disjoint': True, 'all_test_removed_before_selection': True}}),
        'predictions': predictions_path}
    print(f'Holdout task completed. Results saved to {output}')
    return outputs
