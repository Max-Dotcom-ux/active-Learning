"""Locate complete fusion runs and check model input provenance."""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from own_package.settings import PROJECT_ROOT, load_section


FUSION_OUTPUT_ROOT = PROJECT_ROOT / 'results'
FUSION_CONTRACT = 'component_PCE_noise_weighted_fusion'


def fusion_name(numel):
    return f'fusion_uip_n{numel}'


def fusion_signature():
    fusion = load_section('fusion')
    search = {
        'cross_validation': {key: fusion[key] for key in ('cv_folds', 'cv_seed', 'augmentation_seed')},
        'gpr': load_section('gpr'),
        'uip': load_section('uip'),
    }
    return hashlib.sha256(json.dumps(search, sort_keys=True).encode('utf-8')).hexdigest()


def fusion_records(directory, expected_numel=None, expected_signature=None):
    directory = Path(directory)
    if not (directory / 'summary.xlsx').is_file():
        raise ValueError(f'Fusion training is incomplete: {directory}')

    records = []
    for path in sorted((directory / 'data_store').glob('data_store_*.pkl')):
        with path.open('rb') as stream:
            records.extend(pickle.load(stream))
    if not records:
        raise ValueError(f'No candidate records found: {directory}')

    first_info = records[0]['info']
    count = first_info['candidate_count']
    folds = first_info['fold_count']
    if len(records) != count:
        raise ValueError(f'Fusion records contain {len(records)} of {count} candidates: {directory}')
    for record in records:
        info = record['info']
        if (info['prediction_contract'] != FUSION_CONTRACT
                or info['data_augmentation'] != 'uip'
                or info['candidate_count'] != count
                or info['fold_count'] != folds
                or (expected_numel is not None and info['augmentation_numel'] != expected_numel)
                or (expected_signature is not None and info['fusion_signature'] != expected_signature)):
            raise ValueError(f'Fusion run settings do not match: {directory}')

    expected_models = {
        f'mre_gpr_run{run}_{suffix}.pkl'
        for run in range(1, count + 1)
        for suffix in [*range(1, folds + 1), 'full']
    }
    actual_models = {path.name for path in (directory / 'models').glob('mre_gpr_run*.pkl')}
    if actual_models != expected_models:
        raise ValueError(f'Fusion model files are incomplete: {directory}')
    return records


def validate_fusion_training_data(directory, processed_file, expected_numel=None, expected_signature=None):
    from own_package.features_labels_setup import load_data_to_fl

    record = fusion_records(directory, expected_numel, expected_signature)[0]
    fl = load_data_to_fl(str(processed_file), normalise_labels=False)
    columns = ['X1', 'X2', 'X3', 'X4', 'X5', 'VOC', 'JSC', 'FF']
    saved = record['val']['df'][columns].to_numpy(dtype=float)
    current = np.hstack((fl.features_c, fl.labels))
    if saved.shape != current.shape or not np.allclose(saved, current, atol=1e-12, rtol=0):
        raise ValueError(f'The processed workbook does not match the fusion training rows: {processed_file}')
