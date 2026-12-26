import os
import shutil
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from own_package.preprocessing import preprocess_new_data
from own_package.features_labels_setup import load_data_to_fl
from own_package.active_learning import load_model_ensemble, model_ensemble_prediction
from own_package.round_manager import (
    get_project_root,
    find_latest_processed_excel,
    find_latest_active_learning_round,
    validate_model_data_binding,
)

FEATURE_COLUMNS = ['X1', 'X2', 'X3', 'X4', 'X5']
DESIGN_SPACE = {
    'X1': [0.3, 0.5, 0.8, 1.0, 1.2, 1.5],
    'X2': [3000, 3300, 3600, 3900, 4200, 4500, 4800, 5100, 5400, 5700, 6000],
    'X3': [10, 20, 30, 40],
    'X4': [10, 20, 30, 40, 50, 60],
    'X5': [90, 100, 110, 120, 130, 140, 150],
}
DESIGN_MIN = np.array([0.3, 3000.0, 10.0, 10.0, 90.0], dtype=float)
DESIGN_MAX = np.array([1.5, 6000.0, 40.0, 60.0, 150.0], dtype=float)
DESIGN_RANGE = DESIGN_MAX - DESIGN_MIN
UNCOVERED_RATIO_TAUS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
UNCOVERED_RATIO_COLUMNS = ['run'] + [f'tau_{tau:.2f}' for tau in UNCOVERED_RATIO_TAUS]
EXPECTED_CANDIDATE_COUNT = 11088

def build_candidate_space() -> pd.DataFrame:
    candidate_values = [DESIGN_SPACE[col] for col in FEATURE_COLUMNS]
    return pd.DataFrame(product(*candidate_values), columns=FEATURE_COLUMNS)

def _coerce_feature_frame(features) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        column_lookup = {str(col).strip().lower(): col for col in features.columns}
        missing = [col for col in FEATURE_COLUMNS if col.lower() not in column_lookup]
        if missing:
            raise KeyError(f'Missing feature columns for uncovered ratio: {missing}')
        frame = features[[column_lookup[col.lower()] for col in FEATURE_COLUMNS]].copy()
        frame.columns = FEATURE_COLUMNS
    else:
        values = np.asarray(features, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.shape[1] != len(FEATURE_COLUMNS):
            raise ValueError(
                f'Expected {len(FEATURE_COLUMNS)} feature columns for uncovered ratio, got {values.shape[1]}'
            )
        frame = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    return frame.apply(pd.to_numeric, errors='coerce')

def normalize_by_design_range(features) -> np.ndarray:
    frame = _coerce_feature_frame(features)
    values = frame.values.astype(float)
    if np.isnan(values).any():
        raise ValueError('Cannot normalize features with missing values.')

    for idx, col in enumerate(FEATURE_COLUMNS):
        below = values[:, idx] < DESIGN_MIN[idx]
        above = values[:, idx] > DESIGN_MAX[idx]
        out_of_range = int(np.sum(below) + np.sum(above))
        if out_of_range > 0:
            print(
                f'WARNING: {col} has {out_of_range} values outside design range '
                f'[{DESIGN_MIN[idx]}, {DESIGN_MAX[idx]}]; using design-range formula for distance calculation.'
            )

    return (values - DESIGN_MIN) / DESIGN_RANGE

def _nearest_candidate_distances(candidate_norm: np.ndarray, real_norm: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(real_norm)
        distances, _ = tree.query(candidate_norm, k=1)
        return np.asarray(distances, dtype=float)
    except Exception:
        pass

    try:
        from sklearn.neighbors import NearestNeighbors

        nbrs = NearestNeighbors(n_neighbors=1)
        nbrs.fit(real_norm)
        distances, _ = nbrs.kneighbors(candidate_norm)
        return distances[:, 0].astype(float)
    except Exception:
        pass

    nearest = np.empty(candidate_norm.shape[0], dtype=float)
    chunk_size = 2048
    for start in range(0, candidate_norm.shape[0], chunk_size):
        stop = min(start + chunk_size, candidate_norm.shape[0])
        diff = candidate_norm[start:stop, None, :] - real_norm[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        nearest[start:stop] = np.min(dist, axis=1)
    return nearest

def compute_uncovered_ratio(real_features) -> dict:
    real_df = _coerce_feature_frame(real_features)
    missing_rows = int(real_df.isna().any(axis=1).sum())
    if missing_rows > 0:
        print(f'WARNING: dropping {missing_rows} real rows with missing X1-X5 values.')
    real_df = real_df.dropna(axis=0, how='any').reset_index(drop=True)

    before_dedup = len(real_df)
    real_df = real_df.drop_duplicates(subset=FEATURE_COLUMNS).reset_index(drop=True)
    duplicate_rows = before_dedup - len(real_df)
    if duplicate_rows > 0:
        print(f'WARNING: dropping {duplicate_rows} duplicate real X1-X5 combinations.')
    if len(real_df) == 0:
        raise ValueError('No valid real X1-X5 points available for uncovered ratio.')

    candidate_df = build_candidate_space()
    if len(candidate_df) != EXPECTED_CANDIDATE_COUNT:
        raise RuntimeError(
            f'Unexpected candidate space size: {len(candidate_df)} '
            f'(expected {EXPECTED_CANDIDATE_COUNT}).'
        )

    candidate_norm = normalize_by_design_range(candidate_df)
    real_norm = normalize_by_design_range(real_df)
    nearest_distance = _nearest_candidate_distances(candidate_norm, real_norm)

    n_candidate = int(len(candidate_df))

    tau_results = {}
    for tau in UNCOVERED_RATIO_TAUS:
        tau = float(tau)
        tau_n_uncovered = int(np.sum(nearest_distance > tau))
        tau_results[tau] = float(tau_n_uncovered / n_candidate)

    return {
        'n_real': int(len(real_df)),
        'n_candidate': n_candidate,
        'tau_results': tau_results,
    }

def load_uncovered_real_features(project_root: Path):
    source_candidates = [
        (project_root / 'raw_data_perovskite.xlsx', None),
        (project_root / 'excel' / 'Data_loader_Processed.xlsx', 'features'),
    ]
    for file_path, sheet_name in source_candidates:
        if not file_path.exists():
            continue
        if sheet_name is None:
            df = pd.read_excel(file_path)
        else:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
        return _coerce_feature_frame(df), file_path

    searched = ', '.join(str(path) for path, _ in source_candidates)
    raise FileNotFoundError(f'No real data file found for uncovered ratio. Searched: {searched}')

def _normalize_existing_uncovered_results(existing_df: pd.DataFrame) -> pd.DataFrame:
    if existing_df.empty:
        return pd.DataFrame(columns=UNCOVERED_RATIO_COLUMNS)

    existing_df = existing_df.dropna(axis=0, how='all').reset_index(drop=True)
    if existing_df.empty:
        return pd.DataFrame(columns=UNCOVERED_RATIO_COLUMNS)

    if all(col in existing_df.columns for col in UNCOVERED_RATIO_COLUMNS):
        return existing_df[UNCOVERED_RATIO_COLUMNS].copy()

    legacy_columns = [f'Uncovered_ratio_tau_{tau:.2f}' for tau in UNCOVERED_RATIO_TAUS]
    if all(col in existing_df.columns for col in legacy_columns):
        migrated_df = pd.DataFrame()
        migrated_df['run'] = [f'run_{idx + 1}' for idx in range(len(existing_df))]
        for tau, legacy_col in zip(UNCOVERED_RATIO_TAUS, legacy_columns):
            migrated_df[f'tau_{tau:.2f}'] = existing_df[legacy_col]
        return migrated_df[UNCOVERED_RATIO_COLUMNS]

    raise ValueError(
        'Existing uncovered_ratio_results.xlsx does not match the expected '
        'Uncovered_ratio sheet format.'
    )

def save_uncovered_ratio_excel(uncovered_metrics: dict, output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        existing_df = pd.read_excel(output_path, sheet_name='Uncovered_ratio')
        results_df = _normalize_existing_uncovered_results(existing_df)
    else:
        results_df = pd.DataFrame(columns=UNCOVERED_RATIO_COLUMNS)

    run_label = f'run_{len(results_df) + 1}'
    row = {'run': run_label}
    row.update({
        f'tau_{tau:.2f}': uncovered_metrics['tau_results'][float(tau)]
        for tau in UNCOVERED_RATIO_TAUS
    })
    results_df = pd.concat(
        [results_df, pd.DataFrame([row], columns=UNCOVERED_RATIO_COLUMNS)],
        ignore_index=True,
    )
    results_df = results_df[UNCOVERED_RATIO_COLUMNS]
    results_df.to_excel(output_path, sheet_name='Uncovered_ratio', index=False)
    return run_label

def build_processed_test_file(project_root: Path, raw_test_file: str, processed_dir_name: str = 'excel_test_eval') -> str:
    processed_dir = project_root / processed_dir_name
    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    os.makedirs(processed_dir, exist_ok=True)

    preprocess_new_data(read_excel_file=str(project_root / raw_test_file), write_dir=str(processed_dir))
    processed_file = processed_dir / 'Data_loader_Processed.xlsx'
    if not processed_file.exists():
        raise FileNotFoundError(f'Processed test file not found: {processed_file}')
    return str(processed_file)

def evaluate_current_round(train_processed_file: str = None, raw_test_file: str = 'raw_test_data.xlsx', models_dir: str = None, metrics_csv: str = None):
    project_root = get_project_root(__file__)

    if train_processed_file is None:
        train_processed_file = find_latest_processed_excel(project_root)
        if train_processed_file is None:
            raise FileNotFoundError('No processed excel found. Run run_preprocessing.py first.')

    if models_dir is None:
        latest_round, latest_dir = find_latest_active_learning_round(project_root / 'results' / 'active_learning')
        if latest_dir is None:
            raise FileNotFoundError('No active learning round models found. Run run_cross_validation.py first.')
        models_dir = os.path.join(latest_dir, 'models')
    else:
        latest_round = None

    if metrics_csv is None:
        metrics_csv = str(project_root / 'history_metrics.csv')

    if not os.path.exists(train_processed_file):
        raise FileNotFoundError(f'Training processed file not found: {train_processed_file}')
    if not os.path.exists(project_root / raw_test_file):
        raise FileNotFoundError(f'Test set file not found: {project_root / raw_test_file}')
    if not os.path.exists(models_dir):
        raise FileNotFoundError(f'Models directory not found: {models_dir}')

    validate_model_data_binding(models_dir, train_processed_file)

    fl_train = load_data_to_fl(train_processed_file, normalise_labels=False)
    n_samples = int(fl_train.features_c_norm.shape[0])
    uncovered_real_features, uncovered_real_data_path = load_uncovered_real_features(project_root)
    uncovered_metrics = compute_uncovered_ratio(uncovered_real_features)
    uncovered_output_path = project_root / 'uncovered_ratio_results.xlsx'
    uncovered_run_label = save_uncovered_ratio_excel(uncovered_metrics, uncovered_output_path)

    test_processed_file = build_processed_test_file(project_root, raw_test_file)
    fl_test = load_data_to_fl(
        test_processed_file,
        normalise_labels=False,
        scaler=fl_train.scaler,
        norm_mask=fl_train.norm_mask,
    )

    model_store = load_model_ensemble(models_dir)
    pred_mean, pred_std = model_ensemble_prediction(model_store, fl_test.features_c_norm)

    y_true = np.asarray(fl_test.labels, dtype=float)
    y_pred = np.asarray(pred_mean, dtype=float)

    relative_error = np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-8)
    mre_voc = float(np.mean(relative_error[:, 0]))
    mre_jsc = float(np.mean(relative_error[:, 1]))
    mre_ff = float(np.mean(relative_error[:, 2]))
    mre_total = float(np.mean([mre_voc, mre_jsc, mre_ff]))

    metrics_path = Path(metrics_csv)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    if latest_round is None:
        if metrics_path.exists():
            old_df = pd.read_csv(metrics_path)
            next_loop = int(old_df['loop'].max()) + 1 if len(old_df) > 0 else 1
        else:
            next_loop = 1
    else:
        next_loop = int(latest_round)

    row = {
        'loop': next_loop,
        'n_samples': n_samples,
        'MRE_VOC': mre_voc,
        'MRE_JSC': mre_jsc,
        'MRE_FF': mre_ff,
        'MRE_total': mre_total,
    }

    metric_columns = [
        'loop', 'n_samples',
        'MRE_VOC', 'MRE_JSC', 'MRE_FF', 'MRE_total',
    ]

    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        df = df.reindex(columns=metric_columns)
        df = df[df['loop'] != next_loop]
        df = pd.concat([df, pd.DataFrame([row], columns=metric_columns)], ignore_index=True)
        df = df.sort_values('loop')
    else:
        df = pd.DataFrame([row], columns=metric_columns)

    df.to_csv(metrics_path, index=False, encoding='utf-8-sig')

    print('=== Current round evaluation ===')
    print(f"loop      : {row['loop']}")
    print(f"n_samples : {row['n_samples']}")
    print(f"MRE_VOC   : {row['MRE_VOC']:.6f}")
    print(f"MRE_JSC   : {row['MRE_JSC']:.6f}")
    print(f"MRE_FF    : {row['MRE_FF']:.6f}")
    print(f"MRE_total : {row['MRE_total']:.6f}")
    print('--- Uncovered ratio ---')
    print(f"appended_run            : {uncovered_run_label}")
    print(f"real_data_file          : {uncovered_real_data_path}")
    print(f"n_real                  : {uncovered_metrics['n_real']}")
    print(f"n_candidate             : {uncovered_metrics['n_candidate']}")
    for tau, tau_metric in uncovered_metrics['tau_results'].items():
        print(f"tau={tau:.2f}: Uncovered_ratio={tau_metric:.6f}")
    print(f"uncovered_excel_path    : {uncovered_output_path}")
    print('previous rows preserved, new row appended.')
    print(f'Saved to  : {metrics_path}')

if __name__ == '__main__':
    evaluate_current_round()
