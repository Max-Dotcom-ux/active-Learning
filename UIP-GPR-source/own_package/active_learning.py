import itertools
import os
import time
from typing import List, Optional, Sequence

import joblib
import numpy as np
import openpyxl
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from own_package.features_labels_setup import build_global_feature_scaler, load_data_to_fl
from own_package.others import create_excel_file, print_df_to_excel
from own_package.settings import load_section


EXPECTED_COMMITTEE_SIZE = 3
FEATURE_COLUMNS = ['X1', 'X2', 'X3', 'X4', 'X5']
LABEL_COLUMNS = ['VOC', 'JSC', 'FF']
ACTIVE_LEARNING_LEVELS = (
    np.array([0.3, 0.5, 0.8, 1.0, 1.2, 1.5], dtype=float),
    np.arange(3000.0, 6000.0 + 1.0, 300.0),
    np.arange(10.0, 40.0 + 1.0, 10.0),
    np.arange(10.0, 60.0 + 1.0, 10.0),
    np.arange(90.0, 150.0 + 1.0, 10.0),
)


def _unwrap_random_forest(model):
    """Return the underlying RF estimator, including label-scale wrappers."""
    estimator = getattr(model, 'estimator', model)
    return estimator if isinstance(estimator, RandomForestRegressor) else None


def load_model_ensemble(model_directory) -> List:
    """Load and validate the three-RF active-learning committee."""
    if not os.path.isdir(model_directory):
        raise FileNotFoundError(f'Active-learning model directory not found: {model_directory}')

    model_files = sorted(
        os.path.join(model_directory, filename)
        for filename in os.listdir(model_directory)
        if filename.lower().endswith('.pkl')
    )
    print(f'Loading models from {model_directory}. Total models = {len(model_files)}')
    if len(model_files) != EXPECTED_COMMITTEE_SIZE:
        raise RuntimeError(
            f'Expected exactly {EXPECTED_COMMITTEE_SIZE} RandomForestRegressor committee models, '
            f'but found {len(model_files)} in {model_directory}.'
        )

    model_store = []
    for model_file in model_files:
        try:
            model = joblib.load(model_file)
        except Exception as exc:
            raise RuntimeError(f'Failed to load model file {model_file}: {exc}') from exc
        if _unwrap_random_forest(model) is None:
            raise TypeError(
                f'Active-learning committee file is not a RandomForestRegressor: {model_file} '
                f'(loaded type: {type(model).__name__}).'
            )
        model_store.append(model)
        print(f'RandomForestRegressor loaded: {model_file}')
    return model_store


def model_ensemble_prediction(model_store, features_c_norm):
    """Return committee mean and population standard deviation."""
    if len(model_store) != EXPECTED_COMMITTEE_SIZE:
        raise ValueError(
            f'Exactly {EXPECTED_COMMITTEE_SIZE} models are required, got {len(model_store)}.'
        )
    features_c_norm = np.asarray(features_c_norm, dtype=float)
    if features_c_norm.ndim == 1:
        features_c_norm = features_c_norm.reshape(1, -1)
    if features_c_norm.ndim != 2 or not np.isfinite(features_c_norm).all():
        raise ValueError(f'features_c_norm must be a finite 2D array, got {features_c_norm.shape}.')

    predictions_store = []
    for model in model_store:
        prediction = np.asarray(model.predict(features_c_norm), dtype=float)
        if prediction.ndim == 1:
            prediction = prediction.reshape(-1, 1)
        if prediction.shape[0] != features_c_norm.shape[0]:
            raise ValueError(
                f'Committee prediction row mismatch: expected {features_c_norm.shape[0]}, '
                f'got {prediction.shape[0]}.'
            )
        if not np.isfinite(prediction).all():
            raise ValueError('A committee model returned NaN or infinite predictions.')
        predictions_store.append(prediction)

    if len(set(prediction.shape for prediction in predictions_store)) != 1:
        raise ValueError('The three RF committee models returned incompatible prediction shapes.')
    prediction_array = np.asarray(predictions_store, dtype=float)
    return np.mean(prediction_array, axis=0), np.std(prediction_array, axis=0)


def compute_committee_uncertainty(prediction_std, label_scale):
    """Return the original RF disagreement uncertainty and its components."""
    prediction_std = np.asarray(prediction_std, dtype=float)
    label_scale = np.asarray(label_scale, dtype=float).reshape(-1)
    if prediction_std.ndim != 2 or prediction_std.shape[1] != label_scale.size:
        raise ValueError(
            f'Prediction std/label scale mismatch: {prediction_std.shape} vs {label_scale.shape}'
        )
    if not np.isfinite(prediction_std).all() or not np.isfinite(label_scale).all():
        raise ValueError('Prediction uncertainty inputs contain NaN or infinite values.')
    safe_label_scale = label_scale.copy()
    safe_label_scale[safe_label_scale == 0.0] = 1.0
    normalized_std = prediction_std / safe_label_scale.reshape(1, -1)
    disagreement = np.sum(normalized_std, axis=1)
    return disagreement, normalized_std


def _candidate_space(bounds: Optional[Sequence[Sequence[int]]]) -> np.ndarray:
    if bounds is None:
        bounds = [(0, len(levels) - 1) for levels in ACTIVE_LEARNING_LEVELS]
    if len(bounds) != len(ACTIVE_LEARNING_LEVELS):
        raise ValueError(f'Expected {len(ACTIVE_LEARNING_LEVELS)} bounds, got {len(bounds)}.')

    selected_levels = []
    for feature_name, levels, bound in zip(FEATURE_COLUMNS, ACTIVE_LEARNING_LEVELS, bounds):
        if len(bound) != 2:
            raise ValueError(f'Bound for {feature_name} must contain [low_index, high_index].')
        low, high = int(bound[0]), int(bound[1])
        if low < 0 or high >= len(levels) or low > high:
            raise ValueError(
                f'Invalid active-learning index bound for {feature_name}: {bound}; '
                f'valid indices are 0..{len(levels) - 1}.'
            )
        selected_levels.append(levels[low:high + 1])
    return np.asarray(list(itertools.product(*selected_levels)), dtype=float)


def _recipe_key(recipe):
    return tuple(np.round(np.asarray(recipe, dtype=float), decimals=10).tolist())


def _global_normalize(features_raw, fl, global_scaler):
    features_raw = np.asarray(features_raw, dtype=float)
    if features_raw.ndim == 1:
        features_raw = features_raw.reshape(1, -1)
    normalized = features_raw.copy()
    normalized[:, fl.scale_mask] = global_scaler.transform(features_raw[:, fl.scale_mask])
    return normalized


def _minimum_normalized_distance(candidates_norm, known_norm, chunk_size=2048):
    """Minimum Euclidean distance to the known set in fixed [0, 1] geometry."""
    candidates_norm = np.asarray(candidates_norm, dtype=float)
    known_norm = np.asarray(known_norm, dtype=float)
    if candidates_norm.ndim != 2 or known_norm.ndim != 2:
        raise ValueError('Candidate and known feature arrays must both be 2D.')
    if candidates_norm.shape[1] != known_norm.shape[1] or known_norm.shape[0] == 0:
        raise ValueError('Candidate/known dimensions must match and the known set cannot be empty.')

    minimum_distance = np.empty(candidates_norm.shape[0], dtype=float)
    for start in range(0, candidates_norm.shape[0], int(chunk_size)):
        stop = min(start + int(chunk_size), candidates_norm.shape[0])
        difference = candidates_norm[start:stop, None, :] - known_norm[None, :, :]
        minimum_distance[start:stop] = np.min(np.linalg.norm(difference, axis=2), axis=1)
    return minimum_distance


def acquisition_opt(
    bounds,
    loader_file,
    normalise_labels,
    write_dir,
    opt_mode='random_search',
    opt_params=None,
    batch_size=None,
    ignore_distance=False,
    norm_mask=None,
    batch_runs=None,
    random_state=None,
):
    """Select one batch through sequential random searches.

    Each pick samples a fresh, unique pool from the active-learning design grid,
    ranks it by the original ``RF uncertainty * L2`` score, selects the top
    recipe, and immediately treats that recipe as known before the next pick.
    The default unseeded generator intentionally makes independent executions
    explore different random candidate pools.
    """
    settings = load_section('active_learning')
    if batch_runs is not None:
        batch_size = batch_runs
    if batch_size is None:
        batch_size = settings['batch_size']
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f'batch_size must be >= 1, got {batch_size}.')
    if str(opt_mode).lower() not in ('random', 'random_search'):
        raise ValueError("Active learning now supports opt_mode='random_search' only.")

    opt_params = {} if opt_params is None else dict(opt_params)
    random_search_size = int(opt_params.get('random_search_size', settings['candidate_pool_size']))
    if random_search_size < 1:
        raise ValueError(f'random_search_size must be >= 1, got {random_search_size}.')

    model_store = load_model_ensemble(os.path.join(write_dir, 'models'))
    fl = load_data_to_fl(loader_file, normalise_labels=normalise_labels, norm_mask=norm_mask)
    if fl.features_c.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(
            f'Active learning expects {len(FEATURE_COLUMNS)} recipe features, '
            f'got {fl.features_c.shape[1]}.'
        )
    global_scaler = build_global_feature_scaler(fl.features_c.shape[1], norm_mask=fl.norm_mask)
    known_features_global_norm = _global_normalize(fl.features_c, fl, global_scaler)
    label_scale = np.std(fl.labels, axis=0).astype(float)
    label_scale[label_scale == 0.0] = 1.0
    known_recipe_keys = {_recipe_key(row) for row in fl.features_c}
    full_candidate_space = _candidate_space(bounds)
    design_keys = {_recipe_key(row) for row in full_candidate_space}
    if full_candidate_space.shape[0] - len(design_keys.intersection(known_recipe_keys)) < batch_size:
        raise RuntimeError('The active-learning design space has fewer unknown recipes than batch_size.')

    rng = np.random.default_rng(random_state)
    os.makedirs(write_dir, exist_ok=True)
    excel_file = create_excel_file(os.path.join(write_dir, f'{opt_mode}_acq.xlsx'))
    workbook = openpyxl.Workbook()
    workbook.remove(workbook['Sheet'])
    selected_rows = []

    print(f'[INFO] Sequential random-search selection: batch_size={batch_size}')
    print(f'[INFO] Candidate pool per pick: up to {random_search_size}')
    print(f'[INFO] Initial known set size: {known_features_global_norm.shape[0]}')

    for batch_idx in range(batch_size):
        start_time = time.time()
        known_size_before = known_features_global_norm.shape[0]
        available_candidates = np.asarray(
            [row for row in full_candidate_space if _recipe_key(row) not in known_recipe_keys],
            dtype=float,
        )
        sample_size = min(random_search_size, available_candidates.shape[0])
        sampled_indices = rng.choice(available_candidates.shape[0], size=sample_size, replace=False)
        candidates_raw = available_candidates[sampled_indices]
        candidates_model_norm = fl.apply_scaling(candidates_raw)
        candidates_global_norm = _global_normalize(candidates_raw, fl, global_scaler)

        prediction_mean, prediction_std = model_ensemble_prediction(
            model_store,
            candidates_model_norm,
        )
        if prediction_mean.shape[1] != len(LABEL_COLUMNS):
            raise ValueError(
                f'RF committee must predict {len(LABEL_COLUMNS)} labels, '
                f'got {prediction_mean.shape[1]}.'
            )
        disagreement, normalized_std = compute_committee_uncertainty(
            prediction_std,
            label_scale,
        )
        l2_distance = _minimum_normalized_distance(
            candidates_global_norm,
            known_features_global_norm,
        )
        acquisition_score = disagreement if ignore_distance else l2_distance * disagreement
        std_total_raw = np.sum(prediction_std, axis=1)

        data = np.column_stack((
            candidates_raw,
            acquisition_score,
            disagreement,
            l2_distance,
            std_total_raw,
            prediction_mean,
            prediction_std,
            normalized_std,
        ))
        columns = (
            FEATURE_COLUMNS
            + ['A_score', 'disagreement', 'L2', 'Std_total_raw']
            + [f'Pred_{label}' for label in LABEL_COLUMNS]
            + [f'Std_{label}' for label in LABEL_COLUMNS]
            + [f'StdNorm_{label}' for label in LABEL_COLUMNS]
        )
        ranked_df = pd.DataFrame(data=data, columns=columns)
        ranked_df = ranked_df.sort_values('A_score', ascending=False, kind='mergesort').reset_index(drop=True)
        ranked_df.insert(0, 'Candidate_Rank', np.arange(1, len(ranked_df) + 1))

        best_row = ranked_df.iloc[0].copy()
        best_recipe = best_row[FEATURE_COLUMNS].to_numpy(dtype=float)
        best_key = _recipe_key(best_recipe)
        if best_key in known_recipe_keys:
            raise RuntimeError('Internal error: random search selected a recipe already in the known set.')

        known_recipe_keys.add(best_key)
        known_features_global_norm = np.vstack((
            known_features_global_norm,
            _global_normalize(best_recipe, fl, global_scaler),
        ))
        best_row['Selection_Order'] = batch_idx + 1
        best_row['Known_Set_Size_Before'] = known_size_before
        best_row['Known_Set_Size_After'] = known_features_global_norm.shape[0]
        best_row['Random_Candidate_Count'] = sample_size
        selected_rows.append(best_row)

        worksheet = workbook.create_sheet(title=f'Batch_{batch_idx + 1}')
        print_df_to_excel(df=ranked_df, ws=worksheet)
        print(
            f'[INFO] Pick {batch_idx + 1}/{batch_size}: selected {best_recipe.tolist()} | '
            f'A_score={best_row["A_score"]:.8g} | known={known_size_before}->{known_features_global_norm.shape[0]} | '
            f'time={time.time() - start_time:.2f}s'
        )

    summary_df = pd.DataFrame(selected_rows)
    front_columns = [
        'Selection_Order',
        'Known_Set_Size_Before',
        'Known_Set_Size_After',
        'Random_Candidate_Count',
    ]
    summary_df = summary_df[front_columns + [c for c in summary_df.columns if c not in front_columns]]
    summary_sheet = workbook.create_sheet(title='Sequential_Batch_Summary')
    print_df_to_excel(df=summary_df, ws=summary_sheet)
    workbook.save(excel_file)
    workbook.close()
    return summary_df, excel_file
