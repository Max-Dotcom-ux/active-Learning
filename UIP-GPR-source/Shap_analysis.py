from pathlib import Path

import argparse
import hashlib
import json
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import shap

from own_package.features_labels_setup import load_data_to_fl
from own_package.ga_combination import (
    _load_ga_selection,
    _load_saved_model,
    _model_files_for_selected_run,
    _predict_array,
    _predict_selected_model_ensemble,
)
from own_package.fusion_workflow import validate_fusion_training_data
from own_package.round_manager import find_latest_processed_excel
from own_package.settings import PROJECT_ROOT
from run_inverse_design import _find_latest_ga_results, _load_source_dirs_from_ga


FEATURE_NAMES = ['X1', 'X2', 'X3', 'X4', 'X5']
FEATURE_DISPLAY_NAMES = {
    'X1': 'X1 (Concentration)',
    'X2': 'X2 (Rotation speed)',
    'X3': 'X3 (Rotation time)',
    'X4': 'X4 (Annealing time)',
    'X5': 'X5 (Annealing temperature)',
}
OUTPUT_NAMES = ['VOC', 'JSC', 'FF']
SHAP_INTERACTION_UNSUPPORTED_MESSAGE = (
    'SHAP interaction values are not directly supported for this model/explainer. '
    'Skip interaction plots.'
)
PLOT_FONT_FAMILY = 'Times New Roman'
PLOT_FONT_WEIGHT = 'bold'
MAX_BACKGROUND_ROWS = 100
MAX_AUGMENTED_ROWS = 1000
# Keep the SHAP dataset, trained models, and GA allocation from one experiment.
KERNEL_SHAP_NSAMPLES = 2 ** len(FEATURE_NAMES)
INTERACTION_REGION_GRID_SIZE = 80
INTERACTION_REGION_LEVELS = 21
INTERACTION_GOOD_COLOR = '#E18488'
INTERACTION_BAD_COLOR = '#084F99'
INTERACTION_NEUTRAL_COLOR = '#F7F7F7'
INTERACTION_UNIFIED_POINT_COLOR = '#303030'
INTERACTION_POINT_COLOR_STRENGTH = 1.55
INTERACTION_AXIS_PAD_RATIO = 0.025
INTERACTION_PAIRS = [('X2', 'X3'), ('X4', 'X5')]

ROUNDED_UIP_CACHE_VERSION = 1
ROUNDED_UIP_FIGURE_PIXELS = (650, 495)
ROUNDED_UIP_FIGURE_DPI = 150
ROUNDED_UIP_MAIN_AX_POSITION = (110 / 650, 103 / 495, 376 / 650, 371 / 495)
ROUNDED_UIP_COLORBAR_POSITION = (508 / 650, 103 / 495, 6 / 650, 371 / 495)
ROUNDED_UIP_BAR_AX_POSITION = (130 / 650, 125 / 495, 501 / 650, 324 / 495)
ROUNDED_UIP_FEATURE_DISPLAY_NAMES = [
    r'$\mathbf{C}_{\mathbf{SAM}}$',
    r'$\mathbf{V}_{\mathbf{SC}}$',
    r'$\mathbf{t}_{\mathbf{SC}}$',
    r'$\mathbf{t}_{\mathbf{A}}$',
    r'$\mathbf{T}_{\mathbf{A}}$',
]
ROUNDED_UIP_AXIS_SETTINGS = {
    'VOC': ((-0.021, 0.018), (-0.015, 0.0, 0.015)),
    'JSC': ((-0.25, 0.22), (-0.2, 0.0, 0.2)),
    'FF': ((-1.15, 1.10), (-1.0, 0.0, 1.0)),
}
ROUNDED_UIP_BAR_AXIS_SETTINGS = {
    'VOC': (
        (0.0, 0.008),
        (0.0, 0.002, 0.004, 0.006),
        (
            r'$\mathbf{0.000}$',
            r'$\mathbf{0.002}$',
            r'$\mathbf{0.004}$',
            r'$\mathbf{0.006}$',
        ),
    ),
    'JSC': (
        (0.0, 0.15),
        (0.0, 0.04, 0.08, 0.12),
        (
            r'$\mathbf{0.00}$',
            r'$\mathbf{0.04}$',
            r'$\mathbf{0.08}$',
            r'$\mathbf{0.12}$',
        ),
    ),
    'FF': (
        (0.0, 0.7),
        (0.0, 0.2, 0.4, 0.6),
        (
            r'$\mathbf{0.0}$',
            r'$\mathbf{0.2}$',
            r'$\mathbf{0.4}$',
            r'$\mathbf{0.6}$',
        ),
    ),
}
ROUNDED_UIP_BAR_COLORS = (
    '#115FA7',
    '#2B7CBA',
    '#4A98C9',
    '#6FB0D7',
    '#9CC9E1',
)
ROUNDED_UIP_KERNEL_SHAP_N_JOBS = 4
ROUNDED_UIP_PAIR_CACHE_VERSION = 1
ROUNDED_UIP_PAIR_FIGURE_PIXELS = (807, 482)
ROUNDED_UIP_PAIR_BAR_AX_POSITION = (
    143 / 807,
    218 / 482,
    652 / 807,
    216 / 482,
)
ROUNDED_UIP_PAIR_DOT_AX_POSITION = (
    143 / 807,
    8 / 482,
    652 / 807,
    192 / 482,
)
ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS = (650, 507)
ROUNDED_UIP_DEPENDENCE_AX_POSITION = (
    103 / 650,
    81 / 507,
    469 / 650,
    356 / 507,
)
ROUNDED_UIP_DEPENDENCE_SETTINGS = {
    'VOC': {
        'feature_name': 'X1',
        'feature_label': r'$\mathbf{C}_{\mathbf{SAM}}$',
        'filename': 'shap_dependence_CSAM_VOC.png',
        'x_limits': (0.235, 1.635),
        'x_ticks': (0.4, 0.6, 0.8, 1.0, 1.2, 1.4),
        'y_limits': (-0.02, 0.02),
        'y_ticks': (-0.02, -0.01, 0.0, 0.01, 0.02),
    },
    'JSC': {
        'feature_name': 'X5',
        'feature_label': r'$\mathbf{T}_{\mathbf{A}}$',
        'filename': 'shap_dependence_TA_JSC.png',
        'x_limits': (87.0, 153.0),
        'x_ticks': (90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0),
        'y_limits': (-0.2, 0.2),
        'y_ticks': (-0.2, -0.1, 0.0, 0.1, 0.2),
    },
    'FF': {
        'feature_name': 'X2',
        'feature_label': r'$\mathbf{V}_{\mathbf{SC}}$',
        'filename': 'shap_dependence_VSC_FF.png',
        'x_limits': (2850.0, 6150.0),
        'x_ticks': (3000.0, 4000.0, 5000.0, 6000.0),
        'y_limits': (-1.0, 1.0),
        'y_ticks': (-0.8, -0.4, 0.0, 0.4, 0.8),
    },
}
ROUNDED_UIP_INTERACTION_CACHE_VERSION = 1
ROUNDED_UIP_INTERACTION_FIGURE_PIXELS = (730, 559)
ROUNDED_UIP_INTERACTION_MAIN_AX_POSITION = (
    127 / 730,
    116 / 559,
    421 / 730,
    379 / 559,
)
ROUNDED_UIP_INTERACTION_COLORBAR_POSITION = (
    590 / 730,
    116 / 559,
    20 / 730,
    379 / 559,
)
ROUNDED_UIP_CSAM_TA_INTERACTION_X_LIMITS = (0.3, 1.5)
ROUNDED_UIP_CSAM_TA_INTERACTION_Y_LIMITS = (90.0, 150.0)
ROUNDED_UIP_CSAM_TA_INTERACTION_X_TICKS = (0.3, 0.6, 0.9, 1.2, 1.5)
ROUNDED_UIP_CSAM_TA_INTERACTION_Y_TICKS = (
    90.0,
    100.0,
    110.0,
    120.0,
    130.0,
    140.0,
    150.0,
)
ROUNDED_UIP_CSAM_VSC_INTERACTION_X_LIMITS = (0.3, 1.5)
ROUNDED_UIP_CSAM_VSC_INTERACTION_Y_LIMITS = (3000.0, 6000.0)
ROUNDED_UIP_CSAM_VSC_INTERACTION_X_TICKS = (0.3, 0.6, 0.9, 1.2, 1.5)
ROUNDED_UIP_CSAM_VSC_INTERACTION_Y_TICKS = (
    3000.0,
    4000.0,
    5000.0,
    6000.0,
)
ROUNDED_UIP_INTERACTION_POINT_RED = '#DA574E'
ROUNDED_UIP_INTERACTION_POINT_BLUE = '#4480B6'
ROUNDED_UIP_INTERACTION_POINT_GRAY = '#929BA1'
ROUNDED_UIP_INTERACTION_POINT_THRESHOLD = 0.001


def _get_feature_names():
    return list(FEATURE_NAMES)


def _get_feature_display_names(feature_names=None):
    feature_names = list(feature_names or _get_feature_names())
    return [
        FEATURE_DISPLAY_NAMES.get(feature_name, feature_name)
        for feature_name in feature_names
    ]


def _configure_matplotlib_fonts():
    """Apply a consistent bold Times New Roman style to every SHAP figure."""
    plt.rcParams.update({
        'font.family': PLOT_FONT_FAMILY,
        'font.weight': PLOT_FONT_WEIGHT,
        'axes.labelweight': PLOT_FONT_WEIGHT,
        'axes.titleweight': PLOT_FONT_WEIGHT,
        'legend.fontsize': 'medium',
        'mathtext.fontset': 'stix',
        'axes.unicode_minus': False,
    })


def _apply_roman_bold_to_figure(figure=None):
    """Force SHAP-created labels, ticks, legends, and colourbars to match."""
    figure = plt.gcf() if figure is None else figure
    for text in figure.findobj(match=Text):
        text.set_fontfamily(PLOT_FONT_FAMILY)
        text.set_fontweight(PLOT_FONT_WEIGHT)


def _validate_inputs(real_data_file, augmented_data_file, hparam_dir, ga_results_file):
    if not real_data_file.is_file():
        raise FileNotFoundError(f'Real SHAP data file not found: {real_data_file}')
    if not augmented_data_file.is_file():
        raise FileNotFoundError(f'Augmented SHAP data file not found: {augmented_data_file}')
    if not hparam_dir.is_dir():
        raise FileNotFoundError(f'Final GA hparam model directory not found: {hparam_dir}')
    if not (hparam_dir / 'models').is_dir():
        raise FileNotFoundError(f'Final GA model directory not found: {hparam_dir / "models"}')
    if not ga_results_file.is_file():
        raise FileNotFoundError(f'Final GA results file not found: {ga_results_file}')


def _resolve_augmented_data_file(augmented_dir):
    if not augmented_dir.is_dir():
        raise FileNotFoundError(f'Augmented data directory not found: {augmented_dir}')

    requested_file = augmented_dir / 'unique_virtual_data.xlsx'
    if requested_file.is_file():
        return requested_file

    candidates = [
        path for path in sorted(augmented_dir.glob('*.xlsx'))
        if path.name.lower() != 'augmentation_summary.xlsx'
    ]
    if not candidates:
        candidates = sorted(augmented_dir.glob('*.xlsx'))
    if not candidates:
        raise FileNotFoundError(f'No augmented xlsx file found in: {augmented_dir}')

    for candidate in candidates:
        if candidate.name.lower() == 'all_virtual_data.xlsx':
            return candidate
    return candidates[0]


def _read_processed_real_dataframe(real_data_file):
    xls = pd.ExcelFile(real_data_file, engine='openpyxl')
    feature_df = pd.read_excel(xls, sheet_name='features', engine='openpyxl')
    label_df = pd.read_excel(xls, sheet_name='cutoff', engine='openpyxl')
    return pd.concat(
        [feature_df[FEATURE_NAMES], label_df[OUTPUT_NAMES]],
        axis=1,
    )


def _read_augmented_dataframe(augmented_data_file):
    return pd.read_excel(
        augmented_data_file,
        sheet_name=0,
        engine='openpyxl',
    )


def _clean_shap_dataframe(df, source_name):
    required_columns = FEATURE_NAMES + OUTPUT_NAMES
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(
            f'{source_name} data is missing columns {missing_columns}. '
            f'Available columns: {list(df.columns)}'
        )

    cleaned = df[required_columns].copy()
    cleaned = cleaned.apply(pd.to_numeric, errors='coerce')
    bad_rows = cleaned[cleaned.isna().any(axis=1)]
    if len(bad_rows) > 0:
        print(f'[INFO] Dropping {len(bad_rows)} invalid {source_name} row(s).')
    cleaned = cleaned.dropna(axis=0, how='any').reset_index(drop=True)
    if cleaned.empty:
        raise ValueError(f'No valid {source_name} rows remain after cleaning.')
    return cleaned


def load_real_and_augmented_data(real_data_file, hparam_dir):
    augmented_dir = hparam_dir / 'augmented_data'
    augmented_data_file = _resolve_augmented_data_file(augmented_dir)

    real_df = _clean_shap_dataframe(
        _read_processed_real_dataframe(real_data_file),
        'real',
    )
    augmented_df = _clean_shap_dataframe(
        _read_augmented_dataframe(augmented_data_file),
        'augmented',
    )
    return real_df, augmented_df, real_data_file, augmented_data_file


def build_combined_shap_dataset(
        real_df,
        augmented_df,
        max_augmented_rows=MAX_AUGMENTED_ROWS,
        random_state=0):
    real_df = real_df.copy()
    augmented_df = augmented_df.copy()
    original_augmented_count = len(augmented_df)
    sampled_augmented_count = original_augmented_count

    # Keep every real row. If virtual data is large, sample only virtual rows
    # to keep SHAP runtime bounded while preserving the real dataset unchanged.
    if max_augmented_rows is not None and len(augmented_df) > max_augmented_rows:
        augmented_df = augmented_df.sample(
            n=max_augmented_rows,
            random_state=random_state,
        ).reset_index(drop=True)
        sampled_augmented_count = len(augmented_df)

    real_df['source'] = 'real'
    augmented_df['source'] = 'augmented'
    combined_df = pd.concat([real_df, augmented_df], ignore_index=True)
    combined_df = combined_df[FEATURE_NAMES + OUTPUT_NAMES + ['source']]

    sample_info = {
        'real_count': len(real_df),
        'original_augmented_count': original_augmented_count,
        'sampled_augmented_count': sampled_augmented_count,
        'max_augmented_rows': max_augmented_rows,
    }
    return combined_df, sample_info


def load_final_ga_model_ensemble(hparam_dir, ga_results_file):
    selected_model_names = _load_ga_selection(
        str(ga_results_file),
        require_full_models=False,
    )
    selected_model_store = _SelectedModelStore()
    selected_model_store.model_names = selected_model_names

    for model_name in selected_model_names:
        model_files = _model_files_for_selected_run(model_name, [str(hparam_dir)])
        selected_model_store.append([
            _load_saved_model(model_file) for model_file in model_files
        ])
        print(f'[INFO] Loaded GA-selected model {model_name}: {len(model_files)} file(s)')

    print(f'[INFO] Final hparam model directory: {hparam_dir}')
    print(f'[INFO] GA selection file: {ga_results_file}')
    print(f'[INFO] Selected GA models: {len(selected_model_store)}')
    return selected_model_store


class _SelectedModelStore(list):
    """List-compatible model store retaining GA candidate identities."""

    model_names = None


def _load_final_ga_models(hparam_dir, ga_results_file):
    return load_final_ga_model_ensemble(hparam_dir, ga_results_file)


def _predict_with_ga_selection(selected_model_store, features_norm):
    selected_model_names = getattr(selected_model_store, 'model_names', None)
    if selected_model_names is not None:
        predictions = _predict_selected_model_ensemble(
            selected_model_names,
            selected_model_store,
            features_norm,
        )
        predictions = np.asarray(predictions, dtype=float)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        return predictions

    run_predictions = []
    for fold_models in selected_model_store:
        fold_predictions = []
        for model in fold_models:
            fold_predictions.append(_predict_array(model, features_norm))
        run_predictions.append(np.mean(np.asarray(fold_predictions, dtype=float), axis=0))

    predictions = np.mean(np.asarray(run_predictions, dtype=float), axis=0)
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    return predictions


def _as_2d_float_array(input_feature):
    input_feature = np.asarray(input_feature, dtype=float)
    if input_feature.ndim == 1:
        input_feature = input_feature.reshape(1, -1)
    if input_feature.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f'Expected {len(FEATURE_NAMES)} input features {FEATURE_NAMES}, '
            f'but got shape {input_feature.shape}.'
        )
    return input_feature


def _make_output_predictor(selected_model_store, fl, output_idx):
    def predict(input_feature):
        input_feature_2d = _as_2d_float_array(input_feature)
        features_norm = fl.apply_scaling(input_feature_2d)
        predictions = _predict_with_ga_selection(selected_model_store, features_norm)
        if predictions.shape[1] <= output_idx:
            raise ValueError(
                f'Expected model predictions to include {OUTPUT_NAMES}, '
                f'but got prediction shape {predictions.shape}.'
            )
        return predictions[:, output_idx]

    return predict


def _rounded_uip_make_all_output_predictor(selected_model_store, fl):
    """Predict VOC, JSC, and FF together in their original output scales."""
    def predict(input_feature):
        input_feature_2d = _as_2d_float_array(input_feature)
        features_norm = fl.apply_scaling(input_feature_2d)
        predictions = np.asarray(
            _predict_with_ga_selection(selected_model_store, features_norm),
            dtype=float,
        )
        expected_shape = (len(input_feature_2d), len(OUTPUT_NAMES))
        if predictions.shape != expected_shape:
            raise ValueError(
                'Expected all-output prediction shape {}, got {}.'.format(
                    expected_shape,
                    predictions.shape,
                )
            )
        return predictions

    return predict


def _sample_background(input_df):
    if len(input_df) <= MAX_BACKGROUND_ROWS:
        return input_df
    return input_df.sample(n=MAX_BACKGROUND_ROWS, random_state=0).reset_index(drop=True)


def _flatten_model_store(selected_model_store):
    models = []
    for fold_models in selected_model_store:
        models.extend(fold_models)
    if not models:
        raise ValueError('No LinearRegression models were loaded for SHAP analysis.')
    return models


def _as_tree_model(model):
    return getattr(model, 'model', model)


def _select_output_shap_values(shap_values, output_idx):
    if isinstance(shap_values, list):
        return np.asarray(shap_values[output_idx], dtype=float)

    values = np.asarray(shap_values, dtype=float)
    if values.ndim == 2:
        return values
    if values.ndim == 3:
        if values.shape[-1] == len(OUTPUT_NAMES):
            return values[:, :, output_idx]
        if values.shape[0] == len(OUTPUT_NAMES):
            return values[output_idx, :, :]

    raise ValueError(f'Unsupported TreeExplainer SHAP value shape: {values.shape}')


def _tree_shap_values_for_output(model_store, features_norm, output_idx):
    shap_values_store = []
    for model in model_store:
        explainer = shap.TreeExplainer(_as_tree_model(model))
        shap_values = explainer.shap_values(features_norm)
        shap_values_store.append(_select_output_shap_values(shap_values, output_idx))
    return np.mean(np.asarray(shap_values_store, dtype=float), axis=0)


def _make_norm_output_predictor(selected_model_store, output_idx):
    def predict(features_norm):
        features_norm_2d = _as_2d_float_array(features_norm)
        predictions = _predict_with_ga_selection(selected_model_store, features_norm_2d)
        if predictions.shape[1] <= output_idx:
            raise ValueError(
                f'Expected model predictions to include {OUTPUT_NAMES}, '
                f'but got prediction shape {predictions.shape}.'
            )
        return predictions[:, output_idx]

    return predict


def _select_kernel_shap_values(shap_values):
    if isinstance(shap_values, list):
        if len(shap_values) != 1:
            raise ValueError(
                f'Expected one KernelExplainer output, got {len(shap_values)} outputs.'
            )
        shap_values = shap_values[0]

    values = np.asarray(shap_values, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f'Unsupported KernelExplainer SHAP value shape: {values.shape}')
    return values


def _kernel_shap_values_for_output(
        selected_model_store,
        features_norm,
        background_norm,
        output_idx):
    predict_norm = _make_norm_output_predictor(selected_model_store, output_idx)
    explainer = shap.KernelExplainer(predict_norm, background_norm)
    shap_values = explainer.shap_values(
        features_norm,
        nsamples=KERNEL_SHAP_NSAMPLES,
    )
    return _select_kernel_shap_values(shap_values)


def _shap_values_for_output(
        selected_model_store,
        model_store,
        features_norm,
        background_norm,
        output_idx):
    try:
        return _tree_shap_values_for_output(model_store, features_norm, output_idx)
    except Exception as exc:
        print(f'[INFO] TreeExplainer SHAP unavailable; using KernelExplainer: {exc}')
        return _kernel_shap_values_for_output(
            selected_model_store,
            features_norm,
            background_norm,
            output_idx,
        )


def _select_output_interaction_values(interaction_values, output_idx):
    if isinstance(interaction_values, list):
        return np.asarray(interaction_values[output_idx], dtype=float)

    values = np.asarray(interaction_values, dtype=float)
    if values.ndim == 3:
        return values
    if values.ndim == 4:
        if values.shape[-1] == len(OUTPUT_NAMES):
            return values[:, :, :, output_idx]
        if values.shape[0] == len(OUTPUT_NAMES):
            return values[output_idx, :, :, :]

    raise ValueError(f'Unsupported TreeExplainer interaction value shape: {values.shape}')


def _print_default_interaction_output_message(output_idx, output_name, shape):
    target_label = output_name if output_name is not None else f'output index {output_idx}'
    print(
        f'[INFO] Unable to determine SHAP interaction target for {target_label} '
        f'from shape {shape}; using the first output by default.'
    )


def _coerce_single_output_interaction_values(
        interaction_values,
        output_idx,
        sample_count,
        feature_count,
        output_name=None):
    values = np.asarray(interaction_values, dtype=float)
    if values.ndim == 3:
        if values.shape[1] == feature_count and values.shape[2] == feature_count:
            return values
        print(f'[INFO] Unsupported SHAP interaction value shape: {values.shape}')
        return None

    if values.ndim != 4:
        print(f'[INFO] Unsupported SHAP interaction value shape: {values.shape}')
        return None

    layouts = [
        (
            values.shape[0] == sample_count
            and values.shape[1] == feature_count
            and values.shape[2] == feature_count,
            values.shape[3],
            lambda selected_idx: values[:, :, :, selected_idx],
        ),
        (
            values.shape[1] == sample_count
            and values.shape[2] == feature_count
            and values.shape[3] == feature_count,
            values.shape[0],
            lambda selected_idx: values[selected_idx, :, :, :],
        ),
        (
            values.shape[0] == sample_count
            and values.shape[2] == feature_count
            and values.shape[3] == feature_count,
            values.shape[1],
            lambda selected_idx: values[:, selected_idx, :, :],
        ),
    ]
    for is_match, output_count, selector in layouts:
        if not is_match:
            continue
        if output_idx < output_count:
            return selector(output_idx)
        _print_default_interaction_output_message(output_idx, output_name, values.shape)
        return selector(0)

    fallback_layouts = [
        (
            values.shape[1] == feature_count and values.shape[2] == feature_count,
            lambda: values[:, :, :, 0],
        ),
        (
            values.shape[2] == feature_count and values.shape[3] == feature_count,
            lambda: values[0, :, :, :],
        ),
    ]
    for is_match, selector in fallback_layouts:
        if is_match:
            _print_default_interaction_output_message(output_idx, output_name, values.shape)
            return selector()

    print(f'[INFO] Unsupported SHAP interaction value shape: {values.shape}')
    return None


def _select_safe_output_interaction_values(
        interaction_values,
        output_idx,
        sample_count,
        feature_count,
        output_name=None):
    if isinstance(interaction_values, list):
        if not interaction_values:
            print('[INFO] Empty SHAP interaction value list returned.')
            return None
        if output_idx < len(interaction_values):
            selected_values = interaction_values[output_idx]
        else:
            _print_default_interaction_output_message(
                output_idx,
                output_name,
                f'list length {len(interaction_values)}',
            )
            selected_values = interaction_values[0]
        return _coerce_single_output_interaction_values(
            selected_values,
            output_idx,
            sample_count,
            feature_count,
            output_name=output_name,
        )

    return _coerce_single_output_interaction_values(
        interaction_values,
        output_idx,
        sample_count,
        feature_count,
        output_name=output_name,
    )


def _safe_get_shap_interaction_values(model, X_shap, output_idx=0, output_name=None):
    feature_count = len(_get_feature_names())
    X_shap = np.asarray(X_shap, dtype=float)
    if X_shap.ndim == 1:
        X_shap = X_shap.reshape(1, -1)
    try:
        model = _as_tree_model(model)
        explainer = shap.TreeExplainer(model)
        if not hasattr(explainer, 'shap_interaction_values'):
            print(SHAP_INTERACTION_UNSUPPORTED_MESSAGE)
            return None
        interaction_values = explainer.shap_interaction_values(X_shap)
    except Exception:
        print(SHAP_INTERACTION_UNSUPPORTED_MESSAGE)
        return None

    selected_values = _select_safe_output_interaction_values(
        interaction_values,
        output_idx,
        X_shap.shape[0],
        feature_count,
        output_name=output_name,
    )
    if selected_values is None:
        print(SHAP_INTERACTION_UNSUPPORTED_MESSAGE)
        return None

    selected_values = np.asarray(selected_values, dtype=float)
    if (
            selected_values.ndim != 3
            or selected_values.shape[1] != feature_count
            or selected_values.shape[2] != feature_count):
        print(f'[INFO] Unsupported selected SHAP interaction value shape: {selected_values.shape}')
        print(SHAP_INTERACTION_UNSUPPORTED_MESSAGE)
        return None
    return selected_values


def _tree_interaction_values_for_output(model_store, X_shap, output_idx, output_name):
    interaction_store = []
    for model in model_store:
        interaction_values = _safe_get_shap_interaction_values(
            model,
            X_shap,
            output_idx=output_idx,
            output_name=output_name,
        )
        if interaction_values is None:
            return None
        interaction_store.append(interaction_values)

    if not interaction_store:
        return None
    return np.mean(np.asarray(interaction_store, dtype=float), axis=0)


def _coerce_plot_interaction_values(interaction_values, feature_names):
    values = np.asarray(interaction_values, dtype=float)
    feature_count = len(feature_names)
    if (
            values.ndim != 3
            or values.shape[1] != feature_count
            or values.shape[2] != feature_count):
        print(f'[INFO] Cannot plot SHAP interaction values with shape: {values.shape}')
        return None
    return values


def plot_main_and_interaction_effects(
        interaction_values,
        output_path,
        feature_names=None,
        normalize=True,
        title='Main and interaction effects',
        ylabel='Normalized mean |SHAP interaction value|',
        main_label='Main effect',
        interaction_label='Interaction effect',
        log_label='Main and interaction effects'):
    feature_names = list(feature_names or _get_feature_names())
    values = _coerce_plot_interaction_values(interaction_values, feature_names)
    if values is None:
        return

    mean_abs_matrix = np.nanmean(np.abs(values), axis=0)
    main_effect = np.diag(mean_abs_matrix).astype(float)
    interaction_effect = np.sum(mean_abs_matrix, axis=1) - main_effect

    if normalize:
        max_value = np.nanmax(np.concatenate([main_effect, interaction_effect]))
        if np.isfinite(max_value) and max_value > 0:
            main_effect = main_effect / max_value
            interaction_effect = interaction_effect / max_value

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x_positions = np.arange(len(feature_names))
    bar_width = 0.36

    plt.figure(figsize=(7.2, 5.2))
    ax = plt.gca()
    main_bars = ax.bar(
        x_positions - bar_width / 2,
        main_effect,
        width=bar_width,
        label=main_label,
        color='#1f77b4',
    )
    interaction_bars = ax.bar(
        x_positions + bar_width / 2,
        interaction_effect,
        width=bar_width,
        label=interaction_label,
        color='#E3A51A',
    )
    for bars in [main_bars, interaction_bars]:
        for bar in bars:
            height = float(bar.get_height())
            ax.annotate(
                f'{height:.3f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=8,
            )

    max_height = np.nanmax(np.concatenate([main_effect, interaction_effect]))
    if not np.isfinite(max_height) or max_height <= 0:
        max_height = 1.0
    ax.set_ylim(0, max(1.0 if normalize else max_height * 1.15, max_height * 1.15))
    ax.set_xticks(x_positions)
    ax.set_xticklabels(feature_names)
    ax.set_xlabel('Feature')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=True)
    _apply_roman_bold_to_figure()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Saved {log_label} plot: {output_path}')


def _matplotlib_heatmap(interaction_matrix, feature_names, cmap, colorbar_label):
    ax = plt.gca()
    image = ax.imshow(interaction_matrix, cmap=cmap, aspect='auto')
    colorbar = plt.colorbar(image, ax=ax)
    colorbar.set_label(colorbar_label)
    ax.set_xticks(np.arange(len(feature_names)))
    ax.set_yticks(np.arange(len(feature_names)))
    ax.set_xticklabels(feature_names)
    ax.set_yticklabels(feature_names)

    finite_values = interaction_matrix[np.isfinite(interaction_matrix)]
    midpoint = (
        float(np.nanmin(finite_values) + np.nanmax(finite_values)) / 2
        if finite_values.size else 0.0
    )
    for row_idx in range(interaction_matrix.shape[0]):
        for col_idx in range(interaction_matrix.shape[1]):
            value = interaction_matrix[row_idx, col_idx]
            text_color = 'white' if np.isfinite(value) and value > midpoint else 'black'
            ax.text(
                col_idx,
                row_idx,
                f'{value:.3f}',
                ha='center',
                va='center',
                color=text_color,
                fontsize=8,
            )


def plot_shap_interaction_matrix(
        interaction_values,
        output_path,
        feature_names=None,
        cmap='Blues',
        title='SHAP interaction matrix',
        colorbar_label='Mean |SHAP interaction value|',
        log_label='SHAP interaction matrix heatmap'):
    feature_names = list(feature_names or _get_feature_names())
    values = _coerce_plot_interaction_values(interaction_values, feature_names)
    if values is None:
        return

    interaction_matrix = np.nanmean(np.abs(values), axis=0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6.2, 5.4))
    try:
        import seaborn as sns
        ax = plt.gca()
        sns.heatmap(
            interaction_matrix,
            annot=True,
            fmt='.3f',
            xticklabels=feature_names,
            yticklabels=feature_names,
            cmap=cmap,
            cbar_kws={'label': colorbar_label},
            square=True,
            ax=ax,
        )
    except ImportError:
        _matplotlib_heatmap(interaction_matrix, feature_names, cmap, colorbar_label)

    ax = plt.gca()
    ax.set_title(title)
    ax.set_xlabel('Feature')
    ax.set_ylabel('Feature')
    _apply_roman_bold_to_figure()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'[INFO] Saved {log_label}: {output_path}')


def plot_pairwise_interaction_relationships(
        interaction_values,
        output_path,
        feature_names=None,
        title='Pairwise interaction relationships',
        ylabel='Average |interaction value|',
        log_label='Pairwise interaction relationship plot'):
    feature_names = list(feature_names or _get_feature_names())
    values = _coerce_plot_interaction_values(interaction_values, feature_names)
    if values is None:
        return

    _configure_matplotlib_fonts()
    pair_records = []
    for feature_i, feature_j in combinations(range(len(feature_names)), 2):
        pair_values = np.abs(values[:, feature_i, feature_j])
        finite_values = pair_values[np.isfinite(pair_values)]
        average_value = float(np.nanmean(finite_values)) if finite_values.size else np.nan
        pair_records.append((feature_i, feature_j, average_value))

    if not pair_records:
        print('[INFO] No pairwise interaction records to plot.')
        return

    order = np.argsort([
        record[2] if np.isfinite(record[2]) else -np.inf
        for record in pair_records
    ])[::-1]
    sorted_records = [pair_records[index] for index in order]
    sorted_values = np.asarray([
        record[2] if np.isfinite(record[2]) else 0.0
        for record in sorted_records
    ], dtype=float)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    column_count = len(sorted_records)
    x_positions = np.arange(column_count)
    feature_count = len(feature_names)
    row_positions = np.arange(feature_count)[::-1]
    row_lookup = {
        feature_idx: row_positions[feature_idx]
        for feature_idx in range(feature_count)
    }

    figure_width = max(7.2, 0.56 * column_count + 2.4)
    figure_height = max(5.2, 3.1 + 0.45 * feature_count)
    fig, (bar_ax, dot_ax) = plt.subplots(
        2,
        1,
        figsize=(figure_width, figure_height),
        sharex=True,
        gridspec_kw={'height_ratios': [3.2, 1.65], 'hspace': 0.02},
    )

    if column_count == 1:
        bar_colors = ['#1F5A91']
    else:
        bar_colors = plt.cm.Blues(np.linspace(0.88, 0.18, column_count))
    bar_ax.bar(
        x_positions,
        sorted_values,
        color=bar_colors,
        edgecolor='#222222',
        linewidth=1.15,
        width=0.78,
    )

    max_value = float(np.nanmax(sorted_values)) if sorted_values.size else 0.0
    if not np.isfinite(max_value) or max_value <= 0:
        max_value = 1.0
    bar_ax.set_ylim(0, max_value * 1.16)
    bar_ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
    bar_ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    bar_ax.tick_params(axis='x', bottom=False, labelbottom=False)
    bar_ax.tick_params(axis='y', width=1.2)
    for spine in bar_ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color('#222222')

    all_dot_x = np.repeat(x_positions, feature_count)
    all_dot_y = np.tile(row_positions, column_count)
    dot_ax.scatter(
        all_dot_x,
        all_dot_y,
        s=62,
        facecolors='white',
        edgecolors='#DADADA',
        linewidths=1.2,
        zorder=1,
    )
    for column_idx, (feature_i, feature_j, _) in enumerate(sorted_records):
        y_i = row_lookup[feature_i]
        y_j = row_lookup[feature_j]
        dot_ax.plot(
            [column_idx, column_idx],
            [min(y_i, y_j), max(y_i, y_j)],
            color='black',
            linewidth=2.2,
            zorder=2,
        )
        dot_ax.scatter(
            [column_idx, column_idx],
            [y_i, y_j],
            s=68,
            facecolors='black',
            edgecolors='black',
            linewidths=1.0,
            zorder=3,
        )

    dot_ax.set_xlim(-0.5, column_count - 0.5)
    dot_ax.set_ylim(-0.5, feature_count - 0.5)
    dot_ax.set_yticks(row_positions)
    dot_ax.set_yticklabels(_get_feature_display_names(feature_names), fontsize=10)
    dot_ax.set_xticks(x_positions)
    dot_ax.set_xticklabels([])
    dot_ax.tick_params(axis='x', length=0)
    dot_ax.tick_params(axis='y', length=0, pad=7)
    for label in dot_ax.get_yticklabels():
        label.set_fontweight('bold')
    for spine in dot_ax.spines.values():
        spine.set_visible(False)

    fig.align_ylabels([bar_ax, dot_ax])
    fig.subplots_adjust(left=0.22, right=0.985, top=0.92, bottom=0.08)
    _apply_roman_bold_to_figure(fig)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[INFO] Saved {log_label}: {output_path}')


def _tree_interaction_values_for_pair(model_store, features_norm, output_idx, feature_x, feature_y):
    pair_i, pair_j = _get_pair_indices(feature_x, feature_y)
    interaction_store = []
    for model in model_store:
        try:
            explainer = shap.TreeExplainer(_as_tree_model(model))
            if not hasattr(explainer, 'shap_interaction_values'):
                return None
            interaction_values = explainer.shap_interaction_values(features_norm)
            output_interactions = _select_output_interaction_values(interaction_values, output_idx)
        except Exception as exc:
            print(f'[INFO] TreeExplainer interaction values unavailable: {exc}')
            return None
        interaction_store.append(output_interactions[:, pair_i, pair_j])

    return np.mean(np.asarray(interaction_store, dtype=float), axis=0)


def _save_summary_plot(shap_values, input_df, output_path, plot_type=None):
    values = shap_values.values if hasattr(shap_values, 'values') else shap_values
    plt.figure()
    shap.summary_plot(
        values,
        input_df,
        feature_names=FEATURE_NAMES,
        plot_type=plot_type,
        max_display=len(FEATURE_NAMES),
        show=False,
    )
    _apply_roman_bold_to_figure()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def _get_pair_indices(feature_x, feature_y):
    try:
        return FEATURE_NAMES.index(feature_x), FEATURE_NAMES.index(feature_y)
    except ValueError as exc:
        raise ValueError(
            f'Interaction features must be in {FEATURE_NAMES}, got '
            f'{feature_x!r} and {feature_y!r}.'
        ) from exc


def _try_true_shap_interaction_values(explainer, input_df, feature_x, feature_y):
    """Return true SHAP interaction values when the explainer exposes them."""
    if not hasattr(explainer, 'shap_interaction_values'):
        return None

    pair_i, pair_j = _get_pair_indices(feature_x, feature_y)
    try:
        interaction_values = explainer.shap_interaction_values(input_df)
    except Exception as exc:
        print(f'[INFO] True SHAP interaction values unavailable: {exc}')
        return None

    if isinstance(interaction_values, list):
        interaction_values = interaction_values[0]
    interaction_values = np.asarray(interaction_values, dtype=float)

    if interaction_values.ndim == 3:
        return interaction_values[:, pair_i, pair_j]
    if interaction_values.ndim == 4:
        return interaction_values[:, pair_i, pair_j, 0]
    return None


def _approximate_pair_interaction_effect(predict_fn, input_df, background, feature_x, feature_y):
    """Approximate interaction effect when true SHAP interaction values are unavailable.

    This is not a true SHAP interaction value. It uses a second-order
    finite-difference effect around the background median reference:
    f(x) - f(x with X_i fixed) - f(x with X_j fixed) + f(x with both fixed).
    """
    pair_i, pair_j = _get_pair_indices(feature_x, feature_y)
    base_values = np.asarray(background[FEATURE_NAMES].median(axis=0), dtype=float)
    full = input_df[FEATURE_NAMES].to_numpy(dtype=float, copy=True)
    fixed_x = full.copy()
    fixed_y = full.copy()
    fixed_both = full.copy()

    fixed_x[:, pair_i] = base_values[pair_i]
    fixed_y[:, pair_j] = base_values[pair_j]
    fixed_both[:, pair_i] = base_values[pair_i]
    fixed_both[:, pair_j] = base_values[pair_j]

    return np.asarray(
        predict_fn(full)
        - predict_fn(fixed_x)
        - predict_fn(fixed_y)
        + predict_fn(fixed_both),
        dtype=float,
    ).reshape(-1)


def _approximate_interaction_tensor(predict_fn, input_df, background):
    """Build a model-response approximation of main and pairwise effects.

    Diagonal entries are first-order main effects around the background median.
    Off-diagonal entries are second-order finite-difference interaction effects.
    These values are approximate model-response effects, not exact SHAP
    interaction values.
    """
    feature_names = _get_feature_names()
    feature_count = len(feature_names)
    base_values = np.asarray(background[feature_names].median(axis=0), dtype=float)
    full = input_df[feature_names].to_numpy(dtype=float, copy=True)
    sample_count = full.shape[0]
    tensor = np.zeros((sample_count, feature_count, feature_count), dtype=float)

    full_prediction = np.asarray(predict_fn(full), dtype=float).reshape(-1)
    fixed_predictions = []
    for feature_idx in range(feature_count):
        fixed = full.copy()
        fixed[:, feature_idx] = base_values[feature_idx]
        fixed_prediction = np.asarray(predict_fn(fixed), dtype=float).reshape(-1)
        fixed_predictions.append(fixed_prediction)
        tensor[:, feature_idx, feature_idx] = full_prediction - fixed_prediction

    for feature_i in range(feature_count):
        for feature_j in range(feature_i + 1, feature_count):
            fixed_both = full.copy()
            fixed_both[:, feature_i] = base_values[feature_i]
            fixed_both[:, feature_j] = base_values[feature_j]
            fixed_both_prediction = np.asarray(
                predict_fn(fixed_both),
                dtype=float,
            ).reshape(-1)
            interaction_effect = (
                full_prediction
                - fixed_predictions[feature_i]
                - fixed_predictions[feature_j]
                + fixed_both_prediction
            )
            tensor[:, feature_i, feature_j] = interaction_effect
            tensor[:, feature_j, feature_i] = interaction_effect

    return tensor


def _make_pair_interaction_region_grid(
        predict_fn,
        input_df,
        background,
        feature_x,
        feature_y,
        grid_size=INTERACTION_REGION_GRID_SIZE):
    """Build a smooth pair-interaction surface for region coloring."""
    pair_i, pair_j = _get_pair_indices(feature_x, feature_y)
    base_values = np.asarray(background[FEATURE_NAMES].median(axis=0), dtype=float)
    x_values = input_df[feature_x].to_numpy(dtype=float)
    y_values = input_df[feature_y].to_numpy(dtype=float)

    x_grid = np.linspace(np.nanmin(x_values), np.nanmax(x_values), grid_size)
    y_grid = np.linspace(np.nanmin(y_values), np.nanmax(y_values), grid_size)
    mesh_x, mesh_y = np.meshgrid(x_grid, y_grid)

    full = np.tile(base_values, (mesh_x.size, 1))
    full[:, pair_i] = mesh_x.reshape(-1)
    full[:, pair_j] = mesh_y.reshape(-1)

    fixed_x = full.copy()
    fixed_y = full.copy()
    fixed_both = full.copy()
    fixed_x[:, pair_i] = base_values[pair_i]
    fixed_y[:, pair_j] = base_values[pair_j]
    fixed_both[:, pair_i] = base_values[pair_i]
    fixed_both[:, pair_j] = base_values[pair_j]

    grid_values = np.asarray(
        predict_fn(full)
        - predict_fn(fixed_x)
        - predict_fn(fixed_y)
        + predict_fn(fixed_both),
        dtype=float,
    ).reshape(mesh_x.shape)
    return mesh_x, mesh_y, grid_values


def _symmetric_color_limits(values):
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    max_abs = float(np.max(np.abs(finite_values))) if finite_values.size else 0.0
    if not np.isfinite(max_abs) or max_abs == 0.0:
        max_abs = 1.0
    return -max_abs, max_abs


def _nice_symmetric_color_scale(values):
    """Return a data-driven symmetric limit and five readable ticks."""
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    max_abs = float(np.max(np.abs(finite_values))) if finite_values.size else 0.0
    if not np.isfinite(max_abs) or max_abs == 0.0:
        max_abs = 1.0
    locator = matplotlib.ticker.MaxNLocator(
        nbins=4,
        symmetric=True,
        steps=[1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10],
    )
    ticks = np.asarray(locator.tick_values(-max_abs, max_abs), dtype=float)
    color_limit = float(np.max(np.abs(ticks)))
    ticks = np.linspace(-color_limit, color_limit, 5)
    return color_limit, ticks


def _interpolate_regular_grid_at_points(mesh_x, mesh_y, grid_values, x, y):
    """Bilinearly interpolate a regular mesh at paired x/y coordinates."""
    x_grid = np.asarray(mesh_x, dtype=float)[0, :]
    y_grid = np.asarray(mesh_y, dtype=float)[:, 0]
    values = np.asarray(grid_values, dtype=float)
    x = np.clip(np.asarray(x, dtype=float), x_grid[0], x_grid[-1])
    y = np.clip(np.asarray(y, dtype=float), y_grid[0], y_grid[-1])

    x_idx = np.clip(
        np.searchsorted(x_grid, x, side='right') - 1,
        0,
        len(x_grid) - 2,
    )
    y_idx = np.clip(
        np.searchsorted(y_grid, y, side='right') - 1,
        0,
        len(y_grid) - 2,
    )
    x0 = x_grid[x_idx]
    x1 = x_grid[x_idx + 1]
    y0 = y_grid[y_idx]
    y1 = y_grid[y_idx + 1]
    x_weight = np.divide(
        x - x0,
        x1 - x0,
        out=np.zeros_like(x),
        where=x1 != x0,
    )
    y_weight = np.divide(
        y - y0,
        y1 - y0,
        out=np.zeros_like(y),
        where=y1 != y0,
    )

    lower = (
        values[y_idx, x_idx] * (1.0 - x_weight)
        + values[y_idx, x_idx + 1] * x_weight
    )
    upper = (
        values[y_idx + 1, x_idx] * (1.0 - x_weight)
        + values[y_idx + 1, x_idx + 1] * x_weight
    )
    return lower * (1.0 - y_weight) + upper * y_weight


def _padded_axis_limits(values, pad_ratio=INTERACTION_AXIS_PAD_RATIO):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    span = max_value - min_value
    if span <= 0:
        pad = abs(max_value) * pad_ratio if max_value != 0 else pad_ratio
    else:
        pad = span * pad_ratio
    return min_value - pad, max_value + pad


def plot_feature_interaction(
        input_df,
        interaction_values,
        feature_x,
        feature_y,
        output_name,
        output_path,
        value_source,
        source_series=None,
        region_grid=None):
    """Plot a two-feature interaction map for one model output."""
    x_values = input_df[feature_x].to_numpy(dtype=float)
    y_values = input_df[feature_y].to_numpy(dtype=float)
    interaction_values = np.asarray(interaction_values, dtype=float).reshape(-1)
    if len(interaction_values) != len(input_df):
        raise ValueError(
            f'Interaction value length {len(interaction_values)} does not match '
            f'input row count {len(input_df)}.'
        )
    limit_values = [interaction_values]
    if region_grid is not None:
        limit_values.append(np.asarray(region_grid[2], dtype=float).reshape(-1))
    vmin, vmax = _symmetric_color_limits(np.concatenate(limit_values))

    cmap = LinearSegmentedColormap.from_list(
        'interaction_blue_white_red_default',
        [
            INTERACTION_BAD_COLOR,
            INTERACTION_NEUTRAL_COLOR,
            INTERACTION_GOOD_COLOR,
        ],
    )
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    levels = np.linspace(vmin, vmax, INTERACTION_REGION_LEVELS)

    plt.figure(figsize=(8.6, 6.9))
    ax = plt.gca()
    region_plot = None
    if region_grid is not None:
        mesh_x, mesh_y, grid_values = region_grid
        region_plot = ax.contourf(
            mesh_x,
            mesh_y,
            grid_values,
            levels=levels,
            cmap=cmap,
            norm=norm,
            alpha=0.84,
            extend='both',
        )

    point_color_values = np.clip(
        interaction_values * INTERACTION_POINT_COLOR_STRENGTH,
        vmin,
        vmax,
    )
    scatter_plot = ax.scatter(
        x_values,
        y_values,
        c=point_color_values,
        cmap=cmap,
        norm=norm,
        marker='o',
        s=40,
        alpha=0.96,
        edgecolors='0.42',
        linewidths=0.55,
        zorder=3,
    )

    if region_plot is None:
        colorbar = plt.colorbar(scatter_plot, ax=ax, extend='both')
    else:
        colorbar = plt.colorbar(region_plot, ax=ax)
    colorbar.set_label(f'{value_source} contribution to {output_name}', fontsize=18)
    colorbar.ax.tick_params(labelsize=15)
    colorbar_ticks = np.linspace(vmin, vmax, 7)
    colorbar.set_ticks(colorbar_ticks)
    colorbar.set_ticklabels([f'{tick:.4f}' for tick in colorbar_ticks])

    ax.axhline(
        np.median(y_values),
        color='0.58',
        linewidth=1.1,
        linestyle='--',
        zorder=4,
    )
    ax.axvline(
        np.median(x_values),
        color='0.58',
        linewidth=1.1,
        linestyle='--',
        zorder=4,
    )
    ax.set_xlim(_padded_axis_limits(x_values))
    ax.set_ylim(_padded_axis_limits(y_values))
    ax.set_xlabel(feature_x, fontsize=19)
    ax.set_ylabel(feature_y, fontsize=19)
    ax.set_title(
        f'SHAP interaction between {feature_x} and {feature_y} on {output_name}',
        fontsize=23,
        pad=12,
    )
    ax.tick_params(axis='both', labelsize=17, width=1.1, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    _apply_roman_bold_to_figure()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_interaction_unified_points(
        input_df,
        interaction_values,
        feature_x,
        feature_y,
        output_name,
        output_path,
        value_source,
        region_grid):
    """Plot region-colored interaction map with one unified point style."""
    x_values = input_df[feature_x].to_numpy(dtype=float)
    y_values = input_df[feature_y].to_numpy(dtype=float)
    interaction_values = np.asarray(interaction_values, dtype=float).reshape(-1)
    if len(interaction_values) != len(input_df):
        raise ValueError(
            f'Interaction value length {len(interaction_values)} does not match '
            f'input row count {len(input_df)}.'
        )

    mesh_x, mesh_y, grid_values = region_grid
    limit_values = np.concatenate([
        interaction_values,
        np.asarray(grid_values, dtype=float).reshape(-1),
    ])
    vmin, vmax = _symmetric_color_limits(limit_values)
    cmap = LinearSegmentedColormap.from_list(
        'interaction_blue_white_red',
        [
            INTERACTION_BAD_COLOR,
            INTERACTION_NEUTRAL_COLOR,
            INTERACTION_GOOD_COLOR,
        ],
    )
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    levels = np.linspace(vmin, vmax, INTERACTION_REGION_LEVELS)

    plt.figure(figsize=(7.2, 5.6))
    ax = plt.gca()
    region_plot = ax.contourf(
        mesh_x,
        mesh_y,
        grid_values,
        levels=levels,
        cmap=cmap,
        norm=norm,
        alpha=0.86,
        extend='both',
    )

    finite_grid = np.asarray(grid_values, dtype=float)
    if np.nanmin(finite_grid) < 0 < np.nanmax(finite_grid):
        ax.contour(
            mesh_x,
            mesh_y,
            grid_values,
            levels=[0],
            colors='0.42',
            linewidths=0.7,
            linestyles='--',
            alpha=0.65,
        )

    point_color_values = np.clip(
        interaction_values * INTERACTION_POINT_COLOR_STRENGTH,
        vmin,
        vmax,
    )
    ax.scatter(
        x_values,
        y_values,
        c=point_color_values,
        cmap=cmap,
        norm=norm,
        marker='o',
        s=26,
        alpha=0.98,
        edgecolors='0.18',
        linewidths=0.25,
    )

    colorbar = plt.colorbar(region_plot, ax=ax)
    colorbar.set_label(f'{value_source} contribution to {output_name}')
    ax.set_xlim(_padded_axis_limits(x_values))
    ax.set_ylim(_padded_axis_limits(y_values))
    ax.set_xlabel(feature_x)
    ax.set_ylabel(feature_y)
    ax.set_title(f'SHAP interaction between {feature_x} and {feature_y} on {output_name}')
    _apply_roman_bold_to_figure()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def _interaction_output_name(feature_x, feature_y, output_name):
    return f'{feature_x.lower()}_{feature_y.lower()}_interaction_{output_name.lower()}.png'


def _target_plot_suffix(output_name):
    return f'_{output_name}' if len(OUTPUT_NAMES) > 1 else ''


def _main_interaction_effects_output_name(output_name):
    return f'shap_main_interaction_effects{_target_plot_suffix(output_name)}.png'


def _interaction_matrix_output_name(output_name):
    return f'shap_interaction_matrix{_target_plot_suffix(output_name)}.png'


def _pairwise_interaction_relationships_output_name(output_name):
    return f'shap_pairwise_interaction_relationships{_target_plot_suffix(output_name)}.png'


def _approx_main_interaction_effects_output_name(output_name):
    return f'approx_main_interaction_effects{_target_plot_suffix(output_name)}.png'


def _approx_interaction_matrix_output_name(output_name):
    return f'approx_interaction_matrix{_target_plot_suffix(output_name)}.png'


def _approx_pairwise_interaction_relationships_output_name(output_name):
    return f'approx_pairwise_interaction_relationships{_target_plot_suffix(output_name)}.png'


def _interaction_unified_output_name(feature_x, feature_y, output_name):
    return (
        f'{feature_x.lower()}_{feature_y.lower()}_interaction_'
        f'{output_name.lower()}_pinkblue_unified.png'
    )


def run_shap_analysis(
        paths,
        make_summary_plots=True,
        make_default_interaction_plots=True,
        make_unified_region_plots=False):
    _configure_matplotlib_fonts()
    real_data_file, hparam_dir, ga_results_file, output_dir = paths

    real_df, augmented_df, real_data_file, augmented_data_file = load_real_and_augmented_data(
        real_data_file,
        hparam_dir,
    )
    _validate_inputs(real_data_file, augmented_data_file, hparam_dir, ga_results_file)
    selected_model_store = load_final_ga_model_ensemble(hparam_dir, ga_results_file)
    flat_model_store = _flatten_model_store(selected_model_store)
    real_fl = load_data_to_fl(str(real_data_file), normalise_labels=False)

    combined_df, sample_info = build_combined_shap_dataset(real_df, augmented_df)
    input_feature = combined_df[FEATURE_NAMES].copy()
    if input_feature.empty:
        raise ValueError('No valid X1-X5 rows found in the combined SHAP dataset.')

    background = _sample_background(input_feature)
    input_feature_norm = real_fl.apply_scaling(input_feature.to_numpy(dtype=float))
    background_norm = real_fl.apply_scaling(background.to_numpy(dtype=float))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f'[INFO] Real SHAP data file: {real_data_file}')
    print(f'[INFO] Augmented SHAP data file: {augmented_data_file}')
    print(f'[INFO] Combined SHAP rows: {len(combined_df)}')
    print(f'[INFO] Real rows kept: {sample_info["real_count"]}')
    print(
        f'[INFO] Augmented rows used: {sample_info["sampled_augmented_count"]} '
        f'of {sample_info["original_augmented_count"]}'
    )
    print(f'[INFO] SHAP input features: {FEATURE_NAMES}')
    print(f'[INFO] SHAP output directory: {output_dir}')
    if not make_summary_plots:
        print('[INFO] Skipping summary/bar SHAP plots; regenerating interaction plots only.')
    if make_unified_region_plots:
        print('[INFO] Generating additional pink-blue unified point interaction plots.')

    for output_idx, output_name in enumerate(OUTPUT_NAMES):
        print(f'[INFO] Calculating SHAP values and interaction effects for {output_name}...')
        predict_fn = _make_output_predictor(selected_model_store, real_fl, output_idx)

        if make_summary_plots:
            shap_values = _shap_values_for_output(
                selected_model_store,
                flat_model_store,
                input_feature_norm,
                background_norm,
                output_idx,
            )
            _save_summary_plot(
                shap_values,
                input_feature,
                output_dir / f'shap_summary_{output_name}.png',
            )
            _save_summary_plot(
                shap_values,
                input_feature,
                output_dir / f'shap_bar_{output_name}.png',
                plot_type='bar',
            )

        full_interaction_values = _tree_interaction_values_for_output(
            flat_model_store,
            input_feature_norm,
            output_idx,
            output_name,
        )
        if full_interaction_values is not None:
            plot_main_and_interaction_effects(
                full_interaction_values,
                output_dir / _main_interaction_effects_output_name(output_name),
                feature_names=_get_feature_names(),
            )
            plot_shap_interaction_matrix(
                full_interaction_values,
                output_dir / _interaction_matrix_output_name(output_name),
                feature_names=_get_feature_names(),
                cmap='Blues',
            )
            plot_pairwise_interaction_relationships(
                full_interaction_values,
                output_dir / _pairwise_interaction_relationships_output_name(output_name),
                feature_names=_get_feature_names(),
                title=f'Pairwise SHAP interaction relationships on {output_name}',
                ylabel='Average |SHAP interaction value|',
                log_label='Pairwise SHAP interaction relationship plot',
            )
        else:
            print(
                f'[INFO] Generating approximate main/interaction matrix plots '
                f'for {output_name}.'
            )
            approximate_interaction_values = _approximate_interaction_tensor(
                predict_fn,
                input_feature,
                background,
            )
            plot_main_and_interaction_effects(
                approximate_interaction_values,
                output_dir / _approx_main_interaction_effects_output_name(output_name),
                feature_names=_get_feature_names(),
                title='Approximate main and interaction effects',
                ylabel='Normalized mean |approximate interaction effect|',
                main_label='Main effect (approx.)',
                interaction_label='Interaction effect (approx.)',
                log_label='Approximate main and interaction effects',
            )
            plot_shap_interaction_matrix(
                approximate_interaction_values,
                output_dir / _approx_interaction_matrix_output_name(output_name),
                feature_names=_get_feature_names(),
                cmap='YlOrBr',
                title='Approximate interaction matrix',
                colorbar_label='Mean |approximate interaction effect|',
                log_label='Approximate interaction matrix heatmap',
            )
            plot_pairwise_interaction_relationships(
                approximate_interaction_values,
                output_dir / _approx_pairwise_interaction_relationships_output_name(output_name),
                feature_names=_get_feature_names(),
                title=f'Approximate pairwise interaction relationships on {output_name}',
                ylabel='Average |approximate interaction effect|',
                log_label='Approximate pairwise interaction relationship plot',
            )

        for feature_x, feature_y in INTERACTION_PAIRS:
            interaction_values = _tree_interaction_values_for_pair(
                flat_model_store,
                input_feature_norm,
                output_idx,
                feature_x,
                feature_y,
            )
            if interaction_values is None:
                value_source = 'Approximate interaction effect'
                interaction_values = _approximate_pair_interaction_effect(
                    predict_fn,
                    input_feature,
                    background,
                    feature_x,
                    feature_y,
                )
            else:
                value_source = 'True SHAP interaction value'

            output_path = output_dir / _interaction_output_name(
                feature_x,
                feature_y,
                output_name,
            )
            region_grid = _make_pair_interaction_region_grid(
                predict_fn,
                input_feature,
                background,
                feature_x,
                feature_y,
            )
            if make_default_interaction_plots:
                plot_feature_interaction(
                    input_feature,
                    interaction_values,
                    feature_x,
                    feature_y,
                    output_name,
                    output_path,
                    value_source,
                    source_series=combined_df['source'],
                    region_grid=region_grid,
                )
                print(f'[INFO] Saved {feature_x} x {feature_y} interaction plot: {output_path}')

            if make_unified_region_plots:
                unified_output_path = output_dir / _interaction_unified_output_name(
                    feature_x,
                    feature_y,
                    output_name,
                )
                plot_feature_interaction_unified_points(
                    input_feature,
                    interaction_values,
                    feature_x,
                    feature_y,
                    output_name,
                    unified_output_path,
                    value_source,
                    region_grid,
                )
                print(
                    f'[INFO] Saved {feature_x} x {feature_y} unified interaction plot: '
                    f'{unified_output_path}'
                )

    print('[INFO] SHAP analysis completed.')


def _rounded_uip_sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _rounded_uip_source_fingerprint(
        real_data_file,
        augmented_data_file,
        ga_results_file,
        hparam_dir,
        selected_model_names):
    paths = [
        Path(real_data_file),
        Path(augmented_data_file),
        Path(ga_results_file),
    ]
    for model_name in selected_model_names:
        paths.extend(
            Path(path)
            for path in _model_files_for_selected_run(
                model_name,
                [str(hparam_dir)],
            )
        )
    records = []
    for path in paths:
        path = path.resolve()
        records.append({
            'path': str(path),
            'bytes': path.stat().st_size,
            'sha256': _rounded_uip_sha256_file(path),
        })
    payload = json.dumps(
        records,
        ensure_ascii=False,
        sort_keys=True,
    ).encode('utf-8')
    return hashlib.sha256(payload).hexdigest(), records


def _rounded_uip_select_all_kernel_outputs(shap_values):
    if isinstance(shap_values, list):
        if len(shap_values) != len(OUTPUT_NAMES):
            raise ValueError(
                'Expected {} KernelExplainer outputs, got {}.'.format(
                    len(OUTPUT_NAMES),
                    len(shap_values),
                )
            )
        values = np.stack(
            [np.asarray(output_values, dtype=float) for output_values in shap_values],
            axis=-1,
        )
    else:
        values = np.asarray(shap_values, dtype=float)
        if values.ndim == 3 and values.shape[0] == len(OUTPUT_NAMES):
            values = np.moveaxis(values, 0, -1)

    expected_tail = (len(FEATURE_NAMES), len(OUTPUT_NAMES))
    if values.ndim != 3 or values.shape[1:] != expected_tail:
        raise ValueError(
            'Unsupported multi-output KernelExplainer SHAP shape: {}'.format(
                values.shape
            )
        )
    return values


def _rounded_uip_kernel_shap_chunk(
        selected_model_store,
        features_norm,
        background_norm):
    def predict_all_outputs(features_norm_chunk):
        return _predict_with_ga_selection(
            selected_model_store,
            _as_2d_float_array(features_norm_chunk),
        )

    explainer = shap.KernelExplainer(predict_all_outputs, background_norm)
    shap_values = explainer.shap_values(
        features_norm,
        nsamples=KERNEL_SHAP_NSAMPLES,
    )
    return _rounded_uip_select_all_kernel_outputs(shap_values)


def _rounded_uip_kernel_shap_all_outputs(
        selected_model_store,
        features_norm,
        background_norm):
    features_norm = np.asarray(features_norm, dtype=float)
    chunks = [
        chunk
        for chunk in np.array_split(
            features_norm,
            ROUNDED_UIP_KERNEL_SHAP_N_JOBS,
        )
        if len(chunk) > 0
    ]
    print(
        '[INFO] Calculating UIP SHAP in {} deterministic chunks; '
        'VOC, JSC, and FF share the same coalition predictions.'.format(
            len(chunks)
        )
    )
    chunk_values = Parallel(
        n_jobs=len(chunks),
        backend='threading',
        verbose=10,
    )(
        delayed(_rounded_uip_kernel_shap_chunk)(
            selected_model_store,
            chunk,
            background_norm,
        )
        for chunk in chunks
    )
    return np.concatenate(chunk_values, axis=0)


def _draw_rounded_uip_summary_template(
        shap_values,
        input_feature,
        output_path,
        x_limits,
        x_ticks):
    """Draw one rounded-UIP output using the supplied transparent template."""
    _configure_matplotlib_fonts()
    plt.rcParams.update({
        'figure.facecolor': 'none',
        'axes.facecolor': 'none',
        'savefig.facecolor': 'none',
        'savefig.edgecolor': 'none',
    })
    np.random.seed(0)
    plt.figure(
        figsize=(
            ROUNDED_UIP_FIGURE_PIXELS[0] / ROUNDED_UIP_FIGURE_DPI,
            ROUNDED_UIP_FIGURE_PIXELS[1] / ROUNDED_UIP_FIGURE_DPI,
        ),
        dpi=ROUNDED_UIP_FIGURE_DPI,
    )
    importance_values = np.mean(np.abs(np.asarray(shap_values)), axis=0)
    plot_order = np.argsort(-importance_values, kind='stable').tolist()
    plot_shap_values = np.asarray(shap_values)[:, plot_order]
    plot_input_feature = input_feature.iloc[:, plot_order]
    plot_feature_names = [
        ROUNDED_UIP_FEATURE_DISPLAY_NAMES[index]
        for index in plot_order
    ]
    shap.summary_plot(
        plot_shap_values,
        plot_input_feature,
        feature_names=plot_feature_names,
        max_display=len(FEATURE_NAMES),
        plot_size=None,
        show=False,
        color_bar=True,
        color_bar_label='Feature value',
        alpha=1.0,
        sort=False,
    )

    figure = plt.gcf()
    figure.set_size_inches(
        ROUNDED_UIP_FIGURE_PIXELS[0] / ROUNDED_UIP_FIGURE_DPI,
        ROUNDED_UIP_FIGURE_PIXELS[1] / ROUNDED_UIP_FIGURE_DPI,
        forward=True,
    )
    if len(figure.axes) < 2:
        raise RuntimeError('SHAP summary plot did not create the colour bar.')
    main_ax = figure.axes[0]
    colorbar_ax = figure.axes[-1]
    main_ax.set_position(ROUNDED_UIP_MAIN_AX_POSITION)
    colorbar_ax.set_position(ROUNDED_UIP_COLORBAR_POSITION)
    main_ax.set_xlim(*x_limits)
    main_ax.set_xticks(x_ticks)
    main_ax.set_xlabel(
        'SHAP value',
        fontsize=22,
        fontweight=PLOT_FONT_WEIGHT,
        labelpad=5,
    )
    main_ax.tick_params(
        axis='x',
        labelsize=20,
        width=0.9,
        length=5,
        pad=0,
        colors='#000000',
    )
    main_ax.tick_params(axis='y', length=0, pad=4, colors='#333333')
    for label in main_ax.get_yticklabels():
        label.set_fontsize(20)
        label.set_fontweight(PLOT_FONT_WEIGHT)
        label.set_color('#333333')

    main_ax.grid(
        axis='y',
        color='#D9D9D9',
        linestyle=(0, (1.0, 2.4)),
        linewidth=0.7,
        alpha=0.72,
    )
    main_ax.set_axisbelow(True)
    for line in main_ax.lines:
        xdata = np.asarray(line.get_xdata(), dtype=float)
        if len(xdata) == 2 and np.allclose(xdata, [0.0, 0.0]):
            line.set_color('#A5A5A5')
            line.set_linewidth(1.0)
            line.set_alpha(1.0)
    for name, spine in main_ax.spines.items():
        spine.set_visible(name == 'bottom')
        if name == 'bottom':
            spine.set_color('#000000')
            spine.set_linewidth(0.8)

    colorbar_ax.tick_params(
        axis='y',
        labelsize=18,
        length=0,
        pad=3,
        colors='#000000',
    )
    colorbar_ax.set_ylabel(
        'Feature value',
        fontsize=24,
        fontweight=PLOT_FONT_WEIGHT,
        labelpad=-6,
    )
    for label in colorbar_ax.get_yticklabels():
        label.set_fontsize(18)
        label.set_fontweight(PLOT_FONT_WEIGHT)

    _apply_roman_bold_to_figure(figure)
    figure.patch.set_alpha(0.0)
    main_ax.patch.set_alpha(0.0)
    colorbar_ax.patch.set_alpha(0.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        str(output_path),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        transparent=True,
        facecolor='none',
        edgecolor='none',
    )
    plt.close(figure)
    return plot_order


def _draw_rounded_uip_bar_template(
        shap_values,
        output_path,
        x_limits,
        x_ticks,
        x_tick_labels):
    """Draw one compact horizontal mean-|SHAP| ranking figure."""
    _configure_matplotlib_fonts()
    plt.rcParams.update({
        'figure.facecolor': 'none',
        'axes.facecolor': 'none',
        'savefig.facecolor': 'none',
        'savefig.edgecolor': 'none',
    })

    importance_values = np.mean(
        np.abs(np.asarray(shap_values, dtype=float)),
        axis=0,
    )
    plot_order = np.argsort(-importance_values, kind='stable').tolist()
    plot_values = importance_values[plot_order]
    plot_feature_names = [
        ROUNDED_UIP_FEATURE_DISPLAY_NAMES[index]
        for index in plot_order
    ]

    figure = plt.figure(
        figsize=(
            ROUNDED_UIP_FIGURE_PIXELS[0] / ROUNDED_UIP_FIGURE_DPI,
            ROUNDED_UIP_FIGURE_PIXELS[1] / ROUNDED_UIP_FIGURE_DPI,
        ),
        dpi=ROUNDED_UIP_FIGURE_DPI,
    )
    main_ax = figure.add_axes(ROUNDED_UIP_BAR_AX_POSITION)
    y_positions = np.arange(len(plot_feature_names))
    main_ax.barh(
        y_positions,
        plot_values,
        height=0.8,
        color=ROUNDED_UIP_BAR_COLORS,
        edgecolor='#F2F2F2',
        linewidth=0.45,
    )
    main_ax.set_yticks(y_positions)
    main_ax.set_yticklabels(plot_feature_names)
    main_ax.invert_yaxis()
    main_ax.set_xlim(*x_limits)
    main_ax.set_xticks(x_ticks)
    main_ax.set_xticklabels(x_tick_labels)
    main_ax.set_xlabel(
        'Mean |SHAP value|',
        fontsize=21,
        fontweight=PLOT_FONT_WEIGHT,
        labelpad=9,
    )
    main_ax.tick_params(
        axis='x',
        labelsize=26,
        width=0.9,
        length=5,
        pad=0,
        colors='#000000',
    )
    main_ax.tick_params(axis='y', length=0, pad=4, colors='#000000')
    for label in main_ax.get_yticklabels():
        label.set_fontsize(20)
        label.set_fontweight(PLOT_FONT_WEIGHT)
        label.set_color('#000000')

    main_ax.grid(
        axis='x',
        color='#E3E8EC',
        linestyle='-',
        linewidth=0.7,
        alpha=0.72,
    )
    main_ax.set_axisbelow(True)
    for name, spine in main_ax.spines.items():
        spine.set_visible(name in ('left', 'bottom'))
        if name in ('left', 'bottom'):
            spine.set_color('#747D86')
            spine.set_linewidth(0.8)

    _apply_roman_bold_to_figure(figure)
    figure.patch.set_alpha(0.0)
    main_ax.patch.set_alpha(0.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        str(output_path),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        transparent=True,
        facecolor='none',
        edgecolor='none',
    )
    plt.close(figure)
    return plot_order, importance_values


def _draw_rounded_uip_dependence_template(
        shap_values,
        input_feature,
        output_path,
        feature_name,
        feature_label,
        output_name,
        x_limits,
        x_ticks,
        y_limits,
        y_ticks):
    """Draw one red/blue SHAP dependence plot in the supplied template."""
    feature_idx = FEATURE_NAMES.index(feature_name)
    feature_values = input_feature.iloc[:, feature_idx].to_numpy(dtype=float)
    feature_shap = np.asarray(shap_values, dtype=float)[:, feature_idx]
    finite_mask = np.isfinite(feature_values) & np.isfinite(feature_shap)
    feature_values = feature_values[finite_mask]
    feature_shap = feature_shap[finite_mask]
    if feature_values.size == 0:
        raise ValueError(
            'No finite {} SHAP dependence values were found.'.format(
                feature_name
            )
        )

    bin_count = 80
    bin_edges = np.linspace(
        float(np.min(feature_values)),
        float(np.max(feature_values)),
        bin_count + 1,
    )
    bin_indices = np.clip(
        np.digitize(feature_values, bin_edges) - 1,
        0,
        bin_count - 1,
    )
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_means = np.full(bin_count, np.nan, dtype=float)
    for bin_idx in range(bin_count):
        values_in_bin = feature_shap[bin_indices == bin_idx]
        if values_in_bin.size:
            bin_means[bin_idx] = float(np.mean(values_in_bin))
    valid_bins = np.isfinite(bin_means)
    interpolated_means = np.interp(
        bin_centers,
        bin_centers[valid_bins],
        bin_means[valid_bins],
    )
    kernel_x = np.arange(-6, 7, dtype=float)
    smooth_kernel = np.exp(-0.5 * (kernel_x / 2.0) ** 2)
    smooth_kernel /= np.sum(smooth_kernel)
    padded_means = np.pad(interpolated_means, 6, mode='edge')
    smoothed_means = np.convolve(
        padded_means,
        smooth_kernel,
        mode='same',
    )[6:-6]
    trend_x = np.linspace(
        float(np.min(feature_values)),
        float(np.max(feature_values)),
        400,
    )
    trend_y = np.interp(trend_x, bin_centers, smoothed_means)

    _configure_matplotlib_fonts()
    figure = plt.figure(
        figsize=(
            ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS[0] /
            ROUNDED_UIP_FIGURE_DPI,
            ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS[1] /
            ROUNDED_UIP_FIGURE_DPI,
        ),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        facecolor='none',
    )
    main_ax = figure.add_axes(ROUNDED_UIP_DEPENDENCE_AX_POSITION)

    positive_mask = feature_shap >= 0.0
    negative_mask = ~positive_mask
    main_ax.scatter(
        feature_values[positive_mask],
        feature_shap[positive_mask],
        s=34,
        facecolors='#F8766D',
        edgecolors='#E4574E',
        linewidths=0.8,
        alpha=0.68,
        label='Positive SHAP',
        zorder=3,
    )
    main_ax.scatter(
        feature_values[negative_mask],
        feature_shap[negative_mask],
        s=34,
        facecolors='#6BAED6',
        edgecolors='#3B7FB7',
        linewidths=0.8,
        alpha=0.72,
        label='Negative SHAP',
        zorder=3,
    )
    main_ax.plot(
        trend_x,
        np.ma.masked_where(trend_y < 0.0, trend_y),
        color='#E25D52',
        linewidth=2.0,
        zorder=4,
    )
    main_ax.plot(
        trend_x,
        np.ma.masked_where(trend_y >= 0.0, trend_y),
        color='#3F86C2',
        linewidth=2.0,
        zorder=4,
    )
    main_ax.axhline(
        0.0,
        color='#8E989F',
        linestyle='--',
        linewidth=0.9,
        zorder=1,
    )

    main_ax.set_xlim(*x_limits)
    main_ax.set_ylim(*y_limits)
    main_ax.set_xticks(x_ticks)
    main_ax.set_yticks(y_ticks)
    main_ax.set_xlabel('')
    main_ax.set_ylabel('')
    main_ax.set_title(
        'SHAP dependence: {} on {}'.format(feature_label, output_name),
        fontsize=15,
        fontweight=PLOT_FONT_WEIGHT,
        pad=8,
    )
    main_ax.tick_params(
        axis='both',
        labelsize=12,
        width=1.0,
        length=5,
        colors='#000000',
    )
    for spine in main_ax.spines.values():
        spine.set_color('#383838')
        spine.set_linewidth(1.0)

    legend = main_ax.legend(
        loc='upper right',
        fontsize=8,
        frameon=True,
        facecolor='none',
        edgecolor='#B8B8B8',
        framealpha=1.0,
        borderpad=0.6,
        labelspacing=0.4,
        handletextpad=0.5,
    )
    for text in legend.get_texts():
        text.set_fontfamily(PLOT_FONT_FAMILY)
        text.set_fontweight(PLOT_FONT_WEIGHT)

    figure.text(
        16 / ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS[0],
        259 / ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS[1],
        'SHAP value',
        rotation=90,
        ha='center',
        va='center',
        fontsize=16,
        fontweight=PLOT_FONT_WEIGHT,
        color='#000000',
    )
    figure.text(
        338 / ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS[0],
        23 / ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS[1],
        feature_label,
        ha='center',
        va='center',
        fontsize=17,
        fontweight=PLOT_FONT_WEIGHT,
        color='#000000',
    )

    _apply_roman_bold_to_figure(figure)
    figure.patch.set_alpha(0.0)
    main_ax.patch.set_alpha(0.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        str(output_path),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        transparent=True,
        facecolor='none',
        edgecolor='none',
    )
    plt.close(figure)
    return {
        'feature_min': float(np.min(feature_values)),
        'feature_max': float(np.max(feature_values)),
        'shap_min': float(np.min(feature_shap)),
        'shap_max': float(np.max(feature_shap)),
        'positive_count': int(np.sum(positive_mask)),
        'negative_count': int(np.sum(negative_mask)),
    }


def run_uip_summaries(paths, recompute=False):
    """Rebuild VOC, JSC, and FF from UIP data and its GA model."""
    real_data_file, hparam_dir, ga_results_file, output_dir = paths
    output_dir.mkdir(parents=True, exist_ok=True)

    real_df, augmented_df, real_data_file, augmented_data_file = (
        load_real_and_augmented_data(real_data_file, hparam_dir)
    )
    _validate_inputs(
        real_data_file,
        augmented_data_file,
        hparam_dir,
        ga_results_file,
    )
    combined_df, sample_info = build_combined_shap_dataset(
        real_df,
        augmented_df,
        max_augmented_rows=None,
    )
    input_feature = combined_df[FEATURE_NAMES].copy()
    selected_model_names = _load_ga_selection(
        str(ga_results_file),
        require_full_models=False,
    )
    source_fingerprint, source_records = _rounded_uip_source_fingerprint(
        real_data_file,
        augmented_data_file,
        ga_results_file,
        hparam_dir,
        selected_model_names,
    )

    cache_npz = output_dir / 'shap_summary_all_outputs_values.npz'
    all_output_shap_values = None
    if not recompute and cache_npz.is_file():
        try:
            with np.load(str(cache_npz), allow_pickle=False) as cached:
                cached_fingerprint = str(cached['source_fingerprint'].item())
                cached_version = int(cached['cache_version'].item())
                cached_features = np.asarray(cached['features'], dtype=float)
                cached_values = np.asarray(cached['shap_values'], dtype=float)
            expected_shape = (
                len(input_feature),
                len(FEATURE_NAMES),
                len(OUTPUT_NAMES),
            )
            if (
                    cached_fingerprint == source_fingerprint
                    and cached_version == ROUNDED_UIP_CACHE_VERSION
                    and cached_features.shape == input_feature.shape
                    and cached_values.shape == expected_shape
                    and np.allclose(
                        cached_features,
                        input_feature.to_numpy(dtype=float),
                        rtol=0.0,
                        atol=0.0,
                        equal_nan=True,
                    )):
                all_output_shap_values = cached_values
                print(
                    '[INFO] Reusing verified UIP SHAP cache: '
                    '{}'.format(cache_npz)
                )
        except (KeyError, OSError, ValueError):
            all_output_shap_values = None

    if all_output_shap_values is None:
        selected_model_store = load_final_ga_model_ensemble(
            hparam_dir,
            ga_results_file,
        )
        real_fl = load_data_to_fl(
            str(real_data_file),
            normalise_labels=False,
        )
        background = _sample_background(input_feature)
        input_feature_norm = real_fl.apply_scaling(
            input_feature.to_numpy(dtype=float)
        )
        background_norm = real_fl.apply_scaling(
            background.to_numpy(dtype=float)
        )
        all_output_shap_values = _rounded_uip_kernel_shap_all_outputs(
            selected_model_store,
            input_feature_norm,
            background_norm,
        )
        np.savez_compressed(
            str(cache_npz),
            shap_values=np.asarray(all_output_shap_values, dtype=float),
            features=input_feature.to_numpy(dtype=float),
            source_fingerprint=np.asarray(source_fingerprint),
            cache_version=np.asarray(ROUNDED_UIP_CACHE_VERSION),
        )
        print('[INFO] Saved UIP SHAP cache: {}'.format(cache_npz))

    generated_paths = []
    output_metadata = {}
    for output_idx, output_name in enumerate(OUTPUT_NAMES):
        shap_values = np.asarray(
            all_output_shap_values[:, :, output_idx],
            dtype=float,
        )
        x_limits, x_ticks = ROUNDED_UIP_AXIS_SETTINGS[output_name]
        output_path = output_dir / 'shap_summary_{}.png'.format(output_name)
        plot_order = _draw_rounded_uip_summary_template(
            shap_values,
            input_feature,
            output_path,
            x_limits=x_limits,
            x_ticks=x_ticks,
        )
        shap_min = float(np.min(shap_values))
        shap_max = float(np.max(shap_values))
        output_metadata[output_name] = {
            'shap_min': shap_min,
            'shap_max': shap_max,
            'fixed_x_limits': list(x_limits),
            'values_below_fixed_axis': int(np.sum(shap_values < x_limits[0])),
            'values_above_fixed_axis': int(np.sum(shap_values > x_limits[1])),
            'feature_order': [FEATURE_NAMES[index] for index in plot_order],
        }
        generated_paths.append(output_path)
        print(
            '[INFO] Saved UIP {} SHAP plot: {}'.format(
                output_name,
                output_path,
            )
        )

    metadata = {
        'cache_version': ROUNDED_UIP_CACHE_VERSION,
        'experiment': hparam_dir.name,
        'ga_experiment': ga_results_file.parent.name,
        'real_rows': int(sample_info['real_count']),
        'virtual_rows': int(sample_info['sampled_augmented_count']),
        'total_rows': int(len(input_feature)),
        'real_data_file': str(Path(real_data_file).resolve()),
        'augmented_data_file': str(Path(augmented_data_file).resolve()),
        'ga_results_file': str(ga_results_file.resolve()),
        'selected_model_names': selected_model_names,
        'source_fingerprint': source_fingerprint,
        'source_files': source_records,
        'figure_pixels': list(ROUNDED_UIP_FIGURE_PIXELS),
        'figure_dpi': ROUNDED_UIP_FIGURE_DPI,
        'outputs': output_metadata,
    }
    metadata_path = output_dir / 'shap_summary_metadata.json'
    with metadata_path.open('w', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)

    print('[INFO] Real rows: {}'.format(sample_info['real_count']))
    print('[INFO] Virtual rows: {}'.format(
        sample_info['sampled_augmented_count']
    ))
    print('[INFO] UIP total SHAP rows: {}'.format(len(input_feature)))
    return generated_paths


def run_uip_shap_bars(paths, recompute=False):
    """Draw VOC, JSC, and FF mean-|SHAP| bars from UIP data."""
    real_data_file, hparam_dir, ga_results_file, output_dir = paths
    output_dir.mkdir(parents=True, exist_ok=True)

    real_df, augmented_df, real_data_file, augmented_data_file = (
        load_real_and_augmented_data(real_data_file, hparam_dir)
    )
    _validate_inputs(
        real_data_file,
        augmented_data_file,
        hparam_dir,
        ga_results_file,
    )
    combined_df, sample_info = build_combined_shap_dataset(
        real_df,
        augmented_df,
        max_augmented_rows=None,
    )
    input_feature = combined_df[FEATURE_NAMES].copy()
    selected_model_names = _load_ga_selection(
        str(ga_results_file),
        require_full_models=False,
    )
    source_fingerprint, source_records = _rounded_uip_source_fingerprint(
        real_data_file,
        augmented_data_file,
        ga_results_file,
        hparam_dir,
        selected_model_names,
    )

    cache_npz = output_dir / 'shap_summary_all_outputs_values.npz'

    def load_verified_cache():
        if not cache_npz.is_file():
            return None
        try:
            with np.load(str(cache_npz), allow_pickle=False) as cached:
                cached_fingerprint = str(cached['source_fingerprint'].item())
                cached_version = int(cached['cache_version'].item())
                cached_features = np.asarray(cached['features'], dtype=float)
                cached_values = np.asarray(cached['shap_values'], dtype=float)
        except (KeyError, OSError, ValueError):
            return None

        expected_shape = (
            len(input_feature),
            len(FEATURE_NAMES),
            len(OUTPUT_NAMES),
        )
        if (
                cached_fingerprint != source_fingerprint
                or cached_version != ROUNDED_UIP_CACHE_VERSION
                or cached_features.shape != input_feature.shape
                or cached_values.shape != expected_shape
                or not np.allclose(
                    cached_features,
                    input_feature.to_numpy(dtype=float),
                    rtol=0.0,
                    atol=0.0,
                    equal_nan=True,
                )):
            return None
        return cached_values

    all_output_shap_values = None if recompute else load_verified_cache()
    if all_output_shap_values is None:
        run_uip_summaries(paths, recompute=recompute)
        all_output_shap_values = load_verified_cache()
    if all_output_shap_values is None:
        raise RuntimeError(
            'UIP SHAP cache was not created or failed validation.'
        )
    print(
        '[INFO] Reusing verified UIP SHAP cache for bar plots: '
        '{}'.format(cache_npz)
    )

    generated_paths = []
    output_metadata = {}
    for output_idx, output_name in enumerate(OUTPUT_NAMES):
        shap_values = np.asarray(
            all_output_shap_values[:, :, output_idx],
            dtype=float,
        )
        x_limits, x_ticks, x_tick_labels = (
            ROUNDED_UIP_BAR_AXIS_SETTINGS[output_name]
        )
        output_path = output_dir / 'shap_bar_{}.png'.format(output_name)
        plot_order, importance_values = _draw_rounded_uip_bar_template(
            shap_values,
            output_path,
            x_limits=x_limits,
            x_ticks=x_ticks,
            x_tick_labels=x_tick_labels,
        )

        value_column = 'mean_abs_shap_{}'.format(output_name.lower())
        importance_table = pd.DataFrame([
            {
                'rank': rank,
                'feature': FEATURE_NAMES[feature_idx],
                'display_name': ROUNDED_UIP_FEATURE_DISPLAY_NAMES[feature_idx],
                value_column: float(importance_values[feature_idx]),
            }
            for rank, feature_idx in enumerate(plot_order, start=1)
        ])
        importance_csv = output_dir / (
            'shap_bar_{}_importance.csv'.format(output_name)
        )
        importance_table.to_csv(
            importance_csv,
            index=False,
            encoding='utf-8-sig',
        )
        importance_max = float(np.max(importance_values))
        output_metadata[output_name] = {
            'mean_abs_shap_max': importance_max,
            'x_limits': list(x_limits),
            'x_ticks': list(x_ticks),
            'values_outside_axis': int(np.sum(importance_values > x_limits[1])),
            'feature_order': [FEATURE_NAMES[index] for index in plot_order],
            'ranked_values': [
                {
                    'rank': rank,
                    'feature': FEATURE_NAMES[feature_idx],
                    'mean_abs_shap': float(importance_values[feature_idx]),
                }
                for rank, feature_idx in enumerate(plot_order, start=1)
            ],
        }
        generated_paths.append(output_path)
        print(
            '[INFO] Saved UIP {} SHAP bar plot: {}'.format(
                output_name,
                output_path,
            )
        )

    metadata = {
        'cache_version': ROUNDED_UIP_CACHE_VERSION,
        'experiment': hparam_dir.name,
        'ga_experiment': ga_results_file.parent.name,
        'real_rows': int(sample_info['real_count']),
        'virtual_rows': int(sample_info['sampled_augmented_count']),
        'total_rows': int(len(input_feature)),
        'real_data_file': str(Path(real_data_file).resolve()),
        'augmented_data_file': str(Path(augmented_data_file).resolve()),
        'ga_results_file': str(ga_results_file.resolve()),
        'selected_model_names': selected_model_names,
        'source_fingerprint': source_fingerprint,
        'source_files': source_records,
        'figure_pixels': list(ROUNDED_UIP_FIGURE_PIXELS),
        'figure_dpi': ROUNDED_UIP_FIGURE_DPI,
        'outputs': output_metadata,
    }
    metadata_path = output_dir / 'shap_bar_metadata.json'
    with metadata_path.open('w', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)

    print('[INFO] Real rows: {}'.format(sample_info['real_count']))
    print('[INFO] Virtual rows: {}'.format(
        sample_info['sampled_augmented_count']
    ))
    print('[INFO] UIP SHAP bar rows: {}'.format(len(input_feature)))
    return generated_paths


def run_uip_dependence_plots(paths, recompute=False):
    """Draw VOC C_SAM, JSC T_A, and FF V_SC dependence plots."""
    real_data_file, hparam_dir, ga_results_file, output_dir = paths
    output_dir.mkdir(parents=True, exist_ok=True)

    real_df, augmented_df, real_data_file, augmented_data_file = (
        load_real_and_augmented_data(real_data_file, hparam_dir)
    )
    _validate_inputs(
        real_data_file,
        augmented_data_file,
        hparam_dir,
        ga_results_file,
    )
    combined_df, sample_info = build_combined_shap_dataset(
        real_df,
        augmented_df,
        max_augmented_rows=None,
    )
    input_feature = combined_df[FEATURE_NAMES].copy()
    selected_model_names = _load_ga_selection(
        str(ga_results_file),
        require_full_models=False,
    )
    source_fingerprint, source_records = _rounded_uip_source_fingerprint(
        real_data_file,
        augmented_data_file,
        ga_results_file,
        hparam_dir,
        selected_model_names,
    )

    cache_npz = output_dir / 'shap_summary_all_outputs_values.npz'

    def load_verified_cache():
        if not cache_npz.is_file():
            return None
        try:
            with np.load(str(cache_npz), allow_pickle=False) as cached:
                cached_fingerprint = str(cached['source_fingerprint'].item())
                cached_version = int(cached['cache_version'].item())
                cached_features = np.asarray(cached['features'], dtype=float)
                cached_values = np.asarray(cached['shap_values'], dtype=float)
        except (KeyError, OSError, ValueError):
            return None

        expected_shape = (
            len(input_feature),
            len(FEATURE_NAMES),
            len(OUTPUT_NAMES),
        )
        if (
                cached_fingerprint != source_fingerprint
                or cached_version != ROUNDED_UIP_CACHE_VERSION
                or cached_features.shape != input_feature.shape
                or cached_values.shape != expected_shape
                or not np.allclose(
                    cached_features,
                    input_feature.to_numpy(dtype=float),
                    rtol=0.0,
                    atol=0.0,
                    equal_nan=True,
                )):
            return None
        return cached_values

    all_output_shap_values = None if recompute else load_verified_cache()
    if all_output_shap_values is None:
        run_uip_summaries(paths, recompute=recompute)
        all_output_shap_values = load_verified_cache()
    if all_output_shap_values is None:
        raise RuntimeError(
            'UIP SHAP cache was not created or failed validation.'
        )
    print(
        '[INFO] Reusing verified UIP SHAP cache for dependence '
        'plots: {}'.format(cache_npz)
    )

    generated_paths = []
    output_metadata = {}
    for output_idx, output_name in enumerate(OUTPUT_NAMES):
        settings = ROUNDED_UIP_DEPENDENCE_SETTINGS[output_name]
        feature_name = settings['feature_name']
        feature_idx = FEATURE_NAMES.index(feature_name)
        shap_values = np.asarray(
            all_output_shap_values[:, :, output_idx],
            dtype=float,
        )
        output_path = output_dir / settings['filename']
        plot_stats = _draw_rounded_uip_dependence_template(
            shap_values,
            input_feature,
            output_path,
            feature_name=feature_name,
            feature_label=settings['feature_label'],
            output_name=output_name,
            x_limits=settings['x_limits'],
            x_ticks=settings['x_ticks'],
            y_limits=settings['y_limits'],
            y_ticks=settings['y_ticks'],
        )

        feature_values = input_feature.iloc[:, feature_idx].to_numpy(dtype=float)
        feature_shap = shap_values[:, feature_idx]
        dependence_table = pd.DataFrame({
            feature_name: feature_values,
            'shap_value': feature_shap,
            'shap_sign': np.where(feature_shap >= 0.0, 'positive', 'negative'),
        })
        values_csv = output_dir / (
            Path(settings['filename']).stem + '_values.csv'
        )
        dependence_table.to_csv(values_csv, index=False, encoding='utf-8-sig')

        x_limits = settings['x_limits']
        y_limits = settings['y_limits']
        output_metadata[output_name] = {
            'feature': feature_name,
            'feature_label': settings['feature_label'],
            'filename': settings['filename'],
            'x_limits': list(x_limits),
            'x_ticks': list(settings['x_ticks']),
            'y_limits': list(y_limits),
            'y_ticks': list(settings['y_ticks']),
            'values_left_of_axis': int(np.sum(feature_values < x_limits[0])),
            'values_right_of_axis': int(np.sum(feature_values > x_limits[1])),
            'values_below_axis': int(np.sum(feature_shap < y_limits[0])),
            'values_above_axis': int(np.sum(feature_shap > y_limits[1])),
            **plot_stats,
        }
        generated_paths.append(output_path)
        print(
            '[INFO] Saved UIP {} {} dependence plot: {}'.format(
                output_name,
                feature_name,
                output_path,
            )
        )

    metadata = {
        'cache_version': ROUNDED_UIP_CACHE_VERSION,
        'experiment': hparam_dir.name,
        'ga_experiment': ga_results_file.parent.name,
        'real_rows': int(sample_info['real_count']),
        'virtual_rows': int(sample_info['sampled_augmented_count']),
        'total_rows': int(len(input_feature)),
        'real_data_file': str(Path(real_data_file).resolve()),
        'augmented_data_file': str(Path(augmented_data_file).resolve()),
        'ga_results_file': str(ga_results_file.resolve()),
        'selected_model_names': selected_model_names,
        'source_fingerprint': source_fingerprint,
        'source_files': source_records,
        'figure_pixels': list(ROUNDED_UIP_DEPENDENCE_FIGURE_PIXELS),
        'figure_dpi': ROUNDED_UIP_FIGURE_DPI,
        'outputs': output_metadata,
    }
    metadata_path = output_dir / 'shap_dependence_metadata.json'
    with metadata_path.open('w', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)

    print('[INFO] Real rows: {}'.format(sample_info['real_count']))
    print('[INFO] Virtual rows: {}'.format(
        sample_info['sampled_augmented_count']
    ))
    print('[INFO] UIP dependence rows: {}'.format(len(input_feature)))
    return generated_paths


def _rounded_uip_approximate_interaction_tensor_all_outputs(
        predict_fn,
        input_df,
        background):
    """Calculate second-order model-response interactions for all outputs."""
    feature_count = len(FEATURE_NAMES)
    output_count = len(OUTPUT_NAMES)
    base_values = np.asarray(
        background[FEATURE_NAMES].median(axis=0),
        dtype=float,
    )
    full = input_df[FEATURE_NAMES].to_numpy(dtype=float, copy=True)
    sample_count = full.shape[0]
    tensor = np.zeros(
        (sample_count, feature_count, feature_count, output_count),
        dtype=float,
    )

    full_prediction = np.asarray(predict_fn(full), dtype=float)
    expected_shape = (sample_count, output_count)
    if full_prediction.shape != expected_shape:
        raise ValueError(
            'Unexpected all-output prediction shape {}; expected {}.'.format(
                full_prediction.shape,
                expected_shape,
            )
        )

    fixed_predictions = []
    for feature_idx in range(feature_count):
        fixed = full.copy()
        fixed[:, feature_idx] = base_values[feature_idx]
        fixed_prediction = np.asarray(predict_fn(fixed), dtype=float)
        fixed_predictions.append(fixed_prediction)
        tensor[:, feature_idx, feature_idx, :] = (
            full_prediction - fixed_prediction
        )

    for feature_i in range(feature_count):
        for feature_j in range(feature_i + 1, feature_count):
            fixed_both = full.copy()
            fixed_both[:, feature_i] = base_values[feature_i]
            fixed_both[:, feature_j] = base_values[feature_j]
            fixed_both_prediction = np.asarray(
                predict_fn(fixed_both),
                dtype=float,
            )
            interaction_effect = (
                full_prediction
                - fixed_predictions[feature_i]
                - fixed_predictions[feature_j]
                + fixed_both_prediction
            )
            tensor[:, feature_i, feature_j, :] = interaction_effect
            tensor[:, feature_j, feature_i, :] = interaction_effect

    return tensor, base_values


def _rounded_uip_pairwise_records(interaction_values):
    values = _coerce_plot_interaction_values(
        interaction_values,
        FEATURE_NAMES,
    )
    if values is None:
        raise ValueError('Invalid rounded UIP pairwise interaction tensor.')

    records = []
    for feature_i, feature_j in combinations(range(len(FEATURE_NAMES)), 2):
        pair_values = np.abs(values[:, feature_i, feature_j])
        finite_values = pair_values[np.isfinite(pair_values)]
        average_value = (
            float(np.nanmean(finite_values))
            if finite_values.size else 0.0
        )
        records.append((feature_i, feature_j, average_value))
    records.sort(key=lambda record: record[2], reverse=True)
    return records


def _rounded_uip_pairwise_axis_settings(interaction_values):
    """Choose three readable ticks while retaining the reference proportions."""
    pair_records = _rounded_uip_pairwise_records(interaction_values)
    pairwise_max = max(
        (record[2] for record in pair_records),
        default=0.0,
    )
    if pairwise_max <= 0.0:
        major_tick = 0.1
    else:
        magnitude = 10.0 ** np.floor(np.log10(pairwise_max))
        normalized = pairwise_max / magnitude
        nice_normalized = next(
            candidate
            for candidate in (1.0, 2.0, 2.5, 5.0, 10.0)
            if normalized <= candidate
        )
        major_tick = nice_normalized * magnitude

    y_ticks = (0.0, major_tick, 2.0 * major_tick)
    y_limits = (0.0, 2.0 * major_tick)
    decimals = 1
    while decimals < 8 and not np.isclose(
            major_tick,
            round(major_tick, decimals),
            rtol=0.0,
            atol=1e-12):
        decimals += 1

    y_tick_labels = []
    for value in y_ticks:
        if decimals >= 3:
            if np.isclose(value, 0.0):
                label = '0.000'
            else:
                label = ('{:.%df}' % decimals).format(value).rstrip('0')
        else:
            label = ('{:.%df}' % decimals).format(value)
        y_tick_labels.append(label)
    return y_limits, y_ticks, tuple(y_tick_labels), pairwise_max


def _draw_rounded_uip_pairwise_template(
        interaction_values,
        output_path,
        output_name,
        y_limits,
        y_ticks,
        y_tick_labels,
        y_label_x_pixels=30,
        y_tick_pad=3):
    """Draw the supplied compact bar-and-dot pairwise interaction template."""
    pair_records = _rounded_uip_pairwise_records(interaction_values)
    sorted_values = np.asarray(
        [record[2] for record in pair_records],
        dtype=float,
    )
    column_count = len(pair_records)
    x_positions = np.arange(column_count)
    row_positions = np.arange(len(FEATURE_NAMES))[::-1]
    row_lookup = {
        feature_idx: row_positions[feature_idx]
        for feature_idx in range(len(FEATURE_NAMES))
    }

    _configure_matplotlib_fonts()
    figure = plt.figure(
        figsize=(
            ROUNDED_UIP_PAIR_FIGURE_PIXELS[0] / ROUNDED_UIP_FIGURE_DPI,
            ROUNDED_UIP_PAIR_FIGURE_PIXELS[1] / ROUNDED_UIP_FIGURE_DPI,
        ),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        facecolor='none',
    )
    bar_ax = figure.add_axes(ROUNDED_UIP_PAIR_BAR_AX_POSITION)
    dot_ax = figure.add_axes(ROUNDED_UIP_PAIR_DOT_AX_POSITION)

    bar_colors = plt.cm.Blues(np.linspace(0.88, 0.18, column_count))
    bar_ax.bar(
        x_positions,
        sorted_values,
        width=0.78,
        color=bar_colors,
        edgecolor='#292929',
        linewidth=1.15,
    )
    bar_ax.set_xlim(-0.5, column_count - 0.5)
    bar_ax.set_ylim(*y_limits)
    bar_ax.set_yticks(y_ticks)
    bar_ax.set_yticklabels(y_tick_labels)
    bar_ax.tick_params(axis='x', bottom=False, labelbottom=False)
    bar_ax.tick_params(
        axis='y',
        labelsize=18,
        width=1.0,
        length=4,
        pad=y_tick_pad,
        colors='#000000',
    )
    bar_ax.set_title(
        'Pairwise interactions ({})'.format(output_name),
        fontsize=21,
        fontweight=PLOT_FONT_WEIGHT,
        pad=5,
    )
    for spine in bar_ax.spines.values():
        spine.set_color('#292929')
        spine.set_linewidth(1.05)

    figure.text(
        y_label_x_pixels / ROUNDED_UIP_PAIR_FIGURE_PIXELS[0],
        328.5 / ROUNDED_UIP_PAIR_FIGURE_PIXELS[1],
        'Mean |interaction|',
        rotation=90,
        ha='center',
        va='center',
        fontsize=18,
        fontweight=PLOT_FONT_WEIGHT,
        color='#000000',
    )

    all_dot_x = np.repeat(x_positions, len(FEATURE_NAMES))
    all_dot_y = np.tile(row_positions, column_count)
    dot_ax.scatter(
        all_dot_x,
        all_dot_y,
        s=36,
        facecolors='white',
        edgecolors='#78838C',
        linewidths=1.05,
        zorder=1,
    )
    for column_idx, (feature_i, feature_j, _) in enumerate(pair_records):
        y_i = row_lookup[feature_i]
        y_j = row_lookup[feature_j]
        dot_ax.plot(
            [column_idx, column_idx],
            [min(y_i, y_j), max(y_i, y_j)],
            color='#000000',
            linewidth=1.8,
            zorder=2,
        )
        dot_ax.scatter(
            [column_idx, column_idx],
            [y_i, y_j],
            s=42,
            facecolors='#000000',
            edgecolors='#000000',
            linewidths=0.8,
            zorder=3,
        )

    dot_ax.set_xlim(-0.5, column_count - 0.5)
    dot_ax.set_ylim(-0.5, len(FEATURE_NAMES) - 0.5)
    dot_ax.set_yticks(row_positions)
    dot_ax.set_yticklabels(ROUNDED_UIP_FEATURE_DISPLAY_NAMES)
    dot_ax.set_xticks(x_positions)
    dot_ax.set_xticklabels([])
    dot_ax.tick_params(axis='x', length=0)
    dot_ax.tick_params(axis='y', length=0, pad=5, colors='#000000')
    for label in dot_ax.get_yticklabels():
        label.set_fontsize(18)
        label.set_fontweight(PLOT_FONT_WEIGHT)
        label.set_color('#000000')
    for spine in dot_ax.spines.values():
        spine.set_visible(False)

    _apply_roman_bold_to_figure(figure)
    figure.patch.set_alpha(0.0)
    bar_ax.patch.set_alpha(0.0)
    dot_ax.patch.set_alpha(0.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        str(output_path),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        transparent=True,
        facecolor='none',
        edgecolor='none',
    )
    plt.close(figure)
    return pair_records


def run_uip_pairwise_interactions(paths, recompute=False):
    """Rebuild VOC, JSC, and FF pairwise plots from UIP data."""
    real_data_file, hparam_dir, ga_results_file, output_dir = paths
    output_dir.mkdir(parents=True, exist_ok=True)

    real_df, augmented_df, real_data_file, augmented_data_file = (
        load_real_and_augmented_data(real_data_file, hparam_dir)
    )
    _validate_inputs(
        real_data_file,
        augmented_data_file,
        hparam_dir,
        ga_results_file,
    )
    combined_df, sample_info = build_combined_shap_dataset(
        real_df,
        augmented_df,
        max_augmented_rows=None,
    )
    input_feature = combined_df[FEATURE_NAMES].copy()
    selected_model_names = _load_ga_selection(
        str(ga_results_file),
        require_full_models=False,
    )
    source_fingerprint, source_records = _rounded_uip_source_fingerprint(
        real_data_file,
        augmented_data_file,
        ga_results_file,
        hparam_dir,
        selected_model_names,
    )

    cache_npz = output_dir / 'pairwise_interaction_all_outputs_values.npz'
    all_interaction_values = None
    baseline_values = None
    if not recompute and cache_npz.is_file():
        try:
            with np.load(str(cache_npz), allow_pickle=False) as cached:
                cached_fingerprint = str(cached['source_fingerprint'].item())
                cached_version = int(cached['cache_version'].item())
                cached_features = np.asarray(cached['features'], dtype=float)
                cached_values = np.asarray(
                    cached['interaction_values'],
                    dtype=float,
                )
                cached_baseline = np.asarray(
                    cached['baseline_values'],
                    dtype=float,
                )
            expected_shape = (
                len(input_feature),
                len(FEATURE_NAMES),
                len(FEATURE_NAMES),
                len(OUTPUT_NAMES),
            )
            if (
                    cached_fingerprint == source_fingerprint
                    and cached_version == ROUNDED_UIP_PAIR_CACHE_VERSION
                    and cached_features.shape == input_feature.shape
                    and cached_values.shape == expected_shape
                    and cached_baseline.shape == (len(FEATURE_NAMES),)
                    and np.allclose(
                        cached_features,
                        input_feature.to_numpy(dtype=float),
                        rtol=0.0,
                        atol=0.0,
                        equal_nan=True,
                    )):
                all_interaction_values = cached_values
                baseline_values = cached_baseline
                print(
                    '[INFO] Reusing verified UIP pairwise cache: '
                    '{}'.format(cache_npz)
                )
        except (KeyError, OSError, ValueError):
            all_interaction_values = None
            baseline_values = None

    if all_interaction_values is None:
        selected_model_store = load_final_ga_model_ensemble(
            hparam_dir,
            ga_results_file,
        )
        real_fl = load_data_to_fl(
            str(real_data_file),
            normalise_labels=False,
        )
        background = _sample_background(input_feature)
        predict_all_outputs = _rounded_uip_make_all_output_predictor(
            selected_model_store,
            real_fl,
        )
        all_interaction_values, baseline_values = (
            _rounded_uip_approximate_interaction_tensor_all_outputs(
                predict_all_outputs,
                input_feature,
                background,
            )
        )
        np.savez_compressed(
            str(cache_npz),
            interaction_values=np.asarray(all_interaction_values, dtype=float),
            features=input_feature.to_numpy(dtype=float),
            baseline_values=np.asarray(baseline_values, dtype=float),
            source_fingerprint=np.asarray(source_fingerprint),
            cache_version=np.asarray(ROUNDED_UIP_PAIR_CACHE_VERSION),
        )
        print(
            '[INFO] Saved UIP pairwise cache: {}'.format(
                cache_npz
            )
        )

    generated_paths = []
    output_metadata = {}
    for output_idx, output_name in enumerate(OUTPUT_NAMES):
        interaction_values = np.asarray(
            all_interaction_values[:, :, :, output_idx],
            dtype=float,
        )
        y_limits, y_ticks, y_tick_labels, pairwise_max = (
            _rounded_uip_pairwise_axis_settings(interaction_values)
        )
        output_path = output_dir / (
            'shap_pairwise_interactions_{}.png'.format(output_name)
        )
        pair_records = _draw_rounded_uip_pairwise_template(
            interaction_values,
            output_path,
            output_name=output_name,
            y_limits=y_limits,
            y_ticks=y_ticks,
            y_tick_labels=y_tick_labels,
            y_label_x_pixels=(20 if output_name == 'VOC' else 30),
            y_tick_pad=(-2 if output_name == 'VOC' else 3),
        )

        value_column = 'mean_abs_interaction_{}'.format(output_name.lower())
        interaction_table = pd.DataFrame([
            {
                'rank': rank,
                'feature_1': FEATURE_NAMES[feature_i],
                'feature_2': FEATURE_NAMES[feature_j],
                value_column: average_value,
            }
            for rank, (feature_i, feature_j, average_value)
            in enumerate(pair_records, start=1)
        ])
        interaction_csv = output_dir / (
            'shap_pairwise_interactions_{}.csv'.format(output_name)
        )
        interaction_table.to_csv(
            interaction_csv,
            index=False,
            encoding='utf-8-sig',
        )
        output_metadata[output_name] = {
            'pairwise_max': float(pairwise_max),
            'y_limits': list(y_limits),
            'y_ticks': list(y_ticks),
            'y_tick_labels': list(y_tick_labels),
            'ranked_pairs': [
                {
                    'rank': rank,
                    'feature_1': FEATURE_NAMES[feature_i],
                    'feature_2': FEATURE_NAMES[feature_j],
                    'mean_abs_interaction': float(average_value),
                }
                for rank, (feature_i, feature_j, average_value)
                in enumerate(pair_records, start=1)
            ],
        }
        generated_paths.append(output_path)
        print(
            '[INFO] Saved UIP {} pairwise plot: {}'.format(
                output_name,
                output_path,
            )
        )

    metadata = {
        'cache_version': ROUNDED_UIP_PAIR_CACHE_VERSION,
        'experiment': hparam_dir.name,
        'ga_experiment': ga_results_file.parent.name,
        'method': (
            'second-order finite-difference model-response interaction effect '
            'around the median reference; not exact SHAP interaction values'
        ),
        'real_rows': int(sample_info['real_count']),
        'virtual_rows': int(sample_info['sampled_augmented_count']),
        'total_rows': int(len(input_feature)),
        'real_data_file': str(Path(real_data_file).resolve()),
        'augmented_data_file': str(Path(augmented_data_file).resolve()),
        'ga_results_file': str(ga_results_file.resolve()),
        'selected_model_names': selected_model_names,
        'source_fingerprint': source_fingerprint,
        'source_files': source_records,
        'baseline_feature_values': {
            feature_name: float(value)
            for feature_name, value in zip(FEATURE_NAMES, baseline_values)
        },
        'figure_pixels': list(ROUNDED_UIP_PAIR_FIGURE_PIXELS),
        'figure_dpi': ROUNDED_UIP_FIGURE_DPI,
        'outputs': output_metadata,
    }
    metadata_path = output_dir / 'shap_pairwise_interactions_metadata.json'
    with metadata_path.open('w', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)

    print('[INFO] Real rows: {}'.format(sample_info['real_count']))
    print('[INFO] Virtual rows: {}'.format(
        sample_info['sampled_augmented_count']
    ))
    print('[INFO] UIP pairwise rows: {}'.format(len(input_feature)))
    return generated_paths


def _draw_rounded_uip_pair_interaction_template(
        input_feature,
        point_interaction_values,
        region_grid,
        output_path,
        feature_x,
        feature_y,
        x_limits,
        y_limits,
        x_ticks,
        y_ticks,
        x_label,
        y_label,
        title,
        compact_colorbar_ticks):
    """Draw one reference-matched pair-interaction region."""
    x_values = input_feature[feature_x].to_numpy(dtype=float)
    y_values = input_feature[feature_y].to_numpy(dtype=float)
    point_values = np.asarray(point_interaction_values, dtype=float).reshape(-1)
    mesh_x, mesh_y, grid_values = region_grid
    mesh_x = np.asarray(mesh_x, dtype=float)
    mesh_y = np.asarray(mesh_y, dtype=float)
    grid_values = np.asarray(grid_values, dtype=float)

    color_limit, colorbar_ticks = _nice_symmetric_color_scale(
        grid_values.reshape(-1)
    )
    colorbar_label_text = 'Interaction effect'
    colorbar_tick_scale = 1.0
    if compact_colorbar_ticks:
        colorbar_tick_exponent = int(np.floor(np.log10(color_limit)))
        colorbar_tick_scale = 10.0 ** colorbar_tick_exponent
        colorbar_label_text = (
            'Interaction effect '
            + r'($\times 10^{{{}}}$)'.format(colorbar_tick_exponent)
        )

    cmap = LinearSegmentedColormap.from_list(
        'rounded_uip_interaction_blue_white_red',
        [
            INTERACTION_BAD_COLOR,
            INTERACTION_NEUTRAL_COLOR,
            INTERACTION_GOOD_COLOR,
        ],
    )
    norm = matplotlib.colors.Normalize(vmin=-color_limit, vmax=color_limit)
    background_x = np.linspace(
        x_limits[0],
        x_limits[1],
        round(
            ROUNDED_UIP_INTERACTION_MAIN_AX_POSITION[2]
            * ROUNDED_UIP_INTERACTION_FIGURE_PIXELS[0]
        ),
    )
    background_y = np.linspace(
        y_limits[0],
        y_limits[1],
        round(
            ROUNDED_UIP_INTERACTION_MAIN_AX_POSITION[3]
            * ROUNDED_UIP_INTERACTION_FIGURE_PIXELS[1]
        ),
    )
    background_mesh_x, background_mesh_y = np.meshgrid(
        background_x,
        background_y,
    )
    background_values = _interpolate_regular_grid_at_points(
        mesh_x,
        mesh_y,
        grid_values,
        background_mesh_x.reshape(-1),
        background_mesh_y.reshape(-1),
    ).reshape(background_mesh_x.shape)
    background_values = np.clip(
        background_values,
        -color_limit,
        color_limit,
    )

    _configure_matplotlib_fonts()
    figure = plt.figure(
        figsize=(
            (ROUNDED_UIP_INTERACTION_FIGURE_PIXELS[0] + 0.01)
            / ROUNDED_UIP_FIGURE_DPI,
            (ROUNDED_UIP_INTERACTION_FIGURE_PIXELS[1] + 0.01)
            / ROUNDED_UIP_FIGURE_DPI,
        ),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        facecolor='none',
    )
    main_ax = figure.add_axes(ROUNDED_UIP_INTERACTION_MAIN_AX_POSITION)
    colorbar_ax = figure.add_axes(ROUNDED_UIP_INTERACTION_COLORBAR_POSITION)

    main_ax.imshow(
        background_values,
        extent=(x_limits[0], x_limits[1], y_limits[0], y_limits[1]),
        origin='lower',
        interpolation='nearest',
        cmap=cmap,
        norm=norm,
        aspect='auto',
        alpha=1.0,
        zorder=0,
    )
    point_region_values = _interpolate_regular_grid_at_points(
        mesh_x,
        mesh_y,
        grid_values,
        x_values,
        y_values,
    )
    point_edgecolors = np.tile(
        matplotlib.colors.to_rgba(ROUNDED_UIP_INTERACTION_POINT_GRAY),
        (len(point_values), 1),
    )
    point_edgecolors[
        point_region_values > ROUNDED_UIP_INTERACTION_POINT_THRESHOLD
    ] = matplotlib.colors.to_rgba(ROUNDED_UIP_INTERACTION_POINT_RED)
    point_edgecolors[
        point_region_values < -ROUNDED_UIP_INTERACTION_POINT_THRESHOLD
    ] = matplotlib.colors.to_rgba(ROUNDED_UIP_INTERACTION_POINT_BLUE)
    point_facecolors = cmap(norm(np.clip(
        point_region_values,
        -color_limit,
        color_limit,
    )))
    point_facecolors[:, 3] = 1.0
    main_ax.scatter(
        x_values,
        y_values,
        s=31,
        marker='o',
        facecolors=point_facecolors,
        edgecolors=point_edgecolors,
        linewidths=1.05,
        alpha=1.0,
        zorder=3,
    )

    main_ax.set_xlim(*x_limits)
    main_ax.set_ylim(*y_limits)
    main_ax.set_xticks(x_ticks)
    main_ax.set_yticks(y_ticks)
    main_ax.set_xlabel(
        x_label,
        fontsize=20,
        fontweight=PLOT_FONT_WEIGHT,
        labelpad=7,
    )
    main_ax.set_ylabel(
        y_label,
        fontsize=20,
        fontweight=PLOT_FONT_WEIGHT,
        labelpad=-6,
    )
    main_ax.set_title(
        title,
        fontsize=18,
        fontweight=PLOT_FONT_WEIGHT,
        pad=7,
    )
    main_ax.tick_params(
        axis='both',
        labelsize=18,
        width=1.1,
        length=5,
        colors='#000000',
    )
    for spine in main_ax.spines.values():
        spine.set_color('#111111')
        spine.set_linewidth(1.1)

    scalar_mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar_mappable.set_array([])
    colorbar = figure.colorbar(
        scalar_mappable,
        cax=colorbar_ax,
        ticks=colorbar_ticks,
    )
    if compact_colorbar_ticks:
        colorbar.set_ticklabels([
            '0' if np.isclose(value, 0.0) else np.format_float_positional(
                value / colorbar_tick_scale,
                precision=8,
                trim='-',
            )
            for value in colorbar_ticks
        ])
    colorbar_label_x = 705 / 730 if compact_colorbar_ticks else 715 / 730
    figure.text(
        colorbar_label_x,
        (
            ROUNDED_UIP_INTERACTION_COLORBAR_POSITION[1]
            + ROUNDED_UIP_INTERACTION_COLORBAR_POSITION[3] / 2
        ),
        colorbar_label_text,
        rotation=90,
        ha='center',
        va='center',
        fontsize=18,
        fontweight=PLOT_FONT_WEIGHT,
        color='#000000',
    )
    colorbar.ax.tick_params(
        axis='y',
        labelsize=16,
        width=1.0,
        length=5,
        pad=3.5,
        colors='#000000',
    )
    colorbar.outline.set_edgecolor('#111111')
    colorbar.outline.set_linewidth(1.0)

    _apply_roman_bold_to_figure(figure)
    figure.patch.set_alpha(0.0)
    main_ax.patch.set_alpha(0.0)
    colorbar_ax.patch.set_alpha(0.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        str(output_path),
        dpi=ROUNDED_UIP_FIGURE_DPI,
        transparent=True,
        facecolor='none',
        edgecolor='none',
    )
    plt.close(figure)
    return {
        'point_interaction_min': float(np.nanmin(point_values)),
        'point_interaction_max': float(np.nanmax(point_values)),
        'point_background_min': float(np.nanmin(point_region_values)),
        'point_background_max': float(np.nanmax(point_region_values)),
        'grid_min': float(np.nanmin(grid_values)),
        'grid_max': float(np.nanmax(grid_values)),
        'color_limit': float(color_limit),
        'colorbar_ticks': colorbar_ticks.tolist(),
        'point_edge_threshold': ROUNDED_UIP_INTERACTION_POINT_THRESHOLD,
        'point_edge_red_count': int(np.sum(
            point_region_values > ROUNDED_UIP_INTERACTION_POINT_THRESHOLD
        )),
        'point_edge_blue_count': int(np.sum(
            point_region_values < -ROUNDED_UIP_INTERACTION_POINT_THRESHOLD
        )),
        'point_edge_gray_count': int(np.sum(
            np.abs(point_region_values)
            <= ROUNDED_UIP_INTERACTION_POINT_THRESHOLD
        )),
    }


def _load_verified_rounded_uip_interaction_grid(
        cache_path,
        source_fingerprint):
    """Load a source-verified 80 x 80 interaction-region cache."""
    if not Path(cache_path).is_file():
        return None
    expected_shape = (INTERACTION_REGION_GRID_SIZE, INTERACTION_REGION_GRID_SIZE)
    try:
        with np.load(str(cache_path), allow_pickle=False) as cached:
            cached_fingerprint = str(cached['source_fingerprint'].item())
            cached_version = int(cached['cache_version'].item())
            mesh_x = np.asarray(cached['mesh_x'], dtype=float)
            mesh_y = np.asarray(cached['mesh_y'], dtype=float)
            grid_values = np.asarray(cached['grid_values'], dtype=float)
        if (
                cached_fingerprint == source_fingerprint
                and cached_version == ROUNDED_UIP_INTERACTION_CACHE_VERSION
                and mesh_x.shape == expected_shape
                and mesh_y.shape == expected_shape
                and grid_values.shape == expected_shape):
            return mesh_x, mesh_y, grid_values
    except (KeyError, OSError, ValueError):
        return None
    return None


def run_uip_interaction_maps(paths, recompute=False):
    """Draw the requested VOC, JSC, and FF interaction-region maps."""
    real_data_file, hparam_dir, ga_results_file, output_dir = paths
    output_dir.mkdir(parents=True, exist_ok=True)

    real_df, augmented_df, real_data_file, augmented_data_file = (
        load_real_and_augmented_data(real_data_file, hparam_dir)
    )
    _validate_inputs(
        real_data_file,
        augmented_data_file,
        hparam_dir,
        ga_results_file,
    )
    combined_df, sample_info = build_combined_shap_dataset(
        real_df,
        augmented_df,
        max_augmented_rows=None,
    )
    input_feature = combined_df[FEATURE_NAMES].copy()
    selected_model_names = _load_ga_selection(
        str(ga_results_file),
        require_full_models=False,
    )
    source_fingerprint, source_records = _rounded_uip_source_fingerprint(
        real_data_file,
        augmented_data_file,
        ga_results_file,
        hparam_dir,
        selected_model_names,
    )

    selected_model_store = load_final_ga_model_ensemble(
        hparam_dir,
        ga_results_file,
    )
    real_fl = load_data_to_fl(
        str(real_data_file),
        normalise_labels=False,
    )
    background = _sample_background(input_feature)

    map_settings = (
        {
            'output_name': 'VOC',
            'output_idx': 0,
            'feature_x': 'X1',
            'feature_y': 'X5',
            'output_file': 'x1_x5_interaction_voc.png',
            'grid_file': 'x1_x5_interaction_voc_grid.npz',
            'points_file': 'x1_x5_interaction_voc_points.csv',
            'x_limits': ROUNDED_UIP_CSAM_TA_INTERACTION_X_LIMITS,
            'y_limits': ROUNDED_UIP_CSAM_TA_INTERACTION_Y_LIMITS,
            'x_ticks': ROUNDED_UIP_CSAM_TA_INTERACTION_X_TICKS,
            'y_ticks': ROUNDED_UIP_CSAM_TA_INTERACTION_Y_TICKS,
            'x_label': r'$\mathbf{C}_{\mathbf{SAM}}$',
            'y_label': r'$\mathbf{T}_{\mathbf{A}}$',
            'title': (
                r'Interaction effect: '
                + r'$\mathbf{C}_{\mathbf{SAM}}\times\mathbf{T}_{\mathbf{A}}$'
                + ' on VOC'
            ),
            'compact_colorbar_ticks': True,
        },
        {
            'output_name': 'JSC',
            'output_idx': 1,
            'feature_x': 'X1',
            'feature_y': 'X2',
            'output_file': 'x1_x2_interaction_jsc.png',
            'grid_file': 'x1_x2_interaction_jsc_grid.npz',
            'points_file': 'x1_x2_interaction_jsc_points.csv',
            'x_limits': ROUNDED_UIP_CSAM_VSC_INTERACTION_X_LIMITS,
            'y_limits': ROUNDED_UIP_CSAM_VSC_INTERACTION_Y_LIMITS,
            'x_ticks': ROUNDED_UIP_CSAM_VSC_INTERACTION_X_TICKS,
            'y_ticks': ROUNDED_UIP_CSAM_VSC_INTERACTION_Y_TICKS,
            'x_label': r'$\mathbf{C}_{\mathbf{SAM}}$',
            'y_label': r'$\mathbf{V}_{\mathbf{SC}}$',
            'title': (
                r'Interaction effect: '
                + r'$\mathbf{C}_{\mathbf{SAM}}\times\mathbf{V}_{\mathbf{SC}}$'
                + ' on JSC'
            ),
            'compact_colorbar_ticks': True,
        },
        {
            'output_name': 'FF',
            'output_idx': 2,
            'feature_x': 'X1',
            'feature_y': 'X2',
            'output_file': 'x1_x2_interaction_ff.png',
            'grid_file': 'x1_x2_interaction_ff_grid.npz',
            'points_file': 'x1_x2_interaction_ff_points.csv',
            'x_limits': ROUNDED_UIP_CSAM_VSC_INTERACTION_X_LIMITS,
            'y_limits': ROUNDED_UIP_CSAM_VSC_INTERACTION_Y_LIMITS,
            'x_ticks': ROUNDED_UIP_CSAM_VSC_INTERACTION_X_TICKS,
            'y_ticks': ROUNDED_UIP_CSAM_VSC_INTERACTION_Y_TICKS,
            'x_label': r'$\mathbf{C}_{\mathbf{SAM}}$',
            'y_label': r'$\mathbf{V}_{\mathbf{SC}}$',
            'title': (
                r'Interaction effect: '
                + r'$\mathbf{C}_{\mathbf{SAM}}\times\mathbf{V}_{\mathbf{SC}}$'
                + ' on FF'
            ),
            'compact_colorbar_ticks': False,
        },
    )

    generated_paths = []
    map_metadata = {}
    for settings in map_settings:
        output_name = settings['output_name']
        predictor = _make_output_predictor(
            selected_model_store,
            real_fl,
            settings['output_idx'],
        )
        point_interaction_values = _approximate_pair_interaction_effect(
            predictor,
            input_feature,
            background,
            settings['feature_x'],
            settings['feature_y'],
        )

        grid_cache_path = output_dir / settings['grid_file']
        region_grid = None
        if not recompute:
            region_grid = _load_verified_rounded_uip_interaction_grid(
                grid_cache_path,
                source_fingerprint,
            )
        if region_grid is None:
            region_grid = _make_pair_interaction_region_grid(
                predictor,
                input_feature,
                background,
                settings['feature_x'],
                settings['feature_y'],
                grid_size=INTERACTION_REGION_GRID_SIZE,
            )
            np.savez_compressed(
                str(grid_cache_path),
                mesh_x=np.asarray(region_grid[0], dtype=float),
                mesh_y=np.asarray(region_grid[1], dtype=float),
                grid_values=np.asarray(region_grid[2], dtype=float),
                source_fingerprint=np.asarray(source_fingerprint),
                cache_version=np.asarray(
                    ROUNDED_UIP_INTERACTION_CACHE_VERSION
                ),
            )
            print(
                '[INFO] Saved UIP {} interaction grid: {}'.format(
                    output_name,
                    grid_cache_path,
                )
            )
        else:
            print(
                '[INFO] Reusing verified UIP {} interaction grid: '
                '{}'.format(output_name, grid_cache_path)
            )

        output_path = output_dir / settings['output_file']
        plot_stats = _draw_rounded_uip_pair_interaction_template(
            input_feature,
            point_interaction_values,
            region_grid,
            output_path,
            feature_x=settings['feature_x'],
            feature_y=settings['feature_y'],
            x_limits=settings['x_limits'],
            y_limits=settings['y_limits'],
            x_ticks=settings['x_ticks'],
            y_ticks=settings['y_ticks'],
            x_label=settings['x_label'],
            y_label=settings['y_label'],
            title=settings['title'],
            compact_colorbar_ticks=settings['compact_colorbar_ticks'],
        )

        mesh_x, mesh_y, grid_values = region_grid
        point_background_values = _interpolate_regular_grid_at_points(
            mesh_x,
            mesh_y,
            grid_values,
            input_feature[settings['feature_x']].to_numpy(dtype=float),
            input_feature[settings['feature_y']].to_numpy(dtype=float),
        )
        edge_class = np.full(len(input_feature), 'gray', dtype=object)
        edge_class[
            point_background_values > ROUNDED_UIP_INTERACTION_POINT_THRESHOLD
        ] = 'red'
        edge_class[
            point_background_values < -ROUNDED_UIP_INTERACTION_POINT_THRESHOLD
        ] = 'blue'
        points_table = pd.DataFrame({
            'source': combined_df['source'].to_numpy(),
            settings['feature_x']: input_feature[
                settings['feature_x']
            ].to_numpy(dtype=float),
            settings['feature_y']: input_feature[
                settings['feature_y']
            ].to_numpy(dtype=float),
            'point_interaction_value': point_interaction_values,
            'background_interaction_value': point_background_values,
            'edge_class': edge_class,
        })
        points_path = output_dir / settings['points_file']
        points_table.to_csv(points_path, index=False, encoding='utf-8-sig')

        map_metadata[output_name] = {
            'feature_x': settings['feature_x'],
            'feature_y': settings['feature_y'],
            'output_file': str(output_path.resolve()),
            'grid_cache_file': str(grid_cache_path.resolve()),
            'points_file': str(points_path.resolve()),
            'x_limits': list(settings['x_limits']),
            'y_limits': list(settings['y_limits']),
            **plot_stats,
        }
        generated_paths.extend((output_path, points_path, grid_cache_path))
        print(
            '[INFO] Saved UIP {} interaction map: {}'.format(
                output_name,
                output_path,
            )
        )

    metadata = {
        'cache_version': ROUNDED_UIP_INTERACTION_CACHE_VERSION,
        'experiment': hparam_dir.name,
        'ga_experiment': ga_results_file.parent.name,
        'method': (
            'second-order finite-difference model-response interaction effect '
            'around the median reference; not exact SHAP interaction values'
        ),
        'real_rows': int(sample_info['real_count']),
        'virtual_rows': int(sample_info['sampled_augmented_count']),
        'total_rows': int(len(input_feature)),
        'real_data_file': str(Path(real_data_file).resolve()),
        'augmented_data_file': str(Path(augmented_data_file).resolve()),
        'ga_results_file': str(ga_results_file.resolve()),
        'selected_model_names': selected_model_names,
        'source_fingerprint': source_fingerprint,
        'source_files': source_records,
        'figure_pixels': list(ROUNDED_UIP_INTERACTION_FIGURE_PIXELS),
        'figure_dpi': ROUNDED_UIP_FIGURE_DPI,
        'grid_size': INTERACTION_REGION_GRID_SIZE,
        'point_edge_threshold': ROUNDED_UIP_INTERACTION_POINT_THRESHOLD,
        'outputs': map_metadata,
    }
    metadata_path = output_dir / 'interaction_maps_metadata.json'
    with metadata_path.open('w', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    generated_paths.append(metadata_path)

    print('[INFO] Training rows: {}'.format(sample_info['real_count']))
    print('[INFO] Virtual rows: {}'.format(
        sample_info['sampled_augmented_count']
    ))
    print('[INFO] Total interaction-map rows: {}'.format(len(input_feature)))
    return generated_paths


def main():
    parser = argparse.ArgumentParser(description='Explain UIP–GPR fusion predictions.')
    parser.add_argument(
        '--plot',
        choices=('summary', 'bars', 'dependence', 'pairwise', 'interaction-maps', 'general'),
        default='summary',
    )
    parser.add_argument('--ga-results', type=Path, help='Specific GA selection workbook.')
    parser.add_argument('--loader-excel', type=Path, help='Processed training workbook used by the chosen GA run.')
    parser.add_argument('--write-dir', type=Path, help='Output folder for figures and caches.')
    parser.add_argument('--recompute', action='store_true', help='Recompute values instead of using the cache.')
    args = parser.parse_args()

    ga_file = args.ga_results.resolve() if args.ga_results else _find_latest_ga_results(PROJECT_ROOT)
    model_dirs = _load_source_dirs_from_ga(ga_file, PROJECT_ROOT)
    if len(model_dirs) != 1:
        raise ValueError(f'Expected one available fusion training directory in {ga_file}.')
    model_dir = Path(model_dirs[0])
    workbook = args.loader_excel or find_latest_processed_excel(PROJECT_ROOT)
    if workbook is None:
        raise FileNotFoundError('Run run_preprocessing.py or supply --loader-excel.')
    workbook = Path(workbook).resolve()
    validate_fusion_training_data(model_dir, workbook)
    output_dir = args.write_dir or PROJECT_ROOT / 'results' / 'shap' / ga_file.parent.name
    paths = (workbook, model_dir, ga_file, Path(output_dir).resolve())

    if args.plot == 'general':
        run_shap_analysis(paths)
        return
    plotters = {
        'summary': run_uip_summaries,
        'bars': run_uip_shap_bars,
        'dependence': run_uip_dependence_plots,
        'pairwise': run_uip_pairwise_interactions,
        'interaction-maps': run_uip_interaction_maps,
    }
    plotters[args.plot](paths, recompute=args.recompute)


if __name__ == '__main__':
    main()
