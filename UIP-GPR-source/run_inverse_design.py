import argparse
import os
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from own_package.features_labels_setup import load_data_to_fl
from own_package.fusion_workflow import validate_fusion_training_data
from own_package.ga_combination import (
    _load_ga_selection,
    _load_saved_model,
    _model_files_for_selected_run,
    _predict_selected_model_ensemble,
)
from own_package.others import create_excel_file, print_df_to_excel
from own_package.pso_ga import pso_ga
from own_package.round_manager import find_latest_processed_excel, get_project_root
from own_package.settings import load_section


FEATURE_COLUMNS = ['X1', 'X2', 'X3', 'X4', 'X5']
LABEL_COLUMNS = ['VOC', 'JSC', 'FF']
PROJECT_MODEL_NAME = 'GPR'

RECIPE_MIN = np.array([0.3, 3000.0, 10.0, 10.0, 90.0], dtype=float)
RECIPE_MAX = np.array([1.5, 6000.0, 40.0, 60.0, 150.0], dtype=float)
INTEGER_RECIPE_INDICES = [1, 2, 3, 4]


def canonicalize_inverse_recipe(recipe):
    """Apply the precision of a physically reportable inverse-design recipe.

    X1 is resolved to 0.01. X2-X5 are whole numbers. The selected model is always
    evaluated on this canonical recipe, so exported predictions and losses
    correspond exactly to the recipe shown to the user.
    """
    recipe = np.asarray(recipe, dtype=float).reshape(-1)
    if recipe.shape != (len(FEATURE_COLUMNS),) or not np.isfinite(recipe).all():
        raise ValueError(
            f'Inverse recipe must contain {len(FEATURE_COLUMNS)} finite values, got {recipe}.'
        )
    recipe = np.clip(recipe, RECIPE_MIN, RECIPE_MAX)
    recipe[0] = np.round(recipe[0], 2)
    recipe[1:] = np.rint(recipe[1:])
    return recipe


def _recipe_key(recipe):
    recipe = canonicalize_inverse_recipe(recipe)
    return (float(recipe[0]),) + tuple(int(value) for value in recipe[1:])


def _write_recipe_dataframe(dataframe, worksheet):
    """Write recipes without an extra index column and apply Excel formats."""
    print_df_to_excel(df=dataframe, ws=worksheet, index=False)
    column_positions = {
        name: dataframe.columns.get_loc(name) + 1
        for name in FEATURE_COLUMNS
        if name in dataframe.columns
    }
    for row_idx in range(2, len(dataframe) + 2):
        if 'X1' in column_positions:
            worksheet.cell(row=row_idx, column=column_positions['X1']).number_format = '0.00'
        for feature_name in FEATURE_COLUMNS[1:]:
            if feature_name in column_positions:
                worksheet.cell(
                    row=row_idx,
                    column=column_positions[feature_name],
                ).number_format = '0'


def _find_latest_ga_results(project_root):
    base_dir = project_root / 'results' / 'ga'
    candidates = [
        path for path in base_dir.rglob('ga_results.xlsx')
        if not any(part.lower().startswith('verification_') for part in path.parts)
    ] if base_dir.is_dir() else []
    if not candidates:
        raise FileNotFoundError(
            f'No GA result found below {base_dir}. Run run_ga_combination.py first.'
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _load_source_dirs_from_ga(ga_results_file, project_root):
    allocation = pd.read_excel(ga_results_file, sheet_name='av', engine='openpyxl')
    if 'source_load_dir' not in allocation.columns:
        return []
    selected = allocation[allocation['av'].astype(int) == 1]
    source_dirs = []
    for value in selected['source_load_dir'].dropna().astype(str):
        source_path = Path(value)
        if not source_path.is_absolute():
            source_path = project_root / source_path
        source_path = source_path.resolve()
        if source_path.is_dir() and str(source_path) not in source_dirs:
            source_dirs.append(str(source_path))
    return source_dirs


def inverse_design_selector(
    targets,
    write_dir=None,
    hparam_dirs=None,
    ga_results_file=None,
    loader_excel=None,
    n_recommendations=20,
):
    """Search recipes with X1 at 0.01 precision and integer X2-X5."""
    project_root = get_project_root(__file__)
    targets = np.asarray(targets, dtype=float)
    if targets.shape != (len(LABEL_COLUMNS),) or not np.isfinite(targets).all():
        raise ValueError(
            f'targets must be three finite values ordered as {LABEL_COLUMNS}, got {targets}.'
        )
    n_recommendations = int(n_recommendations)
    if n_recommendations < 1:
        raise ValueError(f'n_recommendations must be >= 1, got {n_recommendations}.')

    ga_results_file = (
        Path(ga_results_file).resolve()
        if ga_results_file is not None
        else _find_latest_ga_results(project_root)
    )
    if not ga_results_file.is_file():
        raise FileNotFoundError(f'GA results file not found: {ga_results_file}')

    if loader_excel is None:
        loader_excel = find_latest_processed_excel(project_root)
    if loader_excel is None or not Path(loader_excel).is_file():
        raise FileNotFoundError(
            f'Processed training workbook not found: {loader_excel}. Run run_preprocessing.py first.'
        )

    if hparam_dirs is None:
        hparam_dirs = _load_source_dirs_from_ga(ga_results_file, project_root)
    elif isinstance(hparam_dirs, (str, os.PathLike)):
        hparam_dirs = [str(Path(hparam_dirs).resolve())]
    else:
        hparam_dirs = [str(Path(path).resolve()) for path in hparam_dirs]
    if not hparam_dirs:
        raise FileNotFoundError(f'GA results do not identify an available model directory: {ga_results_file}')
    for hparam_dir in hparam_dirs:
        validate_fusion_training_data(hparam_dir, loader_excel)

    selected_model_names = _load_ga_selection(
        str(ga_results_file),
        require_full_models=False,
    )
    selected_model_store = []
    for model_name in selected_model_names:
        model_files = _model_files_for_selected_run(model_name, hparam_dirs)
        selected_model_store.append([_load_saved_model(model_file) for model_file in model_files])

    fl = load_data_to_fl(str(loader_excel), normalise_labels=False)
    if fl.features_c.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(
            f'Inverse design expects {len(FEATURE_COLUMNS)} recipe features, '
            f'got {fl.features_c.shape[1]}.'
        )

    data_store = []

    def evaluate_recipe(recipe):
        recipe = canonicalize_inverse_recipe(recipe)
        features_norm = fl.apply_scaling(recipe.reshape(1, -1))
        prediction = _predict_selected_model_ensemble(
            selected_model_names,
            selected_model_store,
            features_norm,
        ).reshape(-1)
        if prediction.shape != targets.shape or not np.isfinite(prediction).all():
            raise ValueError(
                f'The selected {PROJECT_MODEL_NAME} ensemble must return '
                f'{len(targets)} finite predictions, '
                f'got shape {prediction.shape}.'
            )
        relative_deviation = (prediction - targets) / np.maximum(np.abs(targets), 1e-8)
        loss = float(np.mean(relative_deviation ** 2))
        return recipe, prediction, loss

    def fitness(params):
        recipe, prediction, loss = evaluate_recipe(params)
        data_store.append(recipe.tolist() + [loss] + prediction.tolist())
        return (loss,)

    psoga_params = load_section('inverse_design')
    recipe_span = RECIPE_MAX - RECIPE_MIN
    minimum_speed = np.maximum(recipe_span * psoga_params['min_speed_fraction'], 1e-8)
    minimum_speed[INTEGER_RECIPE_INDICES] = np.maximum(
        minimum_speed[INTEGER_RECIPE_INDICES],
        1.0,
    )

    print(f'Target performance ({LABEL_COLUMNS}): {targets.tolist()}')
    print(f'Using GA selection: {ga_results_file}')
    print(f'Using {PROJECT_MODEL_NAME} model directories: {hparam_dirs}')
    print('Starting inverse design (X1: 0.01 precision; X2-X5: integers)...')
    pso_ga(
        func=fitness,
        pmin=RECIPE_MIN.tolist(),
        pmax=RECIPE_MAX.tolist(),
        smin=minimum_speed.tolist(),
        smax=(recipe_span * psoga_params['max_speed_fraction']).tolist(),
        int_idx=INTEGER_RECIPE_INDICES,
        params=psoga_params,
        ga=True,
    )

    # PSO/GA commonly converges to many duplicate recipes. Add deterministic
    # local neighbours around its best recipe until there are enough distinct
    # candidates to honour --top. This preserves optimization quality while
    # guaranteeing the requested number of reportable recipes.
    if not data_store:
        raise RuntimeError('Inverse-design optimizer did not evaluate any recipes.')
    best_record = min(data_store, key=lambda row: float(row[len(FEATURE_COLUMNS)]))
    best_recipe = canonicalize_inverse_recipe(best_record[:len(FEATURE_COLUMNS)])
    seen_recipe_keys = {_recipe_key(row[:len(FEATURE_COLUMNS)]) for row in data_store}
    target_unique_count = max(n_recommendations, n_recommendations * psoga_params['neighbor_pool_multiplier'])
    max_radius = int(np.max((RECIPE_MAX - RECIPE_MIN) / np.array([0.01, 1, 1, 1, 1])))
    radius = 1
    while len(seen_recipe_keys) < target_unique_count and radius <= max_radius:
        for feature_idx in range(len(FEATURE_COLUMNS)):
            step = 0.01 if feature_idx == 0 else 1.0
            for direction in (-1.0, 1.0):
                candidate = best_recipe.copy()
                candidate[feature_idx] += direction * radius * step
                candidate = canonicalize_inverse_recipe(candidate)
                candidate_key = _recipe_key(candidate)
                if candidate_key in seen_recipe_keys:
                    continue
                recipe, prediction, loss = evaluate_recipe(candidate)
                data_store.append(recipe.tolist() + [loss] + prediction.tolist())
                seen_recipe_keys.add(candidate_key)
                if len(seen_recipe_keys) >= target_unique_count:
                    break
            if len(seen_recipe_keys) >= target_unique_count:
                break
        radius += 1

    if len(seen_recipe_keys) < n_recommendations:
        raise RuntimeError(
            f'Could only generate {len(seen_recipe_keys)} distinct inverse recipes; '
            f'{n_recommendations} were requested.'
        )

    columns = FEATURE_COLUMNS + ['Loss'] + [f'Pred_{label}' for label in LABEL_COLUMNS]
    result_df = pd.DataFrame(data_store, columns=columns)
    result_df['X1'] = result_df['X1'].round(2)
    result_df[FEATURE_COLUMNS[1:]] = result_df[FEATURE_COLUMNS[1:]].round().astype(np.int64)
    result_df = (
        result_df.sort_values('Loss', ascending=True)
        .drop_duplicates(subset=FEATURE_COLUMNS, keep='first')
        .sort_values('Loss', ascending=True)
        .reset_index(drop=True)
    )
    result_df.insert(0, 'Candidate_Rank', np.arange(1, len(result_df) + 1))
    recommendations = result_df.head(n_recommendations).copy()

    write_dir = (
        Path(write_dir).resolve()
        if write_dir is not None
        else project_root / 'results' / 'inverse_design'
    )
    write_dir.mkdir(parents=True, exist_ok=True)
    excel_file = create_excel_file(str(write_dir / 'inverse_results.xlsx'))
    workbook = openpyxl.Workbook()
    workbook.remove(workbook['Sheet'])
    _write_recipe_dataframe(recommendations, workbook.create_sheet('Recommendations'))
    _write_recipe_dataframe(result_df, workbook.create_sheet('All_Candidates'))
    target_df = pd.DataFrame([dict(zip(LABEL_COLUMNS, targets))])
    print_df_to_excel(df=target_df, ws=workbook.create_sheet('Target'), index=False)
    workbook.save(excel_file)
    workbook.close()

    print('Best precision-constrained recipe recommendations:')
    print(recommendations.to_string(index=False))
    print(f'Inverse design results saved to: {excel_file}')
    return recommendations, result_df, excel_file


def _parse_args():
    parser = argparse.ArgumentParser(
        description=f'Inverse recipe search using GA-selected {PROJECT_MODEL_NAME} models. '
        'X1 uses 0.01 precision and X2-X5 are integers.'
    )
    parser.add_argument('--voc', type=float, required=True, help='Target VOC')
    parser.add_argument('--jsc', type=float, required=True, help='Target JSC')
    parser.add_argument('--ff', type=float, required=True, help='Target FF')
    parser.add_argument('--top', type=int, default=20, help='Number of recipes to write to Recommendations')
    parser.add_argument('--ga-results', default=None, help='Optional path to ga_results.xlsx')
    parser.add_argument('--hparam-dir', action='append', default=None,
                        help=f'{PROJECT_MODEL_NAME} hyperparameter result directory; repeat if needed')
    parser.add_argument('--loader-excel', default=None, help='Optional processed training workbook')
    parser.add_argument('--write-dir', default=None, help='Optional output directory')
    return parser.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    inverse_design_selector(
        targets=[args.voc, args.jsc, args.ff],
        write_dir=args.write_dir,
        hparam_dirs=args.hparam_dir,
        ga_results_file=args.ga_results,
        loader_excel=args.loader_excel,
        n_recommendations=args.top,
    )
