import pandas as pd
import numpy as np
import openpyxl
import pickle
import matplotlib.pyplot as plt
import os
import glob
import re
import random
import joblib
import itertools
from pathlib import Path
from deap import algorithms, base, creator, tools
from own_package.cross_validation import mean_relative_error
from own_package.others import print_df_to_excel, create_results_directory
from own_package.settings import load_section


LABEL_COLUMNS = ['VOC', 'JSC', 'FF']
FEATURE_COLUMNS = ['X1', 'X2', 'X3', 'X4', 'X5']
PREDICTION_COLUMNS = ['P_VOC', 'P_JSC', 'P_FF']
FOLD_COLUMN = 'folds'
INVALID_SELECTION_MRE = 1e6
DEFAULT_MIN_SELECTED_MODEL_COUNT = 1
# 当前增强流程使用 GPR，模型类型不再由用户的文件夹名称决定。
PROJECT_MODEL_NAME = 'GPR'
GPR_MODEL_MODES = ('gpr', 'gaussian_process')


def _require_columns(df, columns, context):
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise KeyError(
            f"{context} is missing columns {missing_columns}. Available columns: {list(df.columns)}"
        )


def _label_values(df, context='DataFrame'):
    _require_columns(df, LABEL_COLUMNS, context)
    return df[LABEL_COLUMNS].values


def _prediction_values(df, context='DataFrame'):
    _require_columns(df, PREDICTION_COLUMNS, context)
    return df[PREDICTION_COLUMNS].values


def _predict_array(model, features):
    try:
        prediction = model.predict(features, verbose=0)
    except TypeError:
        prediction = model.predict(features)
    prediction = np.asarray(prediction, dtype=float)
    if prediction.ndim == 1:
        prediction = prediction.reshape(-1, 1)
    return prediction


def prepare_grand_data_store(dir_store):
    data_store = []
    for load_dir in dir_store:
        data_store_dir = os.path.join(load_dir, 'data_store')
        if not os.path.isdir(data_store_dir):
            raise FileNotFoundError(f'Hyperparameter data_store directory not found: {data_store_dir}')
        for filename in sorted(os.listdir(data_store_dir)):
            if filename.endswith(".pkl"):
                with open(os.path.join(data_store_dir, filename), 'rb') as handle:
                    for record in pickle.load(handle):
                        record = dict(record)
                        record['info'] = dict(record.get('info', {}))
                        record['info']['source_load_dir'] = str(load_dir)
                        data_store.append(record)
    return data_store


def _validate_augmented_model_record(data, run_idx, expected_augmentation):
    info = data.get('info', {})
    if str(info.get('model_mode', '')).lower() not in GPR_MODEL_MODES:
        raise ValueError(f'GA member {run_idx} must be a GPR model.')
    augmentation = (info.get('data_augmentation'), info.get('augmentation_numel'))
    if augmentation != expected_augmentation:
        raise ValueError('All GA members must share the same augmentation method and factor.')
    method, factor = augmentation
    if method not in ('uip', 'invariant', 'smote') or type(factor) is not int or factor < 1:
        raise ValueError(f'Invalid augmentation settings for GA member {run_idx}: {augmentation}')


def ga_opt(load_dir_store, hparams, results_dir='./results/ga/ga_opt'):
    """Legacy run-level GA driven only by pooled out-of-fold MRE.

    One gene represents one hyperparameter run.  Each run is evaluated from its
    pooled five-fold out-of-fold predictions, and final inference averages the
    saved fold models for every selected run.  The independent test set is not
    used by this selection function.
    """
    data_store = prepare_grand_data_store(load_dir_store)
    if not data_store:
        raise ValueError(f'No hyperparameter data found in: {load_dir_store}')

    if str(hparams.get('model_mode', 'gpr')).lower() not in GPR_MODEL_MODES:
        raise ValueError('GA ensemble selection requires GPR members.')
    first_info = data_store[0]['info']
    augmentation = (first_info.get('data_augmentation'), first_info.get('augmentation_numel'))

    reference_df = data_store[0].get('val', {}).get('df')
    if reference_df is None:
        raise KeyError('The first hyperparameter run has no out-of-fold validation DataFrame.')
    reference_df = reference_df.copy()
    _require_columns(
        reference_df,
        [FOLD_COLUMN] + FEATURE_COLUMNS + LABEL_COLUMNS + PREDICTION_COLUMNS,
        'reference out-of-fold validation df',
    )
    reference_folds = reference_df[FOLD_COLUMN].to_numpy(dtype=int)
    reference_features = reference_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_true = _label_values(reference_df, context='reference out-of-fold validation df')

    candidate_names = []
    candidate_source_dirs = []
    candidate_predictions = []
    candidate_mre = []
    for run_idx, data in enumerate(data_store, start=1):
        _validate_augmented_model_record(data, run_idx, augmentation)
        run_df = data.get('val', {}).get('df')
        if run_df is None:
            raise KeyError(f'Hyperparameter run {run_idx} has no validation DataFrame.')
        _require_columns(
            run_df,
            [FOLD_COLUMN] + FEATURE_COLUMNS + LABEL_COLUMNS + PREDICTION_COLUMNS,
            f'hyperparameter run {run_idx} validation df',
        )
        if len(run_df) != len(reference_df):
            raise ValueError(
                f'Validation row-count mismatch in run {run_idx}: '
                f'{len(run_df)} vs {len(reference_df)}'
            )
        if not np.array_equal(run_df[FOLD_COLUMN].to_numpy(dtype=int), reference_folds):
            raise ValueError(f'Validation fold assignments differ in run {run_idx}.')
        if not np.allclose(
            run_df[FEATURE_COLUMNS].to_numpy(dtype=float),
            reference_features,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(f'Validation features or row order differ in run {run_idx}.')
        if not np.allclose(
            _label_values(run_df, context=f'hyperparameter run {run_idx} validation df'),
            y_true,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(f'Validation labels or row order differ in run {run_idx}.')

        model_name = data.get('info', {}).get('model_name')
        if not model_name:
            final_name = str(data.get('info', {}).get('final_model_name', ''))
            model_name = re.sub(r'_full$', '', final_name)
        if not model_name:
            raise RuntimeError(f'Hyperparameter run {run_idx} has no run-level model name.')
        _model_files_for_selected_run(str(model_name), load_dir_store)

        prediction = _prediction_values(
            run_df,
            context=f'hyperparameter run {run_idx} validation df',
        )
        candidate_names.append(str(model_name))
        candidate_source_dirs.append(str(data.get('info', {}).get('source_load_dir', '')))
        candidate_predictions.append(prediction)
        candidate_mre.append(mean_relative_error(y_true, prediction))

    if len(set(candidate_names)) != len(candidate_names):
        raise ValueError('Duplicate run-level model names were found in hyperparameter results.')

    candidate_predictions = np.asarray(candidate_predictions, dtype=float)
    candidate_mre = np.asarray(candidate_mre, dtype=float)
    hparams = {**load_section('ga'), **hparams}
    init_probabilities = np.asarray(hparams['init'], dtype=float)
    if init_probabilities.shape != (2,) or np.any(init_probabilities < 0):
        raise ValueError("GA 'init' must contain probabilities for genes [0, 1].")
    if not np.isclose(np.sum(init_probabilities), 1.0):
        raise ValueError("GA 'init' probabilities must sum to 1.")

    if not hasattr(creator, 'LegacyFitnessMREMin'):
        creator.create('LegacyFitnessMREMin', base.Fitness, weights=(-1,))
    if not hasattr(creator, 'LegacyMREIndividual'):
        creator.create('LegacyMREIndividual', list, fitness=creator.LegacyFitnessMREMin)

    ga_random_state = int(hparams['random_state'])
    local_rng = np.random.RandomState(ga_random_state)
    toolbox = base.Toolbox()
    toolbox.register(
        'attr_bool',
        lambda: int(local_rng.choice([0, 1], p=init_probabilities)),
    )
    toolbox.register(
        'individual',
        tools.initRepeat,
        creator.LegacyMREIndividual,
        toolbox.attr_bool,
        n=len(candidate_names),
    )
    toolbox.register('population', tools.initRepeat, list, toolbox.individual)

    def evaluate_individual(individual):
        selected_indices = np.flatnonzero(np.asarray(individual, dtype=int) == 1)
        if selected_indices.size == 0:
            return (INVALID_SELECTION_MRE,)
        prediction = np.mean(candidate_predictions[selected_indices], axis=0)
        return (mean_relative_error(y_true, prediction),)

    toolbox.register('evaluate', evaluate_individual)
    toolbox.register('mate', tools.cxTwoPoint)
    toolbox.register('mutate', tools.mutFlipBit, indpb=float(hparams['indpb']))
    toolbox.register('select', tools.selTournament, tournsize=int(hparams['tournsize']))

    stats = tools.Statistics(key=lambda individual: individual.fitness.values)
    stats.register('avg', np.mean, axis=0)
    stats.register('std', np.std, axis=0)
    stats.register('min', np.min, axis=0)
    stats.register('max', np.max, axis=0)
    population = toolbox.population(n=int(hparams['n_pop']))
    hall_of_fame = tools.HallOfFame(1)

    previous_random_state = random.getstate()
    random.seed(ga_random_state)
    try:
        population, logbook = algorithms.eaSimple(
            toolbox=toolbox,
            population=population,
            cxpb=float(hparams['cxpb']),
            mutpb=float(hparams['mutpb']),
            ngen=int(hparams['n_gen']),
            halloffame=hall_of_fame,
            stats=stats,
            verbose=True,
        )
    finally:
        random.setstate(previous_random_state)
    if len(hall_of_fame) != 1:
        raise RuntimeError('Legacy MRE GA did not produce a valid model selection.')

    allocation = hall_of_fame[0]
    selected_indices = np.flatnonzero(np.asarray(allocation, dtype=int) == 1)
    if selected_indices.size == 0:
        raise RuntimeError('Legacy MRE GA selected no hyperparameter runs.')
    selected_prediction = np.mean(candidate_predictions[selected_indices], axis=0)
    validation_mre = mean_relative_error(y_true, selected_prediction)
    variance = float(np.mean(np.var(candidate_predictions[selected_indices], axis=0)))

    results_dir = create_results_directory(results_dir, folders=['plots'], excels=['ga_results'])
    generations = logbook.select('gen')
    fit_min = [float(np.asarray(value).item()) for value in logbook.select('min')]
    fit_avg = [float(np.asarray(value).item()) for value in logbook.select('avg')]
    fit_max = [float(np.asarray(value).item()) for value in logbook.select('max')]

    fig, axis = plt.subplots()
    axis.plot(generations, fit_min, label='Min MRE')
    axis.plot(generations, fit_avg, label='Avg MRE')
    axis.plot(generations, fit_max, label='Max MRE')
    axis.set_xlabel('Generation')
    axis.set_ylabel('MRE')
    axis.legend()
    fig.savefig(os.path.join(results_dir, 'plots', 'GA_opt_MRE_all.png'), bbox_inches='tight')
    plt.close(fig)

    fig, axis = plt.subplots()
    axis.plot(generations, fit_min, label='Min MRE')
    axis.set_xlabel('Generation')
    axis.set_ylabel('MRE')
    axis.legend()
    fig.savefig(os.path.join(results_dir, 'plots', 'GA_opt_min_only.png'), bbox_inches='tight')
    plt.close(fig)

    workbook = openpyxl.Workbook()
    workbook.create_sheet('av')
    allocation_df = pd.DataFrame({
        'av': list(allocation),
        'model_names': candidate_names,
        'source_load_dir': candidate_source_dirs,
        'individual_cv_mre': candidate_mre,
    })
    print_df_to_excel(df=allocation_df, ws=workbook['av'])

    validation_df = pd.DataFrame(
        np.hstack((y_true, selected_prediction)),
        columns=LABEL_COLUMNS + PREDICTION_COLUMNS,
    )
    validation_df.insert(0, FOLD_COLUMN, reference_folds)
    workbook.create_sheet('val')
    print_df_to_excel(df=validation_df, ws=workbook['val'])
    print_df_to_excel(
        df=pd.DataFrame({'mre': [validation_mre], 'var': [variance]}),
        ws=workbook['val'],
        start_col=len(validation_df.columns) + 3,
    )

    summary_df = pd.DataFrame({
        'val': {
            'mre': validation_mre,
            'var': variance,
            'evaluation_method': 'legacy_pooled_oof_mre_ga',
            'selected_runs': int(selected_indices.size),
            'candidate_runs': int(len(candidate_names)),
            'ga_random_state': ga_random_state,
        }
    })
    print_df_to_excel(df=summary_df, ws=workbook['Sheet'], start_row=5)
    excel_hparams = {
        key: repr(value) if isinstance(value, (list, tuple, dict, set)) else value
        for key, value in hparams.items()
    }
    print_df_to_excel(df=pd.DataFrame([excel_hparams]), ws=workbook['Sheet'])
    workbook.save(os.path.join(results_dir, 'ga_results.xlsx'))
    workbook.close()

    print(f'Legacy pooled out-of-fold GA MRE: {validation_mre:.10f}')
    print(f'Selected hyperparameter runs: {selected_indices.size}')
    return results_dir




def _load_ga_selection(ga_results_file, require_full_models=False):
    av_df = pd.read_excel(ga_results_file, sheet_name='av', engine='openpyxl')
    _require_columns(av_df, ['av', 'model_names'], 'GA allocation sheet')
    selected_df = av_df[av_df['av'].astype(int) == 1]
    selected_model_names = selected_df['model_names'].astype(str).tolist()
    if len(selected_model_names) == 0:
        raise ValueError(f'No selected models found in {ga_results_file}')
    full_model_flags = [_is_full_model_name(name) for name in selected_model_names]
    if require_full_models and not all(full_model_flags):
        raise ValueError(
            'This workflow requires a current GA result containing '
            'full-data models. Rerun hyperparameter optimization and GA selection.'
        )
    if any(full_model_flags):
        if not all(full_model_flags):
            raise ValueError('GA allocation mixes full-data models with legacy model names.')
    return selected_model_names


def _run_number_from_model_name(model_name):
    match = re.search(
        r'_run(\d+)(?:_fold\d+|_full)?$',
        str(model_name).replace('\\', '/'),
    )
    if not match:
        raise ValueError(f'Cannot infer run number from model name: {model_name}')
    return int(match.group(1))


def _fold_number_from_model_name(model_name):
    match = re.search(r'_fold(\d+)$', str(model_name).replace('\\', '/'))
    return int(match.group(1)) if match else None


def _is_full_model_name(model_name):
    return re.search(r'_run\d+_full$', str(model_name).replace('\\', '/')) is not None


def _model_files_for_selected_run(model_name, load_dir_store):
    run_number = _run_number_from_model_name(model_name)
    fold_number = _fold_number_from_model_name(model_name)
    is_full_model = _is_full_model_name(model_name)
    candidate_model_dirs = []

    model_prefix = re.sub(r'_run\d+(?:_fold\d+|_full)?$', '', str(model_name))
    candidate_model_dirs.append(os.path.join(model_prefix, 'models'))
    candidate_model_dirs.extend([os.path.join(load_dir, 'models') for load_dir in load_dir_store])

    model_files = []
    for model_dir in candidate_model_dirs:
        if not os.path.isdir(model_dir):
            continue
        if is_full_model:
            pattern = f'*_run{run_number}_full.pkl'
        elif fold_number is not None:
            pattern = f'*_run{run_number}_{fold_number}.pkl'
        else:
            pattern = f'*_run{run_number}_*.pkl'
        model_files = sorted(glob.glob(os.path.join(model_dir, pattern)))
        if fold_number is None and not is_full_model:
            model_files = [path for path in model_files
                           if re.search(rf'_run{run_number}_\d+\.pkl$', os.path.basename(path))]
        if model_files:
            break

    if not model_files:
        raise FileNotFoundError(
            f'No saved model found for {model_name}. Checked: {candidate_model_dirs}'
        )
    if (fold_number is not None or is_full_model) and len(model_files) != 1:
        raise RuntimeError(
            f'Expected exactly one saved model for {model_name}, found {len(model_files)}: '
            f'{model_files}'
        )
    return model_files


def _load_saved_model(model_file):
    if model_file.endswith('.pkl'):
        try:
            return joblib.load(model_file)
        except Exception as exc:
            raise RuntimeError(f'Failed to load model file {model_file}: {exc}') from exc
    raise ValueError(f'Unsupported model file: {model_file}')


def _predict_selected_model_ensemble(
    selected_model_names,
    selected_model_store,
    features,
):
    """Predict consistently for fold-level and legacy run-level GA results."""
    if len(selected_model_names) != len(selected_model_store):
        raise ValueError('Selected model names and loaded model groups must align.')
    if not selected_model_names:
        raise ValueError('At least one selected model is required for prediction.')

    selection_predictions = []
    fold_numbers = []
    full_model_flags = []
    for model_name, models in zip(selected_model_names, selected_model_store):
        if not models:
            raise ValueError(f'No saved models were loaded for {model_name}.')
        model_predictions = [_predict_array(model, features) for model in models]
        selection_predictions.append(
            np.mean(np.asarray(model_predictions, dtype=float), axis=0)
        )
        fold_numbers.append(_fold_number_from_model_name(model_name))
        full_model_flags.append(_is_full_model_name(model_name))

    if any(full_model_flags):
        if not all(full_model_flags):
            raise ValueError('Selection mixes full-data and legacy models.')
        return np.mean(np.asarray(selection_predictions, dtype=float), axis=0)

    has_fold_names = [fold_number is not None for fold_number in fold_numbers]
    if any(has_fold_names) and not all(has_fold_names):
        raise ValueError('GA allocation mixes fold-level and legacy run-level names.')

    # Legacy allocations select whole hyperparameter runs, each of which has
    # already been averaged across its saved fold models above.
    if not any(has_fold_names):
        return np.mean(np.asarray(selection_predictions, dtype=float), axis=0)

    # New allocations select individual models.  The GA objective evaluates
    # each fold separately, so keep all folds equally weighted at inference.
    fold_predictions = []
    for fold_number in sorted(set(fold_numbers)):
        predictions_in_fold = [
            prediction
            for prediction, candidate_fold in zip(selection_predictions, fold_numbers)
            if candidate_fold == fold_number
        ]
        fold_predictions.append(
            np.mean(np.asarray(predictions_in_fold, dtype=float), axis=0)
        )
    return np.mean(np.asarray(fold_predictions, dtype=float), axis=0)


def evaluate_final_test_mre(
    load_dir_store,
    ga_results_file='./results/ga/ga_opt/ga_results.xlsx',
    train_processed_file='./excel/Data_loader_Processed.xlsx',
    raw_test_file='./raw_test_data.xlsx',
    results_dir='./results/ga/ga_opt',
):
    from own_package.features_labels_setup import load_data_to_fl
    from own_package.preprocessing import preprocess_new_data

    selected_model_names = _load_ga_selection(
        ga_results_file,
        require_full_models=False,
    )

    processed_test_dir = os.path.join(results_dir, 'final_test_processed')
    preprocess_new_data(read_excel_file=raw_test_file, write_dir=processed_test_dir)
    processed_test_file = os.path.join(processed_test_dir, 'Data_loader_Processed.xlsx')

    train_fl = load_data_to_fl(train_processed_file, normalise_labels=False)
    test_fl = load_data_to_fl(
        processed_test_file,
        normalise_labels=False,
        scaler=train_fl.scaler,
        norm_mask=train_fl.norm_mask,
    )

    selected_model_store = []
    selected_rows = []
    for model_name in selected_model_names:
        model_files = _model_files_for_selected_run(model_name, load_dir_store)
        selected_model_store.append([
            _load_saved_model(model_file) for model_file in model_files
        ])
        selected_rows.append({
            'model_name': model_name,
            'run_number': _run_number_from_model_name(model_name),
            'fold_number': _fold_number_from_model_name(model_name),
            'n_model_files': len(model_files),
            'model_files': ';'.join(model_files),
        })

    y_true = np.asarray(test_fl.labels, dtype=float)
    y_pred = _predict_selected_model_ensemble(
        selected_model_names,
        selected_model_store,
        test_fl.features_c_norm,
    )
    relative_errors = np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-8)
    sample_mre = np.mean(relative_errors, axis=1)
    per_label_mre = np.mean(relative_errors, axis=0)
    final_mre = mean_relative_error(y_true, y_pred)

    final_df = pd.DataFrame(
        np.hstack((test_fl.features_c, y_true, y_pred, sample_mre.reshape(-1, 1))),
        columns=list(test_fl.features_c_names) + LABEL_COLUMNS + PREDICTION_COLUMNS + ['sample_mre'],
    )
    summary_df = pd.DataFrame([{
        'n_test_samples': y_true.shape[0],
        'n_selected_models': len(selected_model_names),
        'n_loaded_model_files': sum(row['n_model_files'] for row in selected_rows),
        'MRE_total': final_mre,
        'MRE_VOC': per_label_mre[0],
        'MRE_JSC': per_label_mre[1],
        'MRE_FF': per_label_mre[2],
        'ga_results_file': ga_results_file,
        'raw_test_file': raw_test_file,
        'train_processed_file': train_processed_file,
    }])
    selected_df = pd.DataFrame(selected_rows)

    os.makedirs(results_dir, exist_ok=True)
    plots_dir = os.path.join(results_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, 'final_test_mre.csv')
    xlsx_path = os.path.join(results_dir, 'final_test_mre.xlsx')
    plot_path = os.path.join(plots_dir, 'final_test_mre.png')

    final_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='summary', index=False)
        final_df.to_excel(writer, sheet_name='final_test_predictions', index=False)
        selected_df.to_excel(writer, sheet_name='selected_models', index=False)

    plt.figure(figsize=(8, 4.5))
    plt.bar(np.arange(len(sample_mre)) + 1, sample_mre)
    plt.axhline(final_mre, color='red', linestyle='--', label=f'Final test MRE = {final_mre:.6f}')
    plt.xlabel('Test sample')
    plt.ylabel('Mean relative error')
    plt.title('Final Test MRE')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

    print('=== Final independent test MRE ===')
    print(f'MRE_total: {final_mre:.10f}')
    print(f'MRE_VOC  : {per_label_mre[0]:.10f}')
    print(f'MRE_JSC  : {per_label_mre[1]:.10f}')
    print(f'MRE_FF   : {per_label_mre[2]:.10f}')
    print(f'CSV      : {csv_path}')
    print(f'XLSX     : {xlsx_path}')
    print(f'Plot     : {plot_path}')

    return {
        'mre_total': final_mre,
        'mre_by_label': dict(zip(LABEL_COLUMNS, per_label_mre)),
        'csv_path': csv_path,
        'xlsx_path': xlsx_path,
        'plot_path': plot_path,
        'selected_models': selected_model_names,
    }
