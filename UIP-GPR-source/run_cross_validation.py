"""Train the three random forest regressors used in active learning."""
import os
from pathlib import Path

import joblib

from own_package.features_labels_setup import load_data_to_fl
from own_package.models import RandomForestRegressionModel, create_hparams
from own_package.settings import load_section
from own_package.cross_validation import eval_model_on_fl, mean_relative_error
from own_package.round_manager import (
    get_project_root,
    find_latest_processed_excel,
    find_next_active_learning_round_dir,
    MODEL_DATA_MANIFEST,
    write_model_data_manifest,
)


def _prepare_model_dir(model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    for file_path in Path(model_dir).glob('*'):
        if file_path.is_file() and (
            file_path.suffix.lower() in ('.h5', '.pkl')
            or file_path.name == MODEL_DATA_MANIFEST
        ):
            file_path.unlink()


def _select_fold_metric(model, val_fl, label_scaler):
    predicted_labels = eval_model_on_fl(model, fl=val_fl, label_scaler=label_scaler)
    return float(mean_relative_error(val_fl.labels, predicted_labels))


def _build_random_forest_model(train_fl, hparams):
    return RandomForestRegressionModel(fl=train_fl, **hparams)


def train_and_save_models(data_file: str = None, model_dir: str = None, normalise_labels: bool = False):
    settings = load_section('random_forest')
    parameters = settings['committee']
    if len(parameters) != 3:
        raise ValueError('Active learning requires exactly three RF committee models.')
    committee = [create_hparams(**model) for model in parameters]
    k_folds = int(settings['cv_folds'])
    cv_seed = settings['cv_seed']
    project_root = get_project_root(__file__)
    if data_file is None:
        data_file = find_latest_processed_excel(project_root)
        if data_file is None:
            raise FileNotFoundError('No processed excel found. Run run_preprocessing.py first.')
    if model_dir is None:
        results_base = project_root / 'results' / 'active_learning'
        _, round_dir = find_next_active_learning_round_dir(results_base)
        model_dir = os.path.join(round_dir, 'models')

    fl = load_data_to_fl(data_file, normalise_labels=normalise_labels)
    if not 2 <= k_folds <= fl.count:
        raise ValueError(f'RF cv_folds must be between 2 and the training row count ({fl.count}).')
    _prepare_model_dir(model_dir)

    print('Training RandomForestRegressor committee: 3 RandomForestRegressor models')
    print(f'Data file : {data_file}')
    print(f'Model dir : {model_dir}')
    print(
        f'Cross-validation logic: full {k_folds}-fold CV per RandomForestRegressor model '
        f'({k_folds - 1} folds train, 1 fold validation)'
    )

    print(
        f'Training each RandomForestRegressor model with full {k_folds}-fold '
        'cross-validation, then refitting on all available data...'
    )
    for model_idx, hparams in enumerate(committee):
        fold_metrics = []
        fold_sizes = []
        fl_store = fl.create_kf(k_folds, shuffle=True, random_state=cv_seed)

        print()
        print(f'RandomForestRegressor model {model_idx}: start {k_folds}-fold CV')
        for fold_id, (train_fl, val_fl) in enumerate(fl_store):
            model = _build_random_forest_model(train_fl, hparams)
            model.train_model(train_fl, i_fl=val_fl)
            fold_metric = _select_fold_metric(model, val_fl, train_fl.labels_scaler)
            fold_metrics.append(fold_metric)
            fold_sizes.append(val_fl.count)
            print(
                f'  fold={fold_id + 1}/{k_folds} | '
                f'train_samples={train_fl.count} | val_samples={val_fl.count} | '
                f'val_mre={fold_metric:.6f}'
            )

        mean_cv_mre = float(
            sum(metric * size for metric, size in zip(fold_metrics, fold_sizes))
            / sum(fold_sizes)
        )
        final_model = _build_random_forest_model(fl, hparams)
        final_model.train_model(fl)
        final_save_path = Path(model_dir) / f'random_forest_model_{model_idx}.pkl'
        final_save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model.serializable_model(), final_save_path)
        print(
            f'RandomForestRegressor model {model_idx} refitted on all {fl.count} samples and saved. '
            f'mean_cv_mre={mean_cv_mre:.6f} | all_fold_mre={[round(x, 6) for x in fold_metrics]}'
        )

    print()
    print('Committee training finished. Each saved model was refitted on the full current dataset.')
    manifest_path = write_model_data_manifest(model_dir, data_file, fl)
    print(f'Model/data manifest saved: {manifest_path}')
    return data_file, model_dir


if __name__ == '__main__':
    train_and_save_models()
