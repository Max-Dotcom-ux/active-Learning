from pathlib import Path

import numpy as np
import pandas as pd

from own_package.hparam_opt import train_gpr_members, read_hparam_opt_data_store
from own_package.others import create_results_directory
from own_package.features_labels_setup import load_data_to_fl, load_testset_to_fl
from own_package.data_augmentation import RECIPE_MAX, RECIPE_MIN
from own_package.round_manager import get_project_root
from own_package.settings import load_section


FEATURE_COLUMNS = ['X1', 'X2', 'X3', 'X4', 'X5']
LABEL_COLUMNS = ['VOC', 'JSC', 'FF']


def _column_names(names, defaults):
    if names is None:
        return list(defaults)
    names = [str(name) for name in list(names)]
    if len(names) < len(defaults):
        return list(defaults)
    return names[:len(defaults)]


def _get_fold_train_val(fold_item, fold_id):
    if isinstance(fold_item, (tuple, list)) and len(fold_item) >= 2:
        return fold_item[0], fold_item[1]
    if isinstance(fold_item, dict):
        train_fl = fold_item.get('train') or fold_item.get('train_fl')
        val_fl = fold_item.get('val') or fold_item.get('val_fl')
        if train_fl is not None and val_fl is not None:
            return train_fl, val_fl
    if hasattr(fold_item, 'train') and hasattr(fold_item, 'val'):
        return fold_item.train, fold_item.val
    raise TypeError(f'Cannot infer train/val objects for fold {fold_id}: {type(fold_item)}')


def _extract_array(obj, candidate_attrs, fold_id, kind):
    for attr in candidate_attrs:
        if hasattr(obj, attr):
            value = getattr(obj, attr)
            if value is not None:
                array = np.asarray(value)
                if array.ndim == 1:
                    array = array.reshape(-1, 1)
                return array
    available_attrs = [name for name in dir(obj) if not name.startswith('_')]
    raise AttributeError(
        f'Cannot find {kind} array for fold {fold_id}. '
        f'Tried {candidate_attrs}. Available attributes: {available_attrs}'
    )


def _object_count(obj):
    if obj is None:
        return None
    if hasattr(obj, 'count'):
        return int(getattr(obj, 'count'))
    for attr in ['features_c', 'features']:
        if hasattr(obj, attr):
            return int(np.asarray(getattr(obj, attr)).shape[0])
    return None



def clean_virtual_feature_values(df):
    df = df.copy()
    if df.empty:
        return df

    missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_columns:
        raise KeyError(f'Virtual data is missing feature columns: {missing_columns}')

    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors='coerce')

    if df[FEATURE_COLUMNS].isna().any().any():
        bad_columns = [col for col in FEATURE_COLUMNS if df[col].isna().any()]
        raise ValueError(f'Virtual data has non-numeric feature values in columns: {bad_columns}')

    for column, lower, upper in zip(FEATURE_COLUMNS, RECIPE_MIN, RECIPE_MAX):
        # Decimal rounding is only for readable exports; it does not impose the
        # discrete active-learning steps on augmented GPR training data.
        df[column] = df[column].clip(lower, upper).round(6)
    return df

def save_virtual_augmented_data(fl, fl_store, write_dir, k_folds, numel, data_augmentation):
    augmented_dir = Path(write_dir) / 'augmented_data'
    augmented_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = _column_names(getattr(fl, 'features_c_names', None), FEATURE_COLUMNS)
    label_columns = _column_names(getattr(fl, 'labels_names', None), LABEL_COLUMNS)
    output_columns = feature_columns + label_columns
    original_real_data_count = _object_count(fl)

    all_virtual_data = []
    summary_rows = []

    for fold_idx, fold_item in enumerate(fl_store, start=1):
        train_fl, val_fl = _get_fold_train_val(fold_item, fold_idx)
        train_features = _extract_array(train_fl, ['features_c', 'features'], fold_idx, 'features')
        train_labels = _extract_array(train_fl, ['labels', 'labels_c'], fold_idx, 'labels')

        if train_features.shape[0] != train_labels.shape[0]:
            raise ValueError(
                f'Fold {fold_idx} feature/label row count mismatch: '
                f'{train_features.shape[0]} vs {train_labels.shape[0]}'
            )
        if train_features.shape[1] < len(feature_columns):
            raise ValueError(f'Fold {fold_idx} has only {train_features.shape[1]} feature columns.')
        if train_labels.shape[1] < len(label_columns):
            raise ValueError(f'Fold {fold_idx} has only {train_labels.shape[1]} label columns.')

        augmented_train_count = int(train_features.shape[0])
        val_count = _object_count(val_fl)
        if original_real_data_count is None or val_count is None:
            raise ValueError(f'Cannot infer real train count for fold {fold_idx}.')
        real_train_count = int(original_real_data_count - val_count)
        virtual_count = int(augmented_train_count - real_train_count)
        if virtual_count < 0:
            raise ValueError(
                f'Fold {fold_idx} inferred negative virtual data count: {virtual_count}. '
                f'augmented_train_count={augmented_train_count}, real_train_count={real_train_count}'
            )

        if virtual_count > 0:
            virtual_features = train_features[-virtual_count:, :len(feature_columns)]
            virtual_labels = train_labels[-virtual_count:, :len(label_columns)]
            fold_df = pd.DataFrame(
                np.concatenate((virtual_features, virtual_labels), axis=1),
                columns=output_columns,
            )
        else:
            fold_df = pd.DataFrame(columns=output_columns)

        fold_df = clean_virtual_feature_values(fold_df)
        fold_df.to_excel(augmented_dir / f'fold{fold_idx}_virtual_data.xlsx', index=False)

        fold_df_with_id = fold_df.copy()
        fold_df_with_id.insert(0, 'fold_id', fold_idx)
        all_virtual_data.append(fold_df_with_id)

        summary_rows.append({
            'original_real_data_count': original_real_data_count,
            'k_folds': k_folds,
            'numel': numel,
            'data_augmentation': data_augmentation,
            'fold_id': fold_idx,
            'real_train_count_per_fold': real_train_count,
            'virtual_data_count_per_fold': virtual_count,
            'augmented_train_count_per_fold': augmented_train_count,
        })

        print(
            f'[INFO] Fold {fold_idx}: real_train={real_train_count}, '
            f'virtual={virtual_count}, augmented_train={augmented_train_count}'
        )

    if all_virtual_data:
        all_virtual_df = pd.concat(all_virtual_data, ignore_index=True)
    else:
        all_virtual_df = pd.DataFrame(columns=['fold_id'] + output_columns)

    all_virtual_df = clean_virtual_feature_values(all_virtual_df)
    unique_virtual_df = all_virtual_df.drop_duplicates(subset=feature_columns, keep='first').reset_index(drop=True)
    unique_virtual_df = clean_virtual_feature_values(unique_virtual_df)
    total_virtual_count = int(all_virtual_df.shape[0])
    unique_virtual_count = int(unique_virtual_df.shape[0])

    for row in summary_rows:
        row['total_virtual_data_count_by_fold_sum'] = total_virtual_count
        row['unique_virtual_data_count'] = unique_virtual_count

    all_virtual_df.to_excel(augmented_dir / 'all_virtual_data.xlsx', index=False)
    unique_virtual_df.to_excel(augmented_dir / 'unique_virtual_data.xlsx', index=False)
    pd.DataFrame(summary_rows).to_excel(augmented_dir / 'augmentation_summary.xlsx', index=False)
    print(f'[INFO] Virtual augmented data saved to: {augmented_dir}')


def selector(case, **kwargs):
    if case == 1:
        if kwargs['model_mode'] not in ('gpr', 'gaussian_process'):
            raise ValueError(f"Expected a GPR model, got: {kwargs['model_mode']!r}")
        settings = load_section('fusion')
        fl = load_data_to_fl(kwargs['loader_excel'], normalise_labels=False, norm_mask=None)
        if kwargs['data_augmentation'] == 'smote':
            fl_store = fl.fold_smote_kf_augment(
                numel=kwargs['numel'],
                k_folds=kwargs['k_folds'],
                random_state=settings['cv_seed'],
            )
        elif kwargs['data_augmentation'] in ('uip', 'invariant'):
            fl_store = fl.fold_invariant_kf_augment(
                numel=kwargs['numel'],
                k_folds=kwargs['k_folds'],
                random_state=settings['cv_seed'],
            )
        else:
            fl_store = fl.create_kf(
                k_folds=kwargs['k_folds'],
                random_state=settings['cv_seed'],
            )

        if kwargs['data_augmentation'] in ('smote', 'uip', 'invariant'):
            final_fl = fl.create_full_augmented(
                method=kwargs['data_augmentation'],
                numel=kwargs['numel'],
                random_state=settings['augmentation_seed'],
            )
        else:
            final_fl = fl

        other_fl_dict = {
            name: load_testset_to_fl(
                path,
                norm_mask=fl.norm_mask,
                scaler=fl.scaler,
                train_feature_names=fl.features_c_names,
                train_label_names=fl.labels_names,
            )
            for name, path in zip(kwargs['other_names'], kwargs['other_dir'])
        }
        project_root = get_project_root(__file__)
        output_path = kwargs.get('output_dir')
        if output_path is None:
            output_path = (project_root / 'results' / 'hparam_opt'
                           / f'{kwargs["write_dir_name"]}_{kwargs["model_mode"]}_{kwargs["scoring"]}')
        write_dir = create_results_directory(
            str(output_path),
            folders=['models', 'plots', 'data_store'],
            excels=['hparam_results'],
        )
        if kwargs['data_augmentation'] in ['smote', 'uip', 'invariant']:
            save_virtual_augmented_data(
                fl=fl,
                fl_store=fl_store,
                write_dir=write_dir,
                k_folds=kwargs['k_folds'],
                numel=kwargs['numel'],
                data_augmentation=kwargs['data_augmentation'],
            )
        train_gpr_members(
            fl=fl, fl_store=fl_store, other_fl_dict=other_fl_dict,
            scoring=kwargs['scoring'], total_run=kwargs['total_run'],
            write_dir=write_dir, final_fl=final_fl,
            data_augmentation=kwargs['data_augmentation'], augmentation_numel=kwargs['numel'],
            pce_consistent=kwargs.get('pce_consistent', False),
            pce_fusion=kwargs.get('pce_fusion', False),
        )
        read_hparam_opt_data_store(write_dir=write_dir)
        return write_dir
    elif case == 2:
        if 'write_dir' not in kwargs:
            raise ValueError('case=2 requires write_dir=<existing hyperparameter result directory>.')
        read_hparam_opt_data_store(write_dir=kwargs['write_dir'])
    else:
        raise ValueError(f'Unsupported selector case: {case}')
