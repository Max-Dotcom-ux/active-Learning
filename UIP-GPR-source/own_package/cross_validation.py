import gc
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
import time
import joblib

# Own Scripts
from own_package.models import (
    GaussianProcessRegressionModel,
    RandomForestRegressionModel,
)
from .others import print_df_to_excel

MRE_EPSILON = 1e-8


def mean_relative_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    if y_true.shape != y_pred.shape:
        raise ValueError(f'MRE shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}')
    if y_true.size == 0:
        raise ValueError('MRE cannot be computed on empty arrays.')
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError('MRE inputs contain NaN or infinite values.')

    denom = np.abs(y_true) + MRE_EPSILON

    relative_errors = np.abs(y_true - y_pred) / denom
    sample_mre = np.mean(relative_errors, axis=1)
    return np.mean(sample_mre)


def eval_model_on_fl(model, fl, label_scaler=None):
    p_y = model.predict(fl)
    if label_scaler:  # Means that the prediction returned by the model is normalized. Change to original scale.
        p_y = label_scaler.inverse_transform(p_y)
    return p_y


def run_kf(model_mode, fl, fl_store,
           hparams, scoring,
           other_fl_dict=None,
           write_excel_dir=None,
           save_model_name=None,
           plot_name=None,
           gpr_kernel_cache=None):
    '''
    K-fold cross validation: train one model per fold, evaluate on the held-out fold,
    and pool all fold predictions to compute overall MRE.
    :param model_mode: 'random_forest' for RandomForestRegressor or 'gpr' for GaussianProcessRegressor.
    :param fl: full Features_labels object (used for scalers and column names).
    :param fl_store: list of (train_fl, val_fl) tuples, one per fold.
    :param hparams: hyperparameter dict from create_hparams().
    :param scoring: must be 'mre'.
    :param other_fl_dict: optional dict of extra datasets to predict on with each fold model
                          (predictions are averaged across folds; only 'train' gets MRE).
    :param write_excel_dir: optional existing excel file to append results sheets to.
    :param save_model_name: optional path prefix to save each fold model as <prefix>_<fold>.pkl.
    :return: (avg_score, results_dict)
    '''
    valid_scoring = ['mre']
    if scoring not in valid_scoring:
        raise TypeError(f'Scoring function {scoring} is not a valid option. Choose one of {valid_scoring}')
    k_folds = len(fl_store)
    # Run k model instance to perform skf
    results_dict = {'val': {'df': {'idx': [], 'fold': [], 'features': [], 'labels': [], 'predictions': []},
                            'mre': -1}}
    if other_fl_dict:
        other_fl_dict = {**other_fl_dict, **{'train': fl}}
        results_dict = {**results_dict,
                        **{k: {'df': {'features': v.features_c, 'labels': v.labels, 'predictions': []},
                               'mre': -1} for k, v in other_fl_dict.items()}}

    for fold, fl_tuple in enumerate(fl_store):  # Train, eval, save model, store results for each fold
        instance_start = time.time()
        (ss_fl, i_ss_fl) = fl_tuple  # ss_fl is training fl, i_ss_fl is validation fl
        # Set up model
        if model_mode in ('random_forest', 'rf', 'linear_regression', 'lr'):
            model = RandomForestRegressionModel(fl=ss_fl, **hparams)
            model_label = 'RandomForestRegressor'
        elif model_mode in ('gpr', 'gaussian_process'):
            # 每折增强数据的前部是真实训练行；核参数不读取验证折标签。
            fold_hparams = dict(hparams)
            fold_hparams['random_state'] = hparams.get('random_state', 42) + fold
            fold_hparams['real_training_count'] = fl.count - i_ss_fl.count
            model = GaussianProcessRegressionModel(
                fl=ss_fl, kernel_cache=gpr_kernel_cache, **fold_hparams,
            )
            model_label = 'GaussianProcessRegressor'
        else:
            raise KeyError(f'model_mode {model_mode} is not a valid selection.')
        model.train_model(ss_fl, i_ss_fl)
        # Get prediction
        predicted_labels = eval_model_on_fl(
            model,
            fl=i_ss_fl,
            label_scaler=ss_fl.labels_scaler,
        )
        # Saving model
        if save_model_name:
            # Set save_model_name
            save_model_name1 = f'{save_model_name}_{fold + 1}'
            # Save model
            model_path = Path(save_model_name1 + '.pkl')
            model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f'Saving instance {fold + 1} {model_label} model in {model_path}')
            joblib.dump(model.serializable_model(), model_path,
                        compress=('lzma', 1) if hparams.get('pce_fusion', False) else 0)
        # Store results in list to convert to results_df later
        results_dict['val']['df']['idx'].extend(i_ss_fl.idx)
        results_dict['val']['df']['fold'].extend([fold] * i_ss_fl.count)
        results_dict['val']['df']['features'].append(i_ss_fl.features_c)
        results_dict['val']['df']['labels'].append(i_ss_fl.labels)
        results_dict['val']['df']['predictions'].append(predicted_labels)
        if other_fl_dict:
            for k, other_fl in other_fl_dict.items():
                other_fl_predictions = eval_model_on_fl(
                    model=model,
                    fl=other_fl,
                    label_scaler=ss_fl.labels_scaler,
                )
                results_dict[k]['df']['predictions'].append(other_fl_predictions)
        # Printing one instance summary.
        instance_end = time.time()
        print(
            f'\nFor k-fold run {fold + 1} out of {k_folds}. Each fold has {i_ss_fl.count} examples.'
            f' Model is {model_mode}. Time taken for '
            f'instance = {instance_end - instance_start}\n'
            '####################################################################################################')
        # Need to put the next few lines if not memory will run out
        del model
        gc.collect()

    # Calculate pooled out-of-fold MRE across all folds.
    y_true = np.vstack(results_dict['val']['df']['labels'])
    y_pred = np.vstack(results_dict['val']['df']['predictions'])
    print("VAL y_true shape:", y_true.shape, "y_pred shape:", y_pred.shape)
    mre_avg = mean_relative_error(y_true, y_pred)
    results_dict['val']['mre'] = mre_avg

    def get_results_df(results, feature_names, label_names, idx_fold=False):
        # Convert results_dict df stored results into a dataframe
        if idx_fold:
            data = np.hstack((np.array([results['fold']]).T, np.vstack(results['features']),
                              np.vstack(results['labels']), np.vstack(results['predictions'])))
            predicted_label_names = [f'P_{x}' for x in label_names]
            headers = ['folds'] + list(map(str, feature_names)) + list(fl.labels_names) + predicted_label_names
            return pd.DataFrame(data, columns=headers, index=results['idx']).sort_index(axis=0, ascending=True)
        else:
            data = np.hstack((np.vstack(results['features']),
                              np.vstack(results['labels']), np.vstack(results['predictions'])))
            predicted_label_names = [f'P_{x}' for x in label_names]
            headers = list(map(str, feature_names)) + list(fl.labels_names) + predicted_label_names
            return pd.DataFrame(data, columns=headers)

    results_dict['val']['df'] = get_results_df(results=results_dict['val']['df'], feature_names=fl.features_c_names,
                                               label_names=fl.labels_names, idx_fold=True)
    if other_fl_dict:
        for k, other_fl in other_fl_dict.items():
            results_dict[k]['df']['predictions'] = np.mean(
                np.array(results_dict[k]['df']['predictions']), axis=0
            )

            # Test sets have no real labels, so MRE is not computed.
            if k == 'train':
                results_dict[k]['mre'] = mean_relative_error(
                    results_dict[k]['df']['labels'],
                    results_dict[k]['df']['predictions']
                )
            else:
                results_dict[k]['mre'] = np.nan
            results_dict[k]['df'] = get_results_df(results=results_dict[k]['df'], feature_names=fl.features_c_names,
                                                   label_names=fl.labels_names, idx_fold=False)

    results_dict['info'] = {'hparams': pd.DataFrame(hparams, index=[0])}

    if write_excel_dir:
        # Printing results_df to excel file
        print('Writing into' + write_excel_dir)
        wb = load_workbook(write_excel_dir)
        # Creating new worksheet. Even if results worksheet already exists, a new resultss1 ws will be created and so on
        wb.create_sheet(model_mode)
        ws = wb[wb.sheetnames[-1]]  # Taking the ws name from the back ensures that the new ws is selected
        # Writing results and hparam df
        print_df_to_excel(df=results_dict['val']['df'], ws=ws, start_row=1, start_col=1)
        print_df_to_excel(df=results_dict['info']['hparams'], ws=ws, start_row=1,
                          start_col=len(results_dict['val']['df'].columns) + 3)
        # Writing scores df
        headers = ['mre']
        values = [[mre_avg]]
        scores_df = pd.DataFrame(values, columns=headers, index=['Avg'])
        print_df_to_excel(df=scores_df, ws=ws, start_row=5, start_col=len(results_dict['val']['df'].columns) + 3)
        wb.save(write_excel_dir)
        wb.close()

    return mre_avg, results_dict
