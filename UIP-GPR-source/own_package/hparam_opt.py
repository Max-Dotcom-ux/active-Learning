import pandas as pd
import numpy as np
import pickle, time, os
import openpyxl
import joblib
from pathlib import Path
from openpyxl import load_workbook
from own_package.models import GaussianProcessRegressionModel
from own_package.cross_validation import run_kf, mean_relative_error
from own_package.fusion_workflow import fusion_signature
from own_package.settings import load_section
from own_package.others import print_array_to_excel, print_df_to_excel


LABEL_COLUMNS = ['VOC', 'JSC', 'FF']
PREDICTION_COLUMNS = ['P_VOC', 'P_JSC', 'P_FF']
def _extract_current_labels_predictions(df):
    required_columns = LABEL_COLUMNS + PREDICTION_COLUMNS
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(
            f"DataFrame is missing current label/prediction columns: {missing_columns}. "
            f"Available columns: {list(df.columns)}"
        )
    return df[LABEL_COLUMNS].values, df[PREDICTION_COLUMNS].values


def _train_and_save_full_model(final_fl, hparams, model_file,
                               real_training_count=None, gpr_kernel_cache=None):
    """Materialise one actual full-training-data model for a CV run."""
    model = GaussianProcessRegressionModel(
        fl=final_fl, real_training_count=real_training_count,
        kernel_cache=gpr_kernel_cache, **hparams,
    )
    model.train_model(final_fl)
    model_file = Path(model_file)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.serializable_model(), model_file,
                compress=('lzma', 1) if hparams.get('pce_fusion', False) else 0)
    return str(model_file)


def train_gpr_members(fl, fl_store, other_fl_dict, scoring, total_run, write_dir,
                    final_fl, data_augmentation, augmentation_numel,
                    pce_consistent=False, pce_fusion=False):
    """Evaluate the configured GPR candidates and save GA inputs."""
    settings = load_section('gpr')
    candidates = [(family, alpha) for family in settings['kernel_families']
                  for alpha in settings['virtual_alphas']]
    if not 1 <= total_run <= len(candidates):
        raise ValueError(f'total_run must be between 1 and {len(candidates)}.')
    if len(candidates) != len(set(candidates)):
        raise ValueError('The GPR candidate grid contains duplicate settings.')
    signature = fusion_signature() if pce_fusion else None
    kernel_cache = {}
    data_store = []
    summary = []
    for run_count, (family, alpha) in enumerate(candidates[:total_run], start=1):
        start_time = time.time()
        hparams = dict(loss=scoring, kernel_family=family, virtual_alpha=alpha,
                       random_state=settings['seed'],
                       n_restarts_optimizer=settings['n_restarts_optimizer'],
                       pce_consistent=bool(pce_consistent), pce_fusion=bool(pce_fusion))
        val_score, results_dict = run_kf(
            model_mode='gpr', fl=fl, fl_store=fl_store, hparams=hparams,
            scoring=scoring, other_fl_dict=other_fl_dict,
            save_model_name=f'{write_dir}/models/{scoring}_gpr_run{run_count}',
            gpr_kernel_cache=kernel_cache,
        )
        full_model_file = _train_and_save_full_model(
            final_fl, hparams,
            f'{write_dir}/models/{scoring}_gpr_run{run_count}_full.pkl',
            real_training_count=fl.count, gpr_kernel_cache=kernel_cache,
        )
        results_dict['info'].update({
            'opt': {'kernel_family': family, 'virtual_alpha': alpha,
                    'pce_consistent': bool(pce_consistent), 'pce_fusion': bool(pce_fusion)},
            'model_name': f'{write_dir}_run{run_count}',
            'final_model_name': f'{write_dir}_run{run_count}_full',
            'final_model_file': full_model_file,
            'model_mode': 'gpr',
            'data_augmentation': str(data_augmentation).lower(),
            'augmentation_numel': int(augmentation_numel),
            'candidate_count': total_run,
            'fold_count': len(fl_store),
            'fusion_signature': signature,
            'prediction_contract': ('component_PCE_noise_weighted_fusion' if pce_fusion
                                    else 'VOC_JSC_PCE_to_FF' if pce_consistent
                                    else 'direct_VOC_JSC_FF'),
        })
        # 保持每 5 个候选一个文件及原来的候选排列，保证 GA 操作不变。
        if (run_count - 1) % 5 == 0:
            data_store = []
        data_store.append(results_dict)
        store_number = ((run_count - 1) // 5 + 1) * 5
        with open(f'{write_dir}/data_store/data_store_{store_number}.pkl', 'wb') as handle:
            pickle.dump(data_store, handle)
        summary.append([run_count, family, alpha, val_score])
        print(f'GPR run {run_count}: kernel={family}, virtual_alpha={alpha}, '
              f'MRE={val_score:.10f}, time={time.time() - start_time:.2f}s')
    wb = load_workbook(write_dir + '/hparam_results.xlsx')
    rows = [['index', 'kernel_family', 'virtual_alpha', 'mre']] + summary
    print_array_to_excel(np.asarray(rows, dtype=object), (1, 1), wb[wb.sheetnames[-1]], axis=2)
    wb.save(write_dir + '/hparam_results.xlsx')
    wb.close()


def read_hparam_opt_data_store(write_dir):
    # Load all the saved data_store.pkl into data_store list
    data_store = []
    for filename in os.listdir(f'{write_dir}/data_store'):
        if filename.endswith(".pkl"):
            with open('{}/{}'.format(f'{write_dir}/data_store', filename), 'rb') as handle:
                data_store.extend(pickle.load(handle))

    def _metric_or_recompute(result, metric_name):
        value = result.get(metric_name, np.nan)
        try:
            value_float = float(value)
            if np.isfinite(value_float) and value_float >= 0:
                return value_float
        except (TypeError, ValueError):
            pass

        y_true, y_pred = _extract_current_labels_predictions(result['df'])
        if metric_name == 'mre':
            return float(mean_relative_error(y_true, y_pred))
        raise KeyError(f'Unsupported metric: {metric_name}')

    wb_store = {k: openpyxl.Workbook() for k in data_store[0] if (k not in ['info'])}
    summary_df = []
    for run, data in enumerate(data_store):
        run_summary = data['info']['opt']
        for k, wb in wb_store.items():
            wb.create_sheet(f'run {run + 1}')
            ws = wb[f'run {run + 1}']
            print_df_to_excel(df=data[k]['df'], ws=ws)
            print_df_to_excel(df=data['info']['hparams'], ws=ws, start_col=len(data[k]['df'].columns) + 3)
            mre_value = _metric_or_recompute(data[k], 'mre')
            data[k]['mre'] = mre_value
            run_summary = {
                **run_summary,
                **{
                    'model_name': data['info']['model_name'],
                    'final_model_name': data['info'].get('final_model_name'),
                    'final_model_file': data['info'].get('final_model_file'),
                    f'{k}_mre': mre_value,
                },
            }
        summary_df.append(pd.Series(run_summary))
    # Print summary df
    summary_df = pd.concat(summary_df, axis=1).T
    wb = openpyxl.Workbook()
    ws = wb[wb.sheetnames[-1]]
    print_df_to_excel(df=summary_df, ws=ws)
    wb.save(f'{write_dir}/summary.xlsx')
    wb.close()
    # Print all the other df
    for k, wb in wb_store.items():
        wb.save(f'{write_dir}/{k}.xlsx')
        wb.close()
