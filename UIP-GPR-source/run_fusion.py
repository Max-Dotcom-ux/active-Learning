"""Train UIP–GPR fusion candidates and run GA ensemble selection."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from own_package.cross_validation import mean_relative_error
from own_package.features_labels_setup import load_data_to_fl
from own_package.fusion_workflow import (
    FUSION_CONTRACT,
    FUSION_OUTPUT_ROOT,
    fusion_name,
    fusion_records,
    fusion_signature,
    validate_fusion_training_data,
)
from own_package.ga_combination import _model_files_for_selected_run, _predict_array
from own_package.preprocessing import preprocess_new_data
from own_package.round_manager import find_latest_processed_excel
from own_package.settings import PROJECT_ROOT, load_section
from run_ga_combination import select_and_evaluate
from run_hparam_opt import selector as train_candidates


MODEL_MODE = 'gpr'


def _processed_file():
    path = find_latest_processed_excel(PROJECT_ROOT)
    if path is None:
        raise FileNotFoundError('No processed training workbook found. Run run_preprocessing.py first.')
    return Path(path).resolve()


def train_fusion(numel, processed_file):
    fusion = load_section('fusion')
    gpr = load_section('gpr')
    candidate_count = len(gpr['kernel_families']) * len(gpr['virtual_alphas'])
    if candidate_count < 2:
        raise ValueError('The UIP–GPR candidate grid must contain at least two configurations.')

    name = fusion_name(numel)
    output_dir = FUSION_OUTPUT_ROOT / 'hparam_opt' / f'{name}_gpr_mre'
    directory = train_candidates(
        case=1,
        loader_excel=str(processed_file),
        other_names=[],
        other_dir=[],
        write_dir_name=name,
        k_folds=int(fusion['cv_folds']),
        model_mode=MODEL_MODE,
        scoring='mre',
        total_run=candidate_count,
        data_augmentation='uip',
        numel=numel,
        pce_fusion=True,
        output_dir=output_dir,
    )
    directory = Path(directory).resolve()
    fusion_records(directory, numel, fusion_signature())
    print(f'[UIP–GPR] Training complete: {directory}')
    return directory


def _matching_training_directory(numel, processed_file):
    root = FUSION_OUTPUT_ROOT / 'hparam_opt'
    name = f'{fusion_name(numel)}_gpr_mre'
    candidates = [
        path for path in root.glob(f'{name}*')
        if path.is_dir() and (path.name == name or path.name.startswith(f'{name} - '))
    ]
    signature = fusion_signature()
    for directory in sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            validate_fusion_training_data(directory, processed_file, numel, signature)
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            continue
        return directory
    raise FileNotFoundError(
        f'No completed fusion training matches n={numel}, the workbook and the current configuration. '
        'Run run_fusion.py --stage train first.'
    )


def evaluate_no_ga(numel, hparam_dir, processed_file, raw_test_file):
    """Evaluate the first configured member as the prespecified no-GA reference."""
    numel = int(numel)
    hparam_dir = Path(hparam_dir).resolve()
    output_dir = FUSION_OUTPUT_ROOT / 'no_ga_final_test' / hparam_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_test_dir = output_dir / 'final_test_processed'
    preprocess_new_data(str(raw_test_file), str(processed_test_dir))
    train_fl = load_data_to_fl(str(processed_file), normalise_labels=False)
    test_fl = load_data_to_fl(
        str(processed_test_dir / 'Data_loader_Processed.xlsx'),
        normalise_labels=False,
        scaler=train_fl.scaler,
        norm_mask=train_fl.norm_mask,
    )
    reference_run = 1
    model_files = _model_files_for_selected_run(f'{hparam_dir}_run{reference_run}', [str(hparam_dir)])
    models = [joblib.load(str(path)) for path in model_files]
    predictions = np.mean(
        np.asarray([
            _predict_array(model, test_fl.features_c_norm)
            for model in models
        ]),
        axis=0,
    )
    truth = np.asarray(test_fl.labels, dtype=float)
    relative_errors = np.abs(truth - predictions) / (np.abs(truth) + 1e-8)
    per_label_mre = np.mean(relative_errors, axis=0)
    summary = {
        'augmentation_method': 'UIP',
        'model_mode': MODEL_MODE,
        'prediction_contract': FUSION_CONTRACT,
        'n': numel,
        'selection_method': 'prespecified_first_member_no_ga',
        'selected_run': reference_run,
        'n_fold_models': len(model_files),
        'n_test_samples': len(truth),
        'MRE_total': float(mean_relative_error(truth, predictions)),
        'MRE_VOC': float(per_label_mre[0]),
        'MRE_JSC': float(per_label_mre[1]),
        'MRE_FF': float(per_label_mre[2]),
        'hparam_dir': str(hparam_dir),
        'train_processed_file': str(processed_file),
        'raw_test_file': str(raw_test_file),
    }
    pd.DataFrame([summary]).to_csv(
        output_dir / 'no_ga_final_test_mre.csv',
        index=False,
        encoding='utf-8-sig',
    )
    print('[UIP–GPR] GPR n={} no-GA MRE={:.10f}'.format(
        numel, summary['MRE_total']
    ))
    return summary



def run_ga(numel, processed_file, raw_test_file, hparam_dir=None):
    if hparam_dir is None:
        hparam_dir = _matching_training_directory(numel, processed_file)
    else:
        validate_fusion_training_data(hparam_dir, processed_file, numel, fusion_signature())
    evaluate_no_ga(numel, hparam_dir, processed_file, raw_test_file)
    result_dir = FUSION_OUTPUT_ROOT / 'ga' / fusion_name(numel)
    created = select_and_evaluate(hparam_dir, processed_file, raw_test_file, result_dir)
    print(f'[UIP–GPR] GA complete: {created}')
    return created


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate the UIP–GPR fusion workflow.')
    parser.add_argument('--stage', choices=('train', 'ga', 'train-ga'), default='train-ga')
    parser.add_argument('--n', type=int,
                        help='Virtual samples per real training sample. The default comes from the configuration.')
    parser.add_argument('--test-data', type=Path, default=PROJECT_ROOT / 'raw_test_data.xlsx',
                        help='Evaluation workbook for the GA stage.')
    args = parser.parse_args()
    numel = args.n if args.n is not None else load_section('fusion')['numel']
    if type(numel) is not int or numel < 1:
        parser.error('Every augmentation factor must be a positive integer.')
    processed_file = _processed_file()
    raw_test_file = args.test_data.resolve()
    if args.stage != 'train' and not raw_test_file.is_file():
        parser.error(f'Evaluation workbook not found: {raw_test_file}')
    hparam_dir = None
    if args.stage != 'ga':
        hparam_dir = train_fusion(numel, processed_file)
    if args.stage != 'train':
        run_ga(numel, processed_file, raw_test_file, hparam_dir=hparam_dir)


if __name__ == '__main__':
    main()
