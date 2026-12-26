"""Select GPR runs from out-of-fold predictions and evaluate them."""
from pathlib import Path

from own_package.ga_combination import ga_opt, evaluate_final_test_mre
from own_package.settings import load_section


def select_and_evaluate(hparam_dir, train_processed_file, raw_test_file, results_dir):
    hparams = {**load_section('ga'), 'model_mode': 'gpr'}
    source_dirs = [str(hparam_dir)]
    created_dir = ga_opt(
        load_dir_store=source_dirs,
        hparams=hparams,
        results_dir=str(results_dir),
    )
    evaluate_final_test_mre(
        load_dir_store=source_dirs,
        ga_results_file=str(Path(created_dir) / 'ga_results.xlsx'),
        train_processed_file=str(train_processed_file),
        raw_test_file=str(raw_test_file),
        results_dir=created_dir,
    )
    return Path(created_dir).resolve()
