import os

from own_package.active_learning import acquisition_opt
from own_package.settings import load_section
from own_package.round_manager import (
    get_project_root,
    find_latest_processed_excel,
    find_latest_active_learning_round,
    validate_model_data_binding,
)

bounds = [
    [0, 5],
    [0, 10],
    [0, 3],
    [0, 5],
    [0, 6],
]

def run_active_learning(write_dir: str = None, loader_file: str = None):
    project_root = get_project_root(__file__)
    if loader_file is None:
        loader_file = find_latest_processed_excel(project_root)
        if loader_file is None:
            raise FileNotFoundError('No processed excel found. Run run_preprocessing.py first.')

    if write_dir is None:
        latest_round, latest_dir = find_latest_active_learning_round(project_root / 'results' / 'active_learning')
        if latest_dir is None:
            raise FileNotFoundError('No active learning round models found. Run run_cross_validation.py first.')
        write_dir = latest_dir

    settings = load_section('active_learning')

    print(f'Using processed excel: {loader_file}')
    print(f'Using round results dir: {write_dir}')
    validate_model_data_binding(os.path.join(write_dir, 'models'), loader_file)

    acquisition_opt(
        bounds=bounds,
        write_dir=write_dir,
        loader_file=loader_file,
        opt_mode='random_search',
        opt_params={'random_search_size': settings['candidate_pool_size']},
        batch_size=settings['batch_size'],
        random_state=settings['seed'],
        normalise_labels=False,
        norm_mask=None,
        ignore_distance=False,
    )

if __name__ == '__main__':
    run_active_learning()
