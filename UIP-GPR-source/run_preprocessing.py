from own_package.preprocessing import preprocess_new_data
from own_package.others import create_results_directory
from own_package.round_manager import get_project_root
from pathlib import Path

def run_preprocess(raw_excel: str = 'raw_data_perovskite.xlsx'):
    project_root = get_project_root(__file__)
    write_dir = create_results_directory(str(project_root / 'excel'))
    preprocess_new_data(
        read_excel_file=str(project_root / raw_excel),
        write_dir=write_dir
    )
    print(f'Processed excel saved under: {write_dir}')

if __name__ == '__main__':
    run_preprocess()
