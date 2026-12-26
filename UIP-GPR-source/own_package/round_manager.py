
import os
import re
import json
import hashlib
from pathlib import Path
from typing import Optional, Tuple


MODEL_DATA_MANIFEST = 'model_data_manifest.json'

def get_project_root(current_file: str) -> Path:
    return Path(current_file).resolve().parent

def _extract_trailing_int(name: str, prefix: str) -> int:
    if name == prefix:
        return 0
    patterns = [
        rf'^{re.escape(prefix)}\s*-\s*(\d+)$',
        rf'^{re.escape(prefix)}-(\d+)$',
        rf'^{re.escape(prefix)}_(\d+)$',
    ]
    for pat in patterns:
        m = re.match(pat, name)
        if m:
            return int(m.group(1))
    return -1

def find_latest_processed_excel(project_root: Path, base_prefix: str = 'excel') -> Optional[str]:
    candidates = []
    for child in project_root.iterdir():
        if child.is_dir():
            idx = _extract_trailing_int(child.name, base_prefix)
            if idx >= 0:
                processed = child / 'Data_loader_Processed.xlsx'
                if processed.exists():
                    candidates.append((idx, processed))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return str(candidates[-1][1])

def find_next_excel_dir(project_root: Path, base_prefix: str = 'excel') -> str:
    max_idx = -1
    for child in project_root.iterdir():
        if child.is_dir():
            idx = _extract_trailing_int(child.name, base_prefix)
            if idx > max_idx:
                max_idx = idx
    if max_idx <= 0:
        return str(project_root / f'{base_prefix} - 2')
    return str(project_root / f'{base_prefix} - {max_idx + 1}')

def find_latest_active_learning_round(results_base: Path) -> Tuple[Optional[int], Optional[str]]:
    if not results_base.exists():
        return None, None
    candidates = []
    for child in results_base.iterdir():
        if child.is_dir():
            m = re.match(r'^Round(\d+)$', child.name)
            if m:
                idx = int(m.group(1))
                candidates.append((idx, str(child)))
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1]

def find_next_active_learning_round_dir(results_base: Path) -> Tuple[int, str]:
    latest_idx, _ = find_latest_active_learning_round(results_base)
    next_idx = 1 if latest_idx is None else latest_idx + 1
    return next_idx, str(results_base / f'Round{next_idx}')


def _file_sha256(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_model_data_manifest(model_dir: str, data_file: str, fl) -> str:
    """Bind a model committee to the exact processed workbook used for training."""
    model_dir_path = Path(model_dir).resolve()
    data_path = Path(data_file).resolve()
    model_files = sorted(path.name for path in model_dir_path.glob('*.pkl'))
    if not model_files:
        raise RuntimeError(f'Cannot write model manifest without saved models in {model_dir_path}')

    manifest = {
        'schema_version': 1,
        'data_file': str(data_path),
        'data_sha256': _file_sha256(str(data_path)),
        'n_samples': int(fl.count),
        'feature_names': [str(value) for value in fl.features_c_names],
        'label_names': [str(value) for value in fl.labels_names],
        'model_files': model_files,
    }
    manifest_path = model_dir_path / MODEL_DATA_MANIFEST
    temporary_path = manifest_path.with_suffix('.json.tmp')
    temporary_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    temporary_path.replace(manifest_path)
    return str(manifest_path)


def validate_model_data_binding(model_dir: str, data_file: str) -> dict:
    """Fail closed when models are used with an unrecorded or different workbook."""
    model_dir_path = Path(model_dir).resolve()
    data_path = Path(data_file).resolve()
    manifest_path = model_dir_path / MODEL_DATA_MANIFEST
    if not manifest_path.is_file():
        raise RuntimeError(
            f'Model/data manifest is missing: {manifest_path}. '
            'Retrain this round with run_cross_validation.py before using the models.'
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f'Cannot read model/data manifest {manifest_path}: {exc}') from exc

    expected_hash = manifest.get('data_sha256')
    actual_hash = _file_sha256(str(data_path))
    if not expected_hash or expected_hash != actual_hash:
        raise RuntimeError(
            'The selected model committee was trained with a different processed workbook. '
            f'Manifest data={manifest.get("data_file")}, requested data={data_path}. '
            'Run run_cross_validation.py for the requested workbook first.'
        )

    recorded_models = sorted(manifest.get('model_files', []))
    actual_models = sorted(path.name for path in model_dir_path.glob('*.pkl'))
    if recorded_models != actual_models:
        raise RuntimeError(
            f'Model files no longer match {manifest_path}: '
            f'recorded={recorded_models}, actual={actual_models}'
        )
    return manifest
