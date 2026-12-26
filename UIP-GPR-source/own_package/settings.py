"""Load demonstration settings or a user-supplied configuration."""
import json
import os
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CONFIG = PROJECT_ROOT / 'config.example.json'


@lru_cache(maxsize=4)
def _read_config(path):
    with path.open(encoding='utf-8-sig') as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError(f'Configuration must be a JSON object: {path}')
    return config


def load_section(section):
    configured_path = os.environ.get('UIP_CONFIG')
    path = Path(configured_path).expanduser().resolve() if configured_path else EXAMPLE_CONFIG
    config = _read_config(path)
    expected = _read_config(EXAMPLE_CONFIG)[section]
    values = config.get(section)
    if not isinstance(values, dict):
        raise ValueError(f'Missing JSON object {section!r} in {path}')
    missing = set(expected) - set(values)
    if missing:
        raise ValueError(f'Missing {section} settings in {path}: {", ".join(sorted(missing))}')
    return values
