"""Load explicit settings using the public configuration template."""
import configparser
import json
import os
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CONFIG = PROJECT_ROOT / 'config.example.ini'


def _ini_value(raw):
    if not raw:
        return ''
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _read_ini(stream):
    parser = configparser.ConfigParser(delimiters=('=',), interpolation=None)
    parser.optionxform = str
    parser.read_file(stream)
    if parser.defaults():
        raise ValueError('Use explicit settings in each section instead of DEFAULT.')

    sections = {name: {key: _ini_value(raw) for key, raw in parser.items(name)}
                for name in parser.sections()}
    if sections.get('fusion', {}).get('numel') == '':
        sections['fusion']['numel'] = None
    prefix = 'random_forest.committee.'
    members = [name for name in sections if name.startswith(prefix)]
    if members:
        ordered = [prefix + str(i) for i in range(1, 4)]
        if set(members) != set(ordered) or 'random_forest' not in sections:
            raise ValueError('Expected the random_forest section and committee members 1, 2 and 3.')
        sections['random_forest']['committee'] = [sections.pop(name) for name in ordered]
    return sections


@lru_cache(maxsize=4)
def _read_config(path):
    with path.open(encoding='utf-8-sig') as stream:
        if path.suffix.lower() == '.ini':
            return _read_ini(stream)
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
        raise ValueError(f'Missing configuration section {section!r} in {path}')
    def check_fields(template, supplied, prefix):
        for key in template:
            field = f'{prefix}.{key}'
            if key not in supplied:
                raise ValueError(f'Missing {field} in {path}. Set UIP_CONFIG to a completed configuration.')
            value = supplied[key]
            if key == 'committee' and section == 'random_forest':
                if not isinstance(value, list) or len(value) != len(template[key]):
                    raise ValueError(f'{field} requires three RF configurations.')
                for index, member in enumerate(value):
                    if not isinstance(member, dict):
                        raise ValueError(f'{field}[{index}] requires an RF configuration.')
                    check_fields(template[key][index], member, f'{field}[{index}]')
            elif value is None and (key == 'max_depth' or field == 'fusion.numel'):
                # None is a valid unbounded tree depth. The fusion CLI can supply numel.
                continue
            elif value is None or value == '' or (isinstance(value, list) and
                    (not value or any(item is None or item == '' for item in value))):
                raise ValueError(f'Unset {field} in {path}. Set UIP_CONFIG to a completed configuration.')

    check_fields(expected, values, section)
    return values
