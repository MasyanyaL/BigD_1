"""Единая загрузка конфигурации (с подстановкой ${VAR:default})."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = "configs/configuration.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _expand_env(value):
    """Рекурсивно подставляет ${VAR} и ${VAR:default} из переменных окружения."""
    if isinstance(value, str):
        def _sub(match: re.Match) -> str:
            env_value = os.environ.get(match.group(1))
            if env_value:
                return env_value
            return match.group(2) if match.group(2) is not None else ""

        return _ENV_PATTERN.sub(_sub, value)

    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}

    if isinstance(value, list):
        return [_expand_env(item) for item in value]

    return value


def load_config(path: str = DEFAULT_CONFIG_PATH) -> dict:
    config_path = Path(path)

    if not config_path.is_file():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")

    with open(config_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Конфигурация {path} должна быть словарём")

    return _expand_env(data)


