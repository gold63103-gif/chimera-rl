"""Валидация JSON-конфигурации Chimera и шаблоны конфига.

Понятные ошибки вместо молчаливого игнорирования опечаток: неизвестное поле,
неверный тип или выходящее за разумные границы значение приводят к
`ConfigValidationError` со списком всех проблем сразу.
"""

import json
import math
from dataclasses import fields
from typing import Any

from .errors import ConfigError
from .search import Config, parse_constraints


class ConfigValidationError(ConfigError, ValueError):
    """Ошибка валидации конфигурации: хранит список сообщений."""

    def __init__(self, errors: list[str]):
        """Внутренний помощник __init__. Параметры: errors. Возвращает: результат."""
        self.errors = list(errors)
        ConfigError.__init__(self, "; ".join(self.errors) if self.errors
                             else "некорректная конфигурация",
                             hint="проверьте поля JSON-конфига (шаблон: --config-template)")


def _jsonable(value: Any) -> Any:
    """Внутренний помощник _jsonable. Параметры: value. Возвращает: Any."""
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def config_to_dict(cfg: Config) -> dict:
    """Config -> JSON-совместимый словарь."""
    return {f.name: _jsonable(getattr(cfg, f.name)) for f in fields(Config)}


def config_template() -> dict:
    """Шаблон конфига со значениями по умолчанию."""
    cfg = Config()
    data = config_to_dict(cfg)
    data["_comment"] = ("Шаблон конфигурации Chimera: поля совпадают с полями Config; "
                        "ключи, начинающиеся с _, игнорируются")
    return data


def validate_config(data: Any) -> dict:
    """Проверяет словарь конфигурации и возвращает нормализованную копию.

    Ключи с префиксом `_` считаются комментариями и отбрасываются.
    """
    if not isinstance(data, dict):
        raise ConfigValidationError(["конфигурация должна быть JSON-объектом, получено %s"
                                     % type(data).__name__])
    errors: list[str] = []
    known = {f.name: f for f in fields(Config)}
    normalized: dict = {}
    for key, value in data.items():
        if isinstance(key, str) and key.startswith("_"):
            continue
        if key not in known:
            hint = ""
            aliases = {"budget": "budget_steps", "episodes": "eval_episodes",
                       "out": "out_path", "ca_file": "worker_ca",
                       "insecure_tls": "worker_insecure"}
            if key in aliases:
                hint = " (возможно, имелось в виду %r)" % aliases[key]
            errors.append("неизвестное поле %r%s" % (key, hint))
            continue
        field_type = str(known[key].type)
        try:
            normalized[key] = _check_field(key, value, field_type, errors)
        except Exception as exc:
            errors.append("поле %r: %s" % (key, exc))
    if errors:
        raise ConfigValidationError(errors)
    return normalized


def _is_number(value: Any) -> bool:
    """Внутренний помощник _is_number. Параметры: value. Возвращает: bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_field(key: str, value: Any, field_type: str, errors: list[str]) -> Any:
    """Внутренний помощник _check_field. Параметры: key, value, field_type, errors. Возвращает: Any."""
    if key in ("env", "checkpoint_dir", "out_path", "cache_path", "ray_address",
               "worker_token", "worker_ca", "reward_plugin"):
        if not isinstance(value, str):
            errors.append("поле %r: ожидается строка, получено %s" % (key, type(value).__name__))
            return value
        if key == "env" and not value.strip():
            errors.append("поле 'env': среда не может быть пустой")
        return value

    if key in ("population", "generations", "budget_steps", "eval_episodes",
               "max_steps", "obs_bins", "min_population", "min_types", "workers",
               "seed", "eta", "min_budget_steps", "total_budget_steps",
               "asha_rungs", "asha_start_factor"):
        if not isinstance(value, int) or isinstance(value, bool):
            errors.append("поле %r: ожидается целое число, получено %r" % (key, value))
            return value
        minimums = {"population": 1, "generations": 1, "budget_steps": 1,
                    "eval_episodes": 1, "max_steps": 1, "obs_bins": 1,
                    "min_population": 1, "min_types": 1, "workers": 1,
                    "eta": 2, "asha_rungs": 1}
        min_value = minimums.get(key)
        if min_value is not None and value < min_value:
            errors.append("поле %r: должно быть >= %d, получено %d" % (key, min_value, value))
        if key in ("min_budget_steps", "total_budget_steps", "asha_start_factor") and value < 0:
            errors.append("поле %r: должно быть >= 0, получено %d" % (key, value))
        return value

    if key in ("keep_ratio", "lagrange_lr"):
        if not _is_number(value) or not math.isfinite(float(value)):
            errors.append("поле %r: ожидается конечное число, получено %r" % (key, value))
            return value
        value = float(value)
        if key == "keep_ratio" and not (0.0 < value <= 1.0):
            errors.append("поле 'keep_ratio': должно быть в (0, 1], получено %r" % value)
        if key == "lagrange_lr" and value < 0:
            errors.append("поле 'lagrange_lr': должно быть >= 0, получено %r" % value)
        return value

    if key == "min_mean":
        if value is None:
            return None
        if not _is_number(value) or not math.isfinite(float(value)):
            errors.append("поле 'min_mean': ожидается число или null, получено %r" % (value,))
            return value
        return float(value)

    if key in ("asha_adaptive_eval", "auto_env_spec", "worker_insecure", "hard_constraints"):
        if not isinstance(value, bool):
            errors.append("поле %r: ожидается true/false, получено %r" % (key, value))
        return value

    if key in ("envs", "types", "worker_hosts", "constraints"):
        if isinstance(value, str):
            values = [part.strip() for part in value.split(",") if part.strip()]
        elif isinstance(value, (list, tuple)):
            values = list(value)
        else:
            errors.append("поле %r: ожидается список строк, получено %r" % (key, value))
            return value
        if key == "types" and not values:
            errors.append("поле 'types': список типов не может быть пустым")
        if any(not isinstance(item, str) for item in values):
            errors.append("поле %r: все элементы должны быть строками" % key)
            return value
        if key == "constraints":
            for item in values:
                try:
                    parse_constraints([item])
                except ValueError as exc:
                    errors.append("поле 'constraints': %s" % exc)
        return tuple(values)

    if key == "reward_weights":
        if isinstance(value, str):
            raw = [part.strip() for part in value.split(",") if part.strip()]
            try:
                values = [float(part) for part in raw]
            except ValueError:
                errors.append("поле 'reward_weights': ожидаются числа через запятую, получено %r"
                              % value)
                return tuple()
            return tuple(values)
        if not isinstance(value, (list, tuple)):
            errors.append("поле 'reward_weights': ожидается список чисел, получено %r" % (value,))
            return value
        out = []
        for item in value:
            if not _is_number(item) or not math.isfinite(float(item)):
                errors.append("поле 'reward_weights': элемент %r не число" % (item,))
                return tuple()
            out.append(float(item))
        return tuple(out)

    if key == "dqn_hidden":
        if not isinstance(value, (list, tuple)) or not value or \
                any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in value):
            errors.append("поле 'dqn_hidden': ожидается список положительных целых, получено %r"
                          % (value,))
            return value
        return tuple(int(v) for v in value)

    if key in ("bounds", "sigma"):
        if not isinstance(value, dict):
            errors.append("поле %r: ожидается объект, получено %s"
                          % (key, type(value).__name__))
            return value
        out = {}
        for name, item in value.items():
            if key == "bounds":
                if not isinstance(item, (list, tuple)) or len(item) != 2 or \
                        any(not _is_number(v) for v in item):
                    errors.append("поле 'bounds.%s': ожидается пара [lo, hi], получено %r"
                                  % (name, item))
                    continue
                lo, hi = float(item[0]), float(item[1])
                if lo > hi:
                    errors.append("поле 'bounds.%s': нижняя граница %s больше верхней %s"
                                  % (name, lo, hi))
                    continue
                out[str(name)] = (lo, hi)
            else:
                if not _is_number(item) or not math.isfinite(float(item)):
                    errors.append("поле 'sigma.%s': ожидается число, получено %r" % (name, item))
                    continue
                out[str(name)] = float(item)
        return out

    return value


def load_config_file(path: str) -> dict:
    """Читает и валидирует JSON-конфиг, превращая любые ошибки в ConfigValidationError."""
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except FileNotFoundError:
        raise ConfigValidationError(["файл конфигурации не найден: %s" % path])
    except json.JSONDecodeError as exc:
        raise ConfigValidationError([
            "некорректный JSON в %s: строка %d, столбец %d: %s"
            % (path, exc.lineno, exc.colno, exc.msg)])
    except OSError as exc:
        raise ConfigValidationError(["не удалось прочитать %s: %s" % (path, exc)])
    return validate_config(raw)


def dump_config(path: str, data: dict) -> None:
    """Записывает конфиг в JSON (или печатает в stdout при path == '-'/'stdout')."""
    text = json.dumps(_jsonable(data), ensure_ascii=False, indent=2)
    if path in ("-", "stdout", ""):
        print(text)
        return
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
