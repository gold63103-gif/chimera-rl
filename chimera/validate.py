"""Строгая валидация артефактов и рецептов Chimera v3 (300 правил).

Модуль содержит таблицу из 300 именованных правил (`RULES`) для трёх областей:
- `config` + `artifact` — 100 правил для JSON-конфигурации и чекпоинтов;
- `genome:<type>` — 100 правил для геномов типов small/universal/large;
- `recipes` — 100 правил валидности встроенных рецептов (`chimera.recipes`).

Каждое правило имеет стабильный идентификатор и может быть проверено отдельно.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .config_tools import ConfigValidationError, validate_config
from .recipes import RECIPES, RECIPES_BY_NAME

MISSING = object()


@dataclass(frozen=True)
class Rule:
    """Одно проверяемое правило валидации."""

    id: str
    scope: str
    path: tuple[Any, ...]
    kind: str
    param: Any = None
    description: str = ""


@dataclass(frozen=True)
class Violation:
    """Нарушение правила валидации."""

    rule_id: str
    path: str
    message: str


def _r(rule_id: str, scope: str, path: tuple[Any, ...], kind: str,
       param: Any = None, description: str = "") -> Rule:
    """Внутренний конструктор правила с осмысленным описанием по умолчанию."""
    desc = description or ("%s: проверка %s %s" % (rule_id, kind, param if param is not None else "")).strip()
    return Rule(rule_id, scope, tuple(path), kind, param, desc)


def _get_path(data: Any, path: tuple[Any, ...]) -> Any:
    """Возвращает значение по пути или MISSING, если путь отсутствует."""
    cur = data
    for key in path:
        if isinstance(key, int):
            if not isinstance(cur, (list, tuple)) or key < 0 or key >= len(cur):
                return MISSING
            cur = cur[key]
        else:
            if not isinstance(cur, dict) or key not in cur:
                return MISSING
            cur = cur[key]
    return cur


def _is_number(value: Any) -> bool:
    """Число (int/float), но не bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    """Целое число, но не bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _build_config_and_artifact_rules() -> list[Rule]:
    rules: list[Rule] = []
    int_fields = [
        ("population", 1, 10000), ("generations", 1, 100000),
        ("budget_steps", 1, 10 ** 9), ("eval_episodes", 1, 10000),
        ("max_steps", 1, 10 ** 7), ("obs_bins", 1, 1000),
        ("min_population", 1, 10000), ("min_types", 1, 100),
        ("workers", 1, 256), ("seed", 0, 2 ** 32 - 1),
        ("eta", 2, 100), ("min_budget_steps", 0, 10 ** 9),
        ("total_budget_steps", 0, 10 ** 12), ("asha_rungs", 1, 100),
        ("asha_start_factor", 0, 10 ** 9),
    ]
    for name, lo, hi in int_fields:
        rules.append(_r("config.%s.int" % name, "config", (name,), "int_type"))
        rules.append(_r("config.%s.min" % name, "config", (name,), "int_min", lo))
        rules.append(_r("config.%s.max" % name, "config", (name,), "int_max", hi))

    str_fields = ["env", "checkpoint_dir", "out_path", "cache_path",
                  "reward_plugin", "ray_address", "worker_token", "worker_ca"]
    for name in str_fields:
        rules.append(_r("config.%s.str" % name, "config", (name,), "str_type"))
        rules.append(_r("config.%s.maxlen" % name, "config", (name,), "str_maxlen", 4096))

    for name in ["asha_adaptive_eval", "auto_env_spec", "worker_insecure", "hard_constraints"]:
        rules.append(_r("config.%s.bool" % name, "config", (name,), "bool_type"))

    rules += [
        _r("config.keep_ratio.number", "config", ("keep_ratio",), "number_type"),
        _r("config.keep_ratio.finite", "config", ("keep_ratio",), "finite"),
        _r("config.keep_ratio.gt0", "config", ("keep_ratio",), "number_gt", 0.0),
        _r("config.keep_ratio.le1", "config", ("keep_ratio",), "number_le", 1.0),
        _r("config.lagrange_lr.number", "config", ("lagrange_lr",), "number_type"),
        _r("config.lagrange_lr.finite", "config", ("lagrange_lr",), "finite"),
        _r("config.lagrange_lr.ge0", "config", ("lagrange_lr",), "number_ge", 0.0),
        _r("config.min_mean.optional_number", "config", ("min_mean",), "optional_number"),
    ]

    for name in ["envs", "types", "worker_hosts", "constraints"]:
        rules.append(_r("config.%s.sequence" % name, "config", (name,), "sequence_type"))
        rules.append(_r("config.%s.items_str" % name, "config", (name,), "sequence_of_str"))
    rules += [
        _r("config.reward_weights.type", "config", ("reward_weights",), "reward_weights_type"),
        _r("config.reward_weights.finite", "config", ("reward_weights",), "reward_weights_finite"),
        _r("config.dqn_hidden.sequence", "config", ("dqn_hidden",), "sequence_type"),
        _r("config.dqn_hidden.positive_ints", "config", ("dqn_hidden",), "positive_int_list"),
        _r("config.bounds.dict", "config", ("bounds",), "dict_type"),
        _r("config.bounds.valid_pairs", "config", ("bounds",), "bounds_dict"),
        _r("config.sigma.dict", "config", ("sigma",), "dict_type"),
        _r("config.sigma.finite_numbers", "config", ("sigma",), "sigma_dict"),
    ]

    artifact_rules = [
        _r("artifact.best.dict", "artifact", ("best",), "dict_type"),
        _r("artifact.best.type.nonempty", "artifact", ("best", "type"), "nonempty_str"),
        _r("artifact.best.params.dict", "artifact", ("best", "params"), "dict_type"),
        _r("artifact.best_score.number", "artifact", ("best_score",), "number_type"),
        _r("artifact.best_score.finite", "artifact", ("best_score",), "finite"),
        _r("artifact.log.list", "artifact", ("log",), "list_type"),
        _r("artifact.log.entries", "artifact", ("log",), "log_entries"),
        _r("artifact.population.list", "artifact", ("population",), "list_type"),
        _r("artifact.population.entries", "artifact", ("population",), "genome_entries"),
        _r("artifact.config.dict", "artifact", ("config",), "dict_type"),
        _r("artifact.time.optional_number", "artifact", ("time",), "optional_number"),
    ]
    rules.extend(artifact_rules)
    return rules


def _build_genome_rules() -> list[Rule]:
    rules: list[Rule] = []
    numeric_params = {
        "small": {"epsilon": (0.0, 1.0), "alpha": (0.0, 1.0),
                  "gamma": (0.0, 1.0), "lam": (0.0, 1.0)},
        "universal": {"epsilon": (0.0, 1.0), "alpha": (0.0, 1.0),
                      "gamma": (0.0, 1.0), "lr": (1e-7, 0.1), "n_step": (1, 20)},
        "large": {"lr": (1e-7, 0.1), "gamma": (0.0, 1.0), "clip": (0.0, 10.0),
                  "epochs": (1, 100), "minibatch": (1, 4096), "entropy": (0.0, 1.0)},
    }
    for kind in ("small", "universal", "large"):
        scope = "genome:" + kind
        rules.append(_r("genome.%s.type_str" % kind, scope, ("type",), "str_type"))
        rules.append(_r("genome.%s.type_equals" % kind, scope, ("type",), "str_equals", kind))
        rules.append(_r("genome.%s.params_dict" % kind, scope, ("params",), "dict_type"))
        rules.append(_r("genome.%s.params_present" % kind, scope, ("params",), "required"))
        for name, (lo, hi) in numeric_params[kind].items():
            path = ("params", name)
            rules.append(_r("genome.%s.%s.required" % (kind, name), scope, path, "required"))
            rules.append(_r("genome.%s.%s.number" % (kind, name), scope, path, "number_type"))
            rules.append(_r("genome.%s.%s.finite" % (kind, name), scope, path, "finite"))
            rules.append(_r("genome.%s.%s.min" % (kind, name), scope, path, "number_ge", lo))
            rules.append(_r("genome.%s.%s.max" % (kind, name), scope, path, "number_le", hi))
        rules.append(_r("genome.%s.type_known" % kind, scope, ("type",), "choice",
                        ("small", "universal", "large")))
        if kind in ("universal", "large"):
            path = ("params", "hidden")
            rules.append(_r("genome.%s.hidden.required" % kind, scope, path, "required"))
            rules.append(_r("genome.%s.hidden.list" % kind, scope, path, "list_type"))
            rules.append(_r("genome.%s.hidden.nonempty" % kind, scope, path, "nonempty_list"))
            rules.append(_r("genome.%s.hidden.positive_ints" % kind, scope, path, "positive_int_list"))
            rules.append(_r("genome.%s.params_nonempty" % kind, scope, ("params",), "params_not_empty"))
    # exact count is enforced below
    return rules


def _build_recipe_rules() -> list[Rule]:
    rules: list[Rule] = []
    for recipe in RECIPES:
        rules.append(_r("recipe.%s.valid" % recipe.name, "recipes", (), "recipe_valid",
                        recipe.name, "Рецепт %s проходит все проверки" % recipe.name))
    return rules


RULES: list[Rule] = _build_config_and_artifact_rules() + _build_genome_rules() + _build_recipe_rules()
RULES_BY_ID: dict[str, Rule] = {r.id: r for r in RULES}


def _check_value(rule: Rule, value: Any, data: Any) -> list[str]:
    """Проверяет одно значение по правилу и возвращает список сообщений об ошибках."""
    kind = rule.kind
    if kind == "recipe_valid":
        if not isinstance(data, dict) or not data:
            return ["рецепт пуст или не является объектом"]
        return recipe_errors(rule.param, data)
    if kind == "required":
        return [] if value is not MISSING else ["поле обязательно"]
    if value is MISSING:
        return ["поле отсутствует"]
    if kind == "str_type":
        return [] if isinstance(value, str) else ["ожидается строка"]
    if kind == "nonempty_str":
        return [] if isinstance(value, str) and value.strip() else ["ожидается непустая строка"]
    if kind == "str_maxlen":
        return [] if isinstance(value, str) and len(value) <= rule.param else ["строка длиннее %d" % rule.param]
    if kind == "str_equals":
        return [] if value == rule.param else ["ожидается %r" % rule.param]
    if kind == "bool_type":
        return [] if isinstance(value, bool) else ["ожидается bool"]
    if kind == "dict_type":
        return [] if isinstance(value, dict) else ["ожидается объект"]
    if kind in ("list_type",):
        return [] if isinstance(value, list) else ["ожидается список"]
    if kind in ("sequence_type",):
        return [] if isinstance(value, (list, tuple)) else ["ожидается список или кортеж"]
    if kind == "sequence_of_str":
        if not isinstance(value, (list, tuple)):
            return ["ожидается последовательность строк"]
        return [] if all(isinstance(item, str) for item in value) else ["элементы должны быть строками"]
    if kind == "nonempty_list":
        return [] if isinstance(value, (list, tuple)) and len(value) > 0 else ["список не может быть пустым"]
    if kind == "positive_int_list":
        if not isinstance(value, (list, tuple)) or not value:
            return ["ожидается непустой список положительных целых"]
        return [] if all(_is_int(v) and v > 0 for v in value) else ["элементы должны быть положительными целыми"]
    if kind == "int_type":
        return [] if _is_int(value) else ["ожидается целое число"]
    if kind == "int_min":
        return [] if _is_int(value) and value >= rule.param else ["должно быть >= %s" % rule.param]
    if kind == "int_max":
        return [] if _is_int(value) and value <= rule.param else ["должно быть <= %s" % rule.param]
    if kind == "number_type":
        return [] if _is_number(value) else ["ожидается число"]
    if kind == "finite":
        return [] if _is_number(value) and math.isfinite(float(value)) else ["ожидается конечное число"]
    if kind == "optional_number":
        return [] if value is None or (_is_number(value) and math.isfinite(float(value))) else ["ожидается число или null"]
    if kind == "number_ge":
        return [] if _is_number(value) and float(value) >= float(rule.param) else ["должно быть >= %s" % rule.param]
    if kind == "number_le":
        return [] if _is_number(value) and float(value) <= float(rule.param) else ["должно быть <= %s" % rule.param]
    if kind == "number_gt":
        return [] if _is_number(value) and float(value) > float(rule.param) else ["должно быть > %s" % rule.param]
    if kind == "choice":
        return [] if value in rule.param else ["ожидается одно из %s" % (rule.param,)]
    if kind == "reward_weights_type":
        if isinstance(value, str) or isinstance(value, (list, tuple)):
            return []
        return ["ожидается список чисел или строка"]
    if kind == "reward_weights_finite":
        if isinstance(value, str):
            try:
                vals = [float(x.strip()) for x in value.split(",") if x.strip()]
            except ValueError:
                return ["нечисловое значение"]
            return [] if all(math.isfinite(v) for v in vals) else ["нечисловое значение"]
        if not isinstance(value, (list, tuple)):
            return ["ожидается список чисел"]
        return [] if all(_is_number(v) and math.isfinite(float(v)) for v in value) else ["элементы должны быть конечными числами"]
    if kind == "bounds_dict":
        if not isinstance(value, dict):
            return ["ожидается объект"]
        for k, item in value.items():
            if not isinstance(item, (list, tuple)) or len(item) != 2 or \
                    not all(_is_number(x) and math.isfinite(float(x)) for x in item) or \
                    float(item[0]) > float(item[1]):
                return ["некорректная пара границ %r" % k]
        return []
    if kind == "sigma_dict":
        if not isinstance(value, dict):
            return ["ожидается объект"]
        return [] if all(_is_number(v) and math.isfinite(float(v)) for v in value.values()) else ["значения должны быть конечными числами"]
    if kind == "log_entries":
        if not isinstance(value, list):
            return ["ожидается список"]
        return [] if all(isinstance(item, dict) for item in value) else ["элементы лога должны быть объектами"]
    if kind == "genome_entries":
        if not isinstance(value, list):
            return ["ожидается список"]
        ok = all(isinstance(item, dict) and isinstance(item.get("type"), str) and
                 isinstance(item.get("params"), dict) for item in value)
        return [] if ok else ["элементы популяции должны быть геномами {type, params}"]
    if kind == "params_not_empty":
        return [] if isinstance(value, dict) and len(value) > 0 else ["params не может быть пустым"]
    if kind == "recipe_valid":
        return recipe_errors(rule.param, data)
    return ["неизвестный тип правила %r" % kind]


def _validate_scope(data: Any, scope: str) -> list[Violation]:
    """Применяет все правила указанной области к данным."""
    out: list[Violation] = []
    for rule in RULES:
        if rule.scope != scope:
            continue
        value = _get_path(data, rule.path)
        for msg in _check_value(rule, value, data):
            out.append(Violation(rule.id, ".".join(str(p) for p in rule.path), msg))
    return out


def validate_config_document(data: dict) -> list[Violation]:
    """Проверяет JSON-документ конфигурации по 89 полевым правилам."""
    return _validate_scope(data, "config")


def validate_checkpoint_document(data: dict) -> list[Violation]:
    """Проверяет документ чекпоинта по 11 правилам артефакта."""
    return _validate_scope(data, "artifact")


def validate_genome_document(genome: dict) -> list[Violation]:
    """Проверяет геном по правилам его типа (small/universal/large)."""
    if not isinstance(genome, dict):
        return [Violation("genome.root.dict", "", "геном должен быть объектом")]
    kind = genome.get("type")
    if kind not in ("small", "universal", "large"):
        return [Violation("genome.type.unknown", "type", "неизвестный тип генома %r" % (kind,))]
    return _validate_scope(genome, "genome:" + kind)


def recipe_errors(name: str, recipe: dict | None = None) -> list[str]:
    """Проверяет рецепт: структуру, имя и конфигурационные поля Config."""
    errors: list[str] = []
    known = RECIPES_BY_NAME.get(name)
    if recipe is None:
        recipe = known.to_config_dict() if known else {}
    if not isinstance(recipe, dict):
        return ["рецепт должен быть объектом"]
    if known is None:
        return ["неизвестный рецепт %r" % name]
    if recipe.get("name") not in (None, name):
        errors.append("имя рецепта не совпадает с ключом")
    for key in ("env", "population", "generations", "budget_steps", "eval_episodes",
                "max_steps", "obs_bins", "workers", "seed", "types"):
        if key not in recipe:
            errors.append("нет поля %s" % key)
    try:
        validate_config({k: v for k, v in recipe.items() if k in {
            "env", "envs", "population", "generations", "budget_steps", "eval_episodes",
            "max_steps", "obs_bins", "types", "workers", "seed", "checkpoint_dir",
        }})
    except ConfigValidationError as exc:
        errors.extend(exc.errors)
    return errors


def validate_recipe(name: str, recipe: dict | None = None) -> list[Violation]:
    """Возвращает нарушения для одного рецепта."""
    rule_id = "recipe.%s.valid" % name
    return [Violation(rule_id, "", msg) for msg in recipe_errors(name, recipe)]


def validate_all_recipes() -> list[Violation]:
    """Проверяет все 100 встроенных рецептов."""
    out: list[Violation] = []
    for recipe in RECIPES:
        out.extend(validate_recipe(recipe.name, recipe.to_config_dict()))
    return out


def rule_ids() -> list[str]:
    """Возвращает все 300 идентификаторов правил."""
    return [r.id for r in RULES]


def summary() -> dict:
    """Сводка по правилам для документации и тестов."""
    by_scope: dict[str, int] = {}
    for rule in RULES:
        by_scope[rule.scope] = by_scope.get(rule.scope, 0) + 1
    return {"total": len(RULES), "by_scope": by_scope}


assert len(RULES) == 300, "ожидалось ровно 300 правил, получено %d" % len(RULES)

__all__ = ["Rule", "Violation", "RULES", "RULES_BY_ID", "validate_config_document",
           "validate_checkpoint_document", "validate_genome_document", "validate_recipe",
           "validate_all_recipes", "recipe_errors", "rule_ids", "summary"]
