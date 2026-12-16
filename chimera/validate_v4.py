"""Строгая валидация v4: 3000 правил для 1000 рецептов (конфиг, CLI, документация)."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from .config_tools import ConfigValidationError, validate_config
from .recipes_v4 import (RECIPES_V4, RECIPES_V4_BY_NAME, apply_recipe_v4_to_args)


@dataclass(frozen=True)
class RuleV4:
    """Правило v4, привязанное к конкретному рецепту."""

    id: str
    recipe_name: str
    kind: str
    description: str


def _build_rules_v4() -> list[RuleV4]:
    rules: list[RuleV4] = []
    for r in RECIPES_V4:
        rules.append(RuleV4("v4.%s.config" % r.name, r.name, "config",
                            "Рецепт %s: конфигурационные поля проходят validate_config" % r.name))
        rules.append(RuleV4("v4.%s.cli" % r.name, r.name, "cli",
                            "Рецепт %s: корректно применяется к аргументам CLI" % r.name))
        rules.append(RuleV4("v4.%s.doc" % r.name, r.name, "doc",
                            "Рецепт %s: имя, описание и теги согласованы" % r.name))
    return rules


RULES_V4: list[RuleV4] = _build_rules_v4()
RULES_V4_BY_ID = {r.id: r for r in RULES_V4}

_CONFIG_KEYS = ("env", "population", "generations", "budget_steps", "eval_episodes",
                "max_steps", "obs_bins", "workers", "seed", "types")


def _check_config(recipe: "Any", recipe_dict: dict) -> list[str]:
    errors: list[str] = []
    subset: dict[str, Any] = {}
    for key in _CONFIG_KEYS:
        if key not in recipe_dict:
            errors.append("нет поля %s" % key)
        else:
            subset[key] = recipe_dict[key]
    if errors:
        return errors
    try:
        normalized = validate_config(subset)
    except ConfigValidationError as exc:
        return list(exc.errors)
    for key in ("env", "population", "generations", "budget_steps", "eval_episodes",
                "max_steps", "obs_bins", "workers", "seed"):
        if normalized.get(key) != getattr(recipe, key):
            errors.append("поле %s не совпадает с рецептом" % key)
    if tuple(normalized.get("types", ())) != tuple(recipe.types):
        errors.append("types не совпадает с рецептом")
    return errors


def _check_cli(recipe: "Any", recipe_dict: dict) -> list[str]:
    errors: list[str] = []
    if recipe_dict.get("name") != recipe.name:
        errors.append("имя рецепта не совпадает")
    if recipe_dict.get("mode") not in ("evolution", "asha", "hyperband", "pbt"):
        errors.append("недопустимый режим %r" % (recipe_dict.get("mode"),))
    for key in ("env", "budget_steps", "seed", "population", "generations",
                "eval_episodes", "max_steps", "obs_bins", "workers"):
        if key not in recipe_dict:
            errors.append("нет поля %s" % key)
    if errors:
        return errors
    args = SimpleNamespace()
    applied = apply_recipe_v4_to_args(args, recipe.name)
    if args.env != recipe.env or applied.name != recipe.name:
        errors.append("среда/имя рецепта не совпадают после применения")
    if args.seed != recipe.seed or args.budget != recipe.budget_steps:
        errors.append("seed/budget не совпадают после применения")
    if args.asha != (recipe.mode == "asha") or args.hyperband != (recipe.mode == "hyperband") \
            or args.pbt != (recipe.mode == "pbt"):
        errors.append("флаги режима не совпадают")
    return errors


def _check_doc(recipe: "Any", recipe_dict: dict) -> list[str]:
    errors: list[str] = []
    expected_name = "v4-%s-%s-%s" % (recipe.env_key, recipe.mode, recipe.variant)
    if recipe_dict.get("name") != expected_name:
        errors.append("имя не соответствует формату %s" % expected_name)
    desc = recipe_dict.get("description")
    if not isinstance(desc, str) or not desc.strip():
        errors.append("пустое описание")
    else:
        for part in (recipe.env_key, recipe.mode, recipe.scale):
            if part not in desc:
                errors.append("описание не содержит %s" % part)
    expected_tags = ("v4", recipe.env_key, recipe.mode, recipe.scale, "s%d" % recipe.seed_idx)
    if tuple(recipe_dict.get("tags", ())) != expected_tags:
        errors.append("теги не совпадают")
    return errors


def check_rule_v4(rule: RuleV4, recipe_dict: dict | None = None) -> list[str]:
    """Проверяет одно правило v4 на рецепте (по умолчанию на эталонном)."""
    recipe = RECIPES_V4_BY_NAME[rule.recipe_name]
    data = recipe.as_dict() if recipe_dict is None else recipe_dict
    if not isinstance(data, dict):
        return ["данные рецепта должны быть объектом"]
    if rule.kind == "config":
        return _check_config(recipe, data)
    if rule.kind == "cli":
        return _check_cli(recipe, data)
    if rule.kind == "doc":
        return _check_doc(recipe, data)
    return ["неизвестный вид правила %r" % rule.kind]


def rule_ids_v4() -> list[str]:
    """Возвращает 3000 идентификаторов правил v4."""
    return [r.id for r in RULES_V4]


def summary_v4() -> dict:
    """Сводка по правилам v4."""
    return {"total": len(RULES_V4),
            "config": sum(1 for r in RULES_V4 if r.kind == "config"),
            "cli": sum(1 for r in RULES_V4 if r.kind == "cli"),
            "doc": sum(1 for r in RULES_V4 if r.kind == "doc")}


assert len(RULES_V4) == 3000, "ожидалось 3000 правил v4, получено %d" % len(RULES_V4)

__all__ = ["RuleV4", "RULES_V4", "RULES_V4_BY_ID", "check_rule_v4", "rule_ids_v4",
           "summary_v4"]
