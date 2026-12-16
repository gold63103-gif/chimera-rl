"""Тесты v4: каждое из 3000 правил принимает эталон и ловит поломку (3000 тестов)."""

import pytest

from chimera.recipes_v4 import RECIPES_V4_BY_NAME
from chimera.validate_v4 import RULES_V4, check_rule_v4


def _bad_recipe(rule):
    recipe = RECIPES_V4_BY_NAME[rule.recipe_name]
    bad = recipe.as_dict()
    if rule.kind == "config":
        bad["env"] = ""
    elif rule.kind == "cli":
        bad["mode"] = "bad-mode"
    elif rule.kind == "doc":
        bad["description"] = ""
    else:
        raise AssertionError(rule.kind)
    return bad


@pytest.mark.parametrize("rule", RULES_V4, ids=lambda r: r.id)
def test_v4_rule_accepts_valid_and_rejects_invalid(rule):
    assert check_rule_v4(rule) == []
    assert check_rule_v4(rule, _bad_recipe(rule)) != []
