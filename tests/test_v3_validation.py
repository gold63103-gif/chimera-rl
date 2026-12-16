"""Тесты v3: каждое из 300 формальных правил валидации Chimera."""

import copy

import pytest

from chimera.config_tools import config_to_dict
from chimera.recipes import RECIPES_BY_NAME
from chimera.search import Config
from chimera.validate import RULES, _get_path, _validate_scope

_VALID_CONFIG = config_to_dict(Config())

_ARTIFACT = {
    "best": {"type": "small", "params": {"epsilon": 0.2}},
    "best_score": 12.5,
    "log": [{"gen": 1, "best": 12.5}],
    "population": [{"type": "small", "params": {"epsilon": 0.2}}],
    "config": {"env": "forage"},
    "time": 1.5,
}

_GENOMES = {
    "genome:small": {"type": "small", "params": {"epsilon": 0.2, "alpha": 0.1, "gamma": 0.9, "lam": 0.7}},
    "genome:universal": {"type": "universal", "params": {"epsilon": 0.1, "alpha": 0.2, "gamma": 0.9,
                                                         "lr": 0.001, "hidden": [64, 64], "n_step": 3}},
    "genome:large": {"type": "large", "params": {"lr": 0.0003, "gamma": 0.99, "clip": 0.2,
                                                 "epochs": 4, "minibatch": 64, "entropy": 0.01,
                                                 "hidden": [64, 64]}},
}


def _valid_data(rule):
    if rule.scope == "config":
        return copy.deepcopy(_VALID_CONFIG)
    if rule.scope == "artifact":
        return copy.deepcopy(_ARTIFACT)
    if rule.scope in _GENOMES:
        return copy.deepcopy(_GENOMES[rule.scope])
    if rule.scope == "recipes":
        return RECIPES_BY_NAME[rule.param].to_config_dict()
    raise AssertionError(rule.scope)


def _invalid_value(rule):
    kind, param = rule.kind, rule.param
    if kind in ("str_type", "nonempty_str"):
        return 12345
    if kind == "str_maxlen":
        return "x" * (int(param) + 1)
    if kind == "str_equals":
        return "__wrong__"
    if kind == "bool_type":
        return "yes"
    if kind == "dict_type":
        return []
    if kind == "list_type":
        return "not-a-list"
    if kind == "sequence_type":
        return "not-a-sequence"
    if kind == "sequence_of_str":
        return [123]
    if kind == "nonempty_list":
        return []
    if kind == "positive_int_list":
        return [0]
    if kind == "int_type":
        return "not-int"
    if kind == "int_min":
        return int(param) - 1
    if kind == "int_max":
        return int(param) + 1
    if kind == "number_type":
        return "not-number"
    if kind == "finite":
        return float("nan")
    if kind == "optional_number":
        return "not-number"
    if kind == "number_ge":
        return float(param) - 1.0
    if kind == "number_le":
        return float(param) + 1.0
    if kind == "number_gt":
        return float(param)
    if kind == "choice":
        return "__wrong__"
    if kind == "reward_weights_type":
        return 123
    if kind == "reward_weights_finite":
        return [float("nan")]
    if kind == "bounds_dict":
        return {"x": [2, 1]}
    if kind == "sigma_dict":
        return {"x": "bad"}
    if kind == "log_entries":
        return [123]
    if kind == "genome_entries":
        return [{"type": "small"}]
    if kind == "params_not_empty":
        return {}
    raise AssertionError("нет невалидного примера для %s" % kind)


def _make_invalid(rule, valid):
    if rule.kind == "recipe_valid":
        return {}
    if rule.kind == "required":
        parent_path, key = rule.path[:-1], rule.path[-1]
        parent = _get_path(valid, parent_path)
        parent.pop(key, None)
        return valid
    bad = copy.deepcopy(valid)
    cur = bad
    for key in rule.path[:-1]:
        cur = cur[key]
    cur[rule.path[-1]] = _invalid_value(rule)
    return bad


def _rule_ids(data, scope):
    return {v.rule_id for v in _validate_scope(data, scope)}


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.id)
def test_rule_accepts_valid_data_and_rejects_invalid(rule):
    valid = _valid_data(rule)
    assert rule.id not in _rule_ids(valid, rule.scope), "валидный пример отклонён"
    invalid = _make_invalid(rule, copy.deepcopy(valid))
    assert rule.id in _rule_ids(invalid, rule.scope), "невалидный пример не пойман"


def test_rules_have_unique_ids_and_total_300():
    ids = [r.id for r in RULES]
    assert len(ids) == 300
    assert len(set(ids)) == 300


def test_scope_distribution():
    counts = {}
    for rule in RULES:
        counts[rule.scope] = counts.get(rule.scope, 0) + 1
    assert counts["config"] == 89
    assert counts["artifact"] == 11
    assert counts["recipes"] == 100
    assert counts["genome:small"] + counts["genome:universal"] + counts["genome:large"] == 100
