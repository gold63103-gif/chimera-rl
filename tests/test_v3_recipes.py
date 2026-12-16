"""Тесты v3: 100 встроенных рецептов Chimera (по одному тесту на рецепт + API)."""

import types

import pytest

from chimera.config_tools import validate_config
from chimera.recipes import (RECIPES, apply_recipe_to_args, format_recipe_table,
                             get_recipe, list_recipes)
from chimera.search import Config
from chimera.validate import validate_all_recipes, validate_recipe


def test_100_recipes_present():
    assert len(RECIPES) == 100
    assert len(list_recipes()) == 100


def test_recipe_names_are_unique():
    names = [r.name for r in RECIPES]
    assert len(set(names)) == 100


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r.name)
def test_recipe_is_valid_and_builds_config(recipe):
    assert validate_recipe(recipe.name, recipe.to_config_dict()) == []
    normalized = validate_config(recipe.to_config_dict())
    cfg = Config(**normalized)
    assert cfg.env == recipe.env
    assert cfg.population == recipe.population
    assert cfg.generations == recipe.generations
    assert cfg.budget_steps == recipe.budget_steps
    assert cfg.eval_episodes == recipe.eval_episodes
    assert cfg.seed == recipe.seed
    assert tuple(cfg.types) == tuple(recipe.types)


def test_all_recipes_validate():
    assert validate_all_recipes() == []


def test_every_recipe_has_required_fields():
    for recipe in RECIPES:
        assert recipe.name and recipe.env and recipe.mode and recipe.scale
        assert recipe.description and recipe.tags
        assert recipe.population > 0 and recipe.generations > 0


def test_get_recipe_unknown_raises_keyerror():
    with pytest.raises(KeyError) as exc:
        get_recipe("no-such-recipe")
    assert "неизвестный рецепт" in str(exc.value)


def test_format_recipe_table_contains_all_names():
    table = format_recipe_table()
    for recipe in RECIPES:
        assert recipe.name in table


def test_apply_recipe_to_args():
    args = types.SimpleNamespace()
    r = apply_recipe_to_args(args, "cartpole-hyperband-medium")
    assert r.name == "cartpole-hyperband-medium"
    assert args.hyperband is True
    assert args.asha is False and args.pbt is False
    assert args.env == "cartpole"
    assert args.budget == r.budget_steps
    assert args.seed == r.seed
    assert tuple(args.types) == tuple(r.types)


@pytest.mark.parametrize("mode", ["evolution", "asha", "hyperband", "pbt"])
def test_recipe_mode_flag_mapping(mode):
    args = types.SimpleNamespace()
    r = apply_recipe_to_args(args, "forage-%s-small" % mode)
    assert args.asha is (r.mode == "asha")
    assert args.hyperband is (r.mode == "hyperband")
    assert args.pbt is (r.mode == "pbt")


def test_recipe_to_config_dict_only_has_config_fields():
    allowed = {"env", "envs", "population", "generations", "budget_steps",
               "eval_episodes", "max_steps", "obs_bins", "types", "workers", "seed",
               "checkpoint_dir", "eta", "min_budget_steps", "total_budget_steps",
               "asha_rungs", "asha_start_factor", "asha_adaptive_eval", "auto_env_spec",
               "out_path", "cache_path", "reward_weights", "reward_plugin", "min_mean",
               "constraints", "lagrange_lr", "ray_address", "worker_hosts",
               "worker_token", "worker_ca", "worker_insecure", "hard_constraints",
               "bounds", "sigma", "dqn_hidden"}
    for recipe in RECIPES:
        assert set(recipe.to_config_dict()).issubset(allowed)
