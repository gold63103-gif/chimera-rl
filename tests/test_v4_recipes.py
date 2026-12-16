"""Тесты v4: 3 проверки на каждый из 1000 рецептов (всего 3000 тестов)."""

from types import SimpleNamespace

import pytest

from chimera.config_tools import validate_config
from chimera.recipes_v4 import RECIPES_V4, apply_recipe_v4_to_args
from chimera.search import Config


@pytest.mark.parametrize("recipe", RECIPES_V4, ids=lambda r: r.name)
def test_v4_recipe_config_valid(recipe):
    normalized = validate_config(recipe.to_config_dict())
    cfg = Config(**normalized)
    assert cfg.env == recipe.env
    assert cfg.population == recipe.population
    assert cfg.generations == recipe.generations
    assert cfg.budget_steps == recipe.budget_steps
    assert cfg.eval_episodes == recipe.eval_episodes
    assert cfg.max_steps == recipe.max_steps
    assert cfg.obs_bins == recipe.obs_bins
    assert cfg.workers == recipe.workers
    assert cfg.seed == recipe.seed
    assert tuple(cfg.types) == tuple(recipe.types)


@pytest.mark.parametrize("recipe", RECIPES_V4, ids=lambda r: r.name)
def test_v4_recipe_cli_mapping(recipe):
    args = SimpleNamespace()
    applied = apply_recipe_v4_to_args(args, recipe.name)
    assert applied.name == recipe.name
    assert args.env == recipe.env
    assert args.population == recipe.population
    assert args.generations == recipe.generations
    assert args.budget == recipe.budget_steps
    assert args.episodes == recipe.eval_episodes
    assert args.max_steps == recipe.max_steps
    assert args.obs_bins == recipe.obs_bins
    assert args.workers == recipe.workers
    assert args.seed == recipe.seed
    assert tuple(args.types) == tuple(recipe.types)
    assert args.asha is (recipe.mode == "asha")
    assert args.hyperband is (recipe.mode == "hyperband")
    assert args.pbt is (recipe.mode == "pbt")


@pytest.mark.parametrize("recipe", RECIPES_V4, ids=lambda r: r.name)
def test_v4_recipe_metadata(recipe):
    assert recipe.name == "v4-%s-%s-%s" % (recipe.env_key, recipe.mode,
                                           recipe.variant)
    assert recipe.description
    assert recipe.tags == ("v4", recipe.env_key, recipe.mode, recipe.scale,
                           "s%d" % recipe.seed_idx)
    assert recipe.types == ("small", "universal", "large")
