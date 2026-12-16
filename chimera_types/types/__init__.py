"""Реестр типов обучения small/universal/large."""

import importlib.util
import os

from .small import make as make_small
from .universal import make as make_universal
from .large import make as make_large
from ..agents import DQNAgent, PPOAgent, TabularAgent

CUSTOM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "custom")


def _tabular(kind: str):
    """Внутренний помощник _tabular. Параметры: kind. Возвращает: результат."""
    def make(params: dict, env):
        """Функция make. Параметры: params, env. Возвращает: результат."""
        defaults = {"epsilon": 0.25, "alpha": 0.2, "gamma": 0.9}
        defaults.update({k: float(params[k]) for k in ("epsilon", "alpha", "gamma", "lam") if k in params})
        return TabularAgent(kind, defaults, env.n_actions, env.obs_to_index)
    return make


def _dqn(params: dict, env):
    """Внутренний помощник _dqn. Параметры: params, env. Возвращает: результат."""
    return DQNAgent(int(getattr(env, "n_states", 0)) or 1, env.n_actions, params,
                    env.obs_to_index if getattr(env, "discrete_obs", False) else None)


def _ppo(params: dict, env):
    """Внутренний помощник _ppo. Параметры: params, env. Возвращает: результат."""
    return PPOAgent(int(getattr(env, "n_states", 0)) or 1, env.n_actions, params,
                    env.obs_to_index if getattr(env, "discrete_obs", False) else None)


REGISTRY = {
    "small": make_small,
    "universal": make_universal,
    "large": make_large,
    "qlearn": _tabular("qlearn"),
    "sarsa": _tabular("sarsa"),
    "expected_sarsa": _tabular("expected_sarsa"),
    "double_q": _tabular("double_q"),
    "sarsa_lambda": _tabular("sarsa_lambda"),
    "dqn": _dqn,
    "ppo": _ppo,
}


CONTINUOUS_HIDDEN = {"small": [32, 32], "universal": [64, 64], "large": [128, 128]}


def make_learner(kind: str, params: dict, env, rules=None, rule_params=None, seed: int = 0):
    """Функция make_learner. Параметры: kind, params, env, rules, rule_params, seed. Возвращает: результат."""
    if getattr(env, "continuous", False):
        from ..continuous import make as make_continuous
        merged = dict(params or {})
        merged.setdefault("hidden", CONTINUOUS_HIDDEN.get(kind, [64, 64]))
        return make_continuous(merged, env)
    if kind not in REGISTRY:
        _load_custom(kind)
    if kind not in REGISTRY:
        raise ValueError("неизвестный тип обучения: %s" % kind)
    agent = REGISTRY[kind](params, env)
    if rules:
        from ..rules import RuleAgent
        return RuleAgent(agent, rules, seed=seed, params=rule_params)
    return agent


def _load_custom(kind: str):
    """Внутренний помощник _load_custom. Параметры: kind. Возвращает: результат."""
    path = os.path.join(CUSTOM_DIR, kind + ".py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("chimera_custom_" + kind, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, "build", None)
    if not callable(factory):
        raise ValueError("в %s нужна функция build(params, env)" % path)
    REGISTRY[kind] = factory
    return factory


def load_learner(kind: str, path: str, env, params=None, rules=None, rule_params=None):
    """Функция load_learner. Параметры: kind, path, env, params, rules, rule_params. Возвращает: результат."""
    agent = make_learner(kind, params or {}, env, rules, rule_params)
    base = getattr(agent, "base", agent)
    load = getattr(base, "load", None)
    if load is None:
        raise ValueError("у типа %s нет load()" % kind)
    load(path)
    return agent


def list_types() -> list[str]:
    """Функция list_types. Параметры: нет. Возвращает: list[str]."""
    names = sorted(REGISTRY)
    if os.path.isdir(CUSTOM_DIR):
        for fname in sorted(os.listdir(CUSTOM_DIR)):
            if fname.endswith(".py") and not fname.startswith("_"):
                name = fname[:-3]
                if name not in names:
                    names.append(name)
    return names


__all__ = ["make_learner", "load_learner", "REGISTRY", "list_types", "CUSTOM_DIR"]
