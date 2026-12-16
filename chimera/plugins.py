"""Плагины Chimera: реестр пользовательских сред и наград без правки ядра.

Пример:

    from chimera.plugins import register_env, register_reward
    register_env("toy", lambda max_steps=150, obs_bins=3: ForageEnv(max_steps=max_steps))
    register_reward("double", transform=lambda reward, result: float(reward) * 2.0)
"""

import importlib.util
import os

ENV_REGISTRY: dict[str, object] = {}
REWARD_REGISTRY: dict[str, dict] = {}


class PluginError(ValueError):
    """Ошибка регистрации или применения плагина."""


def register_env(name: str, factory, overwrite: bool = False):
    """Регистрирует фабрику среды.

    Фабрика вызывается с аргументами `max_steps` и `obs_bins`; допускаются также
    сигнатуры `factory(max_steps)` и `factory()`.
    """
    if not isinstance(name, str) or not name.strip():
        raise PluginError("имя среды должно быть непустой строкой")
    if not callable(factory):
        raise PluginError("фабрика среды %r должна быть вызываемой" % (name,))
    name = name.strip()
    if name in ENV_REGISTRY and not overwrite:
        raise PluginError("среда %r уже зарегистрирована" % name)
    ENV_REGISTRY[name] = factory
    return factory


def unregister_env(name: str) -> bool:
    """Функция unregister_env. Параметры: name. Возвращает: bool."""
    return ENV_REGISTRY.pop(name, None) is not None


def list_envs() -> list[str]:
    """Функция list_envs. Параметры: нет. Возвращает: list[str]."""
    return sorted(ENV_REGISTRY)


def has_env(name: str) -> bool:
    """Функция has_env. Параметры: name. Возвращает: bool."""
    return name in ENV_REGISTRY


def build_registered_env(name: str, max_steps: int = 150, obs_bins: int = 3):
    """Функция build_registered_env. Параметры: name, max_steps, obs_bins. Возвращает: результат."""
    factory = ENV_REGISTRY[name]
    try:
        return factory(max_steps=max_steps, obs_bins=obs_bins)
    except TypeError:
        try:
            return factory(max_steps)
        except TypeError:
            return factory()


def register_reward(name: str, weights=None, transform=None, description: str = "",
                    overwrite: bool = False):
    """Регистрирует плагин награды: веса для векторной награды и/или transform(reward, result)."""
    if not isinstance(name, str) or not name.strip():
        raise PluginError("имя плагина награды должно быть непустой строкой")
    if weights is not None:
        weights = tuple(float(w) for w in weights)
    if transform is not None and not callable(transform):
        raise PluginError("transform плагина награды %r должен быть вызываемым" % (name,))
    name = name.strip()
    if name in REWARD_REGISTRY and not overwrite:
        raise PluginError("плагин награды %r уже зарегистрирован" % name)
    REWARD_REGISTRY[name] = {"weights": weights, "transform": transform,
                             "description": description}
    return name


def unregister_reward(name: str) -> bool:
    """Функция unregister_reward. Параметры: name. Возвращает: bool."""
    return REWARD_REGISTRY.pop(name, None) is not None


def list_rewards() -> list[str]:
    """Функция list_rewards. Параметры: нет. Возвращает: list[str]."""
    return sorted(REWARD_REGISTRY)


class RewardPluginEnv:
    """Прозрачная обёртка среды: применяет плагин награды к каждому шагу."""

    def __init__(self, env, spec: dict, name: str = ""):
        """Внутренний помощник __init__. Параметры: env, spec, name. Возвращает: результат."""
        self.env = env
        self.spec = spec
        self.name = getattr(env, "name", name) or name
        self.n_actions = env.n_actions
        self.n_states = getattr(env, "n_states", 0)
        self.discrete_obs = getattr(env, "discrete_obs", False)
        self.continuous = getattr(env, "continuous", False)

    def reset(self, seed=None):
        """Функция reset. Параметры: seed. Возвращает: результат."""
        return self.env.reset(seed)

    def obs_to_index(self, obs):
        """Функция obs_to_index. Параметры: obs. Возвращает: результат."""
        return self.env.obs_to_index(obs)

    def step(self, action):
        """Функция step. Параметры: action. Возвращает: результат."""
        from chimera_types.core import StepResult
        import numpy as np

        result = self.env.step(action)
        reward = result.reward
        weights = self.spec.get("weights")
        if weights and isinstance(reward, (list, tuple, np.ndarray)):
            vector = np.asarray(reward, dtype=float).ravel()
            w = np.asarray(weights, dtype=float)
            size = min(vector.size, w.size)
            reward = float(np.dot(w[:size], vector[:size]))
        reward = float(reward)
        transform = self.spec.get("transform")
        if transform is not None:
            reward = float(transform(reward, result))
        return StepResult(result.obs, reward, result.done, result.truncated,
                          getattr(result, "info", None) or {})


def apply_reward_plugin(env, name: str):
    """Оборачивает среду зарегистрированным плагином награды."""
    key = str(name or "").strip()
    if not key:
        return env
    if key not in REWARD_REGISTRY:
        raise PluginError("неизвестный плагин награды: %s (доступны: %s)"
                          % (key, ", ".join(list_rewards()) or "нет"))
    return RewardPluginEnv(env, REWARD_REGISTRY[key], key)


def load_plugin_file(path: str):
    """Импортирует python-файл плагина; при импорте он регистрирует среды/награды."""
    if not os.path.isfile(path):
        raise PluginError("файл плагина не найден: %s" % path)
    module_name = "chimera_plugin_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PluginError("не удалось загрузить плагин: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
