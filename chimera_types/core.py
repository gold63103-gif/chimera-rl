"""Базовые интерфейсы Env/Agent, StepResult и оценка агента."""

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class StepResult:
    """Класс StepResult."""
    obs: Any
    reward: float
    done: bool = False
    truncated: bool = False
    info: dict = field(default_factory=dict)


class Env(Protocol):
    """Класс Env. Наследует: Protocol."""
    n_actions: int
    n_states: int

    def reset(self, seed: int | None = None) -> Any: ...
    def step(self, action: int) -> StepResult: ...
    def obs_to_index(self, obs: Any) -> int: ...


class Agent(Protocol):
    """Класс Agent. Наследует: Protocol."""
    def fit(self, env: Env, steps: int, seed: int) -> None: ...
    def act(self, obs: Any) -> int: ...
    def save(self, path: str) -> None: ...


def run_episode(agent: Agent, env: Env, seed: int, max_steps: int) -> float:
    """Функция run_episode. Параметры: agent, env, seed, max_steps. Возвращает: float."""
    obs = env.reset(seed)
    total = 0.0
    for _ in range(max_steps):
        action = agent.act(obs)
        result = env.step(action)
        total += float(result.reward)
        observe = getattr(agent, "observe", None)
        if observe is not None:
            observe(float(result.reward))
        obs = result.obs
        if result.done or result.truncated:
            break
    return total


def evaluate(agent: Agent, env: Env, seeds: list[int], max_steps: int) -> tuple[float, float]:
    """Функция evaluate. Параметры: agent, env, seeds, max_steps. Возвращает: tuple[float, float]."""
    scores = [run_episode(agent, env, sd, max_steps) for sd in seeds]
    arr = np.asarray(scores, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std


def run_episode_cost(agent: Agent, env: Env, seed: int, max_steps: int) -> tuple[float, float]:
    """Функция run_episode_cost. Параметры: agent, env, seed, max_steps. Возвращает: tuple[float, float]."""
    obs = env.reset(seed)
    total = 0.0
    cost = 0.0
    for _ in range(max_steps):
        action = agent.act(obs)
        result = env.step(action)
        total += float(result.reward)
        info = getattr(result, "info", None) or {}
        cost += float(info.get("cost", 0.0) or 0.0)
        observe = getattr(agent, "observe", None)
        if observe is not None:
            observe(float(result.reward))
        obs = result.obs
        if result.done or result.truncated:
            break
    return total, cost


def evaluate_costs(agent: Agent, env: Env, seeds: list[int],
                   max_steps: int) -> tuple[float, float, float]:
    """Функция evaluate_costs. Параметры: agent, env, seeds, max_steps. Возвращает: tuple[float, float, float]."""
    pairs = [run_episode_cost(agent, env, sd, max_steps) for sd in seeds]
    rewards = np.asarray([p[0] for p in pairs], dtype=float)
    costs = np.asarray([p[1] for p in pairs], dtype=float)
    std = float(rewards.std(ddof=1)) if len(rewards) > 1 else 0.0
    return float(rewards.mean()), std, float(costs.mean())
