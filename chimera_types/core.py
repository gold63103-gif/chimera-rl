from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass
class StepResult:
    obs: Any
    reward: float
    done: bool = False
    truncated: bool = False


class Env(Protocol):
    n_actions: int
    n_states: int

    def reset(self, seed: int | None = None) -> Any: ...
    def step(self, action: int) -> StepResult: ...
    def obs_to_index(self, obs: Any) -> int: ...


class Agent(Protocol):
    def fit(self, env: Env, steps: int, seed: int) -> None: ...
    def act(self, obs: Any) -> int: ...
    def save(self, path: str) -> None: ...


def run_episode(agent: Agent, env: Env, seed: int, max_steps: int) -> float:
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
    scores = [run_episode(agent, env, sd, max_steps) for sd in seeds]
    arr = np.asarray(scores, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std
