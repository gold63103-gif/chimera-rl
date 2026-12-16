"""Игровые среды, включая ForageEnv и GymEnvAdapter."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import StepResult


@dataclass
class ForageEnv:
    """Класс ForageEnv."""
    size: int = 10
    max_steps: int = 150
    food_reward: float = 10.0
    step_reward: float = -0.05
    revisit_reward: float = -0.3

    def __post_init__(self):
        """Внутренний помощник __post_init__. Параметры: нет. Возвращает: результат."""
        self.name = "forage"
        self.n_actions = 4
        self.n_states = 9 * 16
        self.discrete_obs = True
        self.rng = np.random.default_rng(0)
        self.x = self.y = self.size // 2
        self.foods: list[tuple[int, int]] = []
        self.visited: set[tuple[int, int]] = set()
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[int, int, int]:
        """Функция reset. Параметры: seed. Возвращает: tuple[int, int, int]."""
        self.rng = np.random.default_rng(0 if seed is None else seed)
        self.x = self.y = self.size // 2
        self.foods = []
        self.visited = {(self.x, self.y)}
        self.steps = 0
        for _ in range(3):
            self._spawn()
        return self._observe()

    def _spawn(self) -> None:
        """Внутренний помощник _spawn. Параметры: нет. Возвращает: None."""
        for _ in range(60):
            x = int(self.rng.integers(0, self.size))
            y = int(self.rng.integers(0, self.size))
            if (x, y) == (self.x, self.y) or (x, y) in self.foods:
                continue
            self.foods.append((x, y))
            return

    def _observe(self) -> tuple[int, int, int]:
        """Внутренний помощник _observe. Параметры: нет. Возвращает: tuple[int, int, int]."""
        if self.foods:
            best = min(self.foods, key=lambda f: abs(f[0] - self.x) + abs(f[1] - self.y))
            dx = int(np.sign(best[0] - self.x))
            dy = int(np.sign(best[1] - self.y))
        else:
            dx = dy = 0
        wall = 0
        if self.x == 0:
            wall |= 1
        if self.x == self.size - 1:
            wall |= 2
        if self.y == 0:
            wall |= 4
        if self.y == self.size - 1:
            wall |= 8
        return int(dx), int(dy), int(wall)

    def obs_to_index(self, obs: Any) -> int:
        """Функция obs_to_index. Параметры: obs. Возвращает: int."""
        dx, dy, wall = obs
        return int(wall) * 9 + (int(dx) + 1) * 3 + (int(dy) + 1)

    def step(self, action: int) -> StepResult:
        """Функция step. Параметры: action. Возвращает: StepResult."""
        nx, ny = self.x, self.y
        if action == 0:
            ny -= 1
        elif action == 1:
            nx += 1
        elif action == 2:
            ny += 1
        else:
            nx -= 1
        if not (0 <= nx < self.size and 0 <= ny < self.size):
            nx, ny = self.x, self.y
        self.x, self.y = nx, ny
        self.steps += 1

        reward = self.step_reward
        revisit = (self.x, self.y) in self.visited
        if revisit:
            reward += self.revisit_reward
        else:
            self.visited.add((self.x, self.y))

        if (self.x, self.y) in self.foods:
            self.foods.remove((self.x, self.y))
            reward += self.food_reward
            self._spawn()

        return StepResult(self._observe(), reward, False, self.steps >= self.max_steps)


class GymEnvAdapter:
    """Класс GymEnvAdapter."""
    def __init__(self, env: Any, max_steps: int = 500, obs_bins: int = 3):
        """Внутренний помощник __init__. Параметры: env, max_steps, obs_bins. Возвращает: результат."""
        self.env = env
        self.max_steps = max_steps
        spec = getattr(env, "spec", None)
        spec_id = getattr(spec, "id", "") if spec is not None else ""
        self.name = spec_id.split("-")[0].lower() if spec_id else "gym"
        space_actions = env.action_space
        self.continuous = not hasattr(space_actions, 'n')
        if self.continuous:
            self.n_actions = int(np.prod(space_actions.shape))
            self.action_low = np.asarray(space_actions.low, dtype=float).ravel()
            self.action_high = np.asarray(space_actions.high, dtype=float).ravel()
            self.action_shape = tuple(space_actions.shape)
        else:
            self.n_actions = int(space_actions.n)
        self.discrete_obs = False
        space = env.observation_space
        shape = getattr(space, "shape", None)
        self.discrete_index = hasattr(space, "n") and not shape
        self.obs_bins = int(obs_bins)
        if self.discrete_index:
            self.n_states = int(space.n)
        else:
            dims = int(np.prod(shape)) if shape else 0
            self.obs_low = np.asarray(getattr(space, "low", np.zeros(dims)), dtype=float).ravel()
            self.obs_high = np.asarray(getattr(space, "high", np.ones(dims)), dtype=float).ravel()
            self.n_states = int(self.obs_bins ** dims) if dims else 0
            self.obs_dim = int(dims)
        self.steps = 0
        self.last_obs = None

    def reset(self, seed: int | None = None) -> Any:
        """Функция reset. Параметры: seed. Возвращает: Any."""
        out = self.env.reset(seed=seed)
        obs = out[0] if isinstance(out, tuple) else out
        self.steps = 0
        self.last_obs = np.asarray(obs, dtype=np.float32).ravel()
        return self.last_obs

    def step(self, action: int) -> StepResult:
        """Функция step. Параметры: action. Возвращает: StepResult."""
        out = self.env.step(action)
        if len(out) == 5:
            obs, reward, terminated, truncated, info = out
        else:
            obs, reward, done, info = out
            terminated, truncated = done, False
        self.steps += 1
        self.last_obs = np.asarray(obs, dtype=np.float32).ravel()
        return StepResult(self.last_obs, float(reward), bool(terminated),
                          bool(truncated) or self.steps >= self.max_steps,
                          dict(info or {}))

    def obs_to_index(self, obs: Any) -> int:
        """Функция obs_to_index. Параметры: obs. Возвращает: int."""
        if getattr(self, "discrete_index", False):
            return int(obs)
        arr = np.asarray(obs, dtype=np.float32).ravel()
        low = getattr(self, "obs_low", None)
        high = getattr(self, "obs_high", None)
        if low is None or high is None:
            return int(np.argmax(arr)) if arr.size > 1 else 0
        index = 0
        bins = int(getattr(self, "obs_bins", 3))
        for i, value in enumerate(arr):
            span = float(high[i] - low[i]) if i < len(high) else 0.0
            if not math.isfinite(span) or span <= 0:
                level = 0
            else:
                level = int(np.clip((float(value) - low[i]) / span, 0.0, 0.999999) * bins)
            index = index * bins + level
        return int(index)
