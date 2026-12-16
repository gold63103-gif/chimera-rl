"""Правила-эвристики поверх любого типа обучения.

Правило — это маленькая политика, которая смотрит на наблюдение и действие
базового агента. У правил есть область применимости: `None` — работает в любой
среде (универсальные примитивы), `"forage"` — только там, где наблюдение имеет
форму (dx, dy, wall).
"""

import numpy as np

from .core import Agent

UNIVERSAL = ("hold", "no_repeat", "osc_break", "jitter", "sticky")

SCOPED = {
    "follow_food": "forage",
    "avoid_wall": "forage",
}

RULES = UNIVERSAL + tuple(SCOPED)

PARAMS = {
    "jitter": {"p": 0.05},
    "sticky": {"p": 0.20},
    "osc_break": {"k": 8, "eps": 0.05},
}


def rule_scope(name: str):
    """Функция rule_scope. Параметры: name. Возвращает: результат."""
    return SCOPED.get(name)


def applicable(name: str, env_name) -> bool:
    """Функция applicable. Параметры: name, env_name. Возвращает: bool."""
    scope = rule_scope(name)
    if scope is None:
        return True
    return env_name is not None and str(env_name).startswith(scope)


class RuleAgent(Agent):
    """Класс RuleAgent. Наследует: Agent."""
    def __init__(self, base: Agent, rules, seed: int = 0, params=None):
        """Внутренний помощник __init__. Параметры: base, rules, seed, params. Возвращает: результат."""
        self.base = base
        self.rules = tuple(sorted(set(rules or ())))
        self.rng = np.random.default_rng(seed)
        self.p = {name: dict(values) for name, values in PARAMS.items()}
        for name, values in (params or {}).items():
            if name in self.p and isinstance(values, dict):
                for key, value in values.items():
                    if key in self.p[name]:
                        self.p[name][key] = float(value)
        self.env_name = None
        self.n_actions = 4
        self.last_action = None
        self.last_reward = 0.0
        self.zero_streak = 0
        self._pending = None

    def fit(self, env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        self.base.fit(env, steps, seed)
        self.env_name = getattr(env, "name", None) or type(env).__name__.lower()
        space = getattr(env, "action_space", None)
        n = getattr(space, "n", None)
        if not isinstance(n, int) or n <= 0:
            n = getattr(env, "n_actions", None)
        if isinstance(n, int) and n > 0:
            self.n_actions = n

    def _active(self):
        """Внутренний помощник _active. Параметры: нет. Возвращает: результат."""
        return [r for r in self.rules if applicable(r, self.env_name)]

    def _random_other(self, action):
        """Внутренний помощник _random_other. Параметры: action. Возвращает: результат."""
        if self.n_actions <= 1:
            return action
        choices = [a for a in range(self.n_actions) if a != action]
        return int(choices[int(self.rng.integers(0, len(choices)))])

    def _blocked(self, action: int, wall: int) -> bool:
        """Внутренний помощник _blocked. Параметры: action, wall. Возвращает: bool."""
        if action == 0 and (wall & 4):
            return True
        if action == 1 and (wall & 2):
            return True
        if action == 2 and (wall & 8):
            return True
        if action == 3 and (wall & 1):
            return True
        return False

    def act(self, obs):
        """Функция act. Параметры: obs. Возвращает: результат."""
        action = int(self.base.act(obs))
        rules = self._active()
        if not rules:
            self._pending = action
            return action

        if "hold" in rules and self.last_action is not None and self.last_reward > 0:
            action = self.last_action

        if "osc_break" in rules and self.zero_streak >= self.p["osc_break"]["k"]:
            action = self._random_other(action)
            self.zero_streak = 0
        if "no_repeat" in rules and self.last_action == action:
            action = self._random_other(action)
        if "sticky" in rules and self.last_action is not None and self.rng.random() < self.p["sticky"]["p"]:
            action = self.last_action
        if "jitter" in rules and self.rng.random() < self.p["jitter"]["p"]:
            action = int(self.rng.integers(0, self.n_actions))

        forage_obs = (isinstance(obs, (tuple, list)) and len(obs) == 3)
        if forage_obs:
            dx, dy, wall = int(obs[0]), int(obs[1]), int(obs[2])
            if "follow_food" in rules and (dx or dy):
                if dx > 0 and not self._blocked(1, wall):
                    action = 1
                elif dx < 0 and not self._blocked(3, wall):
                    action = 3
                elif dy > 0 and not self._blocked(2, wall):
                    action = 2
                elif dy < 0 and not self._blocked(0, wall):
                    action = 0
            if "avoid_wall" in rules and self._blocked(action, wall):
                free = [a for a in range(4) if not self._blocked(a, wall)]
                if free:
                    action = int(free[int(self.rng.integers(0, len(free)))])

        self._pending = action
        return action

    def observe(self, reward: float) -> None:
        """Функция observe. Параметры: reward. Возвращает: None."""
        self.last_action = self._pending
        self.last_reward = float(reward)
        limit = self.p["osc_break"]["eps"]
        self.zero_streak = self.zero_streak + 1 if abs(float(reward)) <= limit else 0

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        self.base.save(path)
