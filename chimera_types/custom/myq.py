"""Пример пользовательского типа обучения myq."""

import numpy as np


class MyQ:
    """Класс MyQ."""
    def __init__(self, params, env):
        """Внутренний помощник __init__. Параметры: params, env. Возвращает: результат."""
        self.p = {"epsilon": 0.1, "alpha": 0.2, "gamma": 0.9}
        self.p.update({k: float(params[k]) for k in ("epsilon", "alpha", "gamma") if k in params})
        self.n_actions = int(env.n_actions)
        self.obs_to_index = env.obs_to_index
        self.table = {}
        self.rng = np.random.default_rng(0)

    def _row(self, index):
        """Внутренний помощник _row. Параметры: index. Возвращает: результат."""
        key = int(index)
        if key not in self.table:
            self.table[key] = np.zeros(self.n_actions)
        return self.table[key]

    def fit(self, env, steps, seed):
        """Функция fit. Параметры: env, steps, seed. Возвращает: результат."""
        self.rng = np.random.default_rng(seed)
        obs = env.reset(seed)
        for _ in range(int(steps)):
            if self.rng.random() < self.p["epsilon"]:
                action = int(self.rng.integers(0, self.n_actions))
            else:
                action = int(np.argmax(self._row(self.obs_to_index(obs))))
            result = env.step(action)
            reward = float(result.reward)
            nxt = result.obs
            row = self._row(self.obs_to_index(obs))
            target = reward
            if not (result.done or result.truncated):
                target += self.p["gamma"] * float(np.max(self._row(self.obs_to_index(nxt))))
            row[action] += self.p["alpha"] * (target - row[action])
            obs = nxt
            if result.done or result.truncated:
                obs = env.reset(int(self.rng.integers(0, 2 ** 31 - 1)))

    def act(self, obs):
        """Функция act. Параметры: obs. Возвращает: результат."""
        if self.rng.random() < self.p["epsilon"]:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self._row(self.obs_to_index(obs))))

    def save(self, path):
        """Функция save. Параметры: path. Возвращает: результат."""
        np.savez(path, rows=np.array(sorted(self.table)), q=np.array([self.table[k] for k in sorted(self.table)]))


def build(params, env):
    """Функция build. Параметры: params, env. Возвращает: результат."""
    return MyQ(params, env)
