"""Тип обучения small: табличный Sarsa(lambda)."""

import numpy as np


_DEFAULTS = {
    "epsilon": 0.3,
    "alpha": 0.4,
    "gamma": 0.97,
    "lam": 0.9,
    "eps_final": 0.01,
    "eps_frac": 0.75,
    "alpha_tau": 0.25,
    "alpha_min": 0.02,
    "mix": 1.0,
    "q_init": 0.0,
    "norm": 1.0,
    "inertia": 0.1,
    "replay": 0,
    "replay_alpha": 0.5,
    "buffer": 4000,
}


class SmallLearner:
    """Табличный агент: смесь Sarsa(lambda) и ожидания Sarsa(lambda).

    Следы заменяющие (replacing), адаптивный alpha на пару (s, a),
    расписание epsilon, нормализация наград по скользящему RMS.
    """

    def __init__(self, params: dict, env):
        """Внутренний помощник __init__. Параметры: params, env. Возвращает: результат."""
        p = dict(_DEFAULTS)
        p.update({k: float(v) for k, v in (params or {}).items() if k in _DEFAULTS})
        self.p = p
        self.n_actions = int(env.n_actions)
        self.index = env.obs_to_index
        self.Q: dict[int, np.ndarray] = {}
        self.N: dict[int, np.ndarray] = {}
        self.E: dict[int, np.ndarray] = {}
        self.rms = 1.0
        self.last_action = -1
        self.traj: list[tuple[int, int, float, int, bool]] = []

    def _row(self, obs) -> tuple[int, np.ndarray]:
        """Внутренний помощник _row. Параметры: obs. Возвращает: tuple[int, np.ndarray]."""
        idx = self.index(obs)
        row = self.Q.get(idx)
        if row is None:
            row = np.full(self.n_actions, self.p["q_init"], dtype=np.float64)
            self.Q[idx] = row
            self.N[idx] = np.zeros(self.n_actions, dtype=np.float64)
        return idx, row

    def _trace(self, idx: int) -> np.ndarray:
        """Внутренний помощник _trace. Параметры: idx. Возвращает: np.ndarray."""
        tr = self.E.get(idx)
        if tr is None:
            tr = np.zeros(self.n_actions, dtype=np.float64)
            self.E[idx] = tr
        return tr

    def _policy_value(self, row: np.ndarray, eps: float) -> float:
        """Внутренний помощник _policy_value. Параметры: row, eps. Возвращает: float."""
        return float((1.0 - eps) * row.max() + eps * row.mean())

    def _scale(self, reward: float) -> float:
        """Внутренний помощник _scale. Параметры: reward. Возвращает: float."""
        if self.p["norm"] <= 0:
            return reward
        self.rms = float(np.sqrt(0.98 * self.rms * self.rms + 0.02 * reward * reward))
        return reward / max(self.rms, 1e-6)

    def _act(self, row: np.ndarray, eps: float, rng, last: int = -1) -> int:
        """Внутренний помощник _act. Параметры: row, eps, rng, last. Возвращает: int."""
        if eps > 0 and rng.random() < eps:
            return int(rng.integers(0, self.n_actions))
        scores = row
        bonus = self.p["inertia"]
        if bonus > 0 and last >= 0:
            scale = float(np.abs(row).max())
            if scale > 0:
                scores = row + np.where(np.arange(self.n_actions) == last, bonus * scale, 0.0)
        best = scores.max()
        ties = np.flatnonzero(scores >= best - 1e-12)
        if ties.size == 1:
            return int(ties[0])
        return int(ties[int(rng.integers(0, ties.size))])

    def act(self, obs) -> int:
        """Функция act. Параметры: obs. Возвращает: int."""
        _, row = self._row(obs)
        action = self._act(row, 0.0, np.random.default_rng(0), self.last_action)
        self.last_action = action
        return action

    def _learn(self, s: int, a: int, scaled: float, s2: int, done: bool,
               a2: int, eps2: float) -> None:
        """Внутренний помощник _learn. Параметры: s, a, scaled, s2, done, a2, eps2. Возвращает: None."""
        p = self.p
        gamma = p["gamma"]
        q = self.Q[s]
        if done:
            delta = scaled - q[a]
        else:
            nxt = self.Q[s2]
            mix = min(max(p["mix"], 0.0), 1.0)
            after = mix * self._policy_value(nxt, eps2) + (1.0 - mix) * float(nxt[a2])
            delta = scaled + gamma * after - q[a]
        self._trace(s)[a] = 1.0
        decay = None if done else gamma * p["lam"]
        tau = p["alpha_tau"]
        a0 = p["alpha"]
        amin = p["alpha_min"]
        for key in list(self.E.keys()):
            tr = self.E[key]
            row = self.Q.get(key)
            if row is None:
                continue
            step = np.maximum(amin, a0 / (1.0 + tau * self.N[key]))
            row += step * delta * tr
            if decay is None:
                del self.E[key]
            else:
                tr *= decay
                if tr.max() < 1e-4:
                    del self.E[key]
        if done:
            self.E.clear()

    def _replay_step(self, rng) -> None:
        """Внутренний помощник _replay_step. Параметры: rng. Возвращает: None."""
        buf = self.traj
        if not buf:
            return
        s, a, r, s2, done = buf[int(rng.integers(0, len(buf)))]
        row = self.Q[s]
        if done:
            target = r
        else:
            target = r + self.p["gamma"] * float(self.Q[s2].max())
        row[a] += self.p["alpha"] * self.p["replay_alpha"] * (target - row[a])

    def fit(self, env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        p = self.p
        rng = np.random.default_rng(seed * 7 + 1)
        eps0 = p["epsilon"]
        eps1 = p["eps_final"]
        span = max(1.0, p["eps_frac"] * steps)
        used = 0
        episode = 0
        max_steps = int(getattr(env, "max_steps", 150))
        while used < steps:
            obs = env.reset((seed * 100_003 + episode) % (2**32))
            s, row = self._row(obs)
            eps = eps1 + (eps0 - eps1) * max(0.0, 1.0 - used / span)
            action = self._act(row, eps, rng, -1)
            self.E.clear()
            for _ in range(max_steps):
                result = env.step(action)
                used += 1
                end = result.done or result.truncated or used >= steps
                scaled = self._scale(float(result.reward))
                s2, row2 = self._row(result.obs)
                eps2 = eps1 + (eps0 - eps1) * max(0.0, 1.0 - used / span)
                next_action = 0 if end else self._act(row2, eps2, rng, action)
                self.N[s][action] += 1.0
                self._learn(s, action, scaled, s2, end, next_action, eps2)
                if p["replay"] > 0:
                    self.traj.append((s, action, scaled, s2, end))
                    if len(self.traj) > p["buffer"]:
                        self.traj.pop(0)
                    for _ in range(int(p["replay"])):
                        self._replay_step(rng)
                if end:
                    break
                s, action = s2, next_action
            episode += 1

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        np.savez(path, **{("q_%d" % k): v for k, v in self.Q.items()})

    def load(self, path: str) -> None:
        """Функция load. Параметры: path. Возвращает: None."""
        try:
            data = np.load(path, allow_pickle=False)
        except FileNotFoundError:
            data = np.load(path + ".npz", allow_pickle=False)
        self.Q = {}
        for key in data.files:
            if key.startswith("q_"):
                self.Q[int(key[2:])] = np.asarray(data[key], dtype=float)


def make(params: dict, env):
    """Функция make. Параметры: params, env. Возвращает: результат."""
    if not getattr(env, "discrete_obs", False):
        from . import universal
        return universal.make(params, env)
    return SmallLearner(params or {}, env)
