"""Тип обучения universal: гибрид табличного и DQN."""

import numpy as np

from ..agents import DQNPlus


class UniversalAgent:
    """Класс UniversalAgent."""
    def __init__(self, env, params: dict):
        """Внутренний помощник __init__. Параметры: env, params. Возвращает: результат."""
        p = dict(params or {})
        self.env = env
        self.n_actions = int(env.n_actions)
        self.discrete = bool(getattr(env, "discrete_obs", False))
        self.n_states = int(getattr(env, "n_states", 0)) or 1
        self.obs_to_index = getattr(env, "obs_to_index", None)

        self.gamma = float(p.get("gamma", 0.9))
        self.alpha0 = float(p.get("alpha", 0.2))
        self.alpha_min = float(p.get("alpha_min", 0.05))
        self.eps_floor = float(p.get("epsilon", 0.1))
        self.eps_start = float(p.get("eps_start", 0.5))
        self.nstep = int(p.get("n_step", 2))
        self.opt_init = float(p.get("opt_init", 2.0))
        self.confidence = float(p.get("confidence", 2.0))
        self.table_share = float(p.get("table_share", 0.85))

        self.Q = {}
        self.N = {}
        self.net = DQNPlus(
            self.n_states,
            self.n_actions,
            p,
            self.obs_to_index if self.discrete else None,
        )

    def _row(self, idx):
        """Внутренний помощник _row. Параметры: idx. Возвращает: результат."""
        row = self.Q.get(idx)
        if row is None:
            row = np.full(self.n_actions, self.opt_init, dtype=np.float64)
            self.Q[idx] = row
        return row

    def _counts(self, idx):
        """Внутренний помощник _counts. Параметры: idx. Возвращает: результат."""
        counts = self.N.get(idx)
        if counts is None:
            counts = np.zeros(self.n_actions, dtype=np.float64)
            self.N[idx] = counts
        return counts

    def _net_q(self, obs):
        """Внутренний помощник _net_q. Параметры: obs. Возвращает: результат."""
        torch = getattr(self.net, "torch", None)
        net = getattr(self.net, "net", None)
        if torch is None or net is None:
            return None
        try:
            with torch.no_grad():
                tensor = torch.as_tensor(self.net._encode(obs)).unsqueeze(0)
                return np.asarray(net(tensor).squeeze(0).cpu().numpy(), dtype=np.float64)
        except Exception:
            return None

    def _blend(self, idx, obs):
        """Внутренний помощник _blend. Параметры: idx, obs. Возвращает: результат."""
        row = self.Q.get(idx)
        seen = float(self.N[idx].sum()) if idx in self.N else 0.0
        if row is None or seen <= 0.0:
            q_net = self._net_q(obs)
            if q_net is None:
                return self._row(idx) if row is None else row
            return q_net
        weight = min(1.0, seen / max(1.0, self.confidence))
        if weight >= 1.0:
            return row
        q_net = self._net_q(obs)
        if q_net is None:
            return row
        return weight * row + (1.0 - weight) * q_net

    def act(self, obs):
        """Функция act. Параметры: obs. Возвращает: результат."""
        if not self.discrete:
            return int(self.net.act(obs))
        idx = int(self.obs_to_index(obs))
        return int(np.argmax(self._blend(idx, obs)))

    def _explore(self, idx, rng, eps):
        """Внутренний помощник _explore. Параметры: idx, rng, eps. Возвращает: результат."""
        if rng.random() < eps:
            return int(rng.integers(0, self.n_actions))
        counts = self.N.get(idx)
        if counts is None:
            return int(rng.integers(0, self.n_actions))
        untried = np.flatnonzero(counts == 0)
        if untried.size:
            return int(untried[int(rng.integers(0, untried.size))])
        return int(np.argmax(self.Q[idx]))

    def _fit_table(self, env, steps, seed):
        """Внутренний помощник _fit_table. Параметры: env, steps, seed. Возвращает: результат."""
        rng = np.random.default_rng(seed * 7 + 1)
        max_steps = int(getattr(env, "max_steps", 150))
        decay = max(1, int(steps * 0.6))
        nstep = max(1, min(self.nstep, 2))
        used = 0
        episode = 0
        while used < steps:
            obs = env.reset((seed * 100_003 + episode) % (2 ** 32))
            idx = int(self.obs_to_index(obs))
            buf = []
            action = self._explore(idx, rng, self.eps_start)
            while True:
                frac = used / max(1, steps)
                eps = self.eps_floor + (self.eps_start - self.eps_floor) * max(0.0, 1.0 - used / decay)
                result = env.step(action)
                used += 1
                idx2 = int(self.obs_to_index(result.obs))
                reward = float(result.reward)
                alpha = max(self.alpha_min, self.alpha0 * (1.0 - 0.8 * (used / max(1, steps))))
                end = result.done or result.truncated or used >= steps
                buf.append((idx, action, reward))
                if len(buf) > nstep:
                    buf.pop(0)
                if end or len(buf) == nstep:
                    gamma_pow = 1.0
                    total = 0.0
                    for _, _, value in buf:
                        total += gamma_pow * value
                        gamma_pow *= self.gamma
                    boot = 0.0 if result.done else (self.gamma ** len(buf)) * float(np.max(self._row(idx2)))
                    first_idx, first_action, _ = buf[0]
                    row = self._row(first_idx)
                    row[first_action] += alpha * (total + boot - row[first_action])
                self._counts(idx)[action] += 1.0
                idx = idx2
                if end:
                    break
                action = self._explore(idx, rng, eps)
            episode += 1

    def fit(self, env, steps, seed):
        """Функция fit. Параметры: env, steps, seed. Возвращает: результат."""
        steps = int(steps)
        if not self.discrete:
            self.net.fit(env, steps, seed)
            return
        share = min(1.0, max(0.0, self.table_share))
        table_steps = max(1, min(steps, int(round(steps * share))))
        self._fit_table(env, table_steps, seed)
        rest = steps - table_steps
        if rest > 0:
            self.net.fit(env, rest, seed + 1)

    def save(self, path):
        """Функция save. Параметры: path. Возвращает: результат."""
        if self.discrete and self.Q:
            payload = {"q_%d" % k: v for k, v in self.Q.items()}
            payload.update({"n_%d" % k: v for k, v in self.N.items()})
            np.savez(path, **payload)
            try:
                self.net.save(path + ".net")
            except Exception:
                pass
            return
        self.net.save(path)

    def load(self, path):
        """Функция load. Параметры: path. Возвращает: результат."""
        if self.discrete:
            import os
            try:
                data = np.load(path, allow_pickle=False)
            except FileNotFoundError:
                data = np.load(path + ".npz", allow_pickle=False)
            self.Q = {}
            self.N = {}
            for key in data.files:
                if key.startswith("q_"):
                    self.Q[int(key[2:])] = np.asarray(data[key], dtype=float)
                elif key.startswith("n_"):
                    self.N[int(key[2:])] = np.asarray(data[key], dtype=float)
            net_path = path + ".net"
            if os.path.exists(net_path):
                self.net.load(net_path)
            return
        self.net.load(path)


def make(params: dict, env):
    """Функция make. Параметры: params, env. Возвращает: результат."""
    return UniversalAgent(env, params)
