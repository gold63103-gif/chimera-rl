"""Агенты обучения с подкреплением (табличные, DQN, PPO, гибрид)."""

import random
from typing import Any

import numpy as np

from .core import Agent, Env


def _load_npz(path: str):
    """Внутренний помощник _load_npz. Параметры: path. Возвращает: результат."""
    try:
        return np.load(path, allow_pickle=False)
    except FileNotFoundError:
        return np.load(path + ".npz", allow_pickle=False)


class TabularAgent(Agent):
    """Класс TabularAgent. Наследует: Agent."""
    def __init__(self, kind: str, params: dict, n_actions: int, obs_to_index):
        """Внутренний помощник __init__. Параметры: kind, params, n_actions, obs_to_index. Возвращает: результат."""
        self.kind = kind
        self.p = params
        self.n_actions = n_actions
        self.obs_to_index = obs_to_index
        self.Q: dict[int, np.ndarray] = {}
        self.Q2: dict[int, np.ndarray] = {}
        self.E: dict[int, np.ndarray] = {}
        self.traj: list[tuple[int, int, float]] = []

    def _row(self, obs: Any, second: bool = False) -> np.ndarray:
        """Внутренний помощник _row. Параметры: obs, second. Возвращает: np.ndarray."""
        idx = self.obs_to_index(obs)
        table = self.Q2 if second else self.Q
        if idx not in table:
            table[idx] = np.zeros(self.n_actions, dtype=np.float64)
        return table[idx]

    def _act(self, obs: Any, rng: np.random.Generator, explore: bool) -> int:
        """Внутренний помощник _act. Параметры: obs, rng, explore. Возвращает: int."""
        if explore and rng.random() < self.p["epsilon"]:
            return int(rng.integers(0, self.n_actions))
        if self.kind == "bandit":
            return int(np.argmax(self._row(obs)))
        return int(np.argmax(self._row(obs)))

    def act(self, obs: Any) -> int:
        """Функция act. Параметры: obs. Возвращает: int."""
        rng = np.random.default_rng(0)
        return self._act(obs, rng, explore=False)

    def _learn(self, s: Any, a: int, r: float, s2: Any, done: bool,
               rng: np.random.Generator, a2: int | None) -> None:
        """Внутренний помощник _learn. Параметры: s, a, r, s2, done, rng, a2. Возвращает: None."""
        gamma = self.p["gamma"]
        alpha = self.p["alpha"]
        if self.kind == "qlearn":
            q = self._row(s)
            target = r if done else r + gamma * float(np.max(self._row(s2)))
            q[a] += alpha * (target - q[a])
        elif self.kind == "sarsa":
            q = self._row(s)
            target = r if done or a2 is None else r + gamma * float(self._row(s2)[a2])
            q[a] += alpha * (target - q[a])
        elif self.kind == "sarsa_lambda":
            lam = float(self.p.get("lam", 0.9))
            idx = self.obs_to_index(s)
            if idx not in self.Q:
                self.Q[idx] = np.zeros(self.n_actions, dtype=np.float64)
            if idx not in self.E:
                self.E[idx] = np.zeros(self.n_actions, dtype=np.float64)
            q = self.Q[idx]
            target = r if done or a2 is None else r + gamma * float(self._row(s2)[a2])
            delta = target - q[a]
            self.E[idx][a] += 1.0
            for key in list(self.E.keys()):
                if key not in self.Q:
                    self.Q[key] = np.zeros(self.n_actions, dtype=np.float64)
                self.Q[key] += alpha * delta * self.E[key]
                self.E[key] *= gamma * lam
            if done:
                self.E = {}
        elif self.kind == "expected_sarsa":
            q = self._row(s)
            if done:
                target = r
            else:
                row = self._row(s2)
                eps = self.p["epsilon"]
                target = r + gamma * ((1 - eps) * float(np.max(row)) + eps * float(np.mean(row)))
            q[a] += alpha * (target - q[a])
        elif self.kind == "double_q":
            flip = rng.random() < 0.5
            pick = self._row(s, second=not flip)
            if done:
                target = r
            else:
                other = self._row(s2, second=flip)
                base = self._row(s2, second=not flip)
                target = r + gamma * float(base[int(np.argmax(other))])
            pick[a] += alpha * (target - pick[a])
        elif self.kind == "montecarlo":
            self.traj.append((self.obs_to_index(s), a, r))
            if not done:
                return
            g = 0.0
            for idx, action, reward in reversed(self.traj):
                g = reward + gamma * g
                if idx not in self.Q:
                    self.Q[idx] = np.zeros(self.n_actions, dtype=np.float64)
                self.Q[idx][action] += alpha * (g - self.Q[idx][action])
            self.traj = []
        else:
            q = self._row(s)
            q[a] += alpha * (r - q[a])

    def fit(self, env: Env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        rng = np.random.default_rng(seed * 7 + 1)
        used = 0
        episode = 0
        max_steps = int(getattr(env, "max_steps", 150))
        while used < steps:
            obs = env.reset((seed * 100_003 + episode) % (2**32))
            action = self._act(obs, rng, explore=True)
            for _ in range(max_steps):
                result = env.step(action)
                used += 1
                end = result.done or result.truncated or used >= steps
                next_action = None if end else self._act(result.obs, rng, explore=True)
                self._learn(obs, action, float(result.reward), result.obs, end, rng, next_action)
                obs = result.obs
                if end:
                    break
                action = next_action
            episode += 1

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        payload = {"q_%d" % k: v for k, v in self.Q.items()}
        payload.update({"q2_%d" % k: v for k, v in self.Q2.items()})
        np.savez(path, **payload)

    def load(self, path: str) -> None:
        """Функция load. Параметры: path. Возвращает: None."""
        data = _load_npz(path)
        self.Q = {}
        self.Q2 = {}
        for key in data.files:
            if key.startswith("q2_"):
                self.Q2[int(key[3:])] = np.asarray(data[key], dtype=float)
            elif key.startswith("q_"):
                self.Q[int(key[2:])] = np.asarray(data[key], dtype=float)
        self.E = {}
        self.traj = []


class DQNAgent(Agent):
    """Класс DQNAgent. Наследует: Agent."""
    def __init__(self, obs_dim: int, n_actions: int, params: dict, index_fn=None):
        """Внутренний помощник __init__. Параметры: obs_dim, n_actions, params, index_fn. Возвращает: результат."""
        import torch
        from torch import nn

        self.torch = torch
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.index_fn = index_fn
        self.p = {
            "lr": float(params.get("lr", 1e-3)),
            "gamma": float(params.get("gamma", 0.97)),
            "epsilon": float(params.get("epsilon", 0.25)),
            "batch": int(params.get("batch", 64)),
            "hidden": list(params.get("hidden", [64, 64])),
            "target_every": int(params.get("target_every", 200)),
            "buffer": int(params.get("buffer", 20000)),
            "train_every": int(params.get("train_every", 4)),
            "eps_start": float(params.get("eps_start", 1.0)),
            "eps_end": float(params.get("eps_end", 0.05)),
            "eps_decay": float(params.get("eps_decay", 0.5)),
        }
        def build():
            """Функция build. Параметры: нет. Возвращает: результат."""
            layers = []
            last = obs_dim
            for h in self.p["hidden"]:
                layers += [nn.Linear(last, int(h)), nn.ReLU()]
                last = int(h)
            layers.append(nn.Linear(last, n_actions))
            return nn.Sequential(*layers)

        self.net = build()
        self.target = build()
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.p["lr"])
        self.loss_fn = nn.MSELoss()
        self.buffer: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []
        self.steps = 0

    def _encode(self, obs: Any) -> np.ndarray:
        """Внутренний помощник _encode. Параметры: obs. Возвращает: np.ndarray."""
        if self.index_fn is not None:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[int(self.index_fn(obs))] = 1.0
            return vec
        arr = np.asarray(obs, dtype=np.float32).ravel()
        if arr.size == 1 and self.obs_dim > 1:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[int(arr[0])] = 1.0
            return vec
        if arr.size < self.obs_dim:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[: arr.size] = arr
            return vec
        return arr

    def act(self, obs: Any) -> int:
        """Функция act. Параметры: obs. Возвращает: int."""
        if random.random() < getattr(self, "_epsilon", 0.0):
            return random.randrange(self.n_actions)
        with self.torch.no_grad():
            tensor = self.torch.as_tensor(self._encode(obs)).unsqueeze(0)
            return int(self.torch.argmax(self.net(tensor), dim=1).item())

    def _remember(self, s: np.ndarray, a: int, r: float, s2: np.ndarray, done: bool) -> None:
        """Внутренний помощник _remember. Параметры: s, a, r, s2, done. Возвращает: None."""
        self.buffer.append((s, a, r, s2, done))
        while len(self.buffer) > self.p["buffer"]:
            drop = max(1, len(self.buffer) // 10)
            del self.buffer[:drop]

    def _train_step(self) -> None:
        """Внутренний помощник _train_step. Параметры: нет. Возвращает: None."""
        if len(self.buffer) < self.p["batch"]:
            return
        torch = self.torch
        batch = random.sample(self.buffer, self.p["batch"])
        s = torch.as_tensor(np.stack([b[0] for b in batch]))
        a = torch.as_tensor([b[1] for b in batch], dtype=torch.long)
        r = torch.as_tensor([b[2] for b in batch], dtype=torch.float32)
        s2 = torch.as_tensor(np.stack([b[3] for b in batch]))
        d = torch.as_tensor([b[4] for b in batch], dtype=torch.float32)
        q = self.net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nxt = self.target(s2).max(1).values
            target = r + self.p["gamma"] * nxt * (1.0 - d)
        loss = self.loss_fn(q, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.steps % self.p["target_every"] == 0:
            self.target.load_state_dict(self.net.state_dict())

    def fit(self, env: Env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        torch = self.torch
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        base = self.p["eps_end"] if getattr(self, "_fits", 0) else self.p["eps_start"]
        self._epsilon = base
        decay_steps = max(1, int(steps * self.p["eps_decay"]))
        used = 0
        episode = 0
        max_steps = int(getattr(env, "max_steps", 150))
        while used < steps:
            obs = env.reset((seed * 100_003 + episode) % (2**32))
            s = self._encode(obs)
            for _ in range(max_steps):
                a = self.act(obs)
                self._epsilon = max(self.p["eps_end"],
                                    base - (base - self.p["eps_end"]) * used / decay_steps)
                result = env.step(a)
                used += 1
                self.steps += 1
                s2 = self._encode(result.obs)
                done = result.done or result.truncated or used >= steps
                self._remember(s, a, float(result.reward), s2, bool(result.done))
                if self.steps % self.p["train_every"] == 0:
                    self._train_step()
                obs, s = result.obs, s2
                if done:
                    break
            episode += 1
        self._epsilon = 0.0
        self._fits = getattr(self, "_fits", 0) + 1

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        self.torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> None:
        """Функция load. Параметры: path. Возвращает: None."""
        state = self.torch.load(path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.target.load_state_dict(state)


class PPOAgent(Agent):
    """Класс PPOAgent. Наследует: Agent."""
    def __init__(self, obs_dim: int, n_actions: int, params: dict, index_fn=None):
        """Внутренний помощник __init__. Параметры: obs_dim, n_actions, params, index_fn. Возвращает: результат."""
        import torch
        from torch import nn

        self.torch = torch
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.index_fn = index_fn
        self.p = {
            "lr": float(params.get("lr", 3e-4)),
            "gamma": float(params.get("gamma", 0.99)),
            "clip": float(params.get("clip", 0.2)),
            "epochs": int(params.get("epochs", 4)),
            "minibatch": int(params.get("minibatch", 64)),
            "entropy": float(params.get("entropy", 0.01)),
            "vf_coef": float(params.get("vf_coef", 0.5)),
            "lam": float(params.get("lam", 0.95)),
            "hidden": list(params.get("hidden", [64, 64])),
        }

        def mlp(out_dim: int):
            """Функция mlp. Параметры: out_dim. Возвращает: результат."""
            layers = []
            last = obs_dim
            for h in self.p["hidden"]:
                layers += [nn.Linear(last, int(h)), nn.Tanh()]
                last = int(h)
            layers.append(nn.Linear(last, out_dim))
            return nn.Sequential(*layers)

        self.actor = mlp(n_actions)
        self.critic = mlp(1)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.p["lr"],
        )

    def _encode(self, obs: Any) -> np.ndarray:
        """Внутренний помощник _encode. Параметры: obs. Возвращает: np.ndarray."""
        if self.index_fn is not None:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[int(self.index_fn(obs))] = 1.0
            return vec
        arr = np.asarray(obs, dtype=np.float32).ravel()
        if arr.size < self.obs_dim:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[: arr.size] = arr
            return vec
        return arr

    def act(self, obs: Any) -> int:
        """Функция act. Параметры: obs. Возвращает: int."""
        torch = self.torch
        with torch.no_grad():
            logits = self.actor(torch.as_tensor(self._encode(obs)).unsqueeze(0))
            return int(torch.argmax(logits, dim=1).item())

    def _update(self, obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf) -> None:
        """Внутренний помощник _update. Параметры: obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf. Возвращает: None."""
        torch = self.torch
        total = len(rew_buf)
        adv = np.zeros(total, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(total)):
            next_v = 0.0 if (done_buf[t] or t == total - 1) else val_buf[t + 1]
            mask = 0.0 if done_buf[t] else 1.0
            delta = rew_buf[t] + self.p["gamma"] * next_v * mask - val_buf[t]
            gae = delta + self.p["gamma"] * self.p["lam"] * mask * gae
            adv[t] = gae
        returns = adv + np.asarray(val_buf, dtype=np.float32)

        obs_t = torch.as_tensor(np.stack(obs_buf))
        act_t = torch.as_tensor(act_buf, dtype=torch.long)
        logp_t = torch.as_tensor(logp_buf, dtype=torch.float32)
        adv_t = torch.as_tensor(adv)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.as_tensor(returns)

        for _ in range(self.p["epochs"]):
            order = torch.randperm(total)
            for start in range(0, total, self.p["minibatch"]):
                batch = order[start:start + self.p["minibatch"]]
                logits = self.actor(obs_t[batch])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(act_t[batch])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_logp - logp_t[batch])
                surr1 = ratio * adv_t[batch]
                surr2 = torch.clamp(ratio, 1.0 - self.p["clip"], 1.0 + self.p["clip"]) * adv_t[batch]
                pi_loss = -torch.min(surr1, surr2).mean()
                value = self.critic(obs_t[batch]).squeeze(1)
                v_loss = ((value - ret_t[batch]) ** 2).mean()
                loss = pi_loss + self.p["vf_coef"] * v_loss - self.p["entropy"] * entropy
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()

    def fit(self, env: Env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        torch = self.torch
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))
        random.seed(seed)
        used = 0
        episode = 0
        max_steps = int(getattr(env, "max_steps", 150))
        while used < steps:
            obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
            obs = env.reset((seed * 100_003 + episode) % (2**32))
            episode += 1
            for _ in range(max_steps):
                s = self._encode(obs)
                tensor = torch.as_tensor(s).unsqueeze(0)
                with torch.no_grad():
                    logits = self.actor(tensor)
                    dist = torch.distributions.Categorical(logits=logits)
                    action = int(dist.sample().item())
                    logp = float(dist.log_prob(torch.tensor([action])).item())
                    value = float(self.critic(tensor).item())
                result = env.step(action)
                used += 1
                obs_buf.append(s)
                act_buf.append(action)
                logp_buf.append(logp)
                rew_buf.append(float(result.reward))
                done_buf.append(bool(result.done))
                val_buf.append(value)
                obs = result.obs
                if result.done or result.truncated or used >= steps:
                    break
            self._update(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf)

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        self.torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path: str) -> None:
        """Функция load. Параметры: path. Возвращает: None."""
        state = self.torch.load(path, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])


class DQNPlus(Agent):
    """Класс DQNPlus. Наследует: Agent."""
    def __init__(self, obs_dim: int, n_actions: int, params: dict, index_fn=None):
        """Внутренний помощник __init__. Параметры: obs_dim, n_actions, params, index_fn. Возвращает: результат."""
        import torch
        from torch import nn
        from collections import deque

        self.torch = torch
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.index_fn = index_fn
        self.p = {
            "lr": float(params.get("lr", 5e-4)),
            "gamma": float(params.get("gamma", 0.97)),
            "epsilon": float(params.get("epsilon", 0.25)),
            "batch": int(params.get("batch", 64)),
            "hidden": list(params.get("hidden", [64, 64])),
            "target_every": int(params.get("target_every", 200)),
            "buffer": int(params.get("buffer", 20000)),
            "train_every": int(params.get("train_every", 4)),
            "eps_start": float(params.get("eps_start", 1.0)),
            "eps_end": float(params.get("eps_end", 0.05)),
            "eps_decay": float(params.get("eps_decay", 0.5)),
            "n_step": int(params.get("n_step", 3)),
            "priority_alpha": float(params.get("priority_alpha", 0.6)),
        }

        hidden = list(self.p["hidden"])
        dim = obs_dim
        n_act = n_actions

        class Dueling(nn.Module):
            """Класс Dueling. Наследует: nn.Module."""
            def __init__(self):
                """Внутренний помощник __init__. Параметры: нет. Возвращает: результат."""
                super().__init__()
                layers = []
                last = dim
                for h in hidden:
                    layers += [nn.Linear(last, int(h)), nn.ReLU()]
                    last = int(h)
                self.body = nn.Sequential(*layers)
                self.value = nn.Linear(last, 1)
                self.adv = nn.Linear(last, n_act)

            def forward(self, x):
                """Функция forward. Параметры: x. Возвращает: результат."""
                h = self.body(x)
                value = self.value(h)
                adv = self.adv(h)
                return value + adv - adv.mean(dim=1, keepdim=True)

        self.net = Dueling()
        self.target = Dueling()
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.p["lr"])
        self.loss_fn = nn.MSELoss()
        self.buffer = []
        self.priorities = []
        self.steps = 0
        self._epsilon = 0.0
        self.queue = deque(maxlen=self.p["n_step"])

    def _encode(self, obs: Any) -> np.ndarray:
        """Внутренний помощник _encode. Параметры: obs. Возвращает: np.ndarray."""
        if self.index_fn is not None:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[int(self.index_fn(obs))] = 1.0
            return vec
        arr = np.asarray(obs, dtype=np.float32).ravel()
        if arr.size < self.obs_dim:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[: arr.size] = arr
            return vec
        return arr

    def act(self, obs: Any) -> int:
        """Функция act. Параметры: obs. Возвращает: int."""
        if random.random() < self._epsilon:
            return random.randrange(self.n_actions)
        torch = self.torch
        with torch.no_grad():
            tensor = torch.as_tensor(self._encode(obs)).unsqueeze(0)
            return int(torch.argmax(self.net(tensor), dim=1).item())

    def _remember(self, s, a, r, s2, done, n: int = 1) -> None:
        """Внутренний помощник _remember. Параметры: s, a, r, s2, done, n. Возвращает: None."""
        self.buffer.append((s, a, r, s2, done, int(n)))
        self.priorities.append(1.0)
        while len(self.buffer) > self.p["buffer"]:
            drop = max(1, len(self.buffer) // 10)
            del self.buffer[:drop]
            del self.priorities[:drop]

    def _train_step(self) -> None:
        """Внутренний помощник _train_step. Параметры: нет. Возвращает: None."""
        if len(self.buffer) < self.p["batch"]:
            return
        torch = self.torch
        probs = np.asarray(self.priorities, dtype=np.float64) ** self.p["priority_alpha"]
        probs = probs / probs.sum()
        idx = np.random.choice(len(self.buffer), self.p["batch"], p=probs)
        batch = [self.buffer[i] for i in idx]
        s = torch.as_tensor(np.stack([b[0] for b in batch]))
        a = torch.as_tensor([b[1] for b in batch], dtype=torch.long)
        r = torch.as_tensor([b[2] for b in batch], dtype=torch.float32)
        s2 = torch.as_tensor(np.stack([b[3] for b in batch]))
        d = torch.as_tensor([b[4] for b in batch], dtype=torch.float32)
        q = self.net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nxt = self.target(s2).max(1).values
            n = torch.as_tensor([b[5] for b in batch], dtype=torch.float32)
            target = r + (self.p["gamma"] ** n) * nxt * (1.0 - d)
        loss = self.loss_fn(q, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        td = (q - target).abs().detach().cpu().numpy()
        for i, value in zip(idx, td):
            self.priorities[int(i)] = float(value) + 1e-3
        if self.steps % self.p["target_every"] == 0:
            self.target.load_state_dict(self.net.state_dict())

    def fit(self, env: Env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        torch = self.torch
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))
        random.seed(seed)
        base = self.p["eps_end"] if getattr(self, "_fits", 0) else self.p["eps_start"]
        self._epsilon = base
        decay = max(1, int(steps * self.p["eps_decay"]))
        used = 0
        episode = 0
        max_steps = int(getattr(env, "max_steps", 150))
        self.queue.clear()
        while used < steps:
            obs = env.reset((seed * 100_003 + episode) % (2**32))
            s = self._encode(obs)
            episode += 1
            for _ in range(max_steps):
                action = self.act(obs)
                self._epsilon = max(self.p["eps_end"],
                                    base - (base - self.p["eps_end"]) * used / decay)
                result = env.step(action)
                used += 1
                self.steps += 1
                s2 = self._encode(result.obs)
                done = result.done or result.truncated or used >= steps
                self.queue.append((s, action, float(result.reward)))
                if len(self.queue) == self.p["n_step"] or done:
                    total = 0.0
                    gamma_pow = 1.0
                    for _, _, reward in self.queue:
                        total += gamma_pow * reward
                        gamma_pow *= self.p["gamma"]
                    first_s, first_a, _ = self.queue[0]
                    span = len(self.queue)
                    self._remember(first_s, first_a, total, s2, bool(result.done), span)
                    self.queue.popleft()
                    if done:
                        self.queue.clear()
                if self.steps % self.p["train_every"] == 0:
                    self._train_step()
                obs, s = result.obs, s2
                if done:
                    break
        self._epsilon = 0.0
        self._fits = getattr(self, "_fits", 0) + 1

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        self.torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> None:
        """Функция load. Параметры: path. Возвращает: None."""
        state = self.torch.load(path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.target.load_state_dict(state)


class HybridAgent(Agent):
    """Класс HybridAgent. Наследует: Agent."""
    def __init__(self, env: Env, params: dict):
        """Внутренний помощник __init__. Параметры: env, params. Возвращает: результат."""
        tab_params = {"epsilon": float(params.get("epsilon", 0.1)),
                      "alpha": float(params.get("alpha", 0.2)),
                      "gamma": float(params.get("gamma", 0.9))}
        self.sarsa = TabularAgent("sarsa", tab_params, env.n_actions, env.obs_to_index)
        self.dqn = DQNPlus(int(getattr(env, "n_states", 0)) or 1, env.n_actions, params,
                           env.obs_to_index if getattr(env, "discrete_obs", False) else None)
        self.obs_to_index = env.obs_to_index

    def act(self, obs: Any) -> int:
        """Функция act. Параметры: obs. Возвращает: int."""
        idx = self.obs_to_index(obs)
        if idx in self.sarsa.Q and np.any(self.sarsa.Q[idx] != 0):
            return self.sarsa.act(obs)
        return self.dqn.act(obs)

    def fit(self, env: Env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        half = max(1, steps // 2)
        self.sarsa.fit(env, half, seed)
        self.dqn.fit(env, steps - half, seed + 1)

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        self.dqn.save(path)
        np.savez(path + ".tab", **{"q_%d" % k: v for k, v in self.sarsa.Q.items()})

    def load(self, path: str) -> None:
        """Функция load. Параметры: path. Возвращает: None."""
        self.dqn.load(path)
        try:
            data = _load_npz(path + ".tab")
        except FileNotFoundError:
            return
        self.sarsa.Q = {}
        for key in data.files:
            if key.startswith("q_"):
                self.sarsa.Q[int(key[2:])] = np.asarray(data[key], dtype=float)


def make_agent(genome: dict, env: Env) -> Agent:
    """Функция make_agent. Параметры: genome, env. Возвращает: Agent."""
    kind = genome["type"]
    params = dict(genome.get("params", {}))
    obs_dim = int(getattr(env, "n_states", 0)) or 1
    index_fn = env.obs_to_index if getattr(env, "discrete_obs", False) else None
    if kind == "dqn":
        return DQNAgent(obs_dim, env.n_actions, params, index_fn)
    if kind == "dqn_plus":
        return DQNPlus(obs_dim, env.n_actions, params, index_fn)
    if kind == "ppo":
        return PPOAgent(obs_dim, env.n_actions, params, index_fn)
    if kind == "hybrid":
        if not getattr(env, "discrete_obs", False):
            return DQNPlus(obs_dim, env.n_actions, params, index_fn)
        return HybridAgent(env, params)
    defaults = {"epsilon": 0.25, "alpha": 0.2, "gamma": 0.9}
    defaults.update({k: params[k] for k in ("epsilon", "alpha", "gamma") if k in params})
    return TabularAgent(kind, defaults, env.n_actions, env.obs_to_index)
