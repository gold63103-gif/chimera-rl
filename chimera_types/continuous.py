"""Непрерывная политика (PPO с гауссовым распределением) для сред с Box-действиями."""

import numpy as np


def _torch():
    """Внутренний помощник _torch. Параметры: нет. Возвращает: результат."""
    import torch
    return torch


class ContinuousPPO:
    """Класс ContinuousPPO."""
    def __init__(self, params: dict, env):
        """Внутренний помощник __init__. Параметры: params, env. Возвращает: результат."""
        torch = _torch()
        from torch import nn

        self.torch = torch
        obs_dim = int(getattr(env, "obs_dim", 0) or 0)
        if not obs_dim:
            space = getattr(env, "observation_space", None)
            shape = getattr(space, "shape", None) if space is not None else None
            obs_dim = int(np.prod(shape)) if shape else int(getattr(env, "n_states", 0))
        self.obs_dim = int(obs_dim) or 1
        self.act_dim = int(getattr(env, "n_actions", 1)) or 1
        self.low = np.asarray(getattr(env, "action_low", [-1.0] * self.act_dim), dtype=float)
        self.high = np.asarray(getattr(env, "action_high", [1.0] * self.act_dim), dtype=float)
        self.action_shape = tuple(getattr(env, "action_shape", (self.act_dim,)))

        p = dict(params or {})
        self.p = {
            "lr": float(p.get("lr", 3e-4)),
            "gamma": float(p.get("gamma", 0.99)),
            "clip": float(p.get("clip", 0.2)),
            "epochs": int(p.get("epochs", 4)),
            "minibatch": int(p.get("minibatch", 64)),
            "std_init": float(p.get("std_init", 0.5)),
            "hidden": list(p.get("hidden", [64, 64])),
        }
        hidden = [int(h) for h in self.p["hidden"]]

        def build_actor():
            """Функция build_actor. Параметры: нет. Возвращает: результат."""
            layers = []
            last = self.obs_dim
            for h in hidden:
                layers += [nn.Linear(last, h), nn.Tanh()]
                last = h
            return nn.Sequential(*layers), nn.Linear(last, self.act_dim), nn.Parameter(
                torch.full((self.act_dim,), float(np.log(self.p["std_init"]))))

        self.body, self.mu, self.log_std = build_actor()
        self.params = list(self.body.parameters()) + list(self.mu.parameters()) + [self.log_std]

        critic_layers = []
        last = self.obs_dim
        for h in hidden:
            critic_layers += [nn.Linear(last, h), nn.Tanh()]
            last = h
        critic_layers.append(nn.Linear(last, 1))
        self.critic = nn.Sequential(*critic_layers)

        self.opt = torch.optim.Adam(self.params + list(self.critic.parameters()), lr=self.p["lr"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to_device()

    def to_device(self) -> None:
        """Функция to_device. Параметры: нет. Возвращает: None."""
        torch = self.torch
        self.body.to(self.device)
        self.mu.to(self.device)
        self.log_std = torch.nn.Parameter(self.log_std.detach().to(self.device))
        self.critic.to(self.device)

    def _tensor(self, obs) -> "torch.Tensor":
        """Внутренний помощник _tensor. Параметры: obs. Возвращает: 'torch.Tensor'."""
        arr = np.asarray(obs, dtype=np.float32).ravel()
        if arr.size < self.obs_dim:
            padded = np.zeros(self.obs_dim, dtype=np.float32)
            padded[: arr.size] = arr
            arr = padded
        return self.torch.as_tensor(arr, device=self.device).unsqueeze(0)

    def _dist(self, tensor):
        """Внутренний помощник _dist. Параметры: tensor. Возвращает: результат."""
        torch = self.torch
        features = self.body(tensor)
        mu = self.mu(features)
        std = self.log_std.exp().expand_as(mu)
        return torch.distributions.Normal(mu, std)

    def act(self, obs):
        """Функция act. Параметры: obs. Возвращает: результат."""
        torch = self.torch
        with torch.no_grad():
            dist = self._dist(self._tensor(obs))
            action = dist.mean if not self.training else dist.sample()
            value = float(np.clip(action.cpu().numpy().ravel(), self.low, self.high)[0]) if self.act_dim == 1 else action
        arr = np.clip(np.asarray(action.cpu().numpy().ravel(), dtype=float), self.low, self.high)
        return np.reshape(arr, self.action_shape).astype(np.float32)

    training = True

    def fit(self, env, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        torch = self.torch
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        self.training = False
        used = 0
        episode = 0
        max_steps = int(getattr(env, "max_steps", 200))
        while used < int(steps):
            obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
            obs = env.reset((seed * 100_003 + episode) % (2 ** 32))
            episode += 1
            for _ in range(max_steps):
                tensor = self._tensor(obs)
                with torch.no_grad():
                    dist = self._dist(tensor)
                    action = dist.sample()
                    logp = dist.log_prob(action).sum()
                    value = float(self.critic(tensor).item())
                act = np.clip(action.cpu().numpy().ravel(), self.low, self.high)
                env_action = np.reshape(act, self.action_shape).astype(np.float32)
                result = env.step(env_action)
                obs_buf.append(np.asarray(obs, dtype=np.float32).ravel())
                act_buf.append(np.asarray(act, dtype=np.float32))
                logp_buf.append(float(logp.item()))
                rew_buf.append(float(result.reward))
                done_buf.append(bool(result.done))
                val_buf.append(value)
                used += 1
                obs = result.obs
                if result.done or result.truncated or used >= int(steps):
                    break
            self._update(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf)

    def _update(self, obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf) -> None:
        """Внутренний помощник _update. Параметры: obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf. Возвращает: None."""
        torch = self.torch
        if not obs_buf:
            return
        total = len(rew_buf)
        returns = np.zeros(total, dtype=np.float32)
        adv = np.zeros(total, dtype=np.float32)
        running = 0.0
        for t in reversed(range(total)):
            next_nonterminal = 0.0 if (done_buf[t] or t == total - 1) else 1.0
            next_value = 0.0 if t == total - 1 else val_buf[t + 1]
            delta = rew_buf[t] + self.p["gamma"] * next_value * next_nonterminal - val_buf[t]
            running = delta + self.p["gamma"] * 0.95 * next_nonterminal * running
            adv[t] = running
            returns[t] = running + val_buf[t]

        obs_t = torch.as_tensor(np.stack(obs_buf), device=self.device)
        act_t = torch.as_tensor(np.stack(act_buf), device=self.device)
        old_logp = torch.as_tensor(logp_buf, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        batch = int(self.p["minibatch"])
        for _ in range(int(self.p["epochs"])):
            index = np.random.permutation(total)
            for start in range(0, total, batch):
                idx = torch.as_tensor(index[start:start + batch], device=self.device)
                dist = self._dist(obs_t[idx])
                logp = dist.log_prob(act_t[idx]).sum(dim=1)
                ratio = torch.exp(logp - old_logp[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.p["clip"], 1.0 + self.p["clip"]) * adv_t[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = torch.nn.functional.mse_loss(self.critic(obs_t[idx]).squeeze(1), ret_t[idx])
                loss = policy_loss + 0.5 * value_loss
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params + list(self.critic.parameters()), 1.0)
                self.opt.step()

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        self.torch.save({
            "body": self.body.state_dict(),
            "mu": self.mu.state_dict(),
            "log_std": self.log_std.detach().cpu(),
            "critic": self.critic.state_dict(),
            "params": self.p,
        }, path)

    def load(self, path: str) -> None:
        """Функция load. Параметры: path. Возвращает: None."""
        payload = self.torch.load(path, map_location="cpu", weights_only=False)
        self.body.load_state_dict(payload["body"])
        self.mu.load_state_dict(payload["mu"])
        self.log_std.data = payload["log_std"].to(self.device)
        self.critic.load_state_dict(payload["critic"])


def make(params: dict, env):
    """Функция make. Параметры: params, env. Возвращает: результат."""
    return ContinuousPPO(params, env)
