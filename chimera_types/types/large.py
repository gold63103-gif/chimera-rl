"""Тип обучения `large` — самостоятельный LargeLearner (PPO + mixed precision).

Что внутри:
- собственный актор-критик с residual-транком (масштаб задаётся target_params/width);
- mixed precision: torch.autocast(bf16/fp16) + GradScaler для fp16 на CUDA;
- gradient checkpointing на блоках транка и микробатчи с накоплением градиента
  (ручной лимит активаций), поэтому большой номинальный батч не роняет память;
- rollout/минибатч/микробатч считаются от бюджета шагов, а не от «хотелок»;
- save/load: веса, optimizer state, статистики obs, архитектура.
"""
import math
import os
import random
from typing import Any

import numpy as np

FORMAT = "chimera-large-v1"


def _torch():
    """Внутренний помощник _torch. Параметры: нет. Возвращает: результат."""
    import torch  # noqa: PLC0415 — ленивый импорт, как в agents.py

    return torch


class _RunningStats:
    """По-размерная нормализация наблюдений (для непрерывных сред)."""

    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-2):
        """Внутренний помощник __init__. Параметры: dim, clip, eps. Возвращает: результат."""
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1.0
        self.clip = float(clip)
        self.eps = float(eps)

    def update(self, batch: np.ndarray) -> None:
        """Функция update. Параметры: batch. Возвращает: None."""
        batch = np.asarray(batch, dtype=np.float64)
        if batch.ndim == 1:
            batch = batch[None, :]
        n_b = float(batch.shape[0])
        if n_b <= 0:
            return
        mean_b = batch.mean(axis=0)
        var_b = batch.var(axis=0)
        n_a = self.count
        total = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / total)
        self.var = (self.var * n_a + var_b * n_b + delta ** 2 * n_a * n_b / total) / total
        self.count = total

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Функция normalize. Параметры: x. Возвращает: np.ndarray."""
        out = (np.asarray(x, dtype=np.float32) - self.mean.astype(np.float32)) / \
              np.sqrt(self.var.astype(np.float32) + self.eps)
        return np.clip(out, -self.clip, self.clip).astype(np.float32)

    def state(self) -> dict:
        """Функция state. Параметры: нет. Возвращает: dict."""
        return {"mean": self.mean, "var": self.var, "count": self.count,
                "clip": self.clip, "eps": self.eps}

    def load_state(self, data: dict) -> None:
        """Функция load_state. Параметры: data. Возвращает: None."""
        self.mean = np.asarray(data["mean"], dtype=np.float64)
        self.var = np.asarray(data["var"], dtype=np.float64)
        self.count = float(data.get("count", 1.0))
        self.clip = float(data.get("clip", self.clip))
        self.eps = float(data.get("eps", self.eps))


class LargeLearner:
    """PPO-актор-критик для масштаба 10^7–10^9 параметров (реально 100–300M на 8 ГБ)."""

    def __init__(self, obs_dim: int, n_actions: int, params: dict, index_fn=None,
                 discrete: bool = False):
        """Внутренний помощник __init__. Параметры: obs_dim, n_actions, params, index_fn, discrete. Возвращает: результат."""
        torch = _torch()
        nn = torch.nn

        self.torch = torch
        self.obs_dim = int(obs_dim) or 1
        self.n_actions = int(n_actions)
        self.index_fn = index_fn
        self.discrete = bool(discrete or index_fn is not None)

        p = params or {}
        self.p = {
            "lr": float(np.clip(float(p.get("lr", 3e-4)), 1e-5, 3e-3)),
            "gamma": float(p.get("gamma", 0.99)),
            "lam": float(p.get("lam", 0.95)),
            "clip": float(p.get("clip", 0.2)),
            "vf_clip": float(p.get("vf_clip", 0.2)),
            "vf_coef": float(p.get("vf_coef", 0.5)),
            "entropy": float(p.get("entropy", 0.01)),
            "epochs": max(1, int(p.get("epochs", 4))),
            "grad_clip": float(p.get("grad_clip", 0.5)),
            "target_kl": float(p.get("target_kl", 0.03)),
            "warmup": float(p.get("warmup", 0.1)),
            "target_params": int(float(p.get("target_params", 2_000_000))),
            "blocks": max(1, int(p.get("blocks", 3))),
            "hidden_mult": max(1, int(p.get("hidden_mult", 2))),
            "minibatch": int(p.get("minibatch", 0) or 0),
            "min_updates": max(1, int(p.get("min_updates", 4))),
            "max_rollout": int(p.get("max_rollout", 8192)),
            "max_minibatch": int(p.get("max_minibatch", 2048)),
            "min_minibatch": int(p.get("min_minibatch", 16)),
            "micro_batch": int(p.get("micro_batch", 0) or 0),
            "activation_budget_mb": float(p.get("activation_budget_mb", 0) or 0),
            "grad_checkpoint": str(p.get("grad_checkpoint", "auto")).lower(),
            "device": str(p.get("device", "auto")).lower(),
            "gpu_min_params": int(p.get("gpu_min_params", 5_000_000)),
            "memory_fraction": float(p.get("memory_fraction", 0.4)),
            "amp_dtype": str(p.get("amp_dtype", "auto")).lower(),
        }
        self.notes: list[str] = []

        # --- устройство и бюджет памяти ---
        self.device = self._pick_device()
        self.memory = self._memory_budget()

        # --- архитектура ---
        width = p.get("width")
        if width is not None:
            self.width = int(np.clip(int(width), 16, 4096))
        else:
            self.width = self._width_for_params(self.p["target_params"])
        self.blocks = self.p["blocks"]
        self.hidden_mult = self.p["hidden_mult"]

        class ResBlock(nn.Module):
            """Класс ResBlock. Наследует: nn.Module."""
            def __init__(self, dim: int, mult: int):
                """Внутренний помощник __init__. Параметры: dim, mult. Возвращает: результат."""
                super().__init__()
                self.norm = nn.LayerNorm(dim)
                self.l1 = nn.Linear(dim, dim * mult)
                self.l2 = nn.Linear(dim * mult, dim)
                self.act = nn.SiLU()

            def forward(self, x):
                """Функция forward. Параметры: x. Возвращает: результат."""
                h = self.norm(x)
                h = self.l2(self.act(self.l1(h)))
                return x + h

        class Net(nn.Module):
            """Класс Net. Наследует: nn.Module."""
            def __init__(self, in_dim: int, width: int, blocks: int, mult: int, out_dim: int):
                """Внутренний помощник __init__. Параметры: in_dim, width, blocks, mult, out_dim. Возвращает: результат."""
                super().__init__()
                self.inp = nn.Linear(in_dim, width)
                self.body = nn.ModuleList([ResBlock(width, mult) for _ in range(blocks)])
                self.out_norm = nn.LayerNorm(width)
                self.pi = nn.Linear(width, out_dim)
                self.vf = nn.Linear(width, 1)
                self.use_checkpoint = False

            def forward(self, x):
                """Функция forward. Параметры: x. Возвращает: результат."""
                torch_ = _torch()
                h = self.inp(x)
                for block in self.body:
                    if self.use_checkpoint and self.training:
                        h = torch_.utils.checkpoint(block, h, use_reentrant=False)
                    else:
                        h = block(h)
                h = self.out_norm(h)
                return self.pi(h), self.vf(h).squeeze(-1)

        self.net = Net(self.obs_dim, self.width, self.blocks, self.hidden_mult,
                       self.n_actions).to(self.device)
        self.total_params = int(sum(q.numel() for q in self.net.parameters()))

        if not self.discrete:
            self.norm_stats = _RunningStats(self.obs_dim)
        else:
            self.norm_stats = None

        # --- mixed precision ---
        self.amp_dtype = self._pick_amp_dtype()
        self.use_amp = self.amp_dtype is not None
        self.grad_scaler = None
        if self.use_amp and self.amp_dtype == torch.float16:
            self.grad_scaler = torch.amp.GradScaler("cuda")

        # --- checkpointing / микробатчи ---
        mode = self.p["grad_checkpoint"]
        if mode in ("1", "true", "yes", "on"):
            self.net.use_checkpoint = True
        elif mode in ("0", "false", "no", "off"):
            self.net.use_checkpoint = False
        else:
            self.net.use_checkpoint = self.total_params >= 5_000_000 or self.device.type == "cuda"
        self.micro_batch = self._plan_micro_batch(self.p["max_minibatch"])

        self.opt = torch.optim.AdamW(self.net.parameters(), lr=self.p["lr"], weight_decay=1e-4)
        self.torch_steps = 0
        self.env_steps = 0
        self.updates = 0
        self.ret_scale = 1.0
        self.total_steps_est = 0
        self.warmup_frac = float(np.clip(self.p["warmup"], 0.0, 0.5))

    # ------------------------------------------------------------------ память
    def _pick_device(self):
        """Внутренний помощник _pick_device. Параметры: нет. Возвращает: результат."""
        torch = self.torch
        want = self.p["device"]
        if want == "cpu":
            return torch.device("cpu")
        if want in ("cuda", "gpu"):
            if not torch.cuda.is_available():
                self.notes.append("cuda недоступна — считаю на cpu")
                return torch.device("cpu")
            return torch.device("cuda")
        if torch.cuda.is_available() and self.p["target_params"] >= self.p["gpu_min_params"]:
            return torch.device("cuda")
        return torch.device("cpu")

    def _memory_budget(self) -> dict:
        """Внутренний помощник _memory_budget. Параметры: нет. Возвращает: dict."""
        torch = self.torch
        info = {"device": str(self.device), "activation_mb": 0.0, "free_vram_mb": None}
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            info["free_vram_mb"] = round(free / 2 ** 20, 1)
            info["total_vram_mb"] = round(total / 2 ** 20, 1)
            info["activation_mb"] = self.p["activation_budget_mb"] or round(
                free / 2 ** 20 * self.p["memory_fraction"], 1)
        else:
            info["activation_mb"] = self.p["activation_budget_mb"] or 512.0
        return info

    def _width_for_params(self, target: int) -> int:
        """Внутренний помощник _width_for_params. Параметры: target. Возвращает: int."""
        per_width = self.obs_dim + self.n_actions + 1 + 3
        per_sq = 2 * self.p["hidden_mult"] * self.p["blocks"]
        width = int(math.sqrt(max(target, 1) / max(1, per_sq)))
        width = int(np.clip(width, 32, 4096))
        params = self._params_for_width(width)
        # держим смету Adam (fp32 вес + 2 момента) в пределах доли свободной памяти
        budget_mb = self.memory.get("free_vram_mb") or 0
        if budget_mb:
            limit = int(budget_mb * self.p["memory_fraction"] * 2 ** 20 / 12)
            if params > limit > 0:
                width = int(np.clip(int(math.sqrt(max(limit, 1) / per_sq)), 16, width))
                self.notes.append("width урезан до %d под бюджет VRAM" % width)
        return width

    def _params_for_width(self, width: int) -> int:
        """Внутренний помощник _params_for_width. Параметры: width. Возвращает: int."""
        m = self.p["hidden_mult"]
        total = self.obs_dim * width + width
        total += self.p["blocks"] * (2 * width * width * m + 2 * width + 2 * width * m)
        total += 2 * width + width * self.n_actions + self.n_actions + width + 1
        return int(total)

    def _pick_amp_dtype(self):
        """autocast только там, где он даёт выигрыш: CUDA. На CPU bf16 медленнее и хуже."""
        torch = self.torch
        want = self.p["amp_dtype"]
        if want in ("none", "off", "fp32", "float32"):
            return None
        if self.device.type == "cuda":
            if want in ("bf16", "bfloat16"):
                return torch.bfloat16
            if want in ("fp16", "float16", "half"):
                return torch.float16
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if want in ("bf16", "bfloat16"):
            return torch.bfloat16
        if want in ("fp16", "float16", "half"):
            return torch.float16
        return None

    def _autocast(self):
        """Внутренний помощник _autocast. Параметры: нет. Возвращает: результат."""
        torch = self.torch
        if not self.use_amp:
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _plan_micro_batch(self, minibatch: int) -> int:
        """Внутренний помощник _plan_micro_batch. Параметры: minibatch. Возвращает: int."""
        if self.micro_batch_override():
            return max(1, min(minibatch, self.micro_batch_override()))
        per_sample = max(1, self.width * max(1, self.blocks) * 16)
        budget = self.memory.get("activation_mb", 512.0) * 2 ** 20
        micro = int(np.clip(budget // per_sample, 8, minibatch))
        return max(8, min(minibatch, micro))

    def micro_batch_override(self) -> int:
        """Функция micro_batch_override. Параметры: нет. Возвращает: int."""
        return int(self.p["micro_batch"])

    # ---------------------------------------------------------------- батчи
    def plan_batches(self, env: Any, steps: int) -> dict:
        """Rollout/минибатч считаются от бюджета шагов, а не от фиксированных 64."""
        steps = max(1, int(steps))
        ep_len = max(1, int(getattr(env, "max_steps", 150)))
        rollout = max(ep_len, steps // self.p["min_updates"])
        rollout = min(rollout, self.p["max_rollout"], steps)
        if self.p["minibatch"] > 0:
            minibatch = self.p["minibatch"]
        else:
            minibatch = rollout // 4
        minibatch = int(np.clip(minibatch, min(self.p["min_minibatch"], rollout),
                                min(self.p["max_minibatch"], rollout)))
        epochs = self.p["epochs"]
        # не раздуваем число шагов оптимизатора на маленьком бюджете
        grad_steps = epochs * max(1, math.ceil(rollout / max(1, minibatch)))
        if grad_steps > 64 and epochs > 1:
            epochs = max(1, int(round(epochs * 64 / grad_steps)))
        micro = self._plan_micro_batch(minibatch)
        return {"rollout": int(rollout), "minibatch": int(minibatch),
                "micro": int(micro), "epochs": int(epochs),
                "accum": int(math.ceil(minibatch / max(1, micro)))}

    # ------------------------------------------------------------- кодирование
    def _encode(self, obs: Any) -> np.ndarray:
        """Внутренний помощник _encode. Параметры: obs. Возвращает: np.ndarray."""
        if self.index_fn is not None:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            idx = int(self.index_fn(obs))
            if 0 <= idx < self.obs_dim:
                vec[idx] = 1.0
            return vec
        arr = np.asarray(obs, dtype=np.float32).ravel()
        if arr.size < self.obs_dim:
            vec = np.zeros(self.obs_dim, dtype=np.float32)
            vec[: arr.size] = arr
            return vec
        return arr[: self.obs_dim]

    def _obs_tensor(self, batch: np.ndarray):
        """Внутренний помощник _obs_tensor. Параметры: batch. Возвращает: результат."""
        torch = self.torch
        arr = np.asarray(batch, dtype=np.float32)
        if self.norm_stats is not None:
            arr = self.norm_stats.normalize(arr)
        return torch.as_tensor(np.ascontiguousarray(arr), device=self.device)

    # ------------------------------------------------------------------- act
    def act(self, obs: Any) -> int:
        """Функция act. Параметры: obs. Возвращает: int."""
        torch = self.torch
        self.net.eval()
        with torch.no_grad(), self._autocast():
            x = self._obs_tensor(self._encode(obs)[None, :])
            logits, _ = self.net(x)
            action = int(torch.argmax(logits, dim=1).item())
        return action

    # ------------------------------------------------------------------- fit
    def fit(self, env: Any, steps: int, seed: int) -> None:
        """Функция fit. Параметры: env, steps, seed. Возвращает: None."""
        torch = self.torch
        steps = max(1, int(steps))
        torch.manual_seed(seed)
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed % (2 ** 32))
        random.seed(seed)
        rng = np.random.default_rng(seed * 7919 + 13)

        plan = self.plan_batches(env, steps)
        updates_est = max(1, int(math.ceil(steps / max(1, plan["rollout"]))))
        self.total_steps_est = max(1, updates_est * plan["epochs"]
                                   * max(1, int(math.ceil(plan["rollout"] / max(1, plan["minibatch"])))))
        self.torch_steps = 0
        max_steps = max(1, int(getattr(env, "max_steps", 150)))
        used = 0
        episode = 0
        while used < steps:
            target = min(plan["rollout"], steps - used)
            buf, took, episode = self._collect(env, seed, episode, max_steps, target, rng)
            used += took
            if not buf["rew"]:
                break
            if self.norm_stats is not None:
                self.norm_stats.update(buf["obs"])
            self._update(buf, plan)
            self.env_steps += took
            self.updates += 1
        self.net.eval()

    def _collect(self, env, seed: int, episode: int, max_steps: int, target: int, rng):
        """Сбор rollout по эпизодам: value для bootstrap считается внутри эпизода."""
        torch = self.torch
        buf = {"obs": [], "act": [], "logp": [], "rew": [], "done": [], "val": [], "next": []}
        self.net.train()
        with torch.no_grad():
            while len(buf["rew"]) < target:
                obs = env.reset((seed * 100_003 + episode) % (2 ** 32))
                episode += 1
                ep = {"obs": [], "act": [], "logp": [], "rew": [], "done": [], "val": []}
                final_obs = self._encode(obs)
                need_boot = False
                for _ in range(max_steps):
                    enc = self._encode(obs)
                    with self._autocast():
                        logits, value = self.net(self._obs_tensor(enc[None, :]))
                        dist = torch.distributions.Categorical(logits=logits.float())
                        action_t = dist.sample()
                    action = int(action_t.item())
                    logp = float(dist.log_prob(action_t).item())
                    result = env.step(action)
                    ep["obs"].append(enc)
                    ep["act"].append(action)
                    ep["logp"].append(logp)
                    ep["rew"].append(float(result.reward))
                    ep["done"].append(bool(result.done))
                    ep["val"].append(float(value.item()))
                    final_obs = self._encode(result.obs)
                    obs = result.obs
                    if result.done:
                        break
                    if result.truncated:
                        need_boot = True
                        break
                    if len(buf["rew"]) + len(ep["rew"]) >= target:
                        need_boot = True  # обрыв по бюджету — bootstrap по текущему состоянию
                        break
                boot = 0.0
                if need_boot:
                    with self._autocast():
                        _, boot_t = self.net(self._obs_tensor(final_obs[None, :]))
                    boot = float(boot_t.item())
                n = len(ep["rew"])
                for i in range(n):
                    buf["obs"].append(ep["obs"][i])
                    buf["act"].append(ep["act"][i])
                    buf["logp"].append(ep["logp"][i])
                    buf["rew"].append(ep["rew"][i])
                    buf["done"].append(ep["done"][i])
                    buf["val"].append(ep["val"][i])
                    buf["next"].append(ep["val"][i + 1] if i + 1 < n else boot)
        return buf, len(buf["rew"]), episode

    # ---------------------------------------------------------------- update
    def _update(self, buf: dict, plan: dict) -> None:
        """Внутренний помощник _update. Параметры: buf, plan. Возвращает: None."""
        torch = self.torch
        gamma, lam = self.p["gamma"], self.p["lam"]
        rew = np.asarray(buf["rew"], dtype=np.float32)
        done = np.asarray(buf["done"], dtype=np.float32)
        val = np.asarray(buf["val"], dtype=np.float32)
        next_val = np.asarray(buf["next"], dtype=np.float32)
        total = len(rew)
        if total == 0:
            return

        adv = np.zeros(total, dtype=np.float32)
        last = 0.0
        for t in range(total - 1, -1, -1):
            cont = 0.0 if done[t] > 0.5 else 1.0
            delta = rew[t] + gamma * next_val[t] * cont - val[t]
            last = delta + gamma * lam * cont * last
            adv[t] = last
        returns = adv + val
        if total > 1 and adv.std() > 1e-6:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # масштаб value-лосса: возвраты в CartPole ~сотни, без нормировки
        # v_loss (сотни тысяч) забивает clip_grad_norm и политика не учится
        ret_rms = float(np.sqrt(np.mean(returns.astype(np.float64) ** 2))) if total else 1.0
        self.ret_scale = 0.9 * self.ret_scale + 0.1 * max(ret_rms, 1e-3)
        v_scale = max(self.ret_scale, 1e-3)

        obs_t = self._obs_tensor(np.stack(buf["obs"]))
        act_t = torch.as_tensor(buf["act"], dtype=torch.long, device=self.device)
        old_logp = torch.as_tensor(buf["logp"], dtype=torch.float32, device=self.device)
        old_val = torch.as_tensor(val, device=self.device)
        adv_t = torch.as_tensor(adv, device=self.device)
        ret_t = torch.as_tensor(returns, device=self.device)

        minibatch = plan["minibatch"]
        micro = plan["micro"]
        self.net.train()
        kls: list[float] = []
        stop = False
        for _ in range(plan["epochs"]):
            if stop:
                break
            order = torch.randperm(total, device=self.device)
            for start in range(0, total, minibatch):
                idx = order[start:start + minibatch]
                if idx.numel() < 2:
                    continue
                accum = int(math.ceil(idx.numel() / max(1, micro)))
                self.opt.zero_grad(set_to_none=True)
                kl_batch = 0.0
                for m in range(accum):
                    mb = idx[m * micro:(m + 1) * micro]
                    with self._autocast():
                        logits, value = self.net(obs_t[mb])
                        dist = torch.distributions.Categorical(logits=logits.float())
                        new_logp = dist.log_prob(act_t[mb])
                        entropy = dist.entropy().mean()
                        ratio = torch.exp(new_logp - old_logp[mb])
                        a = adv_t[mb]
                        surr1 = ratio * a
                        surr2 = torch.clamp(ratio, 1.0 - self.p["clip"],
                                            1.0 + self.p["clip"]) * a
                        pi_loss = -torch.min(surr1, surr2).mean()
                        v_pred = value / v_scale
                        v_ret = ret_t[mb] / v_scale
                        v_raw = (v_pred - v_ret) ** 2
                        if self.p["vf_clip"] > 0:
                            old_n = old_val[mb] / v_scale
                            v_clip = old_n + torch.clamp(v_pred - old_n,
                                                         -self.p["vf_clip"], self.p["vf_clip"])
                            v_loss = torch.max(v_raw, (v_clip - v_ret) ** 2).mean()
                        else:
                            v_loss = v_raw.mean()
                        loss = (pi_loss + self.p["vf_coef"] * v_loss
                                - self.p["entropy"] * entropy) / accum
                        with torch.no_grad():
                            kl_batch = float(((ratio.detach() - 1.0)
                                              - (new_logp.detach() - old_logp[mb])).mean().item())
                    if self.grad_scaler is not None:
                        self.grad_scaler.scale(loss).backward()
                    else:
                        loss.backward()
                if self.grad_scaler is not None:
                    self.grad_scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.p["grad_clip"])
                    self._set_lr()
                    self.grad_scaler.step(self.opt)
                    self.grad_scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.p["grad_clip"])
                    self._set_lr()
                    self.opt.step()
                self.torch_steps += 1
                kls.append(kl_batch)
                if kls and len(kls) >= 2:
                    recent = float(np.mean(kls[-2:]))
                    if self.p["target_kl"] > 0 and recent > 1.5 * self.p["target_kl"]:
                        stop = True  # не даём политике уехать далеко за одну итерацию
                        break
            if stop:
                break

    def _set_lr(self) -> None:
        """Warmup + cosine по оценке общего числа шагов оптимизатора."""
        base = self.p["lr"]
        total = max(1, self.total_steps_est)
        progress = min(1.0, (self.torch_steps + 1) / total)
        warm = self.warmup_frac
        if warm > 0 and progress < warm:
            factor = progress / warm
        else:
            span = max(1e-6, 1.0 - warm)
            factor = 0.5 * (1.0 + math.cos(math.pi * min(1.0, (progress - warm) / span)))
        factor = max(factor, 0.1)
        for group in self.opt.param_groups:
            group["lr"] = base * factor

    # ------------------------------------------------------------- чекпоинты
    def config(self) -> dict:
        """Функция config. Параметры: нет. Возвращает: dict."""
        return {"format": FORMAT, "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                "discrete": self.discrete,
                "arch": {"width": self.width, "blocks": self.blocks,
                         "hidden_mult": self.hidden_mult},
                "params": dict(self.p), "total_params": self.total_params}

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        torch = self.torch
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        net_sd = {k: v.detach().to("cpu", dtype=torch.float32)
                  for k, v in self.net.state_dict().items()}
        payload = {
            **self.config(),
            "model": net_sd,
            "optimizer": self.opt.state_dict(),
            "amp": {"dtype": str(self.amp_dtype), "scaler": self.grad_scaler is not None},
            "obs_stats": self.norm_stats.state() if self.norm_stats is not None else None,
            "counters": {"env_steps": self.env_steps, "torch_steps": self.torch_steps,
                         "updates": self.updates},
            "memory": self.memory,
            "notes": list(self.notes),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, env: Any = None, index_fn=None,
             map_location: str = "cpu", **overrides) -> "LargeLearner":
        """Функция load. Параметры: path, env, index_fn, map_location, **overrides. Возвращает: 'LargeLearner'."""
        torch = _torch()
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        if not isinstance(ckpt, dict) or "model" not in ckpt:
            raise ValueError("не чекпоинт LargeLearner: %s" % path)
        params = dict(ckpt.get("params") or {})
        arch = dict(ckpt.get("arch") or {})
        if arch:
            params["width"] = arch.get("width", params.get("width"))
            params["blocks"] = arch.get("blocks", params.get("blocks", 3))
            params["hidden_mult"] = arch.get("hidden_mult", params.get("hidden_mult", 2))
        if "device" not in overrides:
            params["device"] = "cpu" if map_location == "cpu" else params.get("device", "auto")
        params.update(overrides)

        obs_dim = int(ckpt.get("obs_dim") or (int(getattr(env, "n_states", 0)) or 1))
        n_actions = int(ckpt.get("n_actions") or getattr(env, "n_actions", 1))
        discrete = bool(ckpt.get("discrete", False))
        if env is not None:
            discrete = bool(getattr(env, "discrete_obs", discrete))
            index_fn = index_fn if index_fn is not None else (
                env.obs_to_index if getattr(env, "discrete_obs", False) else None)
        elif discrete and index_fn is None:
            index_fn = lambda o: int(np.argmax(np.asarray(o, dtype=np.float32)))

        learner = cls(obs_dim, n_actions, params, index_fn, discrete=discrete)
        state = ckpt["model"]
        try:
            learner.net.load_state_dict(state)
        except RuntimeError:
            learner.net.load_state_dict(state, strict=False)
        if ckpt.get("optimizer"):
            try:
                learner.opt.load_state_dict(ckpt["optimizer"])
            except (ValueError, KeyError):
                learner.notes.append("optimizer state не совместим — стартую с чистого AdamW")
        if learner.norm_stats is not None and ckpt.get("obs_stats"):
            learner.norm_stats.load_state(ckpt["obs_stats"])
        counters = ckpt.get("counters") or {}
        learner.env_steps = int(counters.get("env_steps", 0))
        learner.torch_steps = int(counters.get("torch_steps", 0))
        learner.updates = int(counters.get("updates", 0))
        learner.net.eval()
        return learner


def make(params: dict, env):
    """Функция make. Параметры: params, env. Возвращает: результат."""
    obs_dim = int(getattr(env, "n_states", 0)) or 1
    discrete = bool(getattr(env, "discrete_obs", False))
    index_fn = env.obs_to_index if discrete else None
    return LargeLearner(obs_dim, env.n_actions, params, index_fn, discrete=discrete)


def load(path: str, env=None, **kwargs) -> LargeLearner:
    """Функция load. Параметры: path, env, **kwargs. Возвращает: LargeLearner."""
    return LargeLearner.load(path, env=env, **kwargs)
