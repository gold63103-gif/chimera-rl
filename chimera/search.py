"""Ядро мета-алгоритма: конфигурация, геномы, эволюция и ASHA."""

import copy
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chimera_types.core import StepResult, evaluate, evaluate_costs
from chimera_types.envs import ForageEnv, GymEnvAdapter
from chimera_types.rules import PARAMS as RULE_PARAMS
from chimera_types.rules import RULES
from chimera_types.types import make_learner

from .metrics import summarize_scores

NEG_INF = float("-inf")
TRAIN = "train"
EVAL = "eval"


def make_env(name: str, max_steps: int = 150, obs_bins: int = 3):
    """Функция make_env. Параметры: name, max_steps, obs_bins. Возвращает: результат."""
    if name == "forage":
        return ForageEnv(max_steps=max_steps)
    if name.startswith("gym:"):
        import gymnasium as gym
        return GymEnvAdapter(gym.make(name[4:]), max_steps=max_steps, obs_bins=obs_bins)
    gym_names = {
        "cartpole": "CartPole-v1",
        "mountaincar": "MountainCar-v0",
        "acrobot": "Acrobot-v1",
        "frozenlake": "FrozenLake-v1",
    }
    if name in gym_names:
        import gymnasium as gym
        return GymEnvAdapter(gym.make(gym_names[name]), max_steps=max_steps, obs_bins=obs_bins)
    from .plugins import build_registered_env, has_env
    if has_env(name):
        return build_registered_env(name, max_steps=max_steps, obs_bins=obs_bins)
    raise ValueError("неизвестная среда: %s (для gymnasium используйте gym:EnvId)" % name)


class WeightedReward:
    """Класс WeightedReward."""
    def __init__(self, env, weights):
        """Внутренний помощник __init__. Параметры: env, weights. Возвращает: результат."""
        self.env = env
        self.weights = np.asarray(weights, dtype=float)
        self.n_actions = env.n_actions
        self.n_states = getattr(env, 'n_states', 0)
        self.discrete_obs = getattr(env, 'discrete_obs', False)
        self.name = getattr(env, 'name', '')

    def reset(self, seed=None):
        """Функция reset. Параметры: seed. Возвращает: результат."""
        return self.env.reset(seed)

    def step(self, action):
        """Функция step. Параметры: action. Возвращает: результат."""
        result = self.env.step(action)
        reward = result.reward
        if isinstance(reward, (list, tuple, np.ndarray)):
            vector = np.asarray(reward, dtype=float).ravel()
            size = min(vector.size, self.weights.size)
            reward = float(np.dot(self.weights[:size], vector[:size]))
        return StepResult(result.obs, float(reward), result.done, result.truncated)

    def obs_to_index(self, obs):
        """Функция obs_to_index. Параметры: obs. Возвращает: результат."""
        return self.env.obs_to_index(obs)


class CountingEnv:
    """Прозрачный прокси среды: считает шаги на обучение и на оценку.

    Нужен для честного бюджета: агенты и `evaluate` не знают о счётчике,
    а мы получаем фактические шаги среды, а не заявленные.
    """

    def __init__(self, env: Any):
        """Внутренний помощник __init__. Параметры: env. Возвращает: результат."""
        self._env = env
        self.mode = TRAIN
        self.train_steps = 0
        self.eval_steps = 0

    def __getattr__(self, name: str) -> Any:
        """Внутренний помощник __getattr__. Параметры: name. Возвращает: Any."""
        return getattr(self.__dict__["_env"], name)

    def __deepcopy__(self, memo):
        """Внутренний помощник __deepcopy__. Параметры: memo. Возвращает: результат."""
        return self

    def __copy__(self):
        """Внутренний помощник __copy__. Параметры: нет. Возвращает: результат."""
        return self

    def reset(self, seed: int | None = None) -> Any:
        """Функция reset. Параметры: seed. Возвращает: Any."""
        return self._env.reset(seed)

    def step(self, action: int) -> Any:
        """Функция step. Параметры: action. Возвращает: Any."""
        if self.mode == EVAL:
            self.eval_steps += 1
        else:
            self.train_steps += 1
        return self._env.step(action)

    @property
    def steps(self) -> int:
        """Функция steps. Параметры: нет. Возвращает: int."""
        return self.train_steps + self.eval_steps


@dataclass
class Config:
    """Класс Config."""
    env: str = "forage"
    envs: tuple[str, ...] = ()
    population: int = 6
    generations: int = 10
    budget_steps: int = 5000
    eval_episodes: int = 20
    max_steps: int = 150
    obs_bins: int = 3
    types: tuple[str, ...] = ("small", "universal", "large")
    keep_ratio: float = 0.6
    min_population: int = 4
    min_types: int = 3
    workers: int = 4
    seed: int = 1
    checkpoint_dir: str = "checkpoints"
    eta: int = 3
    min_budget_steps: int = 0
    total_budget_steps: int = 0
    asha_rungs: int = 3
    asha_start_factor: int = 0
    asha_adaptive_eval: bool = True
    auto_env_spec: bool = True
    out_path: str = ""
    cache_path: str = ""
    reward_weights: tuple = ()
    reward_plugin: str = ""
    min_mean: float | None = None
    constraints: tuple = ()
    lagrange_lr: float = 0.1
    ray_address: str = ""
    worker_hosts: tuple = ()
    worker_token: str = ""
    worker_ca: str = ""
    worker_insecure: bool = False
    hard_constraints: bool = False

    bounds: dict = field(default_factory=lambda: {
        "epsilon": (0.02, 0.5),
        "alpha": (0.02, 0.6),
        "gamma": (0.5, 0.995),
        "lr": (1e-4, 1e-2),
    })
    sigma: dict = field(default_factory=lambda: {
        "epsilon": 0.08,
        "alpha": 0.05,
        "gamma": 0.03,
        "lr": 0.0008,
    })
    dqn_hidden: tuple[int, ...] = (64, 64)

    def clamp(self, key: str, value: float) -> float:
        """Функция clamp. Параметры: key, value. Возвращает: float."""
        lo, hi = self.bounds[key]
        return float(np.clip(value, lo, hi))


def default_genome(kind: str, cfg: Config, rng: np.random.Generator, randomize: bool = True) -> dict:
    """Функция default_genome. Параметры: kind, cfg, rng, randomize. Возвращает: dict."""
    if kind == "small":
        params = {"epsilon": 0.2, "alpha": 0.15, "gamma": 0.95, "lam": 0.7}
        if randomize:
            for key in ("epsilon", "alpha", "gamma"):
                params[key] = float(rng.uniform(*cfg.bounds[key]))
    elif kind == "universal":
        params = {"epsilon": 0.1, "alpha": 0.2, "gamma": 0.9,
                  "lr": 5e-4, "hidden": list(cfg.dqn_hidden), "n_step": 3}
        if randomize:
            params["lr"] = float(rng.uniform(*cfg.bounds["lr"]))
            params["gamma"] = float(rng.uniform(*cfg.bounds["gamma"]))
    elif kind == "large":
        params = {"lr": 3e-4, "gamma": 0.99, "clip": 0.2, "epochs": 4,
                  "minibatch": 64, "entropy": 0.01, "hidden": list(cfg.dqn_hidden)}
        if randomize:
            params["lr"] = float(rng.uniform(*cfg.bounds["lr"]))
            params["gamma"] = float(rng.uniform(*cfg.bounds["gamma"]))
    elif kind in ("dqn", "dqn_plus", "ppo"):
        params = {"lr": 5e-4, "gamma": 0.9, "hidden": list(cfg.dqn_hidden)}
        if kind == "ppo":
            params.update({"clip": 0.2, "epochs": 4, "minibatch": 64, "entropy": 0.01})
        if randomize:
            params["lr"] = float(rng.uniform(*cfg.bounds["lr"]))
            params["gamma"] = float(rng.uniform(*cfg.bounds["gamma"]))
    else:
        params = {"epsilon": 0.2, "alpha": 0.15, "gamma": 0.95}
        if randomize:
            for key in ("epsilon", "alpha", "gamma"):
                params[key] = float(rng.uniform(*cfg.bounds[key]))
    rules = []
    rule_params = {}
    if randomize:
        rules = [r for r in RULES if rng.random() < 0.4]
        for name in rules:
            if name in RULE_PARAMS:
                values = {}
                for key, default in RULE_PARAMS[name].items():
                    if key == "p":
                        values[key] = float(np.clip(default * rng.uniform(0.5, 2.0), 0.01, 0.6))
                    else:
                        values[key] = int(max(1, round(default * rng.uniform(0.5, 2.0))))
                rule_params[name] = values
    return {"type": kind, "params": params, "rules": rules, "rule_params": rule_params}


def crossover(a: dict, b: dict, cfg: Config, rng: np.random.Generator) -> dict:
    """Функция crossover. Параметры: a, b, cfg, rng. Возвращает: dict."""
    kind = a["type"] if rng.random() < 0.5 else b["type"]
    params = {}
    keys = set(a["params"]) | set(b["params"])
    for key in keys:
        if key == "hidden":
            params[key] = list(a["params"].get(key, b["params"].get(key, cfg.dqn_hidden)))
            continue
        base = a["params"].get(key, b["params"].get(key))
        other = b["params"].get(key, a["params"].get(key))
        if base is None:
            continue
        value = base if rng.random() < 0.5 else other
        if key in cfg.sigma:
            value = value + float(rng.normal(0, cfg.sigma[key]))
        if key in cfg.bounds:
            value = cfg.clamp(key, value)
        params[key] = value
    rules = set(a.get("rules", [])) | set(b.get("rules", []))
    rules = {r for r in rules if rng.random() > 0.25}
    if rng.random() < 0.3:
        rules.add(RULES[int(rng.integers(0, len(RULES)))])
    rules = sorted(rules)
    rule_params = {}
    for name in rules:
        source = a if rng.random() < 0.5 else b
        values = dict((source.get("rule_params") or {}).get(name, {}))
        if name in RULE_PARAMS and rng.random() < 0.5:
            for key, default in RULE_PARAMS[name].items():
                current = float(values.get(key, default))
                if key == "p":
                    values[key] = float(np.clip(current + rng.normal(0, 0.03), 0.01, 0.6))
                else:
                    values[key] = int(max(1, round(current + rng.normal(0, 1.5))))
        rule_params[name] = values
    return {"type": kind, "params": params, "rules": rules, "rule_params": rule_params}


def seed_runtime(seed: int) -> None:
    """Фиксирует все источники случайности до создания агента и среды."""
    import random
    random.seed(seed)
    np.random.seed(int(seed) % (2 ** 32))
    try:
        import torch
        torch.manual_seed(int(seed))
        torch.set_num_threads(1)
    except Exception:
        pass


NORM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "norm.json")
_NORMS: dict | None = None


def load_norms() -> dict:
    """Функция load_norms. Параметры: нет. Возвращает: dict."""
    global _NORMS
    if _NORMS is None:
        try:
            with open(NORM_PATH, encoding="utf-8") as fh:
                _NORMS = json.load(fh)
        except (OSError, ValueError):
            _NORMS = {}
    return _NORMS


def env_spec(name: str, cfg: "Config") -> dict:
    """Функция env_spec. Параметры: name, cfg. Возвращает: dict."""
    norms = load_norms().get(name, {})
    max_steps = int(cfg.max_steps)
    if getattr(cfg, "auto_env_spec", True) and "max_steps" in norms:
        max_steps = int(norms["max_steps"])
    return {
        "random": float(norms.get("random", 0.0)),
        "best": float(norms.get("best", 1.0)),
        "budget": int(cfg.budget_steps),
        "episodes": int(cfg.eval_episodes),
        "max_steps": max_steps,
    }


def score_one(genome: dict, cfg: "Config", name: str, spec: dict) -> dict:
    """Функция score_one. Параметры: genome, cfg, name, spec. Возвращает: dict."""
    seed_runtime(cfg.seed)
    base_env = make_env(name, int(spec["max_steps"]), getattr(cfg, "obs_bins", 3))
    weights = tuple(getattr(cfg, "reward_weights", ()) or ())
    if len(weights) > 1:
        base_env = WeightedReward(base_env, weights)
    reward_plugin = str(getattr(cfg, "reward_plugin", "") or "")
    if reward_plugin:
        from .plugins import apply_reward_plugin
        base_env = apply_reward_plugin(base_env, reward_plugin)
    env = CountingEnv(base_env)
    agent = make_learner(genome["type"], genome.get("params", {}), env,
                         genome.get("rules"), genome.get("rule_params"), cfg.seed)
    env.mode = TRAIN
    started = time.perf_counter()
    agent.fit(env, int(spec["budget"]), cfg.seed)
    train_time = time.perf_counter() - started
    train_steps = env.train_steps
    env.mode = EVAL
    seeds = [1000 + i for i in range(int(spec["episodes"]))]
    started = time.perf_counter()
    mean, std, cost = evaluate_costs(agent, env, seeds, int(spec["max_steps"]))
    eval_time = time.perf_counter() - started
    total_time = train_time + eval_time
    total_steps = int(env.steps)
    violated = False
    limit = getattr(cfg, "min_mean", None)
    if limit is not None and float(mean) < float(limit):
        violated = True
    violations = {}
    for metric, op, value in parse_constraints(getattr(cfg, "constraints", ())):
        current = {"mean": float(mean), "std": float(std),
                   "steps": float(train_steps), "cost": float(cost)}[metric]
        over = (value - current) if op in (">=", ">") else (current - value)
        if over > 0:
            violations[metric] = float(over)
    if violations and getattr(cfg, "hard_constraints", False):
        violated = True
    return {"mean": float(mean), "std": float(std),
            "train_steps": int(train_steps),
            "eval_steps": int(env.eval_steps),
            "steps": total_steps,
            "time_sec": float(total_time),
            "train_time_sec": float(train_time),
            "eval_time_sec": float(eval_time),
            "steps_per_sec": float(total_steps / total_time) if total_time > 0 else 0.0,
            "violated": violated,
            "violations": violations,
            "cost": float(cost)}


def parse_constraints(items) -> list[tuple[str, str, float]]:
    """Функция parse_constraints. Параметры: items. Возвращает: list[tuple[str, str, float]]."""
    parsed = []
    for item in items or ():
        text = str(item).strip()
        if not text:
            continue
        parts = text.replace(" ", "").split(":")
        if len(parts) != 3:
            raise ValueError("ограничение должно быть metric:op:value, получено %r" % text)
        metric, op, raw = parts
        if metric not in ("mean", "std", "steps", "cost"):
            raise ValueError("неизвестная метрика ограничения: %s" % metric)
        if op not in (">=", "<=", ">", "<"):
            raise ValueError("неизвестный оператор ограничения: %s" % op)
        parsed.append((metric, op, float(raw)))
    return parsed


def normalized(mean: float, name: str) -> float:
    """Функция normalized. Параметры: mean, name. Возвращает: float."""
    spec = load_norms().get(name, {})
    lo = float(spec.get("random", 0.0))
    hi = float(spec.get("best", lo + 1.0))
    span = hi - lo
    if span <= 1e-9:
        return 0.0
    return max(0.0, min(1.5, (float(mean) - lo) / span))


def score_worker(args: tuple[dict, Config]) -> dict:
    """Функция score_worker. Параметры: args. Возвращает: dict."""
    genome, cfg = args
    names = list(getattr(cfg, "envs", ()) or ()) or [cfg.env]
    try:
        per = {name: score_one(genome, cfg, name, env_spec(name, cfg)) for name in names}
        if len(names) == 1:
            out = dict(per[names[0]])
            out["per_env"] = per
            return out
        scored = {name: normalized(r["mean"], name) for name, r in per.items()}
        total_steps = sum(r["steps"] for r in per.values())
        total_time = sum(float(r.get("time_sec", 0.0) or 0.0) for r in per.values())
        return {"mean": 100.0 * float(np.mean(list(scored.values()))),
                "std": float(np.mean([r["std"] for r in per.values()])),
                "per_env": per,
                "normalized": scored,
                "train_steps": sum(r["train_steps"] for r in per.values()),
                "eval_steps": sum(r["eval_steps"] for r in per.values()),
                "steps": total_steps,
                "time_sec": total_time,
                "train_time_sec": sum(float(r.get("train_time_sec", 0.0) or 0.0)
                                      for r in per.values()),
                "eval_time_sec": sum(float(r.get("eval_time_sec", 0.0) or 0.0)
                                     for r in per.values()),
                "steps_per_sec": float(total_steps / total_time) if total_time > 0 else 0.0}
    except Exception as exc:
        return {"mean": NEG_INF, "std": 0.0,
                "train_steps": 0, "eval_steps": 0, "steps": 0,
                "time_sec": 0.0, "steps_per_sec": 0.0,
                "error": "%s: %s" % (type(exc).__name__, exc)}


def _ray_available() -> bool:
    """Внутренний помощник _ray_available. Параметры: нет. Возвращает: bool."""
    try:
        import ray  # noqa: F401
        return True
    except Exception:
        return False


def _score_ray(genomes: list[dict], cfg: Config, on_result=None) -> list[dict]:
    """Внутренний помощник _score_ray. Параметры: genomes, cfg, on_result. Возвращает: list[dict]."""
    import ray

    if not ray.is_initialized():
        address = str(getattr(cfg, "ray_address", "") or "")
        if address in ("auto", "local"):
            ray.init(ignore_reinit_error=True, log_to_driver=False)
        else:
            ray.init(address=address, ignore_reinit_error=True, log_to_driver=False)
    remote = ray.remote(score_worker)
    jobs = [(copy.deepcopy(g), cfg) for g in genomes]
    refs = [remote.remote(job) for job in jobs]
    index_by_ref = {ref: i for i, ref in enumerate(refs)}
    results: list[dict | None] = [None] * len(jobs)
    pending = list(refs)
    while pending:
        done, pending = ray.wait(pending, num_returns=1)
        for ref in done:
            i = index_by_ref[ref]
            try:
                results[i] = ray.get(ref)
            except Exception as exc:
                results[i] = {"mean": NEG_INF, "std": 0.0, "train_steps": 0,
                              "eval_steps": 0, "steps": 0, "error": str(exc)}
            if on_result is not None:
                on_result(i, results[i])
    fallback = {"mean": NEG_INF, "std": 0.0, "train_steps": 0, "eval_steps": 0, "steps": 0,
                "time_sec": 0.0, "steps_per_sec": 0.0}
    return [r if r else dict(fallback) for r in results]


def _post_score(host: str, payload: dict, timeout: float = 3600.0, token: str = "",
                ca_file: str = "", insecure: bool = False) -> dict:
    """Внутренний помощник _post_score. Параметры: host, payload, timeout, token, ca_file, insecure. Возвращает: dict."""
    import ssl
    import urllib.request
    scheme = "https" if (ca_file or insecure) else "http"
    url = "%s://%s/score" % (scheme, host)
    context = None
    if insecure:
        context = ssl._create_unverified_context()
    elif ca_file:
        context = ssl.create_default_context(cafile=ca_file)
    data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Token"] = token
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        return json.loads(response.read().decode("utf-8"))


def _score_http(genomes: list[dict], cfg: Config, hosts: list[str],
                workers: int, on_result=None) -> list[dict]:
    """Внутренний помощник _score_http. Параметры: genomes, cfg, hosts, workers, on_result. Возвращает: list[dict]."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = list(enumerate(genomes))
    results: list[dict | None] = [None] * len(genomes)
    config_dict = dict(cfg.__dict__)

    def run(item):
        """Функция run. Параметры: item. Возвращает: результат."""
        idx, genome = item
        host = hosts[idx % len(hosts)]
        try:
            result = _post_score(host, {"genome": genome, "config": config_dict},
                                 token=str(getattr(cfg, "worker_token", "") or ""),
                                 ca_file=str(getattr(cfg, "worker_ca", "") or ""),
                                 insecure=bool(getattr(cfg, "worker_insecure", False)))
        except Exception as exc:
            result = {"mean": NEG_INF, "std": 0.0, "train_steps": 0,
                      "eval_steps": 0, "steps": 0, "error": str(exc)}
        results[idx] = result
        if on_result is not None:
            on_result(idx, result)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        list(pool.map(run, jobs))
    fallback = {"mean": NEG_INF, "std": 0.0, "train_steps": 0, "eval_steps": 0, "steps": 0,
                "time_sec": 0.0, "steps_per_sec": 0.0}
    return [r if r else dict(fallback) for r in results]


def score_many(genomes: list[dict], cfg: Config, workers: int,
               on_result=None) -> list[dict]:
    """Функция score_many. Параметры: genomes, cfg, workers, on_result. Возвращает: list[dict]."""
    cache_path = str(getattr(cfg, "cache_path", "") or "")
    if cache_path:
        from .cache import get_cache, score_many_cached
        return score_many_cached(genomes, cfg, workers, get_cache(cache_path), on_result)
    return _score_many(genomes, cfg, workers, on_result)


def _score_many(genomes: list[dict], cfg: Config, workers: int,
                on_result=None) -> list[dict]:
    """Внутренний помощник _score_many. Параметры: genomes, cfg, workers, on_result. Возвращает: list[dict]."""
    hosts = [str(h).strip() for h in (getattr(cfg, "worker_hosts", ()) or ()) if str(h).strip()]
    if hosts:
        return _score_http(genomes, cfg, hosts, workers, on_result)
    address = str(getattr(cfg, "ray_address", "") or "")
    if address and _ray_available():
        try:
            return _score_ray(genomes, cfg, on_result)
        except Exception as exc:
            print("Ray недоступен (%s), считаю локальным пулом" % exc)
    jobs = [(copy.deepcopy(g), cfg) for g in genomes]
    results: list[dict | None] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(score_worker, job): i for i, job in enumerate(jobs)}
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:
                results[idx] = {"mean": NEG_INF, "std": 0.0,
                                "train_steps": 0, "eval_steps": 0, "steps": 0,
                                "error": str(exc)}
            if on_result is not None:
                on_result(idx, results[idx])
    fallback = {"mean": NEG_INF, "std": 0.0, "train_steps": 0, "eval_steps": 0, "steps": 0,
                "time_sec": 0.0, "steps_per_sec": 0.0}
    return [r if r else dict(fallback) for r in results]


def fitness_of(score: dict, multipliers: dict | None = None) -> float:
    """Функция fitness_of. Параметры: score, multipliers. Возвращает: float."""
    if score.get("violated"):
        return NEG_INF
    mean = float(score.get("mean", NEG_INF))
    if not math.isfinite(mean):
        return NEG_INF
    std = abs(float(score.get("std", 0.0) or 0.0))
    penalty = min(std / 100.0, 0.5)
    result = mean * (1.0 - penalty) if mean >= 0 else mean * (1.0 + penalty)
    if multipliers:
        extra = sum(float(multipliers.get(k, 0.0)) * float(v)
                    for k, v in (score.get("violations") or {}).items())
        result -= extra
    return result


def _steps(scores: list[dict]) -> tuple[int, int]:
    """Внутренний помощник _steps. Параметры: scores. Возвращает: tuple[int, int]."""
    train = sum(int(s.get("train_steps", 0) or 0) for s in scores)
    evaluation = sum(int(s.get("eval_steps", 0) or 0) for s in scores)
    return train, evaluation


def _write_json(path: str, payload: dict) -> None:
    """Внутренний помощник _write_json. Параметры: path, payload. Возвращает: None."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def _read_json(path: str) -> dict:
    """Внутренний помощник _read_json. Параметры: path. Возвращает: dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _rng_from_state(seed: int, state: dict | None) -> np.random.Generator:
    """Внутренний помощник _rng_from_state. Параметры: seed, state. Возвращает: np.random.Generator."""
    rng = np.random.default_rng(seed)
    if state:
        try:
            rng.bit_generator.state = state
        except Exception:
            pass
    return rng


class Evolution:
    """Класс Evolution."""
    def __init__(self, cfg: Config):
        """Внутренний помощник __init__. Параметры: cfg. Возвращает: результат."""
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.population: list[dict] = []
        self.scored_population: list[dict] = []
        self.scores: list[dict] = []
        self.log: list[dict] = []
        self.best: dict | None = None
        self.best_score = NEG_INF
        self.best_budget = 0
        self.phase = "init"
        self.checked: dict[str, int] = {}
        self.spent = {TRAIN: 0, EVAL: 0}
        self.multipliers: dict[str, float] = {}

    def init(self) -> None:
        """Функция init. Параметры: нет. Возвращает: None."""
        types = list(self.cfg.types)
        self.population = []
        for i in range(self.cfg.population):
            kind = types[i % len(types)]
            self.population.append(default_genome(kind, self.cfg, self.rng, randomize=True))
        self.scored_population = []
        self.scores = []
        self.phase = "search"

    def _fitness(self, score: dict) -> float:
        """Внутренний помощник _fitness. Параметры: score. Возвращает: float."""
        return fitness_of(score, self.multipliers)

    def update_multipliers(self, scores: list[dict]) -> None:
        """Функция update_multipliers. Параметры: scores. Возвращает: None."""
        metrics = {metric for metric, _op, _value in
                   parse_constraints(getattr(self.cfg, "constraints", ()))}
        if not metrics or not scores:
            return
        rate = float(getattr(self.cfg, "lagrange_lr", 0.1))
        for metric in metrics:
            total = sum(float((s.get("violations") or {}).get(metric, 0.0)) for s in scores)
            average = total / len(scores)
            self.multipliers[metric] = max(0.0, self.multipliers.get(metric, 0.0) + rate * average)

    def total_spent(self) -> int:
        """Функция total_spent. Параметры: нет. Возвращает: int."""
        return int(self.spent[TRAIN] + self.spent[EVAL])

    def _autosave_partial(self, partial: list[dict | None]) -> None:
        """Внутренний помощник _autosave_partial. Параметры: partial. Возвращает: None."""
        path = getattr(self.cfg, "out_path", "")
        if not path:
            return
        try:
            _write_json(path + ".partial.json", {
                "mode": "evolution-partial",
                "config": self.cfg.__dict__,
                "population": self.population,
                "scores": partial,
                "spent": dict(self.spent),
                "checked": dict(self.checked),
            })
        except Exception:
            pass

    def score_population(self) -> list[dict]:
        """Функция score_population. Параметры: нет. Возвращает: list[dict]."""
        partial: list[dict | None] = [None] * len(self.population)

        def on_result(idx: int, result: dict) -> None:
            """Функция on_result. Параметры: idx, result. Возвращает: None."""
            partial[idx] = result
            self._autosave_partial(partial)

        results = score_many(self.population, self.cfg, self.cfg.workers, on_result)
        train, evaluation = _steps(results)
        self.spent[TRAIN] += train
        self.spent[EVAL] += evaluation
        for genome in self.population:
            key = genome["type"]
            self.checked[key] = self.checked.get(key, 0) + 1
        self.scores = results
        self.scored_population = copy.deepcopy(self.population)
        return results

    def step(self, scores: list[dict] | None = None) -> None:
        """Функция step. Параметры: scores. Возвращает: None."""
        if not self.population:
            self.init()
        reused = False
        if scores is None:
            if self.scores and self.scored_population == self.population:
                scores = self.scores
                reused = True
            else:
                scores = self.score_population()
                reused = False

        fitness = [self._fitness(s) for s in scores]
        means = np.asarray([float(s.get("mean", NEG_INF)) for s in scores], dtype=float)
        finite = means[np.isfinite(means)]
        best_idx = int(np.argmax(means)) if finite.size else 0
        best_type = self.population[best_idx]["type"]
        if finite.size and float(means[best_idx]) > self.best_score:
            self.best_score = float(means[best_idx])
            self.best = copy.deepcopy(self.population[best_idx])
            self.best_budget = int(self.cfg.budget_steps)

        keep = max(self.cfg.min_population, int(np.ceil(len(self.population) * self.cfg.keep_ratio)))
        keep = min(keep, len(self.population))
        order = np.argsort(np.asarray(fitness))[::-1]
        survivors = [self.population[i] for i in order[:keep]]
        survivors_fit = [fitness[i] for i in order[:keep]]

        def tournament() -> dict:
            """Функция tournament. Параметры: нет. Возвращает: dict."""
            picks = [int(self.rng.integers(0, len(survivors))) for _ in range(3)]
            winner = max(picks, key=lambda i: survivors_fit[i])
            return survivors[winner]

        children: list[dict] = []
        while len(survivors) + len(children) < self.cfg.population:
            child = crossover(tournament(), tournament(), self.cfg, self.rng)
            children.append(child)

        alive = {g["type"] for g in survivors} | {g["type"] for g in children}
        missing = [t for t in self.cfg.types if t not in alive]
        if missing and len(children) >= len(missing) and len(alive) < self.cfg.min_types:
            for i, kind in enumerate(missing):
                children[-(i + 1)] = default_genome(kind, self.cfg, self.rng, randomize=True)

        self.population = survivors + children
        train, evaluation = _steps(scores)
        errors = sum(1 for s in scores if s.get("error"))
        timing = summarize_scores(scores)
        self.log.append({
            "gen": len(self.log) + 1,
            "best": float(finite.max()) if finite.size else NEG_INF,
            "mean": float(finite.mean()) if finite.size else NEG_INF,
            "worst": float(finite.min()) if finite.size else NEG_INF,
            "types": len({g["type"] for g in self.population}),
            "best_type": best_type,
            "genome_train_steps": train,
            "genome_eval_steps": evaluation,
            "genome_steps": train + evaluation,
            "genome_time_sec": timing["time_sec"],
            "genome_train_time_sec": timing["train_time_sec"],
            "genome_eval_time_sec": timing["eval_time_sec"],
            "steps_per_sec": timing["steps_per_sec"],
            "spent_train_steps": int(self.spent[TRAIN]),
            "spent_eval_steps": int(self.spent[EVAL]),
            "spent_steps": self.total_spent(),
            "budget_steps": int(self.cfg.budget_steps),
            "errors": errors,
            "reused_scores": reused,
        })
        self.update_multipliers(scores)

    def run(self, resume: bool = False) -> dict:
        """Функция run. Параметры: resume. Возвращает: dict."""
        if not resume or not self.population:
            self.init()
        else:
            self.phase = "search"
        stopped = "generations"
        for _ in range(self.cfg.generations):
            cap = int(getattr(self.cfg, "total_budget_steps", 0) or 0)
            if cap and self.total_spent() >= cap:
                stopped = "total_budget_steps"
                break
            self.step()
            out = getattr(self.cfg, "out_path", "")
            if out:
                try:
                    self.save(out)
                except Exception:
                    pass
        self.phase = "done"
        return {"best": self.best, "best_score": self.best_score,
                "best_budget_steps": self.best_budget,
                "log": self.log, "population": self.population,
                "scores": self.scores, "spent": dict(self.spent),
                "spent_steps": self.total_spent(),
                "checked": dict(self.checked), "phase": self.phase,
                "stopped": stopped}

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        _write_json(path, {
            "mode": "evolution", "config": self.cfg.__dict__,
            "population": self.population, "scored_population": self.scored_population,
            "scores": self.scores, "best": self.best,
            "best_score": self.best_score, "best_budget_steps": self.best_budget,
            "log": self.log, "phase": self.phase, "checked": self.checked,
            "spent": self.spent, "multipliers": self.multipliers,
            "rng_state": self.rng.bit_generator.state,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    @classmethod
    def load(cls, path: str) -> "Evolution":
        """Функция load. Параметры: path. Возвращает: 'Evolution'."""
        data = _read_json(path)
        if data.get("mode") == "hyperband":
            from .hyperband import Hyperband
            return Hyperband.load(path)
        if data.get("mode") == "asha":
            return ASHA.load(path)
        fields = Config.__dataclass_fields__
        cfg = Config(**{k: v for k, v in data.get("config", {}).items() if k in fields})
        evo = cls(cfg)
        evo.population = data.get("population") or []
        evo.scored_population = data.get("scored_population") or []
        evo.scores = data.get("scores") or []
        evo.log = data.get("log") or []
        evo.best = data.get("best")
        evo.best_score = float(data.get("best_score", NEG_INF))
        evo.best_budget = int(data.get("best_budget_steps", 0) or 0)
        evo.phase = data.get("phase") or "search"
        evo.checked = dict(data.get("checked") or {})
        spent = data.get("spent") or {}
        evo.spent = {TRAIN: int(spent.get(TRAIN, 0)), EVAL: int(spent.get(EVAL, 0))}
        evo.multipliers = {str(k): float(v) for k, v in (data.get("multipliers") or {}).items()}
        evo.rng = _rng_from_state(cfg.seed, data.get("rng_state"))
        return evo


class ASHA:
    """Successive halving: растущие бюджеты и отсев 1/eta на каждой ступени."""

    def __init__(self, cfg: Config, fractions: tuple[float, ...] | None = None):
        """Внутренний помощник __init__. Параметры: cfg, fractions. Возвращает: результат."""
        self.cfg = cfg
        self.fractions = fractions
        self.log: list[dict] = []
        self.best: dict | None = None
        self.best_score = NEG_INF
        self.best_budget = 0
        self.candidates: list[dict] = []
        self.rung = 0
        self.phase = "init"
        self.checked: dict[str, int] = {}
        self.spent = {TRAIN: 0, EVAL: 0}
        self.rng = np.random.default_rng(cfg.seed)

    def schedule(self) -> list[int]:
        """Функция schedule. Параметры: нет. Возвращает: list[int]."""
        cfg = self.cfg
        top = max(1, int(cfg.budget_steps))
        eta = max(2, int(cfg.eta))
        floor = int(cfg.min_budget_steps or 0)
        budgets: list[int] = []
        if self.fractions:
            for fraction in self.fractions:
                budgets.append(max(1, int(top * float(fraction))))
        elif floor > 0 and floor < top:
            budget = floor
            while budget < top:
                budgets.append(budget)
                budget *= eta
            budgets.append(top)
        else:
            rungs = max(1, int(cfg.asha_rungs))
            floor = max(1, top // (eta ** (rungs - 1)))
            budget = floor
            for _ in range(rungs):
                budgets.append(min(budget, top))
                budget *= eta
            budgets[-1] = top
        cleaned: list[int] = []
        for budget in budgets:
            if not cleaned or budget > cleaned[-1]:
                cleaned.append(budget)
        return cleaned or [top]

    def _init_candidates(self) -> None:
        """Внутренний помощник _init_candidates. Параметры: нет. Возвращает: None."""
        types = list(self.cfg.types)
        factor = max(1, int(getattr(self.cfg, "asha_start_factor", 0) or 0))
        if factor <= 1:
            factor = max(2, int(getattr(self.cfg, "eta", 3) or 3))
        count = max(int(self.cfg.population), int(self.cfg.population) * factor)
        self.candidates = [default_genome(types[i % len(types)], self.cfg, self.rng, True)
                           for i in range(count)]
        self.rung = 0
        self.phase = "halving"

    def rung_config(self, budget: int) -> Config:
        """Конфиг ступени: маленький бюджет — меньше эпизодов оценки."""
        episodes = int(self.cfg.eval_episodes)
        if getattr(self.cfg, "asha_adaptive_eval", False):
            top = max(1, int(self.cfg.budget_steps))
            scaled = int(math.ceil(episodes * max(budget, 1) / top))
            episodes = max(2, min(episodes, scaled))
        return Config(**{**self.cfg.__dict__, "budget_steps": int(budget),
                         "eval_episodes": episodes})

    def total_spent(self) -> int:
        """Функция total_spent. Параметры: нет. Возвращает: int."""
        return int(self.spent[TRAIN] + self.spent[EVAL])

    def run(self, resume: bool = False) -> dict:
        """Функция run. Параметры: resume. Возвращает: dict."""
        budgets = self.schedule()
        if not resume or not self.candidates:
            self._init_candidates()
        else:
            self.phase = "halving"
        eta = max(2, int(self.cfg.eta))
        stopped = "rungs"
        while self.rung < len(budgets):
            cap = int(getattr(self.cfg, "total_budget_steps", 0) or 0)
            if cap and self.total_spent() >= cap:
                stopped = "total_budget_steps"
                break
            budget = budgets[self.rung]
            sub = self.rung_config(budget)
            scores = score_many(self.candidates, sub, self.cfg.workers)
            train, evaluation = _steps(scores)
            self.spent[TRAIN] += train
            self.spent[EVAL] += evaluation
            for genome in self.candidates:
                key = genome["type"]
                self.checked[key] = self.checked.get(key, 0) + 1

            means = np.asarray([float(s.get("mean", NEG_INF)) for s in scores], dtype=float)
            finite = means[np.isfinite(means)]
            last = self.rung == len(budgets) - 1
            keep = 1 if last else max(1, int(math.ceil(len(self.candidates) / eta)))
            keep = min(keep, len(self.candidates))

            order = np.argsort(np.asarray([fitness_of(s) for s in scores]))[::-1]
            survivors = [self.candidates[i] for i in order[:keep]]
            if finite.size:
                best_idx = int(np.argmax(means))
                if float(means[best_idx]) > self.best_score:
                    self.best_score = float(means[best_idx])
                    self.best = copy.deepcopy(self.candidates[best_idx])
                    self.best_budget = budget

            timing = summarize_scores(scores)
            self.log.append({
                "budget": budget,
                "best": float(finite.max()) if finite.size else NEG_INF,
                "mean": float(finite.mean()) if finite.size else NEG_INF,
                "kept": keep,
                "candidates": len(self.candidates),
                "genome_train_steps": train,
                "genome_eval_steps": evaluation,
                "genome_steps": train + evaluation,
                "genome_time_sec": timing["time_sec"],
                "genome_train_time_sec": timing["train_time_sec"],
                "genome_eval_time_sec": timing["eval_time_sec"],
                "steps_per_sec": timing["steps_per_sec"],
                "spent_train_steps": int(self.spent[TRAIN]),
                "spent_eval_steps": int(self.spent[EVAL]),
                "spent_steps": self.total_spent(),
                "errors": sum(1 for s in scores if s.get("error")),
            })
            self.candidates = survivors
            self.rung += 1
        self.phase = "done"
        return {"best": self.best, "best_score": self.best_score,
                "best_budget_steps": self.best_budget,
                "log": self.log, "population": self.candidates,
                "scores": [], "spent": dict(self.spent),
                "spent_steps": self.total_spent(), "rung": self.rung,
                "checked": dict(self.checked), "phase": self.phase,
                "stopped": stopped}

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        _write_json(path, {
            "mode": "asha", "config": self.cfg.__dict__,
            "candidates": self.candidates, "population": self.candidates,
            "best": self.best, "best_score": self.best_score,
            "best_budget_steps": self.best_budget,
            "log": self.log, "rung": self.rung, "phase": self.phase,
            "checked": self.checked, "spent": self.spent,
            "fractions": list(self.fractions) if self.fractions else None,
            "rng_state": self.rng.bit_generator.state,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    @classmethod
    def load(cls, path: str) -> "ASHA":
        """Функция load. Параметры: path. Возвращает: 'ASHA'."""
        data = _read_json(path)
        fields = Config.__dataclass_fields__
        cfg = Config(**{k: v for k, v in data.get("config", {}).items() if k in fields})
        fractions = data.get("fractions")
        asha = cls(cfg, tuple(float(f) for f in fractions) if fractions else None)
        asha.candidates = data.get("candidates") or data.get("population") or []
        asha.log = data.get("log") or []
        asha.best = data.get("best")
        asha.best_score = float(data.get("best_score", NEG_INF))
        asha.best_budget = int(data.get("best_budget_steps", 0) or 0)
        asha.rung = int(data.get("rung", 0) or 0)
        asha.phase = data.get("phase") or "halving"
        asha.checked = dict(data.get("checked") or {})
        spent = data.get("spent") or {}
        asha.spent = {TRAIN: int(spent.get(TRAIN, 0)), EVAL: int(spent.get(EVAL, 0))}
        asha.rng = _rng_from_state(cfg.seed, data.get("rng_state"))
        return asha
