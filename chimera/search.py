import copy
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chimera_types.core import StepResult, evaluate
from chimera_types.envs import ForageEnv, GymEnvAdapter
from chimera_types.rules import PARAMS as RULE_PARAMS
from chimera_types.rules import RULES
from chimera_types.types import make_learner

NEG_INF = float("-inf")
TRAIN = "train"
EVAL = "eval"


def make_env(name: str, max_steps: int = 150):
    if name == "forage":
        return ForageEnv(max_steps=max_steps)
    if name.startswith("gym:"):
        import gymnasium as gym
        return GymEnvAdapter(gym.make(name[4:]), max_steps=max_steps)
    gym_names = {
        "cartpole": "CartPole-v1",
        "mountaincar": "MountainCar-v0",
        "acrobot": "Acrobot-v1",
        "frozenlake": "FrozenLake-v1",
    }
    if name in gym_names:
        import gymnasium as gym
        return GymEnvAdapter(gym.make(gym_names[name]), max_steps=max_steps)
    raise ValueError("неизвестная среда: %s (для gymnasium используйте gym:EnvId)" % name)


class WeightedReward:
    def __init__(self, env, weights):
        self.env = env
        self.weights = np.asarray(weights, dtype=float)
        self.n_actions = env.n_actions
        self.n_states = getattr(env, 'n_states', 0)
        self.discrete_obs = getattr(env, 'discrete_obs', False)
        self.name = getattr(env, 'name', '')

    def reset(self, seed=None):
        return self.env.reset(seed)

    def step(self, action):
        result = self.env.step(action)
        reward = result.reward
        if isinstance(reward, (list, tuple, np.ndarray)):
            vector = np.asarray(reward, dtype=float).ravel()
            size = min(vector.size, self.weights.size)
            reward = float(np.dot(self.weights[:size], vector[:size]))
        return StepResult(result.obs, float(reward), result.done, result.truncated)

    def obs_to_index(self, obs):
        return self.env.obs_to_index(obs)


class CountingEnv:
    """Прозрачный прокси среды: считает шаги на обучение и на оценку.

    Нужен для честного бюджета: агенты и `evaluate` не знают о счётчике,
    а мы получаем фактические шаги среды, а не заявленные.
    """

    def __init__(self, env: Any):
        self._env = env
        self.mode = TRAIN
        self.train_steps = 0
        self.eval_steps = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_env"], name)

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def reset(self, seed: int | None = None) -> Any:
        return self._env.reset(seed)

    def step(self, action: int) -> Any:
        if self.mode == EVAL:
            self.eval_steps += 1
        else:
            self.train_steps += 1
        return self._env.step(action)

    @property
    def steps(self) -> int:
        return self.train_steps + self.eval_steps


@dataclass
class Config:
    env: str = "forage"
    envs: tuple[str, ...] = ()
    population: int = 6
    generations: int = 10
    budget_steps: int = 5000
    eval_episodes: int = 20
    max_steps: int = 150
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
    reward_weights: tuple = ()
    min_mean: float | None = None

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
        lo, hi = self.bounds[key]
        return float(np.clip(value, lo, hi))


def default_genome(kind: str, cfg: Config, rng: np.random.Generator, randomize: bool = True) -> dict:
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
    global _NORMS
    if _NORMS is None:
        try:
            with open(NORM_PATH, encoding="utf-8") as fh:
                _NORMS = json.load(fh)
        except (OSError, ValueError):
            _NORMS = {}
    return _NORMS


def env_spec(name: str, cfg: "Config") -> dict:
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
    seed_runtime(cfg.seed)
    base_env = make_env(name, int(spec["max_steps"]))
    weights = tuple(getattr(cfg, "reward_weights", ()) or ())
    if len(weights) > 1:
        base_env = WeightedReward(base_env, weights)
    env = CountingEnv(base_env)
    agent = make_learner(genome["type"], genome.get("params", {}), env,
                         genome.get("rules"), genome.get("rule_params"), cfg.seed)
    env.mode = TRAIN
    agent.fit(env, int(spec["budget"]), cfg.seed)
    train_steps = env.train_steps
    env.mode = EVAL
    seeds = [1000 + i for i in range(int(spec["episodes"]))]
    mean, std = evaluate(agent, env, seeds, int(spec["max_steps"]))
    violated = False
    limit = getattr(cfg, "min_mean", None)
    if limit is not None and float(mean) < float(limit):
        violated = True
    return {"mean": float(mean), "std": float(std),
            "train_steps": int(train_steps),
            "eval_steps": int(env.eval_steps),
            "steps": int(env.steps),
            "violated": violated}


def normalized(mean: float, name: str) -> float:
    spec = load_norms().get(name, {})
    lo = float(spec.get("random", 0.0))
    hi = float(spec.get("best", lo + 1.0))
    span = hi - lo
    if span <= 1e-9:
        return 0.0
    return max(0.0, min(1.5, (float(mean) - lo) / span))


def score_worker(args: tuple[dict, Config]) -> dict:
    genome, cfg = args
    names = list(getattr(cfg, "envs", ()) or ()) or [cfg.env]
    try:
        per = {name: score_one(genome, cfg, name, env_spec(name, cfg)) for name in names}
        if len(names) == 1:
            out = dict(per[names[0]])
            out["per_env"] = per
            return out
        scored = {name: normalized(r["mean"], name) for name, r in per.items()}
        return {"mean": 100.0 * float(np.mean(list(scored.values()))),
                "std": float(np.mean([r["std"] for r in per.values()])),
                "per_env": per,
                "normalized": scored,
                "train_steps": sum(r["train_steps"] for r in per.values()),
                "eval_steps": sum(r["eval_steps"] for r in per.values()),
                "steps": sum(r["steps"] for r in per.values())}
    except Exception as exc:
        return {"mean": NEG_INF, "std": 0.0,
                "train_steps": 0, "eval_steps": 0, "steps": 0,
                "error": "%s: %s" % (type(exc).__name__, exc)}


def score_many(genomes: list[dict], cfg: Config, workers: int,
               on_result=None) -> list[dict]:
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
    fallback = {"mean": NEG_INF, "std": 0.0, "train_steps": 0, "eval_steps": 0, "steps": 0}
    return [r if r else dict(fallback) for r in results]


def fitness_of(score: dict) -> float:
    if score.get("violated"):
        return NEG_INF
    mean = float(score.get("mean", NEG_INF))
    if not math.isfinite(mean):
        return NEG_INF
    std = abs(float(score.get("std", 0.0) or 0.0))
    penalty = min(std / 100.0, 0.5)
    if mean >= 0:
        return mean * (1.0 - penalty)
    return mean * (1.0 + penalty)


def _steps(scores: list[dict]) -> tuple[int, int]:
    train = sum(int(s.get("train_steps", 0) or 0) for s in scores)
    evaluation = sum(int(s.get("eval_steps", 0) or 0) for s in scores)
    return train, evaluation


def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _rng_from_state(seed: int, state: dict | None) -> np.random.Generator:
    rng = np.random.default_rng(seed)
    if state:
        try:
            rng.bit_generator.state = state
        except Exception:
            pass
    return rng


class Evolution:
    def __init__(self, cfg: Config):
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

    def init(self) -> None:
        types = list(self.cfg.types)
        self.population = []
        for i in range(self.cfg.population):
            kind = types[i % len(types)]
            self.population.append(default_genome(kind, self.cfg, self.rng, randomize=True))
        self.scored_population = []
        self.scores = []
        self.phase = "search"

    def _fitness(self, score: dict) -> float:
        return fitness_of(score)

    def total_spent(self) -> int:
        return int(self.spent[TRAIN] + self.spent[EVAL])

    def _autosave_partial(self, partial: list[dict | None]) -> None:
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
        partial: list[dict | None] = [None] * len(self.population)

        def on_result(idx: int, result: dict) -> None:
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
            "spent_train_steps": int(self.spent[TRAIN]),
            "spent_eval_steps": int(self.spent[EVAL]),
            "spent_steps": self.total_spent(),
            "budget_steps": int(self.cfg.budget_steps),
            "errors": errors,
            "reused_scores": reused,
        })

    def run(self, resume: bool = False) -> dict:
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
        _write_json(path, {
            "mode": "evolution", "config": self.cfg.__dict__,
            "population": self.population, "scored_population": self.scored_population,
            "scores": self.scores, "best": self.best,
            "best_score": self.best_score, "best_budget_steps": self.best_budget,
            "log": self.log, "phase": self.phase, "checked": self.checked,
            "spent": self.spent,
            "rng_state": self.rng.bit_generator.state,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    @classmethod
    def load(cls, path: str) -> "Evolution":
        data = _read_json(path)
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
        evo.rng = _rng_from_state(cfg.seed, data.get("rng_state"))
        return evo


class ASHA:
    """Successive halving: растущие бюджеты и отсев 1/eta на каждой ступени."""

    def __init__(self, cfg: Config, fractions: tuple[float, ...] | None = None):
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
        return int(self.spent[TRAIN] + self.spent[EVAL])

    def run(self, resume: bool = False) -> dict:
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

            self.log.append({
                "budget": budget,
                "best": float(finite.max()) if finite.size else NEG_INF,
                "mean": float(finite.mean()) if finite.size else NEG_INF,
                "kept": keep,
                "candidates": len(self.candidates),
                "genome_train_steps": train,
                "genome_eval_steps": evaluation,
                "genome_steps": train + evaluation,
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
