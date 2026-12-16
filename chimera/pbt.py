"""Population Based Training для Chimera."""

import copy
import time
import types as _types

import numpy as np

from chimera_types.core import evaluate
from chimera_types.rules import PARAMS as RULE_PARAMS
from chimera_types.types import make_learner

from .search import (Config, CountingEnv, TRAIN, EVAL, default_genome,
                     fitness_of, make_env, seed_runtime)


def _module_paths(obj, path=(), depth=4):
    """Внутренний помощник _module_paths. Параметры: obj, path, depth. Возвращает: результат."""
    found = []
    if depth <= 0 or not hasattr(obj, "__dict__"):
        return found
    for name, value in vars(obj).items():
        here = path + (name,)
        if isinstance(value, _types.ModuleType):
            found.append(here)
        elif (not isinstance(value, (str, int, float, bool, bytes, list, dict, tuple, set,
                                     type(None), np.ndarray))
              and hasattr(value, "__dict__")):
            found.extend(_module_paths(value, here, depth - 1))
    return found


def _clone(agent):
    """Внутренний помощник _clone. Параметры: agent. Возвращает: результат."""
    paths = _module_paths(agent)
    saved = []
    for path in paths:
        owner = agent
        for name in path[:-1]:
            owner = getattr(owner, name)
        saved.append((path, getattr(owner, path[-1])))
        setattr(owner, path[-1], None)
    try:
        clone = copy.deepcopy(agent)
    finally:
        for path, value in saved:
            owner = agent
            for name in path[:-1]:
                owner = getattr(owner, name)
            setattr(owner, path[-1], value)
    for path, value in saved:
        owner = clone
        for name in path[:-1]:
            owner = getattr(owner, name)
        setattr(owner, path[-1], value)
    return clone


def _mutate(genome: dict, cfg: Config, rng: np.random.Generator) -> None:
    """Внутренний помощник _mutate. Параметры: genome, cfg, rng. Возвращает: None."""
    for key, value in list(genome["params"].items()):
        if key == "hidden":
            continue
        if key in cfg.sigma and rng.random() < 0.5:
            genome["params"][key] = float(value) + float(rng.normal(0, cfg.sigma[key]))
        if key in cfg.bounds:
            genome["params"][key] = cfg.clamp(key, genome["params"][key])
    params = genome.setdefault("rule_params", {})
    for name in genome.get("rules", []):
        if name not in RULE_PARAMS:
            continue
        values = dict(params.get(name, {}))
        if rng.random() < 0.5:
            for key, default in RULE_PARAMS[name].items():
                current = float(values.get(key, default))
                if key == "p":
                    values[key] = float(np.clip(current + rng.normal(0, 0.03), 0.01, 0.6))
                else:
                    values[key] = int(max(1, round(current + rng.normal(0, 1.5))))
        params[name] = values


def _measure(agent, cfg: Config, seed: int, name: str) -> dict:
    """Внутренний помощник _measure. Параметры: agent, cfg, seed, name. Возвращает: dict."""
    env = CountingEnv(make_env(name, cfg.max_steps))
    env.mode = EVAL
    seeds = [1000 + i for i in range(cfg.eval_episodes)]
    started = time.perf_counter()
    mean, std = evaluate(agent, env, seeds, cfg.max_steps)
    elapsed = time.perf_counter() - started
    return {"mean": float(mean), "std": float(std),
            "eval_steps": int(env.eval_steps), "eval_time_sec": float(elapsed)}


def _apply_params(agent, params: dict) -> None:
    """Внутренний помощник _apply_params. Параметры: agent, params. Возвращает: None."""
    inner = getattr(agent, "base", agent)
    p = getattr(inner, "p", None)
    if isinstance(p, dict):
        for key, value in params.items():
            if key == "hidden":
                continue
            if key in p:
                p[key] = value
    opt = getattr(inner, "opt", None)
    if opt is not None and "lr" in params:
        for group in opt.param_groups:
            group["lr"] = float(params["lr"])


def run_pbt(cfg: Config, rounds: int = 6, steps_per_round: int = 500,
            population: int = 6, seed: int = 1) -> dict:
    """Функция run_pbt. Параметры: cfg, rounds, steps_per_round, population, seed. Возвращает: dict."""
    rng = np.random.default_rng(seed)
    env_name = cfg.env
    agents, genomes, scores = [], [], []
    half = max(1, population // 2)

    for i in range(population):
        kind = cfg.types[i % len(cfg.types)]
        genome = default_genome(kind, cfg, rng, randomize=(i > 0))
        agent = make_learner(genome["type"], genome["params"],
                             CountingEnv(make_env(env_name, cfg.max_steps)),
                             genome.get("rules"), genome.get("rule_params"), seed + i)
        agents.append(agent)
        genomes.append(genome)
        scores.append({"mean": float("-inf"), "std": 0.0})

    log = []
    best_genome = None
    best_fitness = float("-inf")
    best_score = float("-inf")
    best_std = 0.0
    total_steps = 0
    total_time = 0.0

    for rnd in range(rounds):
        seed_runtime(seed + rnd * 1000)
        round_steps = 0
        round_time = 0.0
        for i in range(population):
            env = CountingEnv(make_env(env_name, cfg.max_steps))
            env.mode = TRAIN
            started = time.perf_counter()
            agents[i].fit(env, int(steps_per_round), seed + rnd * 1000 + i)
            fit_time = time.perf_counter() - started
            measured = _measure(agents[i], cfg, seed + i, env_name)
            measured["train_steps"] = int(env.train_steps)
            measured["train_time_sec"] = float(fit_time)
            measured["time_sec"] = float(fit_time + measured["eval_time_sec"])
            measured["steps"] = measured["train_steps"] + measured["eval_steps"]
            scores[i] = measured
            round_steps += measured["steps"]
            round_time += measured["time_sec"]
        total_steps += round_steps
        total_time += round_time

        fitness = [fitness_of(s) for s in scores]
        order = sorted(range(population), key=lambda idx: -fitness[idx])
        top = order[0]
        if fitness[top] > best_fitness:
            best_fitness = fitness[top]
            best_genome = copy.deepcopy(genomes[top])
            best_score = float(scores[top]["mean"])
            best_std = float(scores[top]["std"])
        log.append({"round": rnd + 1, "best": round(float(fitness[top]), 1),
                    "mean": round(float(np.mean(fitness)), 1),
                    "best_type": genomes[top]["type"],
                    "genome_steps": round_steps,
                    "genome_time_sec": round(round_time, 6),
                    "steps_per_sec": (round_steps / round_time) if round_time > 0 else 0.0,
                    "spent_steps": total_steps})

        elite_agents = [_clone(agents[i]) for i in order[:half]]
        elite_genomes = [copy.deepcopy(genomes[i]) for i in order[:half]]
        for pos in range(half, population):
            src = pos % half
            agents[pos] = _clone(elite_agents[src])
            genomes[pos] = copy.deepcopy(elite_genomes[src])
            _mutate(genomes[pos], cfg, rng)
            _apply_params(agents[pos], genomes[pos]["params"])

    return {"best": best_genome, "best_score": best_score, "best_std": best_std,
            "best_fitness": best_fitness, "rounds": rounds, "log": log,
            "spent_steps": total_steps, "time_sec": total_time}
