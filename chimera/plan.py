"""Детерминированный план запуска (--dry-run): сиды, оценки объёма и отпечаток плана."""

import hashlib
import json
import math

from .search import ASHA, Config, env_spec
from .seeds import parse_seeds


def _env_names(cfg: Config) -> list[str]:
    """Внутренний помощник _env_names. Параметры: cfg. Возвращает: list[str]."""
    return list(getattr(cfg, "envs", ()) or ()) or [cfg.env]


def _per_individual_cost(cfg: Config, budget: int, episodes: int) -> dict:
    """Внутренний помощник _per_individual_cost. Параметры: cfg, budget, episodes. Возвращает: dict."""
    names = _env_names(cfg)
    train = 0
    evaluation = 0
    max_steps_by_env = {}
    for name in names:
        spec = env_spec(name, cfg)
        max_steps = int(spec["max_steps"])
        max_steps_by_env[name] = max_steps
        train += int(budget)
        evaluation += int(episodes) * max_steps
    return {"train": train, "eval": evaluation, "total": train + evaluation,
            "max_steps_by_env": max_steps_by_env, "envs": names}


def _evolution_estimate(cfg: Config) -> dict:
    """Внутренний помощник _evolution_estimate. Параметры: cfg. Возвращает: dict."""
    gens = max(1, int(cfg.generations))
    pop = max(1, int(cfg.population))
    unit = _per_individual_cost(cfg, cfg.budget_steps, cfg.eval_episodes)
    individuals = gens * pop
    return {"individuals": individuals, "train_steps": individuals * unit["train"],
            "eval_steps": individuals * unit["eval"],
            "total_steps": individuals * unit["total"],
            "max_steps_by_env": unit["max_steps_by_env"],
            "detail": {"generations": gens, "population": pop,
                       "per_individual": unit}}


def _asha_estimate(cfg: Config) -> dict:
    """Внутренний помощник _asha_estimate. Параметры: cfg. Возвращает: dict."""
    asha = ASHA(cfg)
    budgets = asha.schedule()
    eta = max(2, int(cfg.eta))
    factor = max(1, int(getattr(cfg, "asha_start_factor", 0) or 0))
    if factor <= 1:
        factor = max(2, eta)
    count = max(int(cfg.population), int(cfg.population) * factor)
    total_train = 0
    total_eval = 0
    individuals = 0
    rungs = []
    for index, budget in enumerate(budgets):
        sub = asha.rung_config(budget)
        unit = _per_individual_cost(cfg, budget, sub.eval_episodes)
        last = index == len(budgets) - 1
        keep = 1 if last else max(1, int(math.ceil(count / eta)))
        keep = min(keep, count)
        rungs.append({"budget": int(budget), "episodes": int(sub.eval_episodes),
                      "candidates": int(count), "kept": int(keep),
                      "steps": int(count * unit["total"])})
        individuals += count
        total_train += count * unit["train"]
        total_eval += count * unit["eval"]
        count = keep
    return {"individuals": individuals, "train_steps": total_train,
            "eval_steps": total_eval, "total_steps": total_train + total_eval,
            "max_steps_by_env": _per_individual_cost(cfg, cfg.budget_steps, cfg.eval_episodes)["max_steps_by_env"],
            "detail": {"eta": eta, "rungs": rungs}}


def _hyperband_estimate(cfg: Config, eta: int | None = None, max_configs: int | None = None) -> dict:
    """Внутренний помощник _hyperband_estimate. Параметры: cfg, eta, max_configs. Возвращает: dict."""
    from .hyperband import Hyperband

    hb = Hyperband(cfg, eta=eta, max_configs=max_configs)
    specs = hb.brackets_spec()
    total_train = 0
    total_eval = 0
    individuals = 0
    brackets = []
    for spec in specs:
        steps = 0
        for rung in spec["rungs"]:
            sub = hb.rung_config(rung["budget"])
            unit = _per_individual_cost(cfg, rung["budget"], sub.eval_episodes)
            count = int(rung["configs"])
            individuals += count
            total_train += count * unit["train"]
            total_eval += count * unit["eval"]
            steps += count * unit["total"]
        brackets.append({"bracket": spec["bracket"], "configs": spec["configs"],
                         "rungs": len(spec["rungs"]), "steps": int(steps)})
    return {"individuals": individuals, "train_steps": total_train,
            "eval_steps": total_eval, "total_steps": total_train + total_eval,
            "max_steps_by_env": _per_individual_cost(cfg, cfg.budget_steps, cfg.eval_episodes)["max_steps_by_env"],
            "detail": {"eta": hb.eta, "max_configs": hb.max_configs,
                       "brackets": brackets}}


def _pbt_estimate(cfg: Config, rounds: int, steps_per_round: int, population: int) -> dict:
    """Внутренний помощник _pbt_estimate. Параметры: cfg, rounds, steps_per_round, population. Возвращает: dict."""
    unit = _per_individual_cost(cfg, steps_per_round, cfg.eval_episodes)
    individuals = max(1, int(rounds)) * max(1, int(population))
    return {"individuals": individuals, "train_steps": individuals * unit["train"],
            "eval_steps": individuals * unit["eval"],
            "total_steps": individuals * unit["total"],
            "max_steps_by_env": unit["max_steps_by_env"],
            "detail": {"rounds": int(rounds), "steps_per_round": int(steps_per_round),
                       "population": int(population), "per_individual": unit}}


def seed_plan(cfg: Config, mode: str = "evolution", seeds=None,
              pbt_rounds: int = 6, pbt_steps_per_round: int = 500,
              hyperband_eta: int | None = None,
              hyperband_max_configs: int | None = None) -> dict:
    """Строит детерминированный план: сиды, оценка шагов и отпечаток."""
    parsed = parse_seeds(seeds) if seeds else (int(cfg.seed),)
    per_seed_plans = []
    estimates = []
    for seed in parsed:
        if mode == "asha":
            estimate = _asha_estimate(cfg)
        elif mode == "hyperband":
            estimate = _hyperband_estimate(cfg, eta=hyperband_eta,
                                           max_configs=hyperband_max_configs)
        elif mode == "pbt":
            estimate = _pbt_estimate(cfg, pbt_rounds, pbt_steps_per_round, cfg.population)
        else:
            estimate = _evolution_estimate(cfg)
        estimates.append(estimate)
        per_seed_plans.append({
            "seed": int(seed),
            "init_seed": int(seed),
            "eval_seeds": [1000 + i for i in range(int(cfg.eval_episodes))],
            "estimated_steps": int(estimate["total_steps"]),
        })
    total = {
        "runs": len(parsed),
        "individuals": sum(int(e["individuals"]) for e in estimates),
        "train_steps": sum(int(e["train_steps"]) for e in estimates),
        "eval_steps": sum(int(e["eval_steps"]) for e in estimates),
        "total_steps": sum(int(e["total_steps"]) for e in estimates),
    }
    plan = {
        "mode": mode,
        "env": cfg.env,
        "envs": _env_names(cfg),
        "budget_steps": int(cfg.budget_steps),
        "eval_episodes": int(cfg.eval_episodes),
        "max_steps": int(cfg.max_steps),
        "types": list(cfg.types),
        "seeds": [int(s) for s in parsed],
        "seed_plan": per_seed_plans,
        "totals": total,
        "estimate": estimates[0] if estimates else {},
        "budget_limit_steps": int(getattr(cfg, "total_budget_steps", 0) or 0),
        "dry_run": True,
    }
    canonical = json.dumps(plan, ensure_ascii=False, sort_keys=True, default=str)
    plan["digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return plan


def format_plan(plan: dict) -> str:
    """Функция format_plan. Параметры: plan. Возвращает: str."""
    totals = plan.get("totals") or {}
    lines = [
        "План запуска (dry-run): режим %s, среда %s"
        % (plan.get("mode"), ", ".join(plan.get("envs") or [plan.get("env")])),
        "  бюджет особи: %d шагов, эпизодов оценки: %d, max_steps: %d"
        % (plan.get("budget_steps", 0), plan.get("eval_episodes", 0),
           plan.get("max_steps", 0)),
        "  типы: %s" % ", ".join(plan.get("types") or []),
        "  сиды: %s" % ", ".join(str(s) for s in plan.get("seeds") or []),
        "  прогонов: %d, особей: %d" % (totals.get("runs", 0), totals.get("individuals", 0)),
        "  оценка шагов: обучение %d, оценка %d, всего %d"
        % (totals.get("train_steps", 0), totals.get("eval_steps", 0),
           totals.get("total_steps", 0)),
    ]
    if plan.get("budget_limit_steps"):
        lines.append("  лимит бюджета: %d шагов" % plan["budget_limit_steps"])
    lines.append("  отпечаток плана: %s" % plan.get("digest", ""))
    lines.append("  обучение не запускалось (--dry-run)")
    return "\n".join(lines)


def plan_digest(plan: dict) -> str:
    """Функция plan_digest. Параметры: plan. Возвращает: str."""
    return str(plan.get("digest", ""))
