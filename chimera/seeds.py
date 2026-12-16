"""Оценка на нескольких сидах и агрегация результатов mean/std."""

import math
from statistics import median

import numpy as np

from .search import ASHA, Config, Evolution, NEG_INF


def parse_seeds(value) -> tuple[int, ...]:
    """Разбирает строку '1,2,3' или последовательность в кортеж уникальных сидов."""
    if value is None:
        return ()
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    else:
        parts = list(value)
    seeds: list[int] = []
    for part in parts:
        try:
            seed = int(part)
        except (TypeError, ValueError):
            raise ValueError("сид должен быть целым числом, получено %r" % (part,))
        seeds.append(seed)
    if len(set(seeds)) != len(seeds):
        raise ValueError("сиды не должны повторяться: %s" % list(seeds))
    return tuple(seeds)


def aggregate_seed_results(per_seed: list[dict]) -> dict:
    """Сводит результаты прогонов по сидам: mean/std/min/max/median/ci95."""
    values = []
    for row in per_seed:
        score = row.get("best_score")
        if score is None:
            continue
        score = float(score)
        if math.isfinite(score):
            values.append(score)
    seeds = [row.get("seed") for row in per_seed]
    total_steps = sum(int(row.get("spent_steps", 0) or 0) for row in per_seed)
    if not values:
        return {"runs": 0, "seeds": seeds, "mean": None, "std": None,
                "min": None, "max": None, "median": None, "stderr": None,
                "ci95": None, "best_seed": None, "best_score": None,
                "total_spent_steps": total_steps}
    arr = np.asarray(values, dtype=float)
    count = int(arr.size)
    std = float(arr.std(ddof=1)) if count > 1 else 0.0
    stderr = float(std / math.sqrt(count)) if count > 1 else 0.0
    best_idx = max(range(len(per_seed)),
                   key=lambda i: (float(per_seed[i]["best_score"])
                                  if per_seed[i].get("best_score") is not None
                                  and math.isfinite(float(per_seed[i]["best_score"]))
                                  else NEG_INF))
    return {
        "runs": count,
        "seeds": seeds,
        "mean": float(arr.mean()),
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(median([float(v) for v in arr])),
        "stderr": stderr,
        "ci95": 1.96 * stderr,
        "best_seed": per_seed[best_idx].get("seed"),
        "best_score": float(arr.max()),
        "total_spent_steps": total_steps,
    }


def _config_with_seed(cfg: Config, seed: int) -> Config:
    """Внутренний помощник _config_with_seed. Параметры: cfg, seed. Возвращает: Config."""
    return Config(**{**cfg.__dict__, "seed": int(seed)})


def _clean_number(value):
    """Внутренний помощник _clean_number. Параметры: value. Возвращает: результат."""
    value = float(value)
    return value if math.isfinite(value) else None


def default_runner(cfg: Config, mode: str = "evolution") -> dict:
    """Функция default_runner. Параметры: cfg, mode. Возвращает: dict."""
    if mode == "hyperband":
        from .hyperband import Hyperband
        return Hyperband(cfg).run()
    search = ASHA(cfg) if mode == "asha" else Evolution(cfg)
    return search.run()


def run_seeds(cfg: Config, seeds, mode: str = "evolution", runner=None) -> dict:
    """Запускает поиск для каждого сида и возвращает per_seed + aggregate."""
    seeds = parse_seeds(seeds)
    if not seeds:
        raise ValueError("не задано ни одного сида")
    runner = runner or default_runner
    per_seed: list[dict] = []
    for seed in seeds:
        result = runner(_config_with_seed(cfg, seed), mode)
        per_seed.append({
            "seed": int(seed),
            "best": result.get("best"),
            "best_score": _clean_number(result.get("best_score", NEG_INF)),
            "spent_steps": int(result.get("spent_steps", 0) or 0),
            "log": result.get("log", []),
        })
    aggregate = aggregate_seed_results(per_seed)
    return {"mode": "multi-seed", "search_mode": mode, "seeds": list(seeds),
            "per_seed": per_seed, "aggregate": aggregate}


def format_seed_summary(summary: dict) -> str:
    """Функция format_seed_summary. Параметры: summary. Возвращает: str."""
    aggregate = summary.get("aggregate") or {}
    lines = ["Оценка по сидам (%s):" % summary.get("search_mode", "evolution"),
             "сид | лучшая оценка | шагов"]
    for row in summary.get("per_seed") or []:
        score = row.get("best_score")
        score_text = "%.1f" % score if score is not None else "нет"
        lines.append("%3s | %13s | %5d" % (row.get("seed"), score_text,
                                            int(row.get("spent_steps", 0) or 0)))
    if aggregate.get("runs"):
        lines.append("итого: mean=%.1f std=%.1f min=%.1f max=%.1f (сидов %d, лучший сид %s)"
                     % (aggregate["mean"], aggregate["std"], aggregate["min"],
                        aggregate["max"], aggregate["runs"], aggregate.get("best_seed")))
    else:
        lines.append("итого: нет конечных оценок")
    return "\n".join(lines)
