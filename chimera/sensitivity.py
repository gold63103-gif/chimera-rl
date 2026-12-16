"""Анализ чувствительности и важности гиперпараметров по логу эволюции.

Считает ранговую (Спирмена) и линейную (Пирсона) корреляцию числовых параметров генома
со средней наградой, сравнивает типы, вклад правил и тренд лучшей оценки по логу.
"""

import argparse
import json
import math
import os

import numpy as np


def _pearson(x, y) -> float:
    """Внутренний помощник _pearson. Параметры: x, y. Возвращает: float."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or x.size != y.size:
        return 0.0
    sx = float(x.std())
    sy = float(y.std())
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def _ranks(values) -> np.ndarray:
    """Внутренний помощник _ranks. Параметры: values. Возвращает: np.ndarray."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = average
        i = j + 1
    return ranks


def _spearman(x, y) -> float:
    """Внутренний помощник _spearman. Параметры: x, y. Возвращает: float."""
    if len(x) < 2 or len(y) < 2:
        return 0.0
    return _pearson(_ranks(x), _ranks(y))


def _finite_number(value) -> float | None:
    """Внутренний помощник _finite_number. Параметры: value. Возвращает: float | None."""
    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def analyze_history(genomes: list[dict], scores: list) -> dict:
    """Анализ важности параметров по парам (геном, оценка)."""
    samples: list[tuple[dict, float, float]] = []
    for index, genome in enumerate(genomes or []):
        if index >= len(scores or []):
            break
        raw = scores[index]
        if isinstance(raw, dict):
            mean = _finite_number(raw.get("mean"))
            std = _finite_number(raw.get("std")) or 0.0
        else:
            mean = _finite_number(raw)
            std = 0.0
        if mean is None or not isinstance(genome, dict):
            continue
        samples.append((genome, mean, std))

    summary = {"samples": len(samples), "params": {}, "rules": {}, "types": {},
               "controls": {}}
    if not samples:
        return summary

    means = np.asarray([sample[1] for sample in samples], dtype=float)

    by_type: dict[str, list[float]] = {}
    for genome, mean, _std in samples:
        kind = str(genome.get("type", "?"))
        by_type.setdefault(kind, []).append(mean)
    summary["types"] = {
        kind: {
            "count": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }
        for kind, values in sorted(by_type.items())
    }

    param_names: list[str] = []
    for genome, _mean, _std in samples:
        for key in (genome.get("params") or {}):
            if key not in param_names:
                param_names.append(key)
    for key in param_names:
        xs: list[float] = []
        ys: list[float] = []
        for genome, mean, _std in samples:
            value = _finite_number((genome.get("params") or {}).get(key))
            if value is None:
                continue
            xs.append(value)
            ys.append(mean)
        if len(xs) < 2:
            continue
        spearman = _spearman(xs, ys)
        pearson = _pearson(xs, ys)
        groups: dict[float, list[float]] = {}
        for value, mean in zip(xs, ys):
            groups.setdefault(value, []).append(mean)
        best_value = max(groups, key=lambda v: float(np.mean(groups[v])))
        summary["params"][key] = {
            "count": len(xs),
            "pearson": pearson,
            "spearman": spearman,
            "importance": abs(spearman),
            "min_value": min(xs),
            "max_value": max(xs),
            "best_value": best_value,
            "best_mean": float(np.mean(groups[best_value])),
            "distinct_values": len(groups),
        }

    all_rules = sorted({rule for genome, _mean, _std in samples
                        for rule in (genome.get("rules") or [])})
    for rule in all_rules:
        with_values = [mean for genome, mean, _std in samples
                       if rule in (genome.get("rules") or [])]
        without_values = [mean for genome, mean, _std in samples
                          if rule not in (genome.get("rules") or [])]
        delta = 0.0
        if with_values and without_values:
            delta = float(np.mean(with_values) - np.mean(without_values))
        summary["rules"][rule] = {
            "with_count": len(with_values),
            "with_mean": float(np.mean(with_values)) if with_values else None,
            "without_count": len(without_values),
            "without_mean": float(np.mean(without_values)) if without_values else None,
            "delta": delta,
        }

    stds = [sample[2] for sample in samples]
    summary["controls"] = {"corr_mean_std": _pearson(means, stds)}
    return summary


def ranked_params(summary: dict) -> list[dict]:
    """Параметры, отсортированные по убыванию важности |Спирмен|."""
    rows = []
    for name, info in (summary.get("params") or {}).items():
        rows.append({"name": name, **info})
    rows.sort(key=lambda row: (-row.get("importance", 0.0), row["name"]))
    return rows


def log_trend(log: list[dict]) -> dict:
    """Функция log_trend. Параметры: log. Возвращает: dict."""
    rows = list(log or [])
    if not rows:
        return {"rows": 0, "first_best": None, "last_best": None,
                "delta_best": None, "max_best": None}
    best_values = [_finite_number(row.get("best")) for row in rows]
    best_values = [value for value in best_values if value is not None]
    if not best_values:
        return {"rows": len(rows), "first_best": None, "last_best": None,
                "delta_best": None, "max_best": None}
    return {"rows": len(rows), "first_best": best_values[0],
            "last_best": best_values[-1], "max_best": max(best_values),
            "delta_best": best_values[-1] - best_values[0]}


def analyze_checkpoint(path: str) -> dict:
    """Функция analyze_checkpoint. Параметры: path. Возвращает: dict."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    genomes = (data.get("scored_population") or data.get("population")
               or data.get("candidates") or [])
    scores = data.get("scores") or []
    if genomes and scores:
        summary = analyze_history(genomes, scores)
    else:
        summary = analyze_history([], [])
    summary["mode"] = data.get("mode", "unknown")
    summary["best_score"] = data.get("best_score")
    summary["best_type"] = (data.get("best") or {}).get("type")
    summary["log"] = log_trend(data.get("log") or [])
    return summary


def format_sensitivity(summary: dict) -> str:
    """Функция format_sensitivity. Параметры: summary. Возвращает: str."""
    lines = ["Анализ чувствительности (режим %s, выборок %d)"
             % (summary.get("mode", "?"), summary.get("samples", 0))]
    types = summary.get("types") or {}
    if types:
        lines.append("Типы обучения:")
        for kind, info in types.items():
            lines.append("  %-14s n=%d, среднее=%.1f, std=%.1f"
                         % (kind, info["count"], info["mean"], info["std"]))
    ranked = ranked_params(summary)
    if ranked:
        lines.append("Гиперпараметры (по важности, |корреляция Спирмена|):")
        for row in ranked:
            lines.append(
                "  %-12s важность=%.2f, Спирмен=%+.2f, Пирсон=%+.2f, лучший=%s (среднее %.1f), n=%d"
                % (row["name"], row["importance"], row["spearman"], row["pearson"],
                   row["best_value"], row["best_mean"], row["count"]))
    elif summary.get("samples"):
        lines.append("Числовых гиперпараметров для анализа не найдено.")
    else:
        lines.append("Недостаточно данных: в чекпоинте нет пар «геном — оценка».")
    rules = summary.get("rules") or {}
    if rules:
        lines.append("Правила:")
        for name, info in sorted(rules.items(), key=lambda kv: -abs(kv[1].get("delta") or 0.0)):
            lines.append("  %-14s дельта=%+.2f (с правилом %s, без %s)"
                         % (name, info.get("delta", 0.0),
                            info.get("with_count", 0), info.get("without_count", 0)))
    trend = summary.get("log") or {}
    if trend.get("rows"):
        lines.append("Лог: строк %d, лучший от %s до %s (дельта %+.1f), максимум %s"
                     % (trend["rows"],
                        "%.1f" % trend["first_best"] if trend.get("first_best") is not None else "—",
                        "%.1f" % trend["last_best"] if trend.get("last_best") is not None else "—",
                        trend.get("delta_best") or 0.0,
                        "%.1f" % trend["max_best"] if trend.get("max_best") is not None else "—"))
    return "\n".join(lines)


def main() -> None:
    """Функция main. Параметры: нет. Возвращает: None."""
    ap = argparse.ArgumentParser(description="Анализ чувствительности гиперпараметров Chimera")
    ap.add_argument("--checkpoint", required=True, help="JSON-чекпоинт эволюции/ASHA/Hyperband")
    ap.add_argument("--json", default="", help="куда сохранить результат анализа в JSON")
    ap.add_argument("--top", type=int, default=0, help="показать только top-N параметров (0 = все)")
    args = ap.parse_args()
    try:
        summary = analyze_checkpoint(args.checkpoint)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit("ошибка чтения чекпоинта: %s" % exc)
    if args.top and summary.get("params"):
        keep = {row["name"] for row in ranked_params(summary)[:args.top]}
        summary["params"] = {k: v for k, v in summary["params"].items() if k in keep}
    print(format_sensitivity(summary))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
        print("сохранено:", args.json)


if __name__ == "__main__":
    main()
