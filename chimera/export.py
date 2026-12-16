"""Экспорт результатов прогонов и чекпоинтов в CSV/JSON и сводные таблицы."""

import csv
import io
import json
import os
from typing import Any, Iterable

PREFERRED_COLUMNS = [
    "gen", "round", "budget", "best", "mean", "worst", "median", "types", "best_type",
    "kept", "candidates", "genome_train_steps", "genome_eval_steps", "genome_steps",
    "genome_time_sec", "steps_per_sec", "spent_train_steps", "spent_eval_steps",
    "spent_steps", "budget_steps", "errors", "reused_scores",
]


def _write_text(path: str, text: str) -> str:
    """Внутренний помощник _write_text. Параметры: path, text. Возвращает: str."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return path


def _write_json(path: str, payload: Any) -> str:
    """Внутренний помощник _write_json. Параметры: path, payload. Возвращает: str."""
    return _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")


def _columns(rows: list[dict]) -> list[str]:
    """Внутренний помощник _columns. Параметры: rows. Возвращает: list[str]."""
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    ordered = [c for c in PREFERRED_COLUMNS if c in seen]
    ordered += [c for c in keys if c not in ordered]
    return ordered


def rows_to_csv_text(rows: Iterable[dict]) -> str:
    """Функция rows_to_csv_text. Параметры: rows. Возвращает: str."""
    rows = [dict(row) for row in rows]
    if not rows:
        return ""
    columns = _columns(rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean = {}
        for key in columns:
            value = row.get(key)
            if isinstance(value, (list, dict, tuple)):
                value = json.dumps(value, ensure_ascii=False, default=str)
            clean[key] = value
        writer.writerow(clean)
    return buffer.getvalue()


def log_to_csv(rows: Iterable[dict], path: str) -> str:
    """Функция log_to_csv. Параметры: rows, path. Возвращает: str."""
    return _write_text(path, rows_to_csv_text(rows))


def population_rows(result: dict) -> list[dict]:
    """Строки таблицы особей: геном + его оценка (если есть)."""
    population = result.get("population") or []
    scores = result.get("scores") or []
    rows: list[dict] = []
    for i, genome in enumerate(population):
        score = scores[i] if i < len(scores) and isinstance(scores[i], dict) else {}
        params = genome.get("params") or {}
        rows.append({
            "index": i,
            "type": genome.get("type"),
            "rules": ",".join(genome.get("rules") or []),
            "epsilon": params.get("epsilon"),
            "alpha": params.get("alpha"),
            "gamma": params.get("gamma"),
            "lr": params.get("lr"),
            "lam": params.get("lam"),
            "params": json.dumps(params, ensure_ascii=False, default=str),
            "mean": score.get("mean"),
            "std": score.get("std"),
            "train_steps": score.get("train_steps"),
            "eval_steps": score.get("eval_steps"),
            "steps": score.get("steps"),
            "time_sec": score.get("time_sec"),
            "steps_per_sec": score.get("steps_per_sec"),
            "violated": score.get("violated"),
            "error": score.get("error"),
        })
    return rows


def result_summary(result: dict, mode: str = "") -> dict:
    """Функция result_summary. Параметры: result, mode. Возвращает: dict."""
    best = result.get("best") or {}
    best_params = best.get("params") or {}
    return {
        "mode": mode or result.get("mode") or "unknown",
        "best_score": result.get("best_score"),
        "best_type": best.get("type"),
        "best_params": best_params,
        "best_rules": best.get("rules") or [],
        "best_budget_steps": result.get("best_budget_steps"),
        "generations": len([row for row in (result.get("log") or []) if "gen" in row]),
        "rounds": len([row for row in (result.get("log") or []) if "round" in row]),
        "log_rows": len(result.get("log") or []),
        "spent_steps": result.get("spent_steps"),
        "stopped": result.get("stopped"),
    }


def export_result(result: dict, out_dir: str, mode: str = "") -> dict:
    """Пишет summary.json, best_genome.json, log.csv и population.csv; возвращает пути."""
    os.makedirs(out_dir, exist_ok=True)
    paths: dict[str, str] = {}
    paths["summary"] = _write_json(os.path.join(out_dir, "summary.json"),
                                   result_summary(result, mode))
    paths["best_genome"] = _write_json(os.path.join(out_dir, "best_genome.json"),
                                       result.get("best"))
    paths["log_csv"] = log_to_csv(result.get("log") or [], os.path.join(out_dir, "log.csv"))
    paths["population_csv"] = _write_text(
        os.path.join(out_dir, "population.csv"),
        rows_to_csv_text(population_rows(result)))
    return paths


def export_checkpoint(path: str, out_dir: str = "") -> dict:
    """Читает JSON-чекпоинт и экспортирует его в out_dir (по умолчанию рядом)."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out_dir = out_dir or os.path.join(os.path.dirname(path) or ".", "export")
    paths = export_result(data, out_dir, mode=data.get("mode", ""))
    paths["source"] = path
    return paths


def export_multiseed(summary: dict, out_dir: str) -> dict:
    """Функция export_multiseed. Параметры: summary, out_dir. Возвращает: dict."""
    os.makedirs(out_dir, exist_ok=True)
    paths: dict[str, str] = {}
    paths["summary"] = _write_json(os.path.join(out_dir, "summary.json"),
                                   {"mode": "multi-seed", "seeds": summary.get("seeds"),
                                    "aggregate": summary.get("aggregate"),
                                    "search_mode": summary.get("search_mode")})
    rows = []
    for row in summary.get("per_seed") or []:
        rows.append({"seed": row.get("seed"), "best_score": row.get("best_score"),
                     "spent_steps": row.get("spent_steps"),
                     "best_type": (row.get("best") or {}).get("type")})
    paths["seeds_csv"] = _write_text(os.path.join(out_dir, "seeds.csv"),
                                     rows_to_csv_text(rows))
    return paths
