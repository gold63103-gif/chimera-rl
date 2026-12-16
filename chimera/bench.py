"""Бенчмарк и рейтинг типов обучения Chimera."""

import argparse
import csv
import io
import os
import json

import numpy as np

from .search import Config, default_genome, normalized, score_many

ALL_TYPES = ("small", "universal", "large")
DEEP_TYPES = ("universal", "large")


def measure(env: str, kinds: tuple[str, ...], budget: int, episodes: int,
            seeds: list[int], workers: int, max_steps: int) -> dict:
    """Функция measure. Параметры: env, kinds, budget, episodes, seeds, workers, max_steps. Возвращает: dict."""
    table = {}
    for kind in kinds:
        values = []
        for seed in seeds:
            cfg = Config(env=env, budget_steps=budget, eval_episodes=episodes,
                         max_steps=max_steps, workers=workers, seed=seed, types=(kind,))
            genome = default_genome(kind, cfg, np.random.default_rng(seed), randomize=False)
            result = score_many([genome], cfg, workers)[0]
            values.append(float(result["mean"]))
        table[kind] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "seeds": values,
        }
    return table


def _ci95(values: list[float], samples: int = 500, seed: int = 0) -> float:
    """Внутренний помощник _ci95. Параметры: values, samples, seed. Возвращает: float."""
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(samples)]
    return float((np.percentile(means, 97.5) - np.percentile(means, 2.5)) / 2.0)


def show(title: str, table: dict) -> None:
    """Функция show. Параметры: title, table. Возвращает: None."""
    print("")
    print(title)
    print("место | тип            | средняя | std  | 95% ДИ")
    order = sorted(table.items(), key=lambda kv: kv[1]["mean"], reverse=True)
    for i, (kind, row) in enumerate(order, 1):
        ci = row.get("ci95", _ci95(row.get("seeds", [])))
        print("%5d | %-14s | %7.1f | %4.1f | ±%.1f" % (i, kind, row["mean"], row["std"], ci))


def leaderboard(tables: dict[str, dict], env_order: list[str] | None = None) -> list[dict]:
    """Сводный рейтинг типов по нескольким средам с нормировкой и 95% ДИ.

    Для каждого типа считается нормированный балл (0…150) в каждой среде по нормам
    `norm.json`, общий балл — среднее по средам и сидам, ДИ — бутстрап по сидам.
    """
    env_order = list(env_order or tables.keys())
    kinds: list[str] = []
    for env in env_order:
        for kind in (tables.get(env) or {}):
            if kind not in kinds:
                kinds.append(kind)
    rows: list[dict] = []
    for kind in kinds:
        per_env: dict[str, dict] = {}
        per_seed_norm: dict[int, list[float]] = {}
        for env in env_order:
            row = (tables.get(env) or {}).get(kind)
            if row is None:
                continue
            seeds = list(row.get("seeds") or [])
            ci = row.get("ci95", _ci95(seeds))
            per_env[env] = {
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "ci95": float(ci),
                "seeds": seeds,
                "normalized": float(normalized(row["mean"], env)),
            }
            for idx, value in enumerate(seeds):
                per_seed_norm.setdefault(idx, []).append(normalized(value, env) * 100.0)
        overall_values = [float(np.mean(v)) for v in per_seed_norm.values() if v]
        overall = float(np.mean(overall_values)) if overall_values else 0.0
        overall_std = float(np.std(overall_values, ddof=1)) if len(overall_values) > 1 else 0.0
        rows.append({
            "kind": kind,
            "overall": overall,
            "overall_std": overall_std,
            "overall_ci95": _ci95(overall_values),
            "per_env": per_env,
        })
    rows.sort(key=lambda row: (-row["overall"], row["kind"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def format_leaderboard(rows: list[dict], env_order: list[str] | None = None) -> str:
    """Функция format_leaderboard. Параметры: rows, env_order. Возвращает: str."""
    envs = list(env_order or [])
    if not envs and rows:
        envs = list(rows[0].get("per_env", {}).keys())
    header = "место | тип            | общий балл | 95% ДИ | " + " | ".join(
        "%-16s" % env for env in envs)
    lines = ["", "Сводный рейтинг типов (нормированный балл по средам)", header]
    for row in rows:
        cells = []
        for env in envs:
            info = row.get("per_env", {}).get(env)
            cells.append("%7.1f ±%-6.1f" % (info["mean"], info["ci95"]) if info else "%-16s" % "—")
        lines.append("%5d | %-14s | %10.1f | ±%-5.1f | %s" % (
            row["rank"], row["kind"], row["overall"], row.get("overall_ci95", 0.0),
            " | ".join(cells)))
    return "\n".join(lines)


def leaderboard_to_csv(rows: list[dict], env_order: list[str] | None = None) -> str:
    """Функция leaderboard_to_csv. Параметры: rows, env_order. Возвращает: str."""
    envs = list(env_order or [])
    if not envs and rows:
        envs = list(rows[0].get("per_env", {}).keys())
    columns = ["rank", "kind", "overall", "overall_std", "overall_ci95"]
    for env in envs:
        columns += ["%s_mean" % env, "%s_std" % env, "%s_ci95" % env]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        flat = {"rank": row["rank"], "kind": row["kind"], "overall": round(row["overall"], 4),
                "overall_std": round(row.get("overall_std", 0.0), 4),
                "overall_ci95": round(row.get("overall_ci95", 0.0), 4)}
        for env in envs:
            info = row.get("per_env", {}).get(env) or {}
            flat["%s_mean" % env] = round(info.get("mean", 0.0), 4)
            flat["%s_std" % env] = round(info.get("std", 0.0), 4)
            flat["%s_ci95" % env] = round(info.get("ci95", 0.0), 4)
        writer.writerow(flat)
    return buffer.getvalue()


def leaderboard_to_markdown(rows: list[dict], tables: dict[str, dict],
                            config: dict | None = None) -> str:
    """Функция leaderboard_to_markdown. Параметры: rows, tables, config. Возвращает: str."""
    envs = list(tables.keys())
    lines = ["# Отчёт bench: рейтинг типов обучения Chimera", ""]
    if config:
        lines.append("| параметр | значение |")
        lines.append("|---|---|")
        for key, value in config.items():
            lines.append("| %s | %s |" % (key, value))
        lines.append("")
    for env in envs:
        lines.append("## %s" % env)
        lines.append("")
        lines.append("| тип | средняя | std | 95% ДИ | сидов |")
        lines.append("|---|---|---|---|---|")
        table = tables.get(env) or {}
        order = sorted(table.items(), key=lambda kv: kv[1]["mean"], reverse=True)
        for kind, row in order:
            ci = row.get("ci95", _ci95(row.get("seeds", [])))
            lines.append("| %s | %.1f | %.1f | ±%.1f | %d |" % (
                kind, row["mean"], row["std"], ci, len(row.get("seeds") or [])))
        lines.append("")
    lines.append("## Сводный рейтинг")
    lines.append("")
    lines.append("| место | тип | общий балл | 95%% ДИ | %s |" % " | ".join(envs))
    lines.append("|---|---|---|---|%s" % ("---|" * len(envs)))
    for row in rows:
        cells = []
        for env in envs:
            info = row.get("per_env", {}).get(env)
            cells.append("%.1f ±%.1f" % (info["mean"], info["ci95"]) if info else "—")
        lines.append("| %d | %s | %.1f | ±%.1f | %s |" % (
            row["rank"], row["kind"], row["overall"], row.get("overall_ci95", 0.0),
            " | ".join(cells)))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Функция main. Параметры: нет. Возвращает: None."""
    ap = argparse.ArgumentParser(description="Рейтинг типов обучения")
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--cart-budget", type=int, default=8000)
    ap.add_argument("--cart-episodes", type=int, default=10)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--types", default="small,universal,large")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints/bench.json")
    ap.add_argument("--out-md", default="", help="markdown-отчёт с таблицами и рейтингом")
    ap.add_argument("--out-csv", default="", help="CSV со сводным рейтингом")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    kinds = tuple(t.strip() for t in args.types.split(",") if t.strip())
    forage = measure("forage", kinds, args.budget, args.episodes, seeds, args.workers, 150)
    cartpole = measure("cartpole", kinds, args.cart_budget, args.cart_episodes, seeds, args.workers, 500)

    show("Forage (%d шагов, %d эпизодов, сиды %s)" % (args.budget, args.episodes, seeds), forage)
    show("CartPole (%d шагов, %d эпизодов, сиды %s)" % (args.cart_budget, args.cart_episodes, seeds), cartpole)

    tables = {"forage": forage, "cartpole": cartpole}
    rows = leaderboard(tables, ["forage", "cartpole"])
    print(format_leaderboard(rows, ["forage", "cartpole"]))

    payload = {"forage": forage, "cartpole": cartpole,
               "leaderboard": rows,
               "config": {"budget": args.budget, "episodes": args.episodes,
                          "cart_budget": args.cart_budget, "cart_episodes": args.cart_episodes,
                          "seeds": seeds}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("")
    print("сохранено:", args.out)
    if args.out_md:
        os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(leaderboard_to_markdown(rows, tables, payload["config"]))
        print("отчёт markdown:", args.out_md)
    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", encoding="utf-8", newline="") as fh:
            fh.write(leaderboard_to_csv(rows, ["forage", "cartpole"]))
        print("рейтинг CSV:", args.out_csv)


if __name__ == "__main__":
    main()
