import argparse
import os
import json

import numpy as np

from .search import Config, default_genome, score_many

ALL_TYPES = ("small", "universal", "large")
DEEP_TYPES = ("universal", "large")


def measure(env: str, kinds: tuple[str, ...], budget: int, episodes: int,
            seeds: list[int], workers: int, max_steps: int) -> dict:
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


def show(title: str, table: dict) -> None:
    print("")
    print(title)
    print("место | тип            | средняя | std")
    order = sorted(table.items(), key=lambda kv: kv[1]["mean"], reverse=True)
    for i, (kind, row) in enumerate(order, 1):
        print("%5d | %-14s | %7.1f | %5.1f" % (i, kind, row["mean"], row["std"]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Рейтинг типов обучения")
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--cart-budget", type=int, default=8000)
    ap.add_argument("--cart-episodes", type=int, default=10)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--types", default="small,universal,large")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints/bench.json")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    kinds = tuple(t.strip() for t in args.types.split(",") if t.strip())
    forage = measure("forage", kinds, args.budget, args.episodes, seeds, args.workers, 150)
    cartpole = measure("cartpole", kinds, args.cart_budget, args.cart_episodes, seeds, args.workers, 500)

    show("Forage (%d шагов, %d эпизодов, сиды %s)" % (args.budget, args.episodes, seeds), forage)
    show("CartPole (%d шагов, %d эпизодов, сиды %s)" % (args.cart_budget, args.cart_episodes, seeds), cartpole)

    payload = {"forage": forage, "cartpole": cartpole,
               "config": {"budget": args.budget, "episodes": args.episodes,
                          "cart_budget": args.cart_budget, "cart_episodes": args.cart_episodes,
                          "seeds": seeds}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("")
    print("сохранено:", args.out)


if __name__ == "__main__":
    main()
