import argparse
import json
import os

import numpy as np

from .search import ASHA, Config, Evolution, make_env, score_worker


def load_base(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def parse_value(value: str):
    try:
        return float(value) if "." in value else int(value)
    except ValueError:
        return value


def parse_params(value: str) -> dict:
    out = {}
    if not value:
        return out
    for pair in value.split(","):
        if "=" not in pair:
            continue
        key, raw = pair.split("=", 1)
        out[key.strip()] = parse_value(raw.strip())
    return out


def build_config(args) -> dict:
    cfg = load_base(args.config)
    overrides = {
        "env": args.env,
        "generations": args.generations,
        "population": args.population,
        "budget_steps": args.budget,
        "eval_episodes": args.episodes,
        "max_steps": args.max_steps,
        "workers": args.workers,
        "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    if args.types:
        cfg["types"] = [t.strip() for t in args.types.split(",") if t.strip()]
    if args.asha:
        cfg["asha"] = True
    cfg["params"] = parse_params(args.params)
    return cfg


def show(cfg: dict) -> None:
    print("Конфиг теста:")
    order = ["env", "types", "generations", "population", "budget_steps", "eval_episodes",
             "max_steps", "workers", "seed", "asha", "params"]
    for key in order:
        if key in cfg:
            print("  %-14s %s" % (key, cfg[key]))
    if cfg.get("notes"):
        print("  заметка        %s" % cfg["notes"])


def check_env(cfg: dict) -> None:
    env = make_env(cfg["env"], int(cfg.get("max_steps", 150)))
    obs = env.reset(int(cfg.get("seed", 1)))
    state = np.asarray(obs)
    result = env.step(0)
    print("")
    print("Среда:", cfg["env"])
    print("  действий:", env.n_actions)
    print("  наблюдение:", state.shape, state.dtype)
    print("  первый шаг: reward=%.3f done=%s truncated=%s" % (result.reward, result.done, result.truncated))
    print("  тип наблюдений:", "дискретные" if getattr(env, "discrete_obs", False) else "векторные")


def evaluate_model(cfg: dict, path: str, kind: str | None = None) -> None:
    from chimera_types.core import evaluate
    from chimera_types.types import load_learner

    name = kind or (cfg.get("types") or ["universal"])[0]
    env = make_env(cfg["env"], int(cfg.get("max_steps", 150)))
    agent = load_learner(name, path, env)
    episodes = int(cfg.get("eval_episodes", 10))
    seeds = [1000 + i for i in range(episodes)]
    mean, std = evaluate(agent, env, seeds, int(cfg.get("max_steps", 150)))
    print("")
    print("Модель:", path)
    print("  тип:", name)
    print("  среда:", cfg["env"])
    print("  эпизодов:", episodes)
    print("  результат: mean=%.1f std=%.1f" % (mean, std))


def run(cfg: dict) -> None:
    params = cfg.get("params") or {}
    types = list(cfg.get("types") or ["small", "universal"])
    config = Config(env=cfg["env"], population=int(cfg.get("population", 4)),
                    generations=int(cfg.get("generations", 2)),
                    budget_steps=int(cfg.get("budget_steps", 4000)),
                    eval_episodes=int(cfg.get("eval_episodes", 20)),
                    max_steps=int(cfg.get("max_steps", 150)),
                    workers=int(cfg.get("workers", 2)),
                    seed=int(cfg.get("seed", 1)),
                    types=tuple(types))

    if params and len(types) == 1:
        genome = {"type": types[0], "params": params}
        print("\nРучной геном:", json.dumps(genome, ensure_ascii=False))
        result = score_worker((genome, config))
        print("Результат: mean=%.1f std=%.1f" % (result["mean"], result["std"]))
        return

    search = ASHA(config) if cfg.get("asha") else Evolution(config)
    result = search.run()
    print("\nЛучший геном:", json.dumps(result["best"], ensure_ascii=False))
    print("Оценка: %.1f" % result["best_score"])
    out = cfg.get("out") or os.path.join("chimera", "checkpoints", "play.json")
    search.save(out)
    print("чекпоинт:", out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ручная настройка и запуск Chimera")
    ap.add_argument("--config", default=os.path.join("chimera", "configs", "forage.json"))
    ap.add_argument("--env")
    ap.add_argument("--types")
    ap.add_argument("--generations", type=int)
    ap.add_argument("--population", type=int)
    ap.add_argument("--budget", type=int)
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--params", default="")
    ap.add_argument("--asha", action="store_true")
    ap.add_argument("--check-env", action="store_true")
    ap.add_argument("--load", default="", help="оценить сохранённую модель")
    ap.add_argument("--kind", default="", help="тип модели для --load")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    cfg = build_config(args)
    show(cfg)

    if args.load:
        evaluate_model(cfg, args.load, args.kind or None)
        return

    if args.check_env:
        check_env(cfg)
        return

    if not args.run:
        print("")
        print("Обучение не запускаю. Настрой конфиг и добавь --run, когда будешь готов.")
        return

    run(cfg)


if __name__ == "__main__":
    main()
