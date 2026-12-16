"""Запуск, запись и повтор эпизодов обученной особи."""

import argparse
import json
import math
import os
import sys

import numpy as np

from .search import ASHA, Config, Evolution, make_env, score_worker


def _jsonable(value):
    """Внутренний помощник _jsonable. Параметры: value. Возвращает: результат."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def record_episode(agent, env, seed: int = 0, max_steps: int = 150) -> dict:
    """Проигрывает эпизод и записывает наблюдения, действия и награды по шагам."""
    obs = env.reset(seed)
    frames: list[dict] = []
    total = 0.0
    done = False
    truncated = False
    for step in range(max(int(max_steps), 1)):
        action = agent.act(obs)
        result = env.step(action)
        reward = float(result.reward)
        total += reward
        done = bool(result.done)
        truncated = bool(result.truncated)
        frames.append({
            "step": step,
            "obs": _jsonable(obs),
            "action": _jsonable(action),
            "reward": reward,
            "done": done,
            "truncated": truncated,
            "next_obs": _jsonable(result.obs),
        })
        observe = getattr(agent, "observe", None)
        if observe is not None:
            observe(reward)
        obs = result.obs
        if done or truncated:
            break
    return {"env": getattr(env, "name", type(env).__name__), "seed": int(seed),
            "max_steps": int(max_steps), "steps": len(frames),
            "total_reward": float(total), "done": done, "truncated": truncated,
            "frames": frames}


def save_replay(path: str, replay: dict) -> str:
    """Функция save_replay. Параметры: path, replay. Возвращает: str."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(replay, fh, ensure_ascii=False, indent=2, default=str)
    return path


def load_replay(path: str) -> dict:
    """Функция load_replay. Параметры: path. Возвращает: dict."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "frames" not in data:
        raise ValueError("файл %s не похож на запись эпизода (нет поля frames)" % path)
    return data


def replay_stats(replay: dict) -> dict:
    """Статистика записи эпизода: награды, действия, энтропия, число состояний."""
    frames = list(replay.get("frames") or [])
    rewards = [float(frame.get("reward", 0.0) or 0.0) for frame in frames]
    action_counts: dict[str, int] = {}
    observations = set()
    for frame in frames:
        key = str(frame.get("action"))
        action_counts[key] = action_counts.get(key, 0) + 1
        observations.add(json.dumps(frame.get("obs"), ensure_ascii=False, sort_keys=True))
    total = float(replay.get("total_reward", sum(rewards)))
    steps = len(frames)
    entropy = 0.0
    if steps:
        for count in action_counts.values():
            p = count / steps
            if p > 0:
                entropy -= p * math.log(p, 2)
    return {
        "env": replay.get("env"),
        "seed": replay.get("seed"),
        "steps": steps,
        "total_reward": total,
        "mean_reward": (total / steps) if steps else 0.0,
        "min_reward": min(rewards) if rewards else 0.0,
        "max_reward": max(rewards) if rewards else 0.0,
        "action_counts": action_counts,
        "action_entropy": entropy,
        "distinct_observations": len(observations),
        "done": bool(replay.get("done", frames[-1]["done"] if frames else False)),
    }


def format_replay_stats(stats: dict) -> str:
    """Функция format_replay_stats. Параметры: stats. Возвращает: str."""
    lines = [
        "Статистика эпизода:",
        "  среда: %s, сид: %s" % (stats.get("env"), stats.get("seed")),
        "  шагов: %d, суммарная награда: %.2f, средняя за шаг: %.3f"
        % (stats.get("steps", 0), stats.get("total_reward", 0.0),
           stats.get("mean_reward", 0.0)),
        "  min/max награда: %.2f / %.2f" % (stats.get("min_reward", 0.0),
                                             stats.get("max_reward", 0.0)),
        "  действий по видам: %s" % (stats.get("action_counts") or {}),
        "  энтропия действий: %.3f бит, различных наблюдений: %d"
        % (stats.get("action_entropy", 0.0), stats.get("distinct_observations", 0)),
    ]
    return "\n".join(lines)


def record_model(cfg: dict, path: str, kind: str | None, out: str,
                 seed: int = 0, max_steps: int | None = None) -> dict:
    """Загружает модель, записывает один эпизод в JSON и печатает статистику."""
    from chimera_types.types import load_learner

    name = kind or (cfg.get("types") or ["universal"])[0]
    steps = int(max_steps or cfg.get("max_steps", 150))
    env = make_env(cfg["env"], steps)
    agent = load_learner(name, path, env)
    replay = record_episode(agent, env, seed, steps)
    save_replay(out, replay)
    print("")
    print(format_replay_stats(replay_stats(replay)))
    print("запись:", out)
    return replay


def load_base(path: str) -> dict:
    """Функция load_base. Параметры: path. Возвращает: dict."""
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def parse_value(value: str):
    """Функция parse_value. Параметры: value. Возвращает: результат."""
    try:
        return float(value) if "." in value else int(value)
    except ValueError:
        return value


def parse_params(value: str) -> dict:
    """Функция parse_params. Параметры: value. Возвращает: dict."""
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
    """Функция build_config. Параметры: args. Возвращает: dict."""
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
    """Функция show. Параметры: cfg. Возвращает: None."""
    print("Конфиг теста:")
    order = ["env", "types", "generations", "population", "budget_steps", "eval_episodes",
             "max_steps", "workers", "seed", "asha", "params"]
    for key in order:
        if key in cfg:
            print("  %-14s %s" % (key, cfg[key]))
    if cfg.get("notes"):
        print("  заметка        %s" % cfg["notes"])


def check_env(cfg: dict) -> None:
    """Функция check_env. Параметры: cfg. Возвращает: None."""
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
    """Функция evaluate_model. Параметры: cfg, path, kind. Возвращает: None."""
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
    """Функция run. Параметры: cfg. Возвращает: None."""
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
    """Функция main. Параметры: нет. Возвращает: None."""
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
    ap.add_argument("--record", default="",
                    help="записать эпизод загруженной модели (--load) в JSON и показать статистику")
    ap.add_argument("--record-seed", type=int, default=0, help="сид записываемого эпизода")
    ap.add_argument("--record-steps", type=int, default=0,
                    help="лимит шагов записи (0 = max_steps из конфига)")
    ap.add_argument("--replay", default="", help="показать статистику сохранённой записи эпизода")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    if args.replay:
        try:
            replay = load_replay(args.replay)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print("ошибка --replay: %s" % exc, file=sys.stderr)
            raise SystemExit(2)
        print(format_replay_stats(replay_stats(replay)))
        return

    if args.record and not args.load:
        print("ошибка: --record требует --load (путь к сохранённой модели)", file=sys.stderr)
        raise SystemExit(2)

    cfg = build_config(args)
    show(cfg)

    if args.load:
        evaluate_model(cfg, args.load, args.kind or None)
        if args.record:
            record_model(cfg, args.load, args.kind or None, args.record,
                         seed=args.record_seed, max_steps=args.record_steps or None)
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
