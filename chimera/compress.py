"""Сжатие обученных моделей: fp16 и динамическая int8-квантизация.

Смысл: сжать чекпоинт, замерить размер до/после и проверить, что качество
не развалилось. Работает только для типов с нейросетью (dqn, dqn_plus, ppo,
universal с сетью, large).
"""

import argparse
import json
import os

import numpy as np
import torch

from chimera_types.core import evaluate
from chimera_types.types import load_learner

from .search import make_env


def _inner(agent):
    """Внутренний помощник _inner. Параметры: agent. Возвращает: результат."""
    inner = getattr(agent, "base", agent)
    net = getattr(inner, "net", None)
    if net is None:
        raise ValueError("у этого типа нет нейросети — сжимать нечего")
    return inner, net


def _size(path: str) -> int:
    """Внутренний помощник _size. Параметры: path. Возвращает: int."""
    for candidate in (path, path + ".npz", path + ".pt"):
        if os.path.exists(candidate):
            return os.path.getsize(candidate)
    return 0


def _fp16(net, path_out: str) -> int:
    """Внутренний помощник _fp16. Параметры: net, path_out. Возвращает: int."""
    state = {k: v.half() if v.is_floating_point() else v
             for k, v in net.state_dict().items()}
    torch.save(state, path_out)
    return os.path.getsize(path_out)


def _int8(net, path_out: str) -> int:
    """Внутренний помощник _int8. Параметры: net, path_out. Возвращает: int."""
    quantized = torch.quantization.quantize_dynamic(net, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save(quantized.state_dict(), path_out)
    return os.path.getsize(path_out)


def compress(kind: str, model: str, env_name: str, out_dir: str,
             episodes: int = 10, max_steps: int = 150, seed: int = 1) -> dict:
    """Функция compress. Параметры: kind, model, env_name, out_dir, episodes, max_steps, seed. Возвращает: dict."""
    env = make_env(env_name, max_steps)
    agent = load_learner(kind, model, env)
    inner, net = _inner(agent)
    seeds = [1000 + i for i in range(episodes)]
    base_mean, base_std = evaluate(agent, env, seeds, max_steps)

    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(model))[0]
    original = _size(model)

    fp16_path = os.path.join(out_dir, name + ".fp16.pt")
    int8_path = os.path.join(out_dir, name + ".int8.pt")
    fp16_size = _fp16(net, fp16_path)
    int8_size = _int8(net, int8_path)

    quantized = torch.quantization.quantize_dynamic(net, {torch.nn.Linear}, dtype=torch.qint8)
    inner.net = quantized
    int8_mean, int8_std = evaluate(agent, env, seeds, max_steps)
    inner.net = net

    return {
        "kind": kind,
        "env": env_name,
        "model": model,
        "original_bytes": original,
        "fp16_bytes": fp16_size,
        "int8_bytes": int8_size,
        "fp16_ratio": round(original / fp16_size, 2) if fp16_size else 0.0,
        "int8_ratio": round(original / int8_size, 2) if int8_size else 0.0,
        "base_mean": round(float(base_mean), 1),
        "base_std": round(float(base_std), 1),
        "int8_mean": round(float(int8_mean), 1),
        "int8_std": round(float(int8_std), 1),
        "delta": round(float(int8_mean - base_mean), 1),
        "fp16_path": fp16_path,
        "int8_path": int8_path,
    }


def main() -> None:
    """Функция main. Параметры: нет. Возвращает: None."""
    ap = argparse.ArgumentParser(description="Сжатие обученной модели Chimera")
    ap.add_argument("--kind", required=True, help="тип модели: dqn, dqn_plus, ppo, large")
    ap.add_argument("--model", required=True, help="путь к сохранённой модели")
    ap.add_argument("--env", default="forage")
    ap.add_argument("--out", default=os.path.join("checkpoints", "compressed"))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    result = compress(args.kind, args.model, args.env, args.out,
                      episodes=args.episodes, max_steps=args.max_steps)
    print("модель: %s (%s)" % (args.model, args.kind))
    print("исходный размер: %d байт" % result["original_bytes"])
    print("fp16: %d байт (×%.2f)" % (result["fp16_bytes"], result["fp16_ratio"]))
    print("int8: %d байт (×%.2f)" % (result["int8_bytes"], result["int8_ratio"]))
    print("качество: было %.1f ± %.1f, int8 %.1f ± %.1f (разница %+.1f)" % (
        result["base_mean"], result["base_std"],
        result["int8_mean"], result["int8_std"], result["delta"]))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print("сохранено:", args.json)


if __name__ == "__main__":
    main()
