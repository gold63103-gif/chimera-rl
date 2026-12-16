"""Внутренние чекпоинты обучения одной особи и продолжение обучения.

Позволяет обучить выбранный геном по частям (chunk_steps), сохраняя модель и метаданные
после каждой части, а затем продолжить обучение с того же места — без перезапуска поиска.
"""

import copy
import json
import os
import time

import numpy as np

from chimera_types.core import evaluate_costs
from chimera_types.types import load_learner, make_learner

from .search import (Config, CountingEnv, EVAL, TRAIN, WeightedReward, make_env,
                     seed_runtime)


def _finite(value):
    """Внутренний помощник _finite. Параметры: value. Возвращает: результат."""
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


class IndividualTrainer:
    """Обучение одной особи с внутренними чекпоинтами и возможностью продолжения."""

    def __init__(self, genome: dict, cfg: Config, env_name: str | None = None,
                 out: str = "checkpoints/individual.json", chunk_steps: int = 0):
        """Внутренний помощник __init__. Параметры: genome, cfg, env_name, out, chunk_steps. Возвращает: результат."""
        self.genome = copy.deepcopy(genome)
        self.cfg = cfg
        self.env_name = env_name or cfg.env
        self.out = out
        self.chunk_steps = max(0, int(chunk_steps or 0))
        self.trained_steps = 0
        self.history: list[dict] = []
        self.agent = None

    @property
    def model_path(self) -> str:
        """Функция model_path. Параметры: нет. Возвращает: str."""
        root, ext = os.path.splitext(self.out)
        return (root if ext else self.out) + ".model"

    def _model_exists(self) -> bool:
        """Внутренний помощник _model_exists. Параметры: нет. Возвращает: bool."""
        candidates = (self.model_path, self.model_path + ".npz", self.model_path + ".pt")
        return any(os.path.exists(path) for path in candidates)

    def _make_env(self, max_steps: int | None = None):
        """Внутренний помощник _make_env. Параметры: max_steps. Возвращает: результат."""
        env = make_env(self.env_name, int(max_steps or self.cfg.max_steps),
                       getattr(self.cfg, "obs_bins", 3))
        weights = tuple(getattr(self.cfg, "reward_weights", ()) or ())
        if len(weights) > 1:
            env = WeightedReward(env, weights)
        plugin = str(getattr(self.cfg, "reward_plugin", "") or "")
        if plugin:
            from .plugins import apply_reward_plugin
            env = apply_reward_plugin(env, plugin)
        return env

    def _build_or_load(self):
        """Внутренний помощник _build_or_load. Параметры: нет. Возвращает: результат."""
        if self.agent is not None:
            return self.agent
        if self._model_exists():
            self.agent = load_learner(
                self.genome["type"], self.model_path, self._make_env(),
                params=self.genome.get("params", {}),
                rules=self.genome.get("rules") or None,
                rule_params=self.genome.get("rule_params") or None)
            return self.agent
        env = self._make_env()
        self.agent = make_learner(
            self.genome["type"], self.genome.get("params", {}), env,
            self.genome.get("rules"), self.genome.get("rule_params"), int(self.cfg.seed))
        return self.agent

    def _evaluate(self) -> dict:
        """Внутренний помощник _evaluate. Параметры: нет. Возвращает: dict."""
        max_steps = int(self.cfg.max_steps)
        env = CountingEnv(self._make_env(max_steps))
        env.mode = EVAL
        seeds = [1000 + i for i in range(int(self.cfg.eval_episodes))]
        mean, std, cost = evaluate_costs(self.agent, env, seeds, max_steps)
        return {"mean": _finite(mean), "std": _finite(std), "cost": _finite(cost),
                "eval_steps": int(env.eval_steps)}

    def _write_state(self, metrics: dict, target: int, finished: bool) -> None:
        """Внутренний помощник _write_state. Параметры: metrics, target, finished. Возвращает: None."""
        os.makedirs(os.path.dirname(self.out) or ".", exist_ok=True)
        payload = {
            "mode": "individual",
            "genome": self.genome,
            "env": self.env_name,
            "model_path": self.model_path,
            "trained_steps": int(self.trained_steps),
            "target_steps": int(target),
            "finished": bool(finished),
            "mean": metrics.get("mean"),
            "std": metrics.get("std"),
            "cost": metrics.get("cost"),
            "history": self.history,
            "config": {key: getattr(self.cfg, key) for key in
                       ("population", "generations", "eval_episodes", "max_steps",
                        "obs_bins", "seed", "types", "reward_weights", "min_mean",
                        "constraints", "lagrange_lr", "hard_constraints")},
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(self.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)

    def _load_state(self) -> dict | None:
        """Внутренний помощник _load_state. Параметры: нет. Возвращает: dict | None."""
        if not os.path.exists(self.out):
            return None
        with open(self.out, encoding="utf-8") as fh:
            return json.load(fh)

    def train(self, steps: int | None = None, resume: bool = True) -> dict:
        """Обучает до `steps` суммарных шагов (по умолчанию cfg.budget_steps).

        При resume=True и наличии чекпоинта продолжает с сохранённого места.
        Возвращает сводку с историей чанков, метриками и путями к модель/чекпоинту.
        """
        state = self._load_state() if resume else None
        target = int(steps if steps is not None else self.cfg.budget_steps)
        if target < 0:
            raise ValueError("целевое число шагов не может быть отрицательным")
        if state is not None:
            self.genome = state.get("genome") or self.genome
            self.trained_steps = int(state.get("trained_steps", 0) or 0)
            self.history = list(state.get("history") or [])
            if self.trained_steps > target:
                target = self.trained_steps
        else:
            self.trained_steps = 0
            self.history = []
        agent = self._build_or_load()
        remaining = max(0, target - self.trained_steps)
        if self.chunk_steps > 0:
            chunk = self.chunk_steps
        else:
            chunk = max(1, remaining)
        metrics: dict = {}
        if remaining <= 0:
            metrics = self._evaluate()
            self._write_state(metrics, target, self.trained_steps >= target)
        while remaining > 0:
            size = min(chunk, remaining)
            env = CountingEnv(self._make_env())
            env.mode = TRAIN
            seed_runtime(int(self.cfg.seed) + int(self.trained_steps))
            started = time.perf_counter()
            agent.fit(env, int(size), int(self.cfg.seed) + int(self.trained_steps))
            elapsed = time.perf_counter() - started
            used = int(env.train_steps)
            self.trained_steps += used
            remaining -= size if used == 0 else min(size, used)
            if used == 0:
                remaining = 0
            os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
            agent.save(self.model_path)
            metrics = self._evaluate()
            metrics.update({
                "trained_steps": int(self.trained_steps),
                "chunk_requested": int(size),
                "chunk_train_steps": used,
                "time_sec": round(elapsed, 4),
            })
            self.history.append(metrics)
            self._write_state(metrics, target, self.trained_steps >= target)
        if not metrics:
            metrics = self._evaluate()
        return {
            "mode": "individual",
            "genome": self.genome,
            "env": self.env_name,
            "trained_steps": int(self.trained_steps),
            "target_steps": int(target),
            "finished": bool(self.trained_steps >= target),
            "mean": metrics.get("mean"),
            "std": metrics.get("std"),
            "cost": metrics.get("cost"),
            "history": list(self.history),
            "model_path": self.model_path,
            "checkpoint": self.out,
        }


def train_individual(genome: dict, cfg: Config, env_name: str | None = None,
                     out: str = "checkpoints/individual.json", steps: int | None = None,
                     chunk_steps: int = 0, resume: bool = True) -> dict:
    """Функция train_individual. Параметры: genome, cfg, env_name, out, steps, chunk_steps, resume. Возвращает: dict."""
    trainer = IndividualTrainer(genome, cfg, env_name=env_name, out=out,
                                chunk_steps=chunk_steps)
    return trainer.train(steps=steps, resume=resume)
