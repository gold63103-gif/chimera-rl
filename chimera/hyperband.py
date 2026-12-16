"""Hyperband поверх ASHA: несколько корзин (brackets) с разными стартовыми бюджетами.

Классический Hyperband (Li et al., 2017): при максимальном ресурсе R и параметре eta
перебираются корзины s = s_max ... 0. В корзине s запускается n = ceil((s_max+1)/(s+1) * eta^s)
конфигураций с начальным бюджетом r = R / eta^s, затем на каждой ступени число особей
сокращается в eta раз, а бюджет растёт в eta раз. В отличие от одной ASHA-сетки, Hyperband
явно балансирует «много дешёвых» и «мало дорогих» испытаний, а в лог пишется, сколько
особей и каких типов отсеяно на каждой ступени.
"""

import copy
import math
import time

import numpy as np

from .metrics import summarize_scores
from .search import (ASHA, Config, CountingEnv, EVAL, NEG_INF, TRAIN, _read_json,
                     _rng_from_state, _steps, _write_json, default_genome, fitness_of,
                     score_many)


class Hyperband:
    """Класс Hyperband."""
    def __init__(self, cfg: Config, eta: int | None = None, max_configs: int | None = None):
        """Внутренний помощник __init__. Параметры: cfg, eta, max_configs. Возвращает: результат."""
        self.cfg = cfg
        self.eta = max(2, int(eta if eta is not None else getattr(cfg, "eta", 3) or 3))
        self.max_configs = int(max_configs) if max_configs else 0
        self.rng = np.random.default_rng(cfg.seed)
        self.log: list[dict] = []
        self.eliminated: list[dict] = []
        self.best: dict | None = None
        self.best_score = NEG_INF
        self.best_budget = 0
        self.candidates: list[dict] = []
        self.bracket_idx = 0
        self.rung_idx = 0
        self.phase = "init"
        self.checked: dict[str, int] = {}
        self.spent = {TRAIN: 0, EVAL: 0}

    def brackets_spec(self) -> list[dict]:
        """Расписание корзин и ступеней: бюджеты, число особей, сколько остаётся."""
        R = max(1, int(self.cfg.budget_steps))
        eta = self.eta
        s_max = int(math.floor(math.log(R, eta))) if R > 1 else 0
        specs: list[dict] = []
        for s in range(s_max, -1, -1):
            n = int(math.ceil((s_max + 1) / (s + 1) * (eta ** s)))
            if self.max_configs:
                n = max(1, min(n, self.max_configs))
            r = R / (eta ** s)
            rungs: list[dict] = []
            for i in range(s + 1):
                n_i = int(math.floor(n * (eta ** (-i))))
                if n_i < 1:
                    break
                budget = max(1, min(R, int(round(r * (eta ** i)))))
                if rungs and budget < rungs[-1]["budget"]:
                    budget = rungs[-1]["budget"]
                last = i == s
                keep = 1 if last else max(1, int(math.floor(n_i / eta)))
                keep = min(keep, n_i)
                rungs.append({"budget": budget, "configs": n_i, "keep": keep})
            if rungs:
                rungs[-1]["keep"] = 1
                specs.append({"bracket": s, "configs": n, "rungs": rungs})
        return specs

    def rung_config(self, budget: int) -> Config:
        """Конфиг ступени: на малом бюджете меньше эпизодов оценки (как в ASHA)."""
        episodes = int(self.cfg.eval_episodes)
        if getattr(self.cfg, "asha_adaptive_eval", False):
            top = max(1, int(self.cfg.budget_steps))
            scaled = int(math.ceil(episodes * max(budget, 1) / top))
            episodes = max(2, min(episodes, scaled))
        return Config(**{**self.cfg.__dict__, "budget_steps": int(budget),
                         "eval_episodes": episodes})

    def total_spent(self) -> int:
        """Функция total_spent. Параметры: нет. Возвращает: int."""
        return int(self.spent[TRAIN] + self.spent[EVAL])

    def _sample(self, count: int) -> list[dict]:
        """Внутренний помощник _sample. Параметры: count. Возвращает: list[dict]."""
        types = list(self.cfg.types)
        return [default_genome(types[i % len(types)], self.cfg, self.rng, True)
                for i in range(count)]

    def run(self, resume: bool = False) -> dict:
        """Функция run. Параметры: resume. Возвращает: dict."""
        specs = self.brackets_spec()
        if not resume or not (self.candidates or self.log):
            self.bracket_idx = 0
            self.rung_idx = 0
            self.candidates = []
            self.log = []
            self.eliminated = []
            self.spent = {TRAIN: 0, EVAL: 0}
            self.checked = {}
            self.best = None
            self.best_score = NEG_INF
            self.best_budget = 0
        self.phase = "halving"
        stopped = "brackets"
        while self.bracket_idx < len(specs):
            cap = int(getattr(self.cfg, "total_budget_steps", 0) or 0)
            if cap and self.total_spent() >= cap:
                stopped = "total_budget_steps"
                break
            bracket = specs[self.bracket_idx]
            if not self.candidates:
                self.candidates = self._sample(bracket["configs"])
            rungs = bracket["rungs"]
            if self.rung_idx >= len(rungs):
                self.bracket_idx += 1
                self.rung_idx = 0
                self.candidates = []
                continue
            rung = rungs[self.rung_idx]
            budget = int(rung["budget"])
            keep = min(int(rung["keep"]), len(self.candidates))
            sub = self.rung_config(budget)
            scores = score_many(self.candidates, sub, self.cfg.workers)
            train, evaluation = _steps(scores)
            self.spent[TRAIN] += train
            self.spent[EVAL] += evaluation
            for genome in self.candidates:
                key = genome["type"]
                self.checked[key] = self.checked.get(key, 0) + 1

            means = np.asarray([float(s.get("mean", NEG_INF)) for s in scores], dtype=float)
            finite = means[np.isfinite(means)]
            fitness = np.asarray([fitness_of(s) for s in scores], dtype=float)
            order = np.argsort(fitness)[::-1]
            kept_idx = [int(i) for i in order[:keep]]
            dropped_idx = [int(i) for i in order[keep:]]
            survivors = [self.candidates[i] for i in kept_idx]
            dropped = [self.candidates[i] for i in dropped_idx]
            if finite.size:
                best_idx = int(np.argmax(means))
                if float(means[best_idx]) > self.best_score:
                    self.best_score = float(means[best_idx])
                    self.best = copy.deepcopy(self.candidates[best_idx])
                    self.best_budget = budget

            worst_kept = float(fitness[kept_idx[-1]]) if kept_idx else None
            best_dropped = float(fitness[dropped_idx[0]]) if dropped_idx else None
            dropped_types: dict[str, int] = {}
            for genome in dropped:
                dropped_types[genome["type"]] = dropped_types.get(genome["type"], 0) + 1
            elimination = {
                "bracket": bracket["bracket"], "rung": self.rung_idx,
                "budget": budget, "count": len(dropped),
                "types": dropped_types,
            }
            timing = summarize_scores(scores)
            self.eliminated.append(elimination)
            self.log.append({
                "bracket": bracket["bracket"],
                "rung": self.rung_idx,
                "budget": budget,
                "best": float(finite.max()) if finite.size else NEG_INF,
                "mean": float(finite.mean()) if finite.size else NEG_INF,
                "kept": keep,
                "candidates": len(self.candidates),
                "eliminated": len(dropped),
                "eliminated_types": dropped_types,
                "worst_kept_fitness": worst_kept,
                "best_eliminated_fitness": best_dropped,
                "kept_types": sorted({g["type"] for g in survivors}),
                "genome_train_steps": train,
                "genome_eval_steps": evaluation,
                "genome_steps": train + evaluation,
                "genome_time_sec": timing["time_sec"],
                "genome_train_time_sec": timing["train_time_sec"],
                "genome_eval_time_sec": timing["eval_time_sec"],
                "steps_per_sec": timing["steps_per_sec"],
                "spent_train_steps": int(self.spent[TRAIN]),
                "spent_eval_steps": int(self.spent[EVAL]),
                "spent_steps": self.total_spent(),
                "errors": sum(1 for s in scores if s.get("error")),
            })
            self.candidates = survivors
            self.rung_idx += 1
            if self.rung_idx >= len(rungs):
                self.bracket_idx += 1
                self.rung_idx = 0
                self.candidates = []
        self.phase = "done"
        return {"best": self.best, "best_score": self.best_score,
                "best_budget_steps": self.best_budget,
                "log": self.log, "population": self.candidates,
                "scores": [], "spent": dict(self.spent),
                "spent_steps": self.total_spent(),
                "eliminated": self.eliminated,
                "eta": self.eta, "phase": self.phase,
                "checked": dict(self.checked), "stopped": stopped}

    def save(self, path: str) -> None:
        """Функция save. Параметры: path. Возвращает: None."""
        _write_json(path, {
            "mode": "hyperband", "config": self.cfg.__dict__,
            "eta": self.eta, "max_configs": self.max_configs,
            "candidates": self.candidates, "population": self.candidates,
            "best": self.best, "best_score": self.best_score,
            "best_budget_steps": self.best_budget,
            "log": self.log, "eliminated": self.eliminated,
            "bracket_idx": self.bracket_idx, "rung_idx": self.rung_idx,
            "phase": self.phase, "checked": self.checked, "spent": self.spent,
            "rng_state": self.rng.bit_generator.state,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    @classmethod
    def load(cls, path: str) -> "Hyperband":
        """Функция load. Параметры: path. Возвращает: 'Hyperband'."""
        data = _read_json(path)
        fields = Config.__dataclass_fields__
        cfg = Config(**{k: v for k, v in data.get("config", {}).items() if k in fields})
        hb = cls(cfg, eta=data.get("eta"), max_configs=data.get("max_configs") or None)
        hb.candidates = data.get("candidates") or data.get("population") or []
        hb.log = data.get("log") or []
        hb.eliminated = data.get("eliminated") or []
        hb.best = data.get("best")
        hb.best_score = float(data.get("best_score", NEG_INF))
        hb.best_budget = int(data.get("best_budget_steps", 0) or 0)
        hb.bracket_idx = int(data.get("bracket_idx", 0) or 0)
        hb.rung_idx = int(data.get("rung_idx", 0) or 0)
        hb.phase = data.get("phase") or "halving"
        hb.checked = dict(data.get("checked") or {})
        spent = data.get("spent") or {}
        hb.spent = {TRAIN: int(spent.get(TRAIN, 0)), EVAL: int(spent.get(EVAL, 0))}
        hb.rng = _rng_from_state(cfg.seed, data.get("rng_state"))
        return hb
