import json
from pathlib import Path

import pytest

from chimera.search import Config, Evolution, score_worker
from chimera.sensitivity import (analyze_checkpoint, analyze_history, format_sensitivity,
                                 log_trend, ranked_params)


def _inprocess_score_many(genomes, cfg, workers, on_result=None):
    results = [score_worker((genome, cfg)) for genome in genomes]
    if on_result is not None:
        for idx, result in enumerate(results):
            on_result(idx, result)
    return results


def _genomes():
    return [
        {"type": "qlearn", "params": {"epsilon": 0.1, "gamma": 0.9}, "rules": []},
        {"type": "qlearn", "params": {"epsilon": 0.2, "gamma": 0.8}, "rules": ["sticky"]},
        {"type": "sarsa", "params": {"epsilon": 0.3, "gamma": 0.7}, "rules": ["sticky"]},
        {"type": "sarsa", "params": {"epsilon": 0.4, "gamma": 0.6}, "rules": ["sticky"]},
    ]


def test_analyze_history_importance():
    scores = [{"mean": 10.0, "std": 1.0}, {"mean": 20.0, "std": 2.0},
              {"mean": 30.0, "std": 3.0}, {"mean": 40.0, "std": 4.0}]
    summary = analyze_history(_genomes(), scores)
    assert summary["samples"] == 4
    eps = summary["params"]["epsilon"]
    assert eps["spearman"] == pytest.approx(1.0)
    assert eps["pearson"] == pytest.approx(1.0, abs=1e-6)
    assert eps["importance"] == pytest.approx(1.0)
    assert eps["best_value"] == pytest.approx(0.4)
    assert eps["best_mean"] == pytest.approx(40.0)
    assert eps["distinct_values"] == 4
    gamma = summary["params"]["gamma"]
    assert gamma["spearman"] == pytest.approx(-1.0)
    assert gamma["importance"] == pytest.approx(1.0)
    ranked = ranked_params(summary)
    assert {row["name"] for row in ranked[:2]} == {"epsilon", "gamma"}
    assert summary["types"]["qlearn"]["count"] == 2
    assert summary["types"]["qlearn"]["mean"] == pytest.approx(15.0)
    assert summary["types"]["sarsa"]["mean"] == pytest.approx(35.0)
    rule = summary["rules"]["sticky"]
    assert rule["with_count"] == 3 and rule["without_count"] == 1
    assert rule["delta"] == pytest.approx(20.0)
    assert "corr_mean_std" in summary["controls"]


def test_analyze_history_skips_bad_and_empty():
    summary = analyze_history([
        {"type": "qlearn", "params": {"epsilon": 0.1}},
        {"type": "qlearn", "params": {"epsilon": 0.2}},
        {"type": "qlearn", "params": {"epsilon": 0.3}},
    ], [{"mean": 10.0}, {"mean": None}, {"mean": float("nan")}])
    assert summary["samples"] == 1
    assert summary["params"] == {}
    empty = analyze_history([], [])
    assert empty["samples"] == 0
    text = format_sensitivity(empty)
    assert "Недостаточно данных" in text


def test_log_trend():
    trend = log_trend([{"gen": 1, "best": 10.0}, {"gen": 2, "best": 25.0},
                       {"gen": 3, "best": 20.0}])
    assert trend["rows"] == 3
    assert trend["first_best"] == 10.0
    assert trend["last_best"] == 20.0
    assert trend["max_best"] == 25.0
    assert trend["delta_best"] == pytest.approx(10.0)
    assert log_trend([])["rows"] == 0


def test_analyze_saved_evolution_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr("chimera.search.score_many", _inprocess_score_many)
    cfg = Config(env="forage", population=3, generations=2, budget_steps=30,
                 eval_episodes=1, max_steps=10, workers=1, seed=1,
                 types=("qlearn", "sarsa"), out_path="")
    evo = Evolution(cfg)
    evo.run()
    path = tmp_path / "evo.json"
    evo.save(str(path))
    summary = analyze_checkpoint(str(path))
    assert summary["mode"] == "evolution"
    assert summary["samples"] >= 3
    assert summary["params"]
    assert any(key in summary["params"] for key in ("epsilon", "alpha", "gamma"))
    assert summary["log"]["rows"] == 2
    text = format_sensitivity(summary)
    assert "Анализ чувствительности" in text
    assert "Гиперпараметры" in text
    assert "Лог:" in text


def test_cli_sensitivity_flag(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    checkpoint = tmp_path / "ckpt.json"
    checkpoint.write_text(json.dumps({
        "mode": "evolution",
        "scored_population": _genomes(),
        "scores": [{"mean": 10.0}, {"mean": 20.0}, {"mean": 30.0}, {"mean": 40.0}],
        "log": [{"gen": 1, "best": 10.0}, {"gen": 2, "best": 40.0}],
        "best": {"type": "sarsa"},
        "best_score": 40.0,
    }), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["chimera", "--sensitivity", str(checkpoint)])
    main()
    out = capsys.readouterr().out
    assert "Анализ чувствительности" in out
    assert "epsilon" in out
    assert "sticky" in out

    monkeypatch.setattr("sys.argv", ["chimera", "--sensitivity", str(tmp_path / "нет.json")])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert "ошибка --sensitivity" in capsys.readouterr().err
