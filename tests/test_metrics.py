import json
from pathlib import Path

import pytest

from chimera.metrics import (budget_summary, format_performance, performance_summary,
                             summarize_scores)
from chimera.search import Config, Evolution, score_worker


def _inprocess_score_many(genomes, cfg, workers, on_result=None):
    results = [score_worker((genome, cfg)) for genome in genomes]
    if on_result is not None:
        for idx, result in enumerate(results):
            on_result(idx, result)
    return results


def test_summarize_scores():
    scores = [
        {"steps": 120, "train_steps": 100, "eval_steps": 20,
         "time_sec": 0.4, "train_time_sec": 0.3, "eval_time_sec": 0.1},
        {"steps": 80, "train_steps": 60, "eval_steps": 20,
         "time_sec": 0.6, "train_time_sec": 0.5, "eval_time_sec": 0.1},
    ]
    summary = summarize_scores(scores)
    assert summary["individuals"] == 2
    assert summary["steps"] == 200
    assert summary["train_steps"] == 160
    assert summary["eval_steps"] == 40
    assert summary["time_sec"] == pytest.approx(1.0)
    assert summary["train_time_sec"] == pytest.approx(0.8)
    assert summary["eval_time_sec"] == pytest.approx(0.2)
    assert summary["steps_per_sec"] == pytest.approx(200.0)
    assert summary["errors"] == 0

    assert summarize_scores([])["steps_per_sec"] == 0.0
    assert summarize_scores([{"steps": 10, "error": "boom"}])["errors"] == 1


def test_budget_summary():
    summary = budget_summary(60, 100)
    assert summary["cap_steps"] == 100
    assert summary["spent_steps"] == 60
    assert summary["remaining_steps"] == 40
    assert summary["used_ratio"] == pytest.approx(0.6)
    assert summary["exhausted"] is False
    done = budget_summary(150, 100)
    assert done["remaining_steps"] == 0
    assert done["exhausted"] is True
    unbounded = budget_summary(25, 0)
    assert unbounded["remaining_steps"] is None
    assert unbounded["used_ratio"] is None
    assert unbounded["exhausted"] is False


def test_score_worker_reports_timing():
    cfg = Config(env="forage", budget_steps=30, eval_episodes=2, max_steps=10,
                 workers=1, seed=1, types=("qlearn",))
    result = score_worker(({"type": "qlearn", "params": {}}, cfg))
    assert result["steps"] > 0
    assert result["time_sec"] > 0
    assert result["train_time_sec"] >= 0 and result["eval_time_sec"] >= 0
    assert result["time_sec"] == pytest.approx(result["train_time_sec"] + result["eval_time_sec"])
    assert result["steps_per_sec"] == pytest.approx(result["steps"] / result["time_sec"])


def test_evolution_log_tracks_timing(monkeypatch):
    monkeypatch.setattr("chimera.search.score_many", _inprocess_score_many)
    cfg = Config(env="forage", population=2, generations=1, budget_steps=30,
                 eval_episodes=1, max_steps=10, workers=1, seed=1,
                 types=("qlearn",), out_path="")
    result = Evolution(cfg).run()
    row = result["log"][0]
    assert row["genome_time_sec"] > 0
    assert row["steps_per_sec"] > 0
    assert row["genome_train_time_sec"] >= 0
    assert row["genome_eval_time_sec"] >= 0
    summary = performance_summary(result, cap_steps=10000)
    assert summary["timing"]["individuals"] == 2
    assert summary["budget"]["spent_steps"] == result["spent_steps"]
    text = format_performance(summary)
    assert "Эффективность" in text
    assert "шагов/с" in text
    assert "Бюджет" in text


def test_format_performance_without_cap():
    summary = {"timing": {"individuals": 1, "steps": 50, "time_sec": 0.5, "steps_per_sec": 100.0},
               "budget": budget_summary(50, 0)}
    text = format_performance(summary)
    assert "лимит не задан" in text


def test_cli_prints_performance(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    monkeypatch.setattr("chimera.search.score_many", _inprocess_score_many)
    out = tmp_path / "run.json"
    monkeypatch.setattr("sys.argv", [
        "chimera", "--env", "forage", "--types", "qlearn", "--population", "2",
        "--generations", "1", "--budget", "30", "--episodes", "1", "--max-steps", "10",
        "--workers", "1", "--no-baseline", "--out", str(out),
    ])
    main()
    text = capsys.readouterr().out
    assert "Эффективность:" in text
    assert "Бюджет:" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["log"][0]["steps_per_sec"] > 0
    assert data["log"][0]["genome_time_sec"] > 0
