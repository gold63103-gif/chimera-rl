import json
import subprocess
import sys
from pathlib import Path

import pytest

from chimera.search import Config
from chimera.seeds import (aggregate_seed_results, format_seed_summary, parse_seeds,
                           run_seeds)

ROOT = Path(__file__).resolve().parents[1]


def test_parse_seeds():
    assert parse_seeds("1,2,3") == (1, 2, 3)
    assert parse_seeds(" 7 ") == (7,)
    assert parse_seeds([1, 2]) == (1, 2)
    with pytest.raises(ValueError):
        parse_seeds("1,abc")
    with pytest.raises(ValueError):
        parse_seeds("1,1")


def test_aggregate_seed_results():
    per_seed = [
        {"seed": 1, "best_score": 10.0, "spent_steps": 100},
        {"seed": 2, "best_score": 20.0, "spent_steps": 120},
        {"seed": 3, "best_score": 30.0, "spent_steps": 140},
    ]
    agg = aggregate_seed_results(per_seed)
    assert agg["runs"] == 3
    assert agg["mean"] == pytest.approx(20.0)
    assert agg["std"] == pytest.approx(10.0)
    assert agg["min"] == 10.0 and agg["max"] == 30.0
    assert agg["median"] == pytest.approx(20.0)
    assert agg["best_seed"] == 3
    assert agg["total_spent_steps"] == 360
    assert agg["ci95"] > 0


def test_aggregate_handles_empty_and_none():
    agg = aggregate_seed_results([
        {"seed": 1, "best_score": None, "spent_steps": 5},
        {"seed": 2, "best_score": float("-inf"), "spent_steps": 5},
    ])
    assert agg["runs"] == 0
    assert agg["mean"] is None
    assert agg["best_seed"] is None
    assert agg["total_spent_steps"] == 10


def test_run_seeds_tiny_config():
    cfg = Config(env="forage", population=2, generations=1, budget_steps=30,
                 eval_episodes=1, max_steps=15, workers=1, seed=1,
                 types=("qlearn",), out_path="")
    summary = run_seeds(cfg, (1, 2), mode="evolution")
    assert len(summary["per_seed"]) == 2
    assert [row["seed"] for row in summary["per_seed"]] == [1, 2]
    assert summary["aggregate"]["runs"] == 2
    assert summary["aggregate"]["mean"] is not None
    text = format_seed_summary(summary)
    assert "mean=" in text
    assert "сид" in text


def test_cli_seeds_writes_aggregate(tmp_path):
    out = tmp_path / "seeds.json"
    report = tmp_path / "seeds.md"
    result = subprocess.run(
        [sys.executable, "-m", "chimera.cli", "--env", "forage", "--types", "qlearn",
         "--population", "2", "--generations", "1", "--budget", "30", "--episodes", "1",
         "--max-steps", "15", "--workers", "1", "--seeds", "1,2",
         "--out", str(out), "--report", str(report)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert "mean=" in result.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["mode"] == "multi-seed"
    assert data["seeds"] == [1, 2]
    assert data["aggregate"]["runs"] == 2
    assert report.exists() and "несколько сидов" in report.read_text(encoding="utf-8")


def test_cli_seeds_invalid_exit_code():
    result = subprocess.run(
        [sys.executable, "-m", "chimera.cli", "--seeds", "1,x", "--out", "unused.json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert result.returncode == 2
    assert "ошибка --seeds" in result.stderr
