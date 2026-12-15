import csv
import json
from pathlib import Path

from chimera.cli import main as cli_main
from chimera.export import (export_checkpoint, export_multiseed, export_result,
                            log_to_csv, population_rows, result_summary, rows_to_csv_text)


def _sample_result() -> dict:
    return {
        "mode": "evolution",
        "best": {"type": "qlearn", "params": {"epsilon": 0.1}, "rules": ["sticky"],
                 "rule_params": {"sticky": {"p": 0.2}}},
        "best_score": 42.5,
        "best_budget_steps": 100,
        "log": [
            {"gen": 1, "best": 40.0, "mean": 20.0, "worst": 0.0, "types": 2,
             "best_type": "qlearn", "spent_steps": 200, "errors": 0},
            {"gen": 2, "best": 42.5, "mean": 25.0, "worst": 5.0, "types": 2,
             "best_type": "qlearn", "spent_steps": 400, "errors": 0},
        ],
        "population": [
            {"type": "qlearn", "params": {"epsilon": 0.1, "alpha": 0.2}, "rules": ["sticky"]},
            {"type": "sarsa", "params": {"epsilon": 0.3}, "rules": []},
        ],
        "scores": [
            {"mean": 42.5, "std": 1.0, "train_steps": 100, "eval_steps": 20,
             "steps": 120, "time_sec": 0.1, "steps_per_sec": 1200.0, "violated": False},
            {"mean": 5.0, "std": 2.0, "train_steps": 100, "eval_steps": 20,
             "steps": 120, "time_sec": 0.2, "steps_per_sec": 600.0, "violated": False},
        ],
        "spent_steps": 400,
        "stopped": "generations",
    }


def test_rows_to_csv_escapes_structures():
    text = rows_to_csv_text([
        {"gen": 1, "best": 1.5, "params": {"a": 1}, "rules": ["x", "y"]},
        {"gen": 2, "best": 2.5, "extra": "да"},
    ])
    lines = text.strip().splitlines()
    assert lines[0].startswith("gen,best")
    assert "extra" in lines[0]
    parsed = list(csv.DictReader(text.splitlines()))
    assert json.loads(parsed[0]["params"]) == {"a": 1}
    assert json.loads(parsed[0]["rules"]) == ["x", "y"]
    assert parsed[1]["extra"] == "да"
    assert rows_to_csv_text([]) == ""


def test_log_to_csv_and_population_rows(tmp_path):
    result = _sample_result()
    path = tmp_path / "log.csv"
    log_to_csv(result["log"], str(path))
    parsed = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(parsed) == 2
    assert parsed[1]["best"] == "42.5"

    rows = population_rows(result)
    assert len(rows) == 2
    assert rows[0]["type"] == "qlearn"
    assert rows[0]["rules"] == "sticky"
    assert rows[0]["mean"] == 42.5
    assert rows[1]["error"] is None


def test_export_result_writes_all_files(tmp_path):
    result = _sample_result()
    paths = export_result(result, str(tmp_path / "out"), "evolution")
    for key in ("summary", "best_genome", "log_csv", "population_csv"):
        assert Path(paths[key]).exists(), key
    summary = json.loads(Path(paths["summary"]).read_text(encoding="utf-8"))
    assert summary["best_score"] == 42.5
    assert summary["best_type"] == "qlearn"
    assert summary["generations"] == 2
    assert summary["spent_steps"] == 400
    best = json.loads(Path(paths["best_genome"]).read_text(encoding="utf-8"))
    assert best == result["best"]
    rows = list(csv.DictReader(Path(paths["population_csv"]).open(encoding="utf-8")))
    assert [r["type"] for r in rows] == ["qlearn", "sarsa"]


def test_export_checkpoint_and_multiseed(tmp_path):
    ckpt = tmp_path / "run.json"
    ckpt.write_text(json.dumps(_sample_result(), ensure_ascii=False), encoding="utf-8")
    paths = export_checkpoint(str(ckpt))
    assert Path(paths["summary"]).exists()
    assert Path(paths["log_csv"]).exists()

    summary = {
        "search_mode": "evolution",
        "seeds": [1, 2],
        "aggregate": {"mean": 10.0, "std": 1.0, "runs": 2, "best_seed": 2},
        "per_seed": [
            {"seed": 1, "best_score": 9.0, "spent_steps": 10,
             "best": {"type": "qlearn"}},
            {"seed": 2, "best_score": 11.0, "spent_steps": 12,
             "best": {"type": "sarsa"}},
        ],
    }
    paths = export_multiseed(summary, str(tmp_path / "ms"))
    data = json.loads(Path(paths["summary"]).read_text(encoding="utf-8"))
    assert data["mode"] == "multi-seed"
    assert data["aggregate"]["mean"] == 10.0
    rows = list(csv.DictReader(Path(paths["seeds_csv"]).open(encoding="utf-8")))
    assert [r["seed"] for r in rows] == ["1", "2"]
    assert rows[1]["best_type"] == "sarsa"


def test_cli_export_flag(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    export_dir = tmp_path / "export"
    monkeypatch.setattr("sys.argv", [
        "chimera", "--env", "forage", "--types", "qlearn", "--population", "2",
        "--generations", "1", "--budget", "30", "--episodes", "1", "--max-steps", "15",
        "--workers", "1", "--no-baseline", "--out", str(out), "--export", str(export_dir),
    ])
    cli_main()
    assert (export_dir / "summary.json").exists()
    assert (export_dir / "log.csv").exists()
    summary = json.loads((export_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "evolution"
    assert summary["log_rows"] == 1
    assert result_summary(_sample_result())["generations"] == 2
