import csv
import json
from pathlib import Path

import pytest

from chimera import bench
from chimera.bench import (_ci95, format_leaderboard, leaderboard, leaderboard_to_csv,
                           leaderboard_to_markdown)


def _tables() -> dict:
    return {
        "forage": {
            "small": {"mean": 220.0, "std": 10.0, "seeds": [210.0, 230.0]},
            "universal": {"mean": 85.0, "std": 5.0, "seeds": [80.0, 90.0]},
        },
        "cartpole": {
            "small": {"mean": 110.0, "std": 8.0, "seeds": [102.0, 118.0]},
            "universal": {"mean": 300.0, "std": 20.0, "seeds": [280.0, 320.0]},
        },
    }


def test_ci95_monotonic_and_single_value():
    assert _ci95([1.0]) == 0.0
    narrow = _ci95([10.0, 10.1, 9.9, 10.05])
    wide = _ci95([1.0, 50.0, 10.0, 40.0])
    assert narrow >= 0.0
    assert wide > narrow


def test_leaderboard_ranking_and_fields():
    rows = leaderboard(_tables(), ["forage", "cartpole"])
    assert [row["kind"] for row in rows] == ["universal", "small"]
    assert [row["rank"] for row in rows] == [1, 2]
    top = rows[0]
    assert top["overall"] > rows[1]["overall"]
    assert set(top["per_env"]) == {"forage", "cartpole"}
    assert top["per_env"]["cartpole"]["mean"] == 300.0
    assert top["per_env"]["cartpole"]["ci95"] >= 0.0
    assert top["overall_ci95"] >= 0.0
    assert "overall_std" in top


def test_leaderboard_handles_missing_kind():
    tables = _tables()
    tables["cartpole"] = {"small": tables["cartpole"]["small"]}
    rows = leaderboard(tables, ["forage", "cartpole"])
    universal = next(r for r in rows if r["kind"] == "universal")
    assert set(universal["per_env"]) == {"forage"}
    assert universal["overall"] == pytest.approx(
        universal["per_env"]["forage"]["normalized"] * 100.0)


def test_format_csv_markdown():
    tables = _tables()
    rows = leaderboard(tables, ["forage", "cartpole"])
    text = format_leaderboard(rows, ["forage", "cartpole"])
    assert "Сводный рейтинг" in text
    assert "universal" in text and "small" in text
    assert "cartpole" in text

    csv_text = leaderboard_to_csv(rows, ["forage", "cartpole"])
    parsed = list(csv.DictReader(csv_text.splitlines()))
    assert [row["kind"] for row in parsed] == ["universal", "small"]
    assert parsed[0]["rank"] == "1"
    assert "forage_mean" in parsed[0] and "cartpole_ci95" in parsed[0]

    md = leaderboard_to_markdown(rows, tables, {"budget": 100, "seeds": [1, 2]})
    assert md.startswith("# Отчёт bench")
    assert "## forage" in md and "## cartpole" in md
    assert "## Сводный рейтинг" in md
    assert "| universal |" in md
    assert "budget" in md


def test_bench_main_exports_reports(tmp_path, monkeypatch):
    tables = _tables()

    def fake_measure(env, kinds, budget, episodes, seeds, workers, max_steps):
        selected = {kind: dict(tables[env][kind]) for kind in kinds if kind in tables[env]}
        return selected

    monkeypatch.setattr(bench, "measure", fake_measure)
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"
    out_csv = tmp_path / "bench.csv"
    monkeypatch.setattr("sys.argv", [
        "chimera-bench", "--types", "small,universal", "--seeds", "1,2",
        "--out", str(out_json), "--out-md", str(out_md), "--out-csv", str(out_csv),
    ])
    bench.main()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "leaderboard" in payload
    assert payload["leaderboard"][0]["kind"] == "universal"
    assert payload["config"]["seeds"] == [1, 2]
    assert out_md.exists() and "Сводный рейтинг" in out_md.read_text(encoding="utf-8")
    assert out_csv.exists() and "universal" in out_csv.read_text(encoding="utf-8")
