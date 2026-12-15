import json

import pytest

from chimera.hyperband import Hyperband
from chimera.search import Config, score_worker


def _inprocess_score_many(genomes, cfg, workers, on_result=None):
    results = [score_worker((genome, cfg)) for genome in genomes]
    if on_result is not None:
        for idx, result in enumerate(results):
            on_result(idx, result)
    return results


@pytest.fixture(autouse=True)
def _fast_scoring(monkeypatch):
    monkeypatch.setattr("chimera.hyperband.score_many", _inprocess_score_many)


def _cfg(**kw) -> Config:
    base = dict(env="forage", population=2, budget_steps=81, eval_episodes=2,
                max_steps=10, workers=1, seed=1, types=("qlearn", "sarsa"), out_path="")
    base.update(kw)
    return Config(**base)


def test_brackets_spec_invariants():
    hb = Hyperband(_cfg(), eta=3)
    specs = hb.brackets_spec()
    assert [s["bracket"] for s in specs] == [4, 3, 2, 1, 0]
    assert specs[0]["configs"] == 81
    assert specs[-1]["configs"] == 5
    for spec in specs:
        rungs = spec["rungs"]
        assert len(rungs) == spec["bracket"] + 1
        assert rungs[-1]["budget"] == 81
        assert rungs[-1]["keep"] == 1
        budgets = [r["budget"] for r in rungs]
        assert budgets == sorted(budgets)
        for rung in rungs:
            assert 1 <= rung["budget"] <= 81
            assert 1 <= rung["keep"] <= rung["configs"]


def test_brackets_respect_eta_and_cap():
    hb = Hyperband(_cfg(budget_steps=40), eta=2, max_configs=2)
    specs = hb.brackets_spec()
    assert len(specs) == 6
    for spec in specs:
        assert 1 <= spec["configs"] <= 2
        for rung in spec["rungs"]:
            assert rung["configs"] <= 2
            assert rung["budget"] <= 40


def test_hyperband_run_tracks_elimination(tmp_path):
    cfg = _cfg(budget_steps=8)
    hb = Hyperband(cfg, eta=2, max_configs=2)
    result = hb.run()
    assert result["best"] is not None
    assert result["best"]["type"] in ("qlearn", "sarsa")
    assert result["best_score"] == result["best_score"]  # не NaN
    assert result["spent_steps"] > 0
    assert len(result["log"]) > 0
    assert len(result["eliminated"]) == len(result["log"])
    for row, elim in zip(result["log"], result["eliminated"]):
        assert row["candidates"] == row["kept"] + row["eliminated"]
        assert elim["count"] == row["eliminated"]
        assert elim["budget"] == row["budget"]
        assert sum(elim["types"].values()) == elim["count"]
        assert row["budget"] <= 8
        assert "worst_kept_fitness" in row
        assert "kept_types" in row
    assert 8 in [row["budget"] for row in result["log"]]

    path = tmp_path / "hb.json"
    hb.save(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["mode"] == "hyperband"
    loaded = Hyperband.load(str(path))
    assert loaded.log == hb.log
    assert loaded.eliminated == hb.eliminated
    assert loaded.bracket_idx == hb.bracket_idx
    assert loaded.best_score == hb.best_score
    resumed = loaded.run(resume=True)
    assert len(resumed["log"]) == len(hb.log)


def test_cli_hyperband_run(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    out = tmp_path / "hb.json"
    monkeypatch.setattr("sys.argv", [
        "chimera", "--env", "forage", "--types", "qlearn", "--budget", "9",
        "--population", "2", "--episodes", "2", "--max-steps", "10", "--workers", "1",
        "--hyperband", "--hb-eta", "3", "--hb-max-configs", "2", "--no-baseline",
        "--out", str(out),
    ])
    main()
    text = capsys.readouterr().out
    assert "корзина" in text
    assert "отсеяно" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["mode"] == "hyperband"
    assert data["best"] is not None
    assert data["log"] and all("eliminated" in row for row in data["log"])
