import json
from pathlib import Path

from chimera.plan import format_plan, plan_digest, seed_plan
from chimera.search import ASHA, Config, Evolution, env_spec, score_worker


def _inprocess_score_many(genomes, cfg, workers, on_result=None):
    results = [score_worker((genome, cfg)) for genome in genomes]
    if on_result is not None:
        for idx, result in enumerate(results):
            on_result(idx, result)
    return results


def _cfg(**kw) -> Config:
    base = dict(env="forage", population=2, generations=3, budget_steps=100,
                eval_episodes=2, max_steps=20, workers=1, seed=1, types=("qlearn",))
    base.update(kw)
    return Config(**base)


def test_seed_plan_evolution_is_deterministic():
    cfg = _cfg()
    first = seed_plan(cfg, "evolution", seeds=(1, 2))
    second = seed_plan(cfg, "evolution", seeds=(1, 2))
    assert first == second
    assert plan_digest(first) == plan_digest(second)
    assert first["mode"] == "evolution"
    assert first["seeds"] == [1, 2]
    assert len(first["seed_plan"]) == 2
    assert first["seed_plan"][0]["eval_seeds"] == [1000, 1001]
    totals = first["totals"]
    assert totals["runs"] == 2
    assert totals["individuals"] == 2 * 3 * 2
    assert totals["train_steps"] == 12 * 100
    max_steps = int(env_spec("forage", cfg)["max_steps"])
    assert totals["eval_steps"] == 12 * 2 * max_steps
    assert totals["total_steps"] == totals["train_steps"] + totals["eval_steps"]

    other = seed_plan(_cfg(seed=2), "evolution")
    assert other["seeds"] == [2]
    assert plan_digest(other) != plan_digest(seed_plan(_cfg(seed=1), "evolution"))


def test_seed_plan_modes():
    cfg = _cfg(population=2, budget_steps=81, eta=3)
    asha_plan = seed_plan(cfg, "asha")
    assert len(asha_plan["estimate"]["detail"]["rungs"]) == len(ASHA(cfg).schedule())
    assert asha_plan["totals"]["individuals"] > 0

    hb_plan = seed_plan(cfg, "hyperband", hyperband_eta=3, hyperband_max_configs=2)
    assert len(hb_plan["estimate"]["detail"]["brackets"]) > 0
    assert all(row["configs"] <= 2 for row in hb_plan["estimate"]["detail"]["brackets"])
    assert hb_plan["totals"]["total_steps"] > 0

    pbt_plan = seed_plan(cfg, "pbt", pbt_rounds=4, pbt_steps_per_round=50)
    assert pbt_plan["estimate"]["detail"]["rounds"] == 4
    assert pbt_plan["totals"]["individuals"] == 4 * cfg.population
    assert pbt_plan["totals"]["train_steps"] == 4 * cfg.population * 50


def test_format_plan_text():
    plan = seed_plan(_cfg(), "evolution", seeds=(1,))
    text = format_plan(plan)
    assert "dry-run" in text
    assert "отпечаток плана" in text
    assert "обучение не запускалось" in text


def test_cli_dry_run_does_not_train(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    out = tmp_path / "never.json"
    plan_path = tmp_path / "plan.json"
    monkeypatch.setattr("sys.argv", [
        "chimera", "--env", "forage", "--types", "qlearn", "--population", "2",
        "--generations", "2", "--budget", "30", "--episodes", "1", "--max-steps", "10",
        "--dry-run", "--plan-out", str(plan_path), "--out", str(out),
    ])
    main()
    text = capsys.readouterr().out
    assert "dry-run" in text
    assert not out.exists()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["mode"] == "evolution"
    assert plan["seeds"] == [1]
    assert len(plan["digest"]) == 16
    assert plan["totals"]["total_steps"] > 0


def test_cli_plan_out_with_real_run(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    monkeypatch.setattr("chimera.search.score_many", _inprocess_score_many)
    out = tmp_path / "run.json"
    plan_path = tmp_path / "plan.json"
    monkeypatch.setattr("sys.argv", [
        "chimera", "--env", "forage", "--types", "qlearn", "--population", "2",
        "--generations", "1", "--budget", "30", "--episodes", "1", "--max-steps", "10",
        "--workers", "1", "--no-baseline", "--plan-out", str(plan_path), "--out", str(out),
    ])
    main()
    assert out.exists()
    assert plan_path.exists()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["mode"] == "evolution"
    assert "план сохранён" in capsys.readouterr().out
