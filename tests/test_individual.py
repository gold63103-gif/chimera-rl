import json
from pathlib import Path

from chimera.individual import IndividualTrainer, train_individual
from chimera.search import Config


def _cfg(tmp_path: Path) -> Config:
    return Config(env="forage", budget_steps=60, eval_episodes=2, max_steps=10,
                  workers=1, seed=1, types=("qlearn",),
                  checkpoint_dir=str(tmp_path / "checkpoints"))


GENOME = {"type": "qlearn", "params": {"epsilon": 0.2, "alpha": 0.2, "gamma": 0.9},
          "rules": [], "rule_params": {}}


def test_individual_chunked_training_and_checkpoint(tmp_path):
    out = tmp_path / "ind.json"
    trainer = IndividualTrainer(GENOME, _cfg(tmp_path), out=str(out), chunk_steps=20)
    result = trainer.train(steps=60)
    assert result["trained_steps"] == 60
    assert result["finished"] is True
    assert result["mean"] is not None and result["std"] is not None
    assert len(result["history"]) == 3
    assert [row["chunk_train_steps"] for row in result["history"]] == [20, 20, 20]
    assert out.exists()
    assert Path(result["model_path"] + ".npz").exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["mode"] == "individual"
    assert data["trained_steps"] == 60
    assert data["finished"] is True
    assert len(data["history"]) == 3


def test_individual_resume_continues_from_checkpoint(tmp_path):
    out = tmp_path / "ind.json"
    cfg = _cfg(tmp_path)
    first = IndividualTrainer(GENOME, cfg, out=str(out), chunk_steps=20)
    res1 = first.train(steps=40)
    assert res1["trained_steps"] == 40
    assert len(res1["history"]) == 2

    second = IndividualTrainer(GENOME, cfg, out=str(out), chunk_steps=20)
    res2 = second.train(steps=80, resume=True)
    assert res2["trained_steps"] == 80
    assert res2["finished"] is True
    assert len(res2["history"]) == 4
    assert len(second.history) == 4

    fresh = IndividualTrainer(GENOME, cfg, out=str(out), chunk_steps=20)
    res3 = fresh.train(steps=20, resume=False)
    assert res3["trained_steps"] == 20
    assert len(res3["history"]) == 1


def test_train_individual_helper(tmp_path):
    result = train_individual(GENOME, _cfg(tmp_path), out=str(tmp_path / "one.json"),
                              steps=20, resume=False)
    assert result["trained_steps"] == 20
    assert result["genome"]["type"] == "qlearn"
    assert Path(result["checkpoint"]).exists()


def test_cli_train_genome_with_resume(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    out = tmp_path / "cli_ind.json"
    genome_json = json.dumps(GENOME, ensure_ascii=False)
    base = [
        "chimera", "--env", "forage", "--types", "qlearn", "--budget", "60",
        "--episodes", "2", "--max-steps", "10", "--workers", "1",
        "--train-genome", genome_json, "--train-chunk", "20", "--train-out", str(out),
    ]
    monkeypatch.setattr("sys.argv", base + ["--train-steps", "40", "--fresh"])
    main()
    out_text = capsys.readouterr().out
    assert "шагов обучения: 40" in out_text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["trained_steps"] == 40
    assert len(data["history"]) == 2

    monkeypatch.setattr("sys.argv", base + ["--train-steps", "60"])
    main()
    out_text = capsys.readouterr().out
    assert "шагов обучения: 60" in out_text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["trained_steps"] == 60
    assert data["finished"] is True
    assert len(data["history"]) == 3
