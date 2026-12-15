import json

import pytest

from chimera.play import (format_replay_stats, load_replay, record_episode, replay_stats,
                          save_replay)
from chimera.search import make_env
from chimera_types.types import make_learner


def test_record_episode_and_stats(tmp_path):
    env = make_env("forage", 12)
    agent = make_learner("qlearn", {"epsilon": 0.2, "alpha": 0.2, "gamma": 0.9}, env)
    agent.fit(env, 30, 1)
    replay = record_episode(agent, env, seed=2, max_steps=12)
    assert replay["env"] == "forage"
    assert replay["seed"] == 2
    assert 1 <= replay["steps"] <= 12
    assert len(replay["frames"]) == replay["steps"]
    assert replay["total_reward"] == pytest.approx(sum(f["reward"] for f in replay["frames"]))
    first = replay["frames"][0]
    assert {"step", "obs", "action", "reward", "done", "truncated", "next_obs"} <= set(first)
    stats = replay_stats(replay)
    assert stats["steps"] == replay["steps"]
    assert stats["total_reward"] == pytest.approx(replay["total_reward"])
    assert stats["distinct_observations"] >= 1
    text = format_replay_stats(stats)
    assert "Статистика эпизода" in text
    assert "энтропия" in text

    path = tmp_path / "replay.json"
    save_replay(str(path), replay)
    loaded = load_replay(str(path))
    assert loaded["frames"] == replay["frames"]
    assert loaded["total_reward"] == replay["total_reward"]


def test_replay_stats_synthetic():
    replay = {"env": "toy", "seed": 7, "total_reward": 10.0, "done": True,
              "frames": [
                  {"step": 0, "obs": 1, "action": 0, "reward": 1.0, "done": False},
                  {"step": 1, "obs": 2, "action": 1, "reward": 2.0, "done": False},
                  {"step": 2, "obs": 2, "action": 1, "reward": 3.0, "done": False},
                  {"step": 3, "obs": 3, "action": 0, "reward": 4.0, "done": True},
              ]}
    stats = replay_stats(replay)
    assert stats["steps"] == 4
    assert stats["mean_reward"] == pytest.approx(2.5)
    assert stats["min_reward"] == 1.0 and stats["max_reward"] == 4.0
    assert stats["action_counts"] == {"0": 2, "1": 2}
    assert stats["action_entropy"] == pytest.approx(1.0)
    assert stats["distinct_observations"] == 3
    assert stats["done"] is True


def test_load_replay_invalid(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"no_frames": True}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_replay(str(bad))
    with pytest.raises(OSError):
        load_replay(str(tmp_path / "missing.json"))


def test_play_cli_record_and_replay(tmp_path, monkeypatch, capsys):
    from chimera.play import main

    env = make_env("forage", 20)
    agent = make_learner("qlearn", {}, env)
    agent.fit(env, 30, 1)
    model_path = str(tmp_path / "model")
    agent.save(model_path)

    cfg_path = tmp_path / "play.json"
    cfg_path.write_text(json.dumps({
        "env": "forage", "types": ["qlearn"], "generations": 1, "population": 1,
        "budget_steps": 30, "eval_episodes": 2, "max_steps": 20, "workers": 1,
        "seed": 1, "asha": False, "notes": "тест",
    }, ensure_ascii=False), encoding="utf-8")
    replay_path = tmp_path / "replay.json"
    monkeypatch.setattr("sys.argv", [
        "chimera-play", "--config", str(cfg_path), "--load", model_path, "--kind", "qlearn",
        "--record", str(replay_path), "--record-seed", "3", "--record-steps", "10",
    ])
    main()
    out = capsys.readouterr().out
    assert "Статистика эпизода" in out
    assert "запись:" in out
    assert replay_path.exists()
    data = json.loads(replay_path.read_text(encoding="utf-8"))
    assert data["seed"] == 3
    assert data["steps"] <= 10

    monkeypatch.setattr("sys.argv", ["chimera-play", "--replay", str(replay_path)])
    main()
    out2 = capsys.readouterr().out
    assert "Статистика эпизода" in out2
    assert "шагов:" in out2

    monkeypatch.setattr("sys.argv", ["chimera-play", "--replay", str(tmp_path / "missing.json")])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert "ошибка --replay" in capsys.readouterr().err

    monkeypatch.setattr("sys.argv", ["chimera-play", "--record", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert "--record требует --load" in capsys.readouterr().err
