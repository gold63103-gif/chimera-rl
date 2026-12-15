import json

import numpy as np
import pytest

from chimera.plugins import (PluginError, apply_reward_plugin, list_envs, list_rewards,
                             load_plugin_file, register_env, register_reward,
                             unregister_env, unregister_reward)
from chimera.search import Config, make_env, score_worker
from chimera_types.core import StepResult
from chimera_types.envs import ForageEnv


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    for name in list_envs():
        unregister_env(name)
    for name in list_rewards():
        unregister_reward(name)


def _inprocess_score_many(genomes, cfg, workers, on_result=None):
    results = [score_worker((genome, cfg)) for genome in genomes]
    if on_result is not None:
        for idx, result in enumerate(results):
            on_result(idx, result)
    return results


def test_register_env_and_make_env():
    def factory(max_steps=150, obs_bins=3):
        env = ForageEnv(max_steps=max_steps)
        env.name = "toy"
        return env

    register_env("toy", factory)
    assert "toy" in list_envs()
    env = make_env("toy", 30, obs_bins=4)
    assert env.name == "toy"
    assert env.max_steps == 30
    env.reset(1)
    assert isinstance(env.step(0), StepResult)
    with pytest.raises(PluginError):
        register_env("toy", factory)
    register_env("toy", factory, overwrite=True)
    with pytest.raises(PluginError):
        register_env("", factory)
    with pytest.raises(PluginError):
        register_env("bad", "not-callable")
    with pytest.raises(ValueError):
        make_env("no_such_env_xyz")


def test_env_factory_minimal_signature():
    register_env("plain", lambda: ForageEnv(max_steps=25))
    env = make_env("plain", 999)
    assert env.max_steps == 25


def test_reward_plugin_transform_and_weights():
    class _VecEnv:
        name = "vec"
        n_actions = 2
        n_states = 2
        discrete_obs = False

        def reset(self, seed=None):
            return np.zeros(2)

        def step(self, action):
            return StepResult(np.zeros(2), np.array([1.0, 2.0]), False, False)

        def obs_to_index(self, obs):
            return 0

    class _ScalarEnv(_VecEnv):
        def step(self, action):
            return StepResult(np.zeros(2), 2.0, False, False)

    register_reward("weighted", weights=(0.5, 0.25))
    env = apply_reward_plugin(_VecEnv(), "weighted")
    assert env.step(0).reward == pytest.approx(1.0)

    register_reward("triple", transform=lambda reward, result: float(reward) * 3.0)
    wrapped = apply_reward_plugin(_ScalarEnv(), "triple")
    assert wrapped.step(0).reward == pytest.approx(6.0)
    assert wrapped.reset(1).shape == (2,)
    with pytest.raises(PluginError):
        apply_reward_plugin(_ScalarEnv(), "nope")
    with pytest.raises(PluginError):
        register_reward("triple", transform=lambda r, res: r)
    with pytest.raises(PluginError):
        register_reward("bad", transform="not-callable")


def test_score_worker_uses_reward_plugin():
    register_reward("x2", transform=lambda reward, result: float(reward) * 2.0)
    genome = {"type": "qlearn", "params": {"epsilon": 0.2, "alpha": 0.2, "gamma": 0.95}}
    base = dict(env="forage", budget_steps=30, eval_episodes=2, max_steps=10,
                workers=1, seed=1, types=("qlearn",))
    plain = score_worker((genome, Config(**base)))
    doubled = score_worker((genome, Config(**base, reward_plugin="x2")))
    assert doubled["mean"] == pytest.approx(plain["mean"] * 2.0)
    assert doubled["std"] == pytest.approx(plain["std"] * 2.0)


def test_config_accepts_reward_plugin():
    from chimera.config_tools import validate_config

    data = validate_config({"reward_plugin": "x2"})
    assert data["reward_plugin"] == "x2"


def test_load_plugin_file(tmp_path):
    plugin_file = tmp_path / "my_plugin.py"
    plugin_file.write_text(
        "from chimera.plugins import register_env, register_reward\n"
        "from chimera_types.envs import ForageEnv\n\n"
        "def _factory(max_steps=150, obs_bins=3):\n"
        "    env = ForageEnv(max_steps=max_steps)\n"
        "    env.name = 'file_env'\n"
        "    return env\n\n"
        "register_env('file_env', _factory)\n"
        "register_reward('bonus10', transform=lambda reward, result: float(reward) + 10.0)\n",
        encoding="utf-8")
    load_plugin_file(str(plugin_file))
    assert "file_env" in list_envs()
    assert "bonus10" in list_rewards()
    env = make_env("file_env", 20)
    assert env.name == "file_env"
    assert env.max_steps == 20
    with pytest.raises(PluginError):
        load_plugin_file(str(tmp_path / "missing.py"))


def test_cli_plugin_and_reward(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    plugin_file = tmp_path / "plug.py"
    plugin_file.write_text(
        "from chimera.plugins import register_reward\n"
        "register_reward('x3', transform=lambda reward, result: float(reward) * 3.0, "
        "overwrite=True)\n",
        encoding="utf-8")
    monkeypatch.setattr("chimera.search.score_many", _inprocess_score_many)
    out_plain = tmp_path / "plain.json"
    out_plugin = tmp_path / "plugin.json"
    common = ["chimera", "--env", "forage", "--types", "qlearn", "--population", "1",
              "--generations", "1", "--budget", "30", "--episodes", "2", "--max-steps", "10",
              "--workers", "1", "--no-baseline"]
    monkeypatch.setattr("sys.argv", common + ["--out", str(out_plain)])
    main()
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", common + [
        "--plugin", str(plugin_file), "--reward-plugin", "x3", "--out", str(out_plugin)])
    main()
    capsys.readouterr()
    plain = json.loads(out_plain.read_text(encoding="utf-8"))
    plugged = json.loads(out_plugin.read_text(encoding="utf-8"))
    assert plugged["best"] is not None
    assert plugged["best_score"] == pytest.approx(plain["best_score"] * 3.0)

    monkeypatch.setattr("sys.argv", ["chimera", "--plugin", str(plugin_file),
                                     "--reward-plugin", "nope", "--no-baseline",
                                     "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert "неизвестный плагин награды" in capsys.readouterr().err
