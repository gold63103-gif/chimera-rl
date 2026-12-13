import numpy as np

from chimera.pbt import run_pbt
from chimera.search import Config, crossover, default_genome, make_env, score_worker
from chimera_types.rules import PARAMS, RULES, RuleAgent
from chimera_types.types import list_types, load_learner, make_learner


class _Fixed:
    def act(self, obs):
        return 0

    def fit(self, env, steps, seed):
        pass

    def save(self, path):
        pass


def test_rule_params_from_genome():
    agent = RuleAgent(_Fixed(), ["jitter"], params={"jitter": {"p": 0.42}})
    assert abs(agent.p["jitter"]["p"] - 0.42) < 1e-9
    assert agent.p["sticky"]["p"] == PARAMS["sticky"]["p"]


def test_no_repeat_changes_action():
    agent = RuleAgent(_Fixed(), ["no_repeat"])
    agent.env_name = "forage"
    agent.n_actions = 4
    first = agent.act((1, 0, 0))
    agent.observe(0.0)
    second = agent.act((1, 0, 0))
    assert first != second


def test_genome_and_crossover_keep_rules():
    cfg = Config()
    rng = np.random.default_rng(0)
    genome = default_genome("universal", cfg, rng, randomize=True)
    assert set(genome["rules"]) <= set(RULES)
    assert isinstance(genome["rule_params"], dict)
    child = crossover(genome, genome, cfg, rng)
    assert "rule_params" in child
    assert set(child["rules"]) <= set(RULES)


def test_custom_type_is_loaded():
    assert "myq" in list_types()
    env = make_env("forage", 150)
    agent = make_learner("myq", {}, env)
    agent.fit(env, 50, 1)
    assert agent.table
    assert 0 <= agent.act(env.reset(2)) < env.n_actions


def test_load_roundtrip_tabular(tmp_path):
    env = make_env("forage", 150)
    agent = make_learner("qlearn", {}, env)
    agent.fit(env, 100, 1)
    path = str(tmp_path / "q")
    agent.save(path)
    fresh = make_learner("qlearn", {}, env)
    fresh.load(path)
    obs = env.reset(5)
    idx = env.obs_to_index(obs)
    assert np.allclose(fresh.Q[idx], agent.Q[idx])


def test_load_learner_universal(tmp_path):
    env = make_env("forage", 150)
    agent = make_learner("universal", {}, env)
    agent.fit(env, 40, 1)
    path = str(tmp_path / "u")
    agent.save(path)
    restored = load_learner("universal", path, env)
    assert set(restored.Q) == set(agent.Q)
    assert 0 <= restored.act(env.reset(3)) < env.n_actions


def test_pbt_smoke():
    cfg = Config(env="forage", population=2, budget_steps=100, eval_episodes=1,
                 max_steps=40, workers=1, seed=1, types=("qlearn", "sarsa"))
    result = run_pbt(cfg, rounds=1, steps_per_round=50, population=2, seed=1)
    assert result["best"]["type"] in ("qlearn", "sarsa")
    assert len(result["log"]) == 1


def test_multienv_score():
    cfg = Config(envs=("forage", "cartpole"), seed=1, workers=1)
    genome = {"type": "qlearn", "params": {}, "rules": [], "rule_params": {}}
    result = score_worker((genome, cfg))
    assert set(result["per_env"]) == {"forage", "cartpole"}
    assert "normalized" in result
