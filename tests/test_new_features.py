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

def test_gym_id_env():
    env = make_env("gym:CartPole-v1", 60)
    assert env.n_actions == 2
    obs = env.reset(1)
    assert obs.shape == (4,)


def test_weighted_reward():
    from chimera.search import WeightedReward
    from chimera_types.core import StepResult

    class _Vec:
        n_actions = 2
        n_states = 2
        discrete_obs = False
        name = "vec"

        def reset(self, seed=None):
            return np.zeros(2)

        def step(self, action):
            return StepResult(np.zeros(2), np.array([1.0, 2.0]), False, False)

        def obs_to_index(self, obs):
            return 0

    env = WeightedReward(_Vec(), (0.5, 0.25))
    assert abs(env.step(0).reward - 1.0) < 1e-9


def test_partial_checkpoint(tmp_path):
    from chimera.search import Evolution
    out = tmp_path / "run.json"
    cfg = Config(env="forage", population=2, generations=1, budget_steps=40,
                 eval_episodes=1, max_steps=20, workers=1, seed=1,
                 types=("qlearn",), out_path=str(out))
    Evolution(cfg).run()
    assert out.exists()
    assert (tmp_path / "run.json.partial.json").exists()

def test_pendulum_continuous_policy():
    env = make_env("gym:Pendulum-v1", 40)
    agent = make_learner("small", {}, env)
    agent.fit(env, 40, 1)
    action = agent.act(env.reset(2))
    assert np.asarray(action).shape == (1,)


def test_min_mean_constraint():
    from chimera.search import fitness_of
    cfg = Config(env="forage", budget_steps=40, eval_episodes=1,
                 max_steps=20, workers=1, seed=1, min_mean=10000.0)
    result = score_worker(({"type": "qlearn", "params": {}, "rules": []}, cfg))
    assert result.get("violated") is True
    assert fitness_of(result) == float("-inf")

def test_constraints_violations():
    cfg = Config(env="forage", budget_steps=40, eval_episodes=1,
                 max_steps=20, workers=1, seed=1,
                 constraints=("mean:>=:10000", "std:<=:-1"))
    result = score_worker(({"type": "qlearn", "params": {}, "rules": []}, cfg))
    assert set(result.get("violations", {})) == {"mean", "std"}


def test_lagrange_penalty():
    from chimera.search import fitness_of
    score = {"mean": 100.0, "std": 0.0, "violations": {"mean": 50.0}}
    plain = fitness_of(dict(score))
    penalized = fitness_of(dict(score), {"mean": 1.0})
    assert penalized < plain

def test_cost_constraint():
    cfg = Config(env="forage", budget_steps=40, eval_episodes=1,
                 max_steps=20, workers=1, seed=1,
                 constraints=("cost:<=:-1",))
    result = score_worker(({"type": "qlearn", "params": {}, "rules": []}, cfg))
    assert "cost" in result.get("violations", {})


def test_hard_constraints():
    from chimera.search import fitness_of
    cfg = Config(env="forage", budget_steps=40, eval_episodes=1,
                 max_steps=20, workers=1, seed=1,
                 constraints=("mean:>=:10000",), hard_constraints=True)
    result = score_worker(({"type": "qlearn", "params": {}, "rules": []}, cfg))
    assert result.get("violated") is True
    assert fitness_of(result) == float("-inf")
