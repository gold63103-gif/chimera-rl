

from chimera_types.agents import TabularAgent
from chimera_types.core import StepResult, evaluate, run_episode
from chimera_types.envs import ForageEnv


def test_forage_env_shapes():
    env = ForageEnv(max_steps=20)
    obs = env.reset(1)
    assert env.n_actions == 4
    assert env.n_states == 144
    assert env.discrete_obs is True
    assert 0 <= env.obs_to_index(obs) < 144
    result = env.step(0)
    assert isinstance(result, StepResult)


def test_episode_and_evaluate():
    env = ForageEnv(max_steps=30)
    agent = TabularAgent("qlearn", {"epsilon": 0.2, "alpha": 0.2, "gamma": 0.9},
                         env.n_actions, env.obs_to_index)
    agent.fit(env, 300, 1)
    score = run_episode(agent, env, 5, 30)
    assert isinstance(score, float)
    mean, std = evaluate(agent, env, [1, 2, 3], 30)
    assert isinstance(mean, float) and std >= 0.0
