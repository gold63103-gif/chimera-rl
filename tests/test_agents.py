import gymnasium as gym

from chimera_types.agents import make_agent
from chimera_types.envs import ForageEnv, GymEnvAdapter


def test_tabular_types():
    env = ForageEnv(max_steps=20)
    for kind in ("qlearn", "sarsa", "expected_sarsa", "double_q", "montecarlo", "bandit"):
        agent = make_agent({"type": kind, "params": {}}, env)
        agent.fit(env, 100, 1)
        assert 0 <= agent.act(env.reset(1)) < env.n_actions


def test_deep_agents_short():
    env = ForageEnv(max_steps=20)
    dqn = make_agent({"type": "dqn", "params": {"hidden": [16]}}, env)
    dqn.fit(env, 120, 1)
    assert 0 <= dqn.act(env.reset(2)) < env.n_actions
    ppo = make_agent({"type": "ppo", "params": {"hidden": [16]}}, env)
    ppo.fit(env, 120, 1)
    assert 0 <= ppo.act(env.reset(3)) < env.n_actions


def test_gym_adapter():
    env = GymEnvAdapter(gym.make("CartPole-v1"), max_steps=50)
    assert env.n_actions == 2
    assert env.discrete_obs is False
    obs = env.reset(1)
    assert obs.shape == (4,)
    agent = make_agent({"type": "ppo", "params": {"hidden": [16]}}, env)
    agent.fit(env, 100, 1)
    assert 0 <= agent.act(obs) < 2
