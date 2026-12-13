import numpy as np

from chimera.search import ASHA, Config, Evolution, crossover, default_genome


def test_genome_and_crossover():
    cfg = Config()
    rng = np.random.default_rng(0)
    dqn = default_genome("dqn", cfg, rng)
    ppo = default_genome("ppo", cfg, rng)
    assert dqn["type"] == "dqn" and "lr" in dqn["params"]
    assert "clip" in ppo["params"]
    child = crossover(dqn, ppo, cfg, rng)
    assert child["type"] in ("dqn", "ppo")
    assert "hidden" in child["params"]


def test_evolution_one_generation():
    cfg = Config(population=2, generations=1, budget_steps=100,
                 eval_episodes=2, workers=1, types=("qlearn", "sarsa"))
    evo = Evolution(cfg)
    result = evo.run()
    assert result["best"] is not None
    assert len(result["log"]) == 1
    assert result["log"][0]["types"] >= 1


def test_asha_two_stages():
    cfg = Config(population=2, budget_steps=100, eval_episodes=2,
                 workers=1, types=("qlearn", "sarsa"))
    asha = ASHA(cfg, fractions=(0.5, 1.0))
    result = asha.run()
    assert result["best"] is not None
    assert len(result["log"]) == 2
    assert result["log"][-1]["budget"] == 100
