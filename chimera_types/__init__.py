"""Пакет типов обучения Chimera."""

from .agents import DQNAgent, DQNPlus, HybridAgent, PPOAgent, TabularAgent
from .core import StepResult, evaluate, run_episode
from .envs import ForageEnv, GymEnvAdapter
from .types import REGISTRY, make_learner

__version__ = "3.0.0"

__all__ = [
    "StepResult", "evaluate", "run_episode",
    "ForageEnv", "GymEnvAdapter",
    "TabularAgent", "DQNAgent", "DQNPlus", "PPOAgent", "HybridAgent",
    "REGISTRY", "make_learner",
    "__version__",
]
