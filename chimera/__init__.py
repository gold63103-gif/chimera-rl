"""Пакет Chimera: мета-алгоритм эволюции типов обучения с подкреплением."""

from .diagnostics import collect_diagnostics, format_diagnostics
from .search import ASHA, Config, Evolution, score_many, score_worker

__version__ = "4.0.0"

__all__ = ["ASHA", "Config", "Evolution", "score_many", "score_worker",
           "collect_diagnostics", "format_diagnostics", "__version__"]
