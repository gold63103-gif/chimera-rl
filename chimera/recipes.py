"""Каталог из 100 готовых рецептов экспериментов Chimera (v3).

Рецепт — это именованный набор гиперпараметров поиска для конкретной среды,
режима (evolution/asha/hyperband/pbt) и масштаба бюджета. Рецепты можно
перечислять в CLI (`--list-recipes`) и применять (`--recipe NAME`).
"""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Recipe:
    """Один готовый рецепт запуска эксперимента."""

    name: str
    env: str
    mode: str
    scale: str
    population: int
    generations: int
    budget_steps: int
    eval_episodes: int
    max_steps: int
    obs_bins: int
    workers: int
    seed: int
    types: tuple[str, ...]
    tags: tuple[str, ...]
    description: str

    def to_config_dict(self) -> dict[str, Any]:
        """Возвращает только поля, допустимые в JSON-конфиге Config."""
        return {
            "env": self.env,
            "population": self.population,
            "generations": self.generations,
            "budget_steps": self.budget_steps,
            "eval_episodes": self.eval_episodes,
            "max_steps": self.max_steps,
            "obs_bins": self.obs_bins,
            "workers": self.workers,
            "seed": self.seed,
            "types": list(self.types),
        }

    def as_dict(self) -> dict[str, Any]:
        """Полное представление рецепта для JSON-экспорта."""
        return asdict(self)


_ENVS: tuple[tuple[str, str], ...] = (
    ("forage", "forage"),
    ("cartpole", "cartpole"),
    ("mountaincar", "mountaincar"),
    ("acrobot", "acrobot"),
    ("pendulum", "gym:Pendulum-v1"),
)

_MODES: tuple[str, ...] = ("evolution", "asha", "hyperband", "pbt")

_SCALES: dict[str, dict[str, int]] = {
    "tiny": {"population": 4, "generations": 3, "budget_steps": 1500,
             "eval_episodes": 6, "max_steps": 100, "obs_bins": 3, "workers": 2, "seed": 1},
    "small": {"population": 6, "generations": 5, "budget_steps": 3000,
              "eval_episodes": 10, "max_steps": 150, "obs_bins": 3, "workers": 2, "seed": 2},
    "medium": {"population": 8, "generations": 8, "budget_steps": 5000,
               "eval_episodes": 15, "max_steps": 200, "obs_bins": 4, "workers": 4, "seed": 3},
    "large": {"population": 10, "generations": 10, "budget_steps": 8000,
              "eval_episodes": 20, "max_steps": 250, "obs_bins": 5, "workers": 4, "seed": 4},
    "xl": {"population": 12, "generations": 12, "budget_steps": 12000,
           "eval_episodes": 30, "max_steps": 300, "obs_bins": 6, "workers": 4, "seed": 5},
}


def _build_recipes() -> tuple[Recipe, ...]:
    out: list[Recipe] = []
    for env_key, env_id in _ENVS:
        for mode in _MODES:
            for scale, params in _SCALES.items():
                version = "v3"
                out.append(Recipe(
                    name=f"{env_key}-{mode}-{scale}",
                    env=env_id,
                    mode=mode,
                    scale=scale,
                    population=params["population"],
                    generations=params["generations"],
                    budget_steps=params["budget_steps"],
                    eval_episodes=params["eval_episodes"],
                    max_steps=params["max_steps"],
                    obs_bins=params["obs_bins"],
                    workers=params["workers"],
                    seed=params["seed"],
                    types=("small", "universal", "large"),
                    tags=(version, env_key, mode, scale),
                    description=("Рецепт %s: среда %s, режим %s, масштаб %s, бюджет %d шагов."
                                 % (version, env_key, mode, scale, params["budget_steps"])),
                ))
    return tuple(out)


RECIPES: tuple[Recipe, ...] = _build_recipes()
RECIPES_BY_NAME: dict[str, Recipe] = {r.name: r for r in RECIPES}


def list_recipes() -> list[Recipe]:
    """Возвращает все рецепты в стабильном порядке."""
    return list(RECIPES)


def get_recipe(name: str) -> Recipe:
    """Возвращает рецепт по имени или выбрасывает KeyError с подсказкой."""
    if name not in RECIPES_BY_NAME:
        raise KeyError("неизвестный рецепт %r; доступно %d рецептов (см. --list-recipes)"
                       % (name, len(RECIPES)))
    return RECIPES_BY_NAME[name]


def format_recipe_table() -> str:
    """Форматирует таблицу рецептов для вывода в CLI."""
    lines = ["рецепт | среда | режим | масштаб | бюджет | эпизоды | seed"]
    for r in RECIPES:
        lines.append("%s | %s | %s | %s | %d | %d | %d"
                     % (r.name, r.env, r.mode, r.scale, r.budget_steps, r.eval_episodes, r.seed))
    return "\n".join(lines)


def apply_recipe_to_args(args: Any, name: str) -> Recipe:
    """Применяет рецепт к пространству имён argparse."""
    r = get_recipe(name)
    args.env = r.env
    args.population = r.population
    args.generations = r.generations
    args.budget = r.budget_steps
    args.episodes = r.eval_episodes
    args.max_steps = r.max_steps
    args.obs_bins = r.obs_bins
    args.workers = r.workers
    args.seed = r.seed
    args.types = tuple(r.types)
    args.asha = r.mode == "asha"
    args.hyperband = r.mode == "hyperband"
    args.pbt = r.mode == "pbt"
    return r


__all__ = ["Recipe", "RECIPES", "RECIPES_BY_NAME", "list_recipes", "get_recipe",
           "format_recipe_table", "apply_recipe_to_args"]
