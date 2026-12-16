"""Каталог v4: 1000 готовых рецептов экспериментов Chimera (10 сред × 4 режима × 25 вариантов)."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RecipeV4:
    """Один рецепт эксперимента Chimera v4."""

    name: str
    env: str
    env_key: str
    mode: str
    scale: str
    variant: str
    seed_idx: int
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
        """Возвращает поля, допустимые в JSON-конфиге Config."""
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
        """Полное представление рецепта для JSON-экспорта и проверок."""
        return asdict(self)


_ENVS: tuple[tuple[str, str], ...] = (
    ("forage", "forage"),
    ("cartpole", "cartpole"),
    ("mountaincar", "mountaincar"),
    ("acrobot", "acrobot"),
    ("frozenlake", "frozenlake"),
    ("pendulum", "gym:Pendulum-v1"),
    ("lunarlander", "gym:LunarLander-v2"),
    ("taxi", "gym:Taxi-v3"),
    ("cliffwalking", "gym:CliffWalking-v0"),
    ("blackjack", "gym:Blackjack-v1"),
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


def _build_recipes_v4() -> tuple[RecipeV4, ...]:
    """Строит 1000 рецептов: 10 сред × 4 режима × 5 масштабов × 5 сдвигов сида."""
    out: list[RecipeV4] = []
    for env_key, env_id in _ENVS:
        for mode in _MODES:
            for scale, params in _SCALES.items():
                for seed_idx in range(5):
                    variant = "%s-s%d" % (scale, seed_idx)
                    name = "v4-%s-%s-%s" % (env_key, mode, variant)
                    out.append(RecipeV4(
                        name=name,
                        env=env_id,
                        env_key=env_key,
                        mode=mode,
                        scale=scale,
                        variant=variant,
                        seed_idx=seed_idx,
                        population=params["population"],
                        generations=params["generations"],
                        budget_steps=params["budget_steps"],
                        eval_episodes=params["eval_episodes"],
                        max_steps=params["max_steps"],
                        obs_bins=params["obs_bins"],
                        workers=params["workers"],
                        seed=params["seed"] + seed_idx,
                        types=("small", "universal", "large"),
                        tags=("v4", env_key, mode, scale, "s%d" % seed_idx),
                        description="Рецепт v4: среда %s, режим %s, масштаб %s, сид %d."
                                    % (env_key, mode, variant, params["seed"] + seed_idx),
                    ))
    return tuple(out)


RECIPES_V4: tuple[RecipeV4, ...] = _build_recipes_v4()
RECIPES_V4_BY_NAME: dict[str, RecipeV4] = {r.name: r for r in RECIPES_V4}


def list_recipes_v4() -> list[RecipeV4]:
    """Возвращает все 1000 рецептов v4."""
    return list(RECIPES_V4)


def get_recipe_v4(name: str) -> RecipeV4:
    """Возвращает рецепт v4 по имени или выбрасывает KeyError."""
    if name not in RECIPES_V4_BY_NAME:
        raise KeyError("неизвестный рецепт v4 %r; доступно %d рецептов (см. --list-recipes-v4)"
                       % (name, len(RECIPES_V4)))
    return RECIPES_V4_BY_NAME[name]


def format_recipe_table_v4() -> str:
    """Форматирует таблицу 1000 рецептов v4."""
    lines = ["рецепт v4 | среда | режим | масштаб | сид | бюджет"]
    for r in RECIPES_V4:
        lines.append("%s | %s | %s | %s | %d | %d"
                     % (r.name, r.env, r.mode, r.variant, r.seed, r.budget_steps))
    return "\n".join(lines)


def apply_recipe_v4_to_args(args: Any, name: str) -> RecipeV4:
    """Применяет рецепт v4 к пространству имён argparse."""
    r = get_recipe_v4(name)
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


assert len(RECIPES_V4) == 1000, "ожидалось 1000 рецептов v4"

__all__ = ["RecipeV4", "RECIPES_V4", "RECIPES_V4_BY_NAME", "list_recipes_v4",
           "get_recipe_v4", "format_recipe_table_v4", "apply_recipe_v4_to_args"]
