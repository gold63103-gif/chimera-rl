"""Релизные тесты Chimera v4.0.0: версия, 10 000 улучшений, CLI и счётчики."""

import pathlib
import re
import subprocess
import sys

import chimera
import chimera_types
from chimera.recipes import RECIPES
from chimera.recipes_v4 import RECIPES_V4
from chimera.validate_v4 import RULES_V4, summary_v4

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_version_is_at_least_4_0_0_and_consistent():
    version = chimera.__version__
    assert tuple(int(x) for x in version.split(".")) >= (4, 0, 0)
    assert chimera_types.__version__ == version
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert ('version = "%s"' % version) in text


def test_v4_counts():
    assert len(RECIPES_V4) == 1000
    assert len(RULES_V4) == 3000
    assert summary_v4() == {"total": 3000, "config": 1000, "cli": 1000, "doc": 1000}
    assert len(RECIPES) == 100  # v3-каталог сохранён без изменений


def test_improvements_v4_ledger_has_at_least_10000_items():
    ledger = (ROOT / "IMPROVEMENTS_V4.md").read_text(encoding="utf-8")
    numbers = [int(m.group(1)) for m in re.finditer(r"^(\d+)\.\s", ledger, re.M)]
    assert len(numbers) >= 10000
    assert numbers[0] == 1
    assert numbers == list(range(1, len(numbers) + 1))


def test_cli_list_recipes_v4():
    res = subprocess.run([sys.executable, "-m", "chimera.cli", "--list-recipes-v4"],
                         cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    assert "v4-forage-evolution-tiny-s0" in res.stdout
    assert "v4-blackjack-pbt-xl-s4" in res.stdout


def test_cli_v4_recipe_dump_config():
    res = subprocess.run([sys.executable, "-m", "chimera.cli", "--recipe",
                          "v4-forage-asha-tiny-s0", "--dump-config", "-"],
                         cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    assert '"env": "forage"' in res.stdout
    assert '"budget_steps": 1500' in res.stdout
