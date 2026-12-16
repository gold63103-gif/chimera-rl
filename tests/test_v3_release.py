"""Релизные тесты Chimera v3.0.0: версия, реестр 1000+ улучшений, CLI и модули."""

import json
import pathlib
import re
import subprocess
import sys

import chimera
import chimera_types
from chimera.recipes import RECIPES
from chimera.validate import RULES, summary

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_version_is_at_least_3_0_0_and_consistent():
    version = chimera.__version__
    assert tuple(int(x) for x in version.split(".")) >= (3, 0, 0)
    assert chimera_types.__version__ == version
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert ('version = "%s"' % version) in text


def test_improvements_ledger_exists_and_has_at_least_1000_items():
    ledger = (ROOT / "IMPROVEMENTS_V3.md").read_text(encoding="utf-8")
    numbers = [int(m.group(1)) for m in re.finditer(r"^(\d+)\.\s", ledger, re.M)]
    assert len(numbers) >= 1000
    assert numbers[0] == 1
    assert numbers == list(range(1, len(numbers) + 1))


def test_recipes_and_rules_counts():
    assert len(RECIPES) == 100
    assert len(RULES) == 300
    assert summary()["total"] == 300


def test_cli_list_recipes():
    res = subprocess.run([sys.executable, "-m", "chimera.cli", "--list-recipes"],
                         cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    assert "forage-evolution-tiny" in res.stdout
    assert "pendulum-pbt-xl" in res.stdout


def test_cli_recipe_dump_config():
    res = subprocess.run([sys.executable, "-m", "chimera.cli", "--recipe",
                          "forage-asha-tiny", "--dump-config", "-"],
                         cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    assert '"env": "forage"' in res.stdout
    assert '"population": 4' in res.stdout
    assert '"budget_steps": 1500' in res.stdout


def test_cli_recipe_unknown_exit_2():
    res = subprocess.run([sys.executable, "-m", "chimera.cli", "--recipe", "no-such"],
                         cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 2
    assert "неизвестный рецепт" in res.stderr


def test_ledger_summary_counts_are_present():
    ledger = (ROOT / "IMPROVEMENTS_V3.md").read_text(encoding="utf-8")
    for word in ("docstring", "BOM", "рецепт", "правил", "тест"):
        assert word.lower() in ledger.lower()
