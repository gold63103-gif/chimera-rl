import importlib
import json
import subprocess
import sys
from pathlib import Path

import chimera
import chimera_types

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_RELEASES = [
    "0.4.0", "0.5.0", "0.6.0", "0.7.0", "0.8.0", "0.9.0",
    "0.10.0", "0.11.0", "0.12.0", "0.13.0", "0.14.0", "0.15.0",
    "0.16.0", "0.17.0", "0.18.0", "0.19.0", "2.0.0",
]

NEW_MODULES = [
    "chimera.diagnostics", "chimera.config_tools", "chimera.seeds", "chimera.export",
    "chimera.hyperband", "chimera.individual", "chimera.metrics", "chimera.plugins",
    "chimera.sensitivity", "chimera.plan", "chimera.errors", "chimera.logging_utils",
    "chimera.server", "chimera.compare", "chimera.cache",
]


def test_release_2_0_versions():
    # Проверка преемственности: версия не ниже 2.0.0 и совпадает во всех местах.
    version = chimera.__version__
    assert tuple(int(x) for x in version.split(".")) >= (2, 0, 0)
    assert chimera_types.__version__ == version
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert ('version = "%s"' % version) in text


def test_changelog_lists_all_17_releases():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for version in EXPECTED_RELEASES:
        assert ("## v%s" % version) in text, version
    assert len(EXPECTED_RELEASES) == 17
    assert "## v0.3.0" not in text


def test_all_new_modules_importable():
    for name in NEW_MODULES:
        module = importlib.import_module(name)
        assert module is not None


def test_public_api_preserved():
    from chimera import ASHA, Config, Evolution, score_many, score_worker
    from chimera_types import (REGISTRY, StepResult, evaluate, make_learner, run_episode)

    assert callable(score_worker) and callable(score_many)
    assert callable(evaluate) and callable(run_episode) and callable(make_learner)
    assert "qlearn" in REGISTRY and StepResult is not None
    cfg = Config()
    assert hasattr(cfg, "budget_steps") and hasattr(cfg, "reward_weights")
    assert cfg.reward_plugin == "" and cfg.cache_path == ""


def test_cli_help_lists_key_flags():
    result = subprocess.run([sys.executable, "-m", "chimera.cli", "--help"],
                            cwd=str(ROOT), capture_output=True, text=True,
                            timeout=60, encoding="utf-8")
    assert result.returncode == 0
    for flag in ("--version", "--doctor", "--config-template", "--dump-config",
                 "--seeds", "--export", "--hyperband", "--hb-eta", "--train-genome",
                 "--sensitivity", "--dry-run", "--plan-out", "--compare", "--cache",
                 "--plugin", "--reward-plugin", "--api", "--verbose", "--log-file"):
        assert flag in result.stdout, flag


def test_all_docs_updated():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "3.0.0" in readme
    assert "CHANGELOG.md" in readme
    instruction = (ROOT / "ИНСТРУКЦИЯ.md").read_text(encoding="utf-8")
    assert "3.0.0" in instruction
