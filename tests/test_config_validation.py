import json
import subprocess
import sys
from pathlib import Path

import pytest

from chimera.config_tools import (ConfigValidationError, config_template, config_to_dict,
                                  load_config_file, validate_config)
from chimera.search import Config

ROOT = Path(__file__).resolve().parents[1]


def test_template_is_valid_and_roundtrips():
    template = config_template()
    assert "_comment" in template
    normalized = validate_config(template)
    assert "_comment" not in normalized
    assert normalized["env"] == "forage"
    assert normalized["budget_steps"] == 5000
    assert isinstance(normalized["types"], tuple)


def test_unknown_field_gets_hint():
    with pytest.raises(ConfigValidationError) as info:
        validate_config({"budget": 100})
    message = str(info.value)
    assert "budget_steps" in message
    assert "неизвестное поле" in message


def test_multiple_errors_collected():
    with pytest.raises(ConfigValidationError) as info:
        validate_config({
            "population": 0,
            "generations": "много",
            "keep_ratio": 5,
            "hard_constraints": "да",
            "constraints": ["mean:!!:1"],
            "bounds": {"epsilon": [1, 0]},
            "unknown_thing": 1,
        })
    errors = info.value.errors
    assert len(errors) >= 6
    joined = "\n".join(errors)
    for word in ("population", "generations", "keep_ratio", "hard_constraints",
                 "constraints", "bounds", "unknown_thing"):
        assert word in joined


def test_valid_values_are_normalized():
    data = validate_config({
        "env": "forage",
        "types": ["qlearn", "sarsa"],
        "envs": "forage,cartpole",
        "constraints": ["mean:>=:1"],
        "reward_weights": [1, 0.5],
        "bounds": {"epsilon": [0.01, 0.4]},
        "sigma": {"epsilon": 0.1},
        "dqn_hidden": [32, 32],
        "min_mean": None,
    })
    assert data["types"] == ("qlearn", "sarsa")
    assert data["envs"] == ("forage", "cartpole")
    assert data["constraints"] == ("mean:>=:1",)
    assert data["reward_weights"] == (1.0, 0.5)
    assert data["bounds"]["epsilon"] == (0.01, 0.4)
    assert data["dqn_hidden"] == (32, 32)


def test_load_config_file_errors(tmp_path):
    with pytest.raises(ConfigValidationError) as missing:
        load_config_file(str(tmp_path / "нет.json"))
    assert "не найден" in str(missing.value)

    broken = tmp_path / "broken.json"
    broken.write_text("{не json", encoding="utf-8")
    with pytest.raises(ConfigValidationError) as bad:
        load_config_file(str(broken))
    assert "некорректный JSON" in str(bad.value)
    assert "строка 1" in str(bad.value)


def test_cli_config_mapping_and_cli_priority(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({
        "env": "forage",
        "budget_steps": 123,
        "eval_episodes": 7,
        "types": ["qlearn"],
        "keep_ratio": 0.5,
        "eta": 4,
        "_comment": "тест",
    }, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "effective.json"
    result = subprocess.run(
        [sys.executable, "-m", "chimera.cli", "--config", str(cfg_path),
         "--budget", "999", "--dump-config", str(out)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    effective = json.loads(out.read_text(encoding="utf-8"))
    assert effective["budget_steps"] == 999
    assert effective["eval_episodes"] == 7
    assert effective["types"] == ["qlearn"]
    assert effective["keep_ratio"] == 0.5
    assert effective["eta"] == 4


def test_cli_bad_config_exits_with_message(tmp_path):
    cfg_path = tmp_path / "bad.json"
    cfg_path.write_text(json.dumps({"population": -3, "oops": 1}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "chimera.cli", "--config", str(cfg_path), "--dump-config", "-"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert result.returncode == 2
    assert "ошибка конфигурации" in result.stderr
    assert "population" in result.stderr
    assert "oops" in result.stderr


def test_cli_config_template_flag():
    result = subprocess.run(
        [sys.executable, "-m", "chimera.cli", "--config-template"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert "budget_steps" in data
    assert config_to_dict(Config())["env"] == data["env"]


def test_cli_strict_config_valid(tmp_path):
    cfg_path = tmp_path / "strict.json"
    cfg_path.write_text(json.dumps({"env": "forage", "budget_steps": 30}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "chimera.cli", "--config", str(cfg_path),
         "--strict-config", "--dump-config", "-"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["env"] == "forage"
    assert data["budget_steps"] == 30
