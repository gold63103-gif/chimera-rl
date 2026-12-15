import logging

import pytest

from chimera.config_tools import ConfigValidationError
from chimera.errors import CheckpointError, ChimeraError, ConfigError, EnvError
from chimera.logging_utils import get_logger, setup_logging


def test_error_classes_hints():
    err = ConfigError("плохое значение", hint="исправьте поле")
    assert "плохое значение" in str(err)
    assert "Подсказка: исправьте поле" in str(err)
    assert isinstance(err, ChimeraError)
    assert issubclass(CheckpointError, ChimeraError)
    assert issubclass(EnvError, ChimeraError)
    plain = ChimeraError("только сообщение")
    assert "Подсказка" not in str(plain)


def test_config_validation_error_is_config_error():
    err = ConfigValidationError(["поле 'population': должно быть >= 1"])
    assert isinstance(err, ConfigError)
    assert isinstance(err, ValueError)
    assert err.errors == ["поле 'population': должно быть >= 1"]
    assert "Подсказка:" in str(err)


def test_setup_logging_file_and_levels(tmp_path):
    log_path = tmp_path / "logs" / "chimera.log"
    logger = setup_logging(verbose=True, log_file=str(log_path))
    assert logger is get_logger("chimera")
    logger.debug("отладочное сообщение")
    logger.info("информационное сообщение")
    for handler in logger.handlers:
        handler.flush()
    text = log_path.read_text(encoding="utf-8")
    assert "отладочное сообщение" in text
    assert "информационное сообщение" in text

    quiet_logger = setup_logging(quiet=True)
    console = [h for h in quiet_logger.handlers
               if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
    assert console and console[0].level == logging.ERROR
    verbose_logger = setup_logging(verbose=True)
    console = [h for h in verbose_logger.handlers
               if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
    assert console and console[0].level == logging.DEBUG
    setup_logging(quiet=True)


def test_cli_invalid_env_fails_fast(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    monkeypatch.setattr("sys.argv", [
        "chimera", "--env", "no_such_env", "--no-baseline", "--out", str(tmp_path / "x.json"),
    ])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    captured = capsys.readouterr()
    assert "ошибка среды" in captured.err
    assert "неизвестная среда" in captured.err
    assert "доступные среды" in captured.err
    assert "forage" in captured.err
    assert not (tmp_path / "x.json").exists()


def test_cli_log_file_receives_events(tmp_path, monkeypatch, capsys):
    from chimera.cli import main
    from chimera.search import score_worker

    def inprocess(genomes, cfg, workers, on_result=None):
        results = [score_worker((genome, cfg)) for genome in genomes]
        if on_result is not None:
            for idx, result in enumerate(results):
                on_result(idx, result)
        return results

    monkeypatch.setattr("chimera.search.score_many", inprocess)
    log_path = tmp_path / "run.log"
    out = tmp_path / "run.json"
    monkeypatch.setattr("sys.argv", [
        "chimera", "--env", "forage", "--types", "qlearn", "--population", "2",
        "--generations", "1", "--budget", "30", "--episodes", "1", "--max-steps", "10",
        "--workers", "1", "--no-baseline", "--verbose", "--log-file", str(log_path),
        "--out", str(out),
    ])
    main()
    text = log_path.read_text(encoding="utf-8")
    assert "старт:" in text
    assert "готово:" in text
    assert "среды проверены" in text
    assert out.exists()


def test_cli_log_file_invalid_path(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    monkeypatch.setattr("sys.argv", ["chimera", "--log-file", str(tmp_path)])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert "ошибка --log-file" in capsys.readouterr().err
