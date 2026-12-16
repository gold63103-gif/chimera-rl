"""Единое логирование Chimera: консоль и файл, уровни verbose/quiet."""

import logging
import os
import sys

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(verbose: bool = False, quiet: bool = False, log_file: str = "",
                  name: str = "chimera") -> logging.Logger:
    """Настраивает логгер `chimera`: verbose=DEBUG, quiet=ERROR, по умолчанию INFO.

    Если задан log_file, все сообщения (включая DEBUG) пишутся в файл UTF-8.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    console_level = logging.DEBUG if verbose else (logging.ERROR if quiet else logging.INFO)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(console)

    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(FORMAT))
        logger.addHandler(file_handler)
    return logger


def get_logger(name: str = "chimera") -> logging.Logger:
    """Функция get_logger. Параметры: name. Возвращает: logging.Logger."""
    return logging.getLogger(name)
