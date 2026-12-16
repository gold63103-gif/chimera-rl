"""Понятные исключения Chimera с подсказками."""


class ChimeraError(Exception):
    """Базовая ошибка Chimera: сообщение + необязательная подсказка."""

    def __init__(self, message: str, hint: str = ""):
        """Внутренний помощник __init__. Параметры: message, hint. Возвращает: результат."""
        self.message = str(message)
        self.hint = str(hint or "")
        text = self.message
        if self.hint:
            text = "%s Подсказка: %s" % (text, self.hint)
        super().__init__(text)


class ConfigError(ChimeraError):
    """Ошибка конфигурации."""


class CheckpointError(ChimeraError):
    """Ошибка чтения/записи чекпоинта."""


class EnvError(ChimeraError):
    """Ошибка среды: неизвестная среда или сбой при её создании."""
