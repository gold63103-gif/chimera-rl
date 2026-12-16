"""Диагностика окружения Chimera: версии пакетов, доступность torch/CUDA/gymnasium."""

import importlib
import platform
import sys


def _module_info(name: str) -> dict:
    """Внутренний помощник _module_info. Параметры: name. Возвращает: dict."""
    try:
        module = importlib.import_module(name)
        return {"installed": True, "version": str(getattr(module, "__version__", "unknown"))}
    except Exception as exc:
        return {"installed": False, "version": None, "error": "%s: %s" % (type(exc).__name__, exc)}


def collect_diagnostics() -> dict:
    """Собирает сведения об окружении без тяжёлых операций и без падений."""
    from . import __version__

    info: dict = {
        "package": "chimera-rl",
        "version": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
    }
    for mod in ("numpy", "torch", "gymnasium"):
        info[mod] = _module_info(mod)

    torch_info = info.get("torch") or {}
    cuda = {"available": False, "devices": 0, "names": []}
    if torch_info.get("installed"):
        try:
            torch = importlib.import_module("torch")
            cuda["available"] = bool(torch.cuda.is_available())
            if cuda["available"]:
                cuda["devices"] = int(torch.cuda.device_count())
                cuda["names"] = [str(torch.cuda.get_device_name(i))
                                 for i in range(cuda["devices"])]
        except Exception as exc:
            cuda["error"] = "%s: %s" % (type(exc).__name__, exc)
    info["cuda"] = cuda
    return info


def format_diagnostics(info: dict | None = None) -> str:
    """Функция format_diagnostics. Параметры: info. Возвращает: str."""
    info = info or collect_diagnostics()
    lines = [
        "Chimera — диагностика окружения",
        "пакет: %s %s" % (info.get("package", "chimera-rl"), info.get("version", "?")),
        "python: %s (%s)" % (info.get("python", "?"), info.get("implementation", "?")),
        "платформа: %s" % info.get("platform", "?"),
    ]
    for mod in ("numpy", "torch", "gymnasium"):
        row = info.get(mod) or {}
        if row.get("installed"):
            lines.append("%s: %s" % (mod, row.get("version")))
        else:
            lines.append("%s: не установлен (%s)" % (mod, row.get("error", "нет модуля")))
    cuda = info.get("cuda") or {}
    if cuda.get("available"):
        lines.append("cuda: доступна, устройств %d (%s)" % (
            cuda.get("devices", 0), ", ".join(cuda.get("names") or [])))
    else:
        lines.append("cuda: недоступна, обучение пойдёт на CPU")
    return "\n".join(lines)
