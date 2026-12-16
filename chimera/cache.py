"""Кэш оценок геномов: одинаковые (геном + конфиг) повторно не пересчитываются."""

import copy
import hashlib
import json
import os
import threading

NEG_INF = float("-inf")
_CODE_FINGERPRINT: str | None = None


def code_fingerprint(refresh: bool = False) -> str:
    """Отпечаток версии пакета и исходников chimera/chimera_types.

    Ключи кэша включают этот отпечаток, поэтому после изменения алгоритмов,
    сред или настроек оценки старые записи кэша автоматически перестают
    использоваться и не дают устаревших результатов.
    """
    global _CODE_FINGERPRINT
    if _CODE_FINGERPRINT is not None and not refresh:
        return _CODE_FINGERPRINT
    digest = hashlib.sha256()
    try:
        from . import __version__ as version
    except Exception:
        version = "unknown"
    digest.update(("chimera-cache-v1|" + str(version)).encode("utf-8"))
    here = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(here)
    roots = [here, os.path.join(project_root, "chimera_types")]
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for filename in sorted(filenames):
                if not filename.endswith(".py"):
                    continue
                full = os.path.join(dirpath, filename)
                rel = os.path.relpath(full, project_root).replace(os.sep, "/")
                digest.update(rel.encode("utf-8"))
                digest.update(b"\0")
                try:
                    with open(full, "rb") as fh:
                        digest.update(fh.read())
                except OSError:
                    digest.update(b"<unreadable>")
                digest.update(b"\0")
    _CODE_FINGERPRINT = digest.hexdigest()[:16]
    return _CODE_FINGERPRINT


def _canonical(value):
    """Внутренний помощник _canonical. Параметры: value. Возвращает: результат."""
    if isinstance(value, dict):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def genome_key(genome: dict, cfg, env_name: str | None = None) -> str:
    """Стабильный ключ оценки: геном + значимые поля конфига."""
    payload = {
        "genome": _canonical(genome),
        "code_fingerprint": code_fingerprint(),
        "env": env_name or getattr(cfg, "env", ""),
        "envs": list(getattr(cfg, "envs", ()) or ()),
        "budget_steps": int(getattr(cfg, "budget_steps", 0)),
        "eval_episodes": int(getattr(cfg, "eval_episodes", 0)),
        "max_steps": int(getattr(cfg, "max_steps", 0)),
        "obs_bins": int(getattr(cfg, "obs_bins", 3)),
        "seed": int(getattr(cfg, "seed", 0)),
        "types": list(getattr(cfg, "types", ()) or ()),
        "reward_weights": list(getattr(cfg, "reward_weights", ()) or ()),
        "reward_plugin": str(getattr(cfg, "reward_plugin", "") or ""),
        "min_mean": getattr(cfg, "min_mean", None),
        "constraints": list(getattr(cfg, "constraints", ()) or ()),
        "hard_constraints": bool(getattr(cfg, "hard_constraints", False)),
        "lagrange_lr": float(getattr(cfg, "lagrange_lr", 0.1) or 0.0),
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class EvaluationCache:
    """Потокобезопасный кэш результатов оценки с опциональной записью в JSON-файл."""

    def __init__(self, path: str | None = None):
        """Внутренний помощник __init__. Параметры: path. Возвращает: результат."""
        self.path = path or None
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    self._data = {str(k): v for k, v in loaded.items()
                                  if isinstance(v, dict)}
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def __len__(self) -> int:
        """Внутренний помощник __len__. Параметры: нет. Возвращает: int."""
        with self._lock:
            return len(self._data)

    def get(self, key: str):
        """Функция get. Параметры: key. Возвращает: результат."""
        with self._lock:
            if key in self._data:
                self.hits += 1
                return copy.deepcopy(self._data[key])
            self.misses += 1
            return None

    def put(self, key: str, result: dict) -> None:
        """Функция put. Параметры: key, result. Возвращает: None."""
        with self._lock:
            self._data[str(key)] = copy.deepcopy(result)
            self._persist_locked()

    def _persist_locked(self) -> None:
        """Внутренний помощник _persist_locked. Параметры: нет. Возвращает: None."""
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, ensure_ascii=False, default=str)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def save(self) -> None:
        """Функция save. Параметры: нет. Возвращает: None."""
        with self._lock:
            self._persist_locked()

    def clear(self) -> None:
        """Функция clear. Параметры: нет. Возвращает: None."""
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0
            self._persist_locked()

    def keys(self) -> list[str]:
        """Функция keys. Параметры: нет. Возвращает: list[str]."""
        with self._lock:
            return sorted(self._data)

    def stats(self) -> dict:
        """Функция stats. Параметры: нет. Возвращает: dict."""
        with self._lock:
            return {"entries": len(self._data), "hits": self.hits, "misses": self.misses,
                    "path": self.path}


_CACHES: dict[str, EvaluationCache] = {}
_CACHES_LOCK = threading.Lock()


def get_cache(path: str = "") -> EvaluationCache:
    """Функция get_cache. Параметры: path. Возвращает: EvaluationCache."""
    key = str(path or "")
    with _CACHES_LOCK:
        if key not in _CACHES:
            _CACHES[key] = EvaluationCache(key or None)
        return _CACHES[key]


def reset_caches() -> None:
    """Функция reset_caches. Параметры: нет. Возвращает: None."""
    with _CACHES_LOCK:
        _CACHES.clear()


def score_many_cached(genomes: list[dict], cfg, workers: int, cache: EvaluationCache,
                      on_result=None) -> list[dict]:
    """Оценка с кэшем: попадания берутся из кэша, промахи считаются через _score_many."""
    from .search import _score_many

    keys = [genome_key(genome, cfg) for genome in genomes]
    results: list[dict | None] = [None] * len(genomes)
    missing: list[tuple[int, str]] = []
    for idx, key in enumerate(keys):
        cached = cache.get(key)
        if cached is not None:
            results[idx] = cached
            if on_result is not None:
                on_result(idx, cached)
        else:
            missing.append((idx, key))
    if missing:
        fresh = _score_many([genomes[idx] for idx, _key in missing], cfg, workers)
        for (idx, key), result in zip(missing, fresh):
            if isinstance(result, dict) and not result.get("error"):
                cache.put(key, result)
            results[idx] = result
            if on_result is not None:
                on_result(idx, result)
    cache.save()
    fallback = {"mean": NEG_INF, "std": 0.0, "train_steps": 0, "eval_steps": 0,
                "steps": 0, "time_sec": 0.0, "steps_per_sec": 0.0}
    return [row if row is not None else dict(fallback) for row in results]
