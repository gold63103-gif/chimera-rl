"""Веб-API Chimera на стандартном http.server: запуск поиска и просмотр статуса.

Эндпоинты:
  GET  /                    — простая HTML-страница со списком задач
  GET  /health              — {"ok": true, "version": ...}
  GET  /api/version         — имя и версия пакета
  GET  /api/diagnostics     — диагностика окружения
  GET  /api/jobs            — все задачи
  GET  /api/jobs/<id>       — статус и результат задачи
  GET  /api/status?job=<id> — статус конкретной или последней задачи (idle если задач нет)
  POST /api/run             — запуск поиска: {"config": {...}, "mode": "evolution|asha|hyperband|pbt"}
                              (допускается плоский JSON с полями Config и "mode")
"""

import argparse
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__
from .config_tools import ConfigValidationError, validate_config
from .errors import ChimeraError
from .search import ASHA, Config, Evolution

JOBS: dict[str, dict] = {}
_THREADS: dict[str, threading.Thread] = {}
_LOCK = threading.Lock()
_COUNTER = 0

INDEX_HTML = """<!doctype html>
<html lang="ru">
<head><meta charset="utf-8"><title>Chimera API</title></head>
<body>
<h1>Chimera API <small>v__VERSION__</small></h1>
<p>Запуск поиска: <code>POST /api/run</code> с JSON
<code>{"config": {"env": "forage", "budget_steps": 1000}, "mode": "evolution"}</code>.</p>
<p>Статус: <code>GET /api/status?job=ID</code>, список: <code>GET /api/jobs</code>.</p>
<pre id="jobs">загрузка...</pre>
<script>
fetch('/api/jobs').then(r => r.json()).then(d => {
  document.getElementById('jobs').textContent = JSON.stringify(d, null, 2);
}).catch(e => { document.getElementById('jobs').textContent = String(e); });
</script>
</body>
</html>
""".replace("__VERSION__", __version__)


def clear_jobs() -> None:
    """Функция clear_jobs. Параметры: нет. Возвращает: None."""
    with _LOCK:
        JOBS.clear()
        _THREADS.clear()


def _next_job_id() -> str:
    """Внутренний помощник _next_job_id. Параметры: нет. Возвращает: str."""
    global _COUNTER
    with _LOCK:
        _COUNTER += 1
        return "job-%d" % _COUNTER


def _default_run(cfg: Config, mode: str, rounds: int, steps_per_round: int) -> dict:
    """Внутренний помощник _default_run. Параметры: cfg, mode, rounds, steps_per_round. Возвращает: dict."""
    if mode == "pbt":
        from .pbt import run_pbt
        return run_pbt(cfg, rounds=rounds, steps_per_round=steps_per_round,
                       population=cfg.population, seed=cfg.seed)
    if mode == "hyperband":
        from .hyperband import Hyperband
        search = Hyperband(cfg)
    elif mode == "asha":
        search = ASHA(cfg)
    else:
        search = Evolution(cfg)
    result = search.run()
    if getattr(cfg, "out_path", ""):
        try:
            search.save(cfg.out_path)
        except Exception:
            pass
    return result


def _job_summary(job: dict) -> dict:
    """Внутренний помощник _job_summary. Параметры: job. Возвращает: dict."""
    summary = {
        "id": job.get("id"),
        "status": job.get("status"),
        "mode": job.get("mode"),
        "created": job.get("created"),
        "started": job.get("started"),
        "finished": job.get("finished"),
        "error": job.get("error"),
    }
    if job.get("started") and job.get("finished"):
        summary["duration_sec"] = round(float(job["finished"]) - float(job["started"]), 4)
    result = job.get("result")
    if isinstance(result, dict):
        best = result.get("best") or {}
        summary.update({
            "best": best,
            "best_score": result.get("best_score"),
            "best_type": best.get("type") if isinstance(best, dict) else None,
            "spent_steps": result.get("spent_steps"),
            "stopped": result.get("stopped"),
            "log": result.get("log") or [],
        })
    return summary


def submit_job(data: dict, mode: str | None = None, runner=None,
               autostart: bool = True) -> dict:
    """Валидирует конфиг и регистрирует задачу (по умолчанию запускает в фоне)."""
    if not isinstance(data, dict):
        raise ConfigValidationError(["ожидается JSON-объект с полями Config"])
    payload = dict(data)
    envelope_mode = payload.pop("mode", None)
    if "config" in payload and isinstance(payload.get("config"), dict):
        payload = dict(payload["config"])
        mode = mode or envelope_mode
    else:
        mode = mode or envelope_mode
    mode = str(mode or "evolution").strip().lower()
    if mode not in ("evolution", "asha", "hyperband", "pbt"):
        raise ValueError("неизвестный режим: %s (доступны: evolution, asha, hyperband, pbt)"
                         % mode)
    rounds = int(payload.pop("rounds", 6))
    steps_per_round = int(payload.pop("steps_per_round", 500))
    normalized = validate_config(payload)
    cfg = Config(**normalized)

    job_id = _next_job_id()
    job = {
        "id": job_id,
        "status": "queued",
        "mode": mode,
        "created": time.time(),
        "started": None,
        "finished": None,
        "config": normalized,
        "result": None,
        "error": None,
    }
    with _LOCK:
        JOBS[job_id] = job
    if autostart:
        thread = threading.Thread(target=_run_job,
                                  args=(job_id, cfg, mode, rounds, steps_per_round, runner),
                                  daemon=True, name="chimera-" + job_id)
        with _LOCK:
            _THREADS[job_id] = thread
        thread.start()
    return job


def _run_job(job_id: str, cfg: Config, mode: str, rounds: int,
             steps_per_round: int, runner) -> None:
    """Внутренний помощник _run_job. Параметры: job_id, cfg, mode, rounds, steps_per_round, runner. Возвращает: None."""
    job = JOBS[job_id]
    job["status"] = "running"
    job["started"] = time.time()
    try:
        result = (runner or _default_run)(cfg, mode, rounds, steps_per_round)
        job["result"] = result
        job["status"] = "done"
    except Exception as exc:
        job["error"] = "%s: %s" % (type(exc).__name__, exc)
        job["status"] = "error"
    finally:
        job["finished"] = time.time()


def wait_for_job(job_id: str, timeout: float = 60.0) -> dict:
    """Функция wait_for_job. Параметры: job_id, timeout. Возвращает: dict."""
    thread = _THREADS.get(job_id)
    if thread is not None:
        thread.join(timeout=timeout)
    return JOBS.get(job_id, {})


class ApiHandler(BaseHTTPRequestHandler):
    """Класс ApiHandler. Наследует: BaseHTTPRequestHandler."""
    server_version = "ChimeraAPI/" + __version__

    def _send_bytes(self, body: bytes, content_type: str, code: int = 200) -> None:
        """Внутренний помощник _send_bytes. Параметры: body, content_type, code. Возвращает: None."""
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload, code: int = 200) -> None:
        """Внутренний помощник _send_json. Параметры: payload, code. Возвращает: None."""
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", code)

    def _read_json(self) -> dict:
        """Внутренний помощник _read_json. Параметры: нет. Возвращает: dict."""
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def _authorized(self) -> bool:
        """Проверяет Bearer-токен, если сервер создан с api_token."""
        token = getattr(self.server, "api_token", None)
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        return hmac.compare_digest(header[7:].strip(), str(token))

    def do_GET(self) -> None:
        """Функция do_GET. Параметры: нет. Возвращает: None."""
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/health":
            self._send_json({"ok": True, "version": __version__})
            return
        if path == "/api/version":
            self._send_json({"name": "chimera-rl", "version": __version__})
            return
        if path.startswith("/api/") and not self._authorized():
            self._send_json({"error": "требуется авторизация: Bearer-токен"}, 401)
            return
        if path == "/api/diagnostics":
            from .diagnostics import collect_diagnostics
            self._send_json(collect_diagnostics())
            return
        if path == "/api/jobs":
            with _LOCK:
                jobs = list(JOBS.values())
            self._send_json({"jobs": [_job_summary(job) for job in jobs]})
            return
        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/"):].strip("/")
            job = JOBS.get(job_id)
            if job is None:
                self._send_json({"error": "задача не найдена: %s" % job_id}, 404)
                return
            self._send_json({"job": _job_summary(job)})
            return
        if path == "/api/status":
            query = parse_qs(parsed.query)
            job_id = (query.get("job") or [""])[0]
            if job_id:
                job = JOBS.get(job_id)
                if job is None:
                    self._send_json({"error": "задача не найдена: %s" % job_id}, 404)
                    return
                self._send_json({"job": _job_summary(job)})
                return
            with _LOCK:
                jobs = sorted(JOBS.values(), key=lambda j: j.get("created") or 0.0)
            if not jobs:
                self._send_json({"status": "idle", "jobs": 0})
                return
            self._send_json({"status": jobs[-1]["status"], "jobs": len(jobs),
                             "job": _job_summary(jobs[-1])})
            return
        self._send_json({"error": "неизвестный путь: %s" % path}, 404)

    def do_POST(self) -> None:
        """Функция do_POST. Параметры: нет. Возвращает: None."""
        parsed = urlparse(self.path)
        path = parsed.path
        if path not in ("/api/run", "/api/jobs"):
            self._send_json({"error": "неизвестный путь: %s" % path}, 404)
            return
        if not self._authorized():
            self._send_json({"error": "требуется авторизация: Bearer-токен"}, 401)
            return
        try:
            payload = self._read_json()
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json({"error": "некорректный JSON: %s" % exc}, 400)
            return
        if not isinstance(payload, dict):
            self._send_json({"error": "ожидается JSON-объект"}, 400)
            return
        try:
            job = submit_job(payload)
        except ConfigValidationError as exc:
            self._send_json({"error": "ошибка конфигурации", "details": exc.errors}, 400)
            return
        except (ValueError, ChimeraError) as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        self._send_json({"id": job["id"], "job": _job_summary(job)}, 202)

    def log_message(self, *args) -> None:
        """Функция log_message. Параметры: *args. Возвращает: None."""
        pass


def create_server(host: str = "127.0.0.1", port: int = 0,
                  api_token: str | None = None) -> ThreadingHTTPServer:
    """Создаёт HTTP-сервер API; при заданном api_token включает Bearer-аутентификацию."""
    server = ThreadingHTTPServer((host, int(port)), ApiHandler)
    server.daemon_threads = True
    server.api_token = str(api_token or "").strip() or None
    return server


def serve_api(host: str = "127.0.0.1", port: int = 8765,
              api_token: str | None = None) -> None:
    """Запускает HTTP API Chimera; api_token защищает /api/* (кроме /api/version)."""
    server = create_server(host, port, api_token=api_token)
    actual_host, actual_port = server.server_address[0], server.server_address[1]
    mode = " (Bearer-токен включён)" if getattr(server, "api_token", None) else ""
    print("Chimera API слушает http://%s:%d%s" % (actual_host, actual_port, mode), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    """Функция main. Параметры: нет. Возвращает: None."""
    ap = argparse.ArgumentParser(description="HTTP API Chimera (stdlib http.server)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("CHIMERA_API_TOKEN", ""),
                    help="Bearer-токен для /api/* (или переменная CHIMERA_API_TOKEN)")
    args = ap.parse_args()
    serve_api(args.host, args.port, api_token=args.token)


if __name__ == "__main__":
    main()
