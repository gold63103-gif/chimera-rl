"""HTTP-воркер для распределённой оценки: принимает геном и конфиг, возвращает оценку."""

import argparse
import json
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .search import Config, score_worker


def config_from_dict(data: dict) -> Config:
    """Функция config_from_dict. Параметры: data. Возвращает: Config."""
    fields = Config.__dataclass_fields__
    prepared = {k: v for k, v in (data or {}).items() if k in fields}
    for key in ("envs", "types", "constraints", "reward_weights", "worker_hosts"):
        if key in prepared and isinstance(prepared[key], list):
            prepared[key] = tuple(prepared[key])
    return Config(**prepared)


TOKEN = ""


class Handler(BaseHTTPRequestHandler):
    """Класс Handler. Наследует: BaseHTTPRequestHandler."""
    def do_POST(self) -> None:
        """Функция do_POST. Параметры: нет. Возвращает: None."""
        if self.path != "/score":
            self.send_error(404)
            return
        if TOKEN and self.headers.get("X-Token", "") != TOKEN:
            self.send_error(401)
            return
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
            cfg = config_from_dict(payload.get("config") or {})
            result = score_worker((payload.get("genome") or {}, cfg))
            print("[worker] %s:%d оценил %s -> %.1f" % (
                self.server.server_address[0], self.server.server_address[1],
                (payload.get("genome") or {}).get("type", "?"),
                float(result.get("mean", 0.0))), flush=True)
        except Exception as exc:
            result = {"mean": float("-inf"), "std": 0.0,
                      "train_steps": 0, "eval_steps": 0, "steps": 0,
                      "error": "%s: %s" % (type(exc).__name__, exc)}
        body = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Функция do_GET. Параметры: нет. Возвращает: None."""
        if self.path != "/health":
            self.send_error(404)
            return
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        """Функция log_message. Параметры: *args. Возвращает: None."""
        pass


def serve(host: str = "0.0.0.0", port: int = 8765, token: str = "",
          cert: str = "", key: str = "") -> None:
    """Функция serve. Параметры: host, port, token, cert, key. Возвращает: None."""
    global TOKEN
    TOKEN = str(token or "")
    server = ThreadingHTTPServer((host, port), Handler)
    if cert and key:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    print("воркер слушает http://%s:%d/score" % (host, port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main() -> None:
    """Функция main. Параметры: нет. Возвращает: None."""
    ap = argparse.ArgumentParser(description="Воркер распределённой оценки Chimera")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default="", help="общий токен доступа")
    ap.add_argument("--tls-cert", default="", help="PEM-сертификат для HTTPS")
    ap.add_argument("--tls-key", default="", help="PEM-ключ для HTTPS")
    args = ap.parse_args()
    serve(args.host, args.port, args.token, args.tls_cert, args.tls_key)


if __name__ == "__main__":
    main()
