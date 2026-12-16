import json
import threading
import time
import urllib.error
import urllib.request

import pytest

import chimera
from chimera import server
from chimera.config_tools import ConfigValidationError
from chimera.search import score_worker


def _inprocess_score_many(genomes, cfg, workers, on_result=None):
    results = [score_worker((genome, cfg)) for genome in genomes]
    if on_result is not None:
        for idx, result in enumerate(results):
            on_result(idx, result)
    return results


def _request(url: str, data: dict | None = None, raw: bytes | None = None,
             headers: dict | None = None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    body = raw if raw is not None else (json.dumps(data).encode("utf-8") if data is not None else None)
    req = urllib.request.Request(url, data=body, headers=hdrs,
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_submit_job_with_runner():
    server.clear_jobs()
    calls = []

    def runner(cfg, mode, rounds, steps_per_round):
        calls.append((cfg.env, mode, rounds, steps_per_round))
        return {"best": {"type": "qlearn", "params": {}}, "best_score": 12.5,
                "log": [{"gen": 1, "best": 12.5}], "spent_steps": 60,
                "stopped": "generations"}

    job = server.submit_job({
        "env": "forage", "budget_steps": 30, "eval_episodes": 1, "max_steps": 10,
        "population": 2, "generations": 1, "types": ["qlearn"],
    }, mode="evolution", runner=runner)
    assert job["id"].startswith("job-")
    finished = server.wait_for_job(job["id"], timeout=5.0)
    assert finished["status"] == "done"
    assert calls == [("forage", "evolution", 6, 500)]
    summary = server._job_summary(finished)
    assert summary["best_score"] == 12.5
    assert summary["best_type"] == "qlearn"
    assert summary["spent_steps"] == 60
    assert len(summary["log"]) == 1
    assert summary["duration_sec"] >= 0.0


def test_submit_job_validation_errors():
    server.clear_jobs()
    with pytest.raises(ConfigValidationError):
        server.submit_job({"population": -5}, runner=lambda *a: {})
    with pytest.raises(ValueError):
        server.submit_job({"env": "forage"}, mode="wrong", runner=lambda *a: {})
    with pytest.raises(ConfigValidationError):
        server.submit_job(["not", "a", "dict"])


def test_submit_job_runner_error_marks_error():
    server.clear_jobs()

    def failing(cfg, mode, rounds, steps_per_round):
        raise RuntimeError("сломалось")

    job = server.submit_job({"env": "forage", "types": ["qlearn"]}, runner=failing)
    finished = server.wait_for_job(job["id"], timeout=5.0)
    assert finished["status"] == "error"
    assert "RuntimeError: сломалось" in finished["error"]


def test_http_api_endpoints(monkeypatch):
    server.clear_jobs()
    monkeypatch.setattr("chimera.search.score_many", _inprocess_score_many)
    httpd = server.create_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % port
    try:
        code, data = _request(base + "/health")
        assert code == 200 and data["ok"] is True
        assert data["version"] == chimera.__version__

        code, data = _request(base + "/api/version")
        assert code == 200 and data["name"] == "chimera-rl"

        code, data = _request(base + "/api/status")
        assert code == 200 and data["status"] == "idle" and data["jobs"] == 0

        with urllib.request.urlopen(base + "/", timeout=10) as response:
            html = response.read().decode("utf-8")
        assert "Chimera API" in html and "<script>" in html

        payload = {
            "mode": "evolution",
            "config": {
                "env": "forage", "budget_steps": 30, "eval_episodes": 1,
                "max_steps": 10, "population": 2, "generations": 1,
                "workers": 1, "seed": 1, "types": ["qlearn"],
            },
        }
        code, data = _request(base + "/api/run", payload)
        assert code == 202, data
        job_id = data["id"]
        deadline = time.time() + 20
        status = None
        while time.time() < deadline:
            code, status = _request(base + "/api/status?job=" + job_id)
            if status["job"]["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert status["job"]["status"] == "done", status
        assert status["job"]["best_score"] is not None
        assert status["job"]["best_type"] == "qlearn"

        code, data = _request(base + "/api/jobs")
        assert code == 200
        assert any(job["id"] == job_id for job in data["jobs"])

        code, data = _request(base + "/api/jobs/" + job_id)
        assert code == 200 and data["job"]["id"] == job_id

        code, data = _request(base + "/api/status")
        assert code == 200 and data["status"] == "done" and data["job"]["id"] == job_id

        code, data = _request(base + "/api/jobs/nope")
        assert code == 404

        code, data = _request(base + "/api/run", {"config": {"population": 0}})
        assert code == 400
        assert data["error"] == "ошибка конфигурации"
        assert any("population" in item for item in data["details"])

        code, data = _request(base + "/api/run", raw="{не json".encode("utf-8"))
        assert code == 400 and "некорректный JSON" in data["error"]

        code, data = _request(base + "/unknown")
        assert code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_http_api_token_auth():
    server.clear_jobs()
    httpd = server.create_server("127.0.0.1", 0, api_token="secret-token")
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % port
    good = {"Authorization": "Bearer secret-token"}
    try:
        assert _request(base + "/health")[0] == 200
        assert _request(base + "/api/version")[0] == 200
        assert _request(base + "/api/jobs")[0] == 401
        assert _request(base + "/api/jobs", headers={"Authorization": "Bearer wrong"})[0] == 401
        assert _request(base + "/api/jobs", headers=good)[0] == 200
        assert _request(base + "/api/status")[0] == 401
        assert _request(base + "/api/status", headers=good)[0] == 200
        code, data = _request(base + "/api/run", {"config": {"population": 0}})
        assert code == 401 and "авторизация" in data["error"]
        code, data = _request(base + "/api/run", {"config": {"population": 0}}, headers=good)
        assert code == 400 and data["error"] == "ошибка конфигурации"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_cli_api_flag(monkeypatch):
    from chimera.cli import main
    from chimera import server as server_module

    captured = {}

    def fake_serve(host, port, api_token=None):
        captured["host"] = host
        captured["port"] = port
        captured["api_token"] = api_token

    monkeypatch.setattr(server_module, "serve_api", fake_serve)
    monkeypatch.setattr("sys.argv", ["chimera", "--api", "--host", "127.0.0.1", "--port", "9999"])
    main()
    assert captured == {"host": "127.0.0.1", "port": 9999, "api_token": ""}
