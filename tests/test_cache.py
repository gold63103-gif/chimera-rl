import json

import pytest

from chimera.cache import (EvaluationCache, genome_key, get_cache, reset_caches,
                           score_many_cached)
from chimera.config_tools import config_template, validate_config
from chimera.search import Config, score_many, score_worker


def _cfg(**kw) -> Config:
    base = dict(env="forage", budget_steps=30, eval_episodes=1, max_steps=10,
                workers=1, seed=1, types=("qlearn",), out_path="")
    base.update(kw)
    return Config(**base)


def _inprocess_score_many(genomes, cfg, workers, on_result=None):
    results = [score_worker((genome, cfg)) for genome in genomes]
    if on_result is not None:
        for idx, result in enumerate(results):
            on_result(idx, result)
    return results


def test_code_fingerprint_is_stable_hex_and_affects_key(monkeypatch):
    import chimera.cache as cache_mod
    fp = cache_mod.code_fingerprint(refresh=True)
    assert len(fp) == 16
    assert all(ch in "0123456789abcdef" for ch in fp)
    assert cache_mod.code_fingerprint() == fp
    cfg = _cfg()
    genome = {"type": "qlearn", "params": {"epsilon": 0.2}}
    key_before = genome_key(genome, cfg)
    monkeypatch.setattr(cache_mod, "code_fingerprint", lambda refresh=False: "0123456789abcdef")
    key_after = genome_key(genome, cfg)
    assert key_before != key_after


def test_genome_key_is_stable_and_sensitive():
    cfg = _cfg()
    g1 = {"type": "qlearn", "params": {"epsilon": 0.2, "alpha": 0.1}}
    g2 = {"params": {"alpha": 0.1, "epsilon": 0.2}, "type": "qlearn"}
    key = genome_key(g1, cfg)
    assert len(key) == 24
    assert key == genome_key(g2, cfg)
    assert key != genome_key(g1, _cfg(seed=2))
    assert key != genome_key(g1, _cfg(budget_steps=60))
    assert key != genome_key(g1, _cfg(reward_plugin="x2"))
    assert key != genome_key({"type": "qlearn", "params": {"epsilon": 0.3, "alpha": 0.1}}, cfg)


def test_evaluation_cache_persist(tmp_path):
    path = tmp_path / "cache.json"
    cache = EvaluationCache(str(path))
    assert len(cache) == 0
    assert cache.get("k") is None
    assert cache.stats()["misses"] == 1
    cache.put("k", {"mean": 1.5})
    assert cache.get("k") == {"mean": 1.5}
    assert cache.stats()["hits"] == 1
    assert path.exists()
    loaded = EvaluationCache(str(path))
    assert len(loaded) == 1
    assert loaded.get("k") == {"mean": 1.5}
    assert loaded.keys() == ["k"]
    loaded.clear()
    assert len(loaded) == 0
    assert json.loads(path.read_text(encoding="utf-8")) == {}


def test_evaluation_cache_ignores_broken_file(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{не json", encoding="utf-8")
    cache = EvaluationCache(str(path))
    assert len(cache) == 0
    cache.put("a", {"mean": 1.0})
    assert len(cache) == 1


def test_score_many_cached_dedup_and_stats(tmp_path, monkeypatch):
    calls = []

    def fake_score_many(genomes, cfg, workers, on_result=None):
        calls.append(len(genomes))
        return [{"mean": 10.0 + i, "std": 0.0, "steps": 1} for i, _ in enumerate(genomes)]

    monkeypatch.setattr("chimera.search._score_many", fake_score_many)
    reset_caches()
    cache_file = tmp_path / "eval_cache.json"
    cache = get_cache(str(cache_file))
    cfg = _cfg()
    g1 = {"type": "qlearn", "params": {"epsilon": 0.2}}
    g2 = {"type": "qlearn", "params": {"epsilon": 0.3}}

    seen = []
    first = score_many_cached([g1, g2], cfg, 1, cache, on_result=lambda i, r: seen.append((i, r["mean"])))
    assert calls == [2]
    assert [r["mean"] for r in first] == [10.0, 11.0]
    assert seen == [(0, 10.0), (1, 11.0)]

    seen2 = []
    second = score_many_cached([g1, g2], cfg, 1, cache, on_result=lambda i, r: seen2.append((i, r["mean"])))
    assert calls == [2]
    assert [r["mean"] for r in second] == [10.0, 11.0]
    assert seen2 == [(0, 10.0), (1, 11.0)]
    assert cache.stats()["hits"] == 2

    loaded = EvaluationCache(str(cache_file))
    assert loaded.get(genome_key(g1, cfg))["mean"] == 10.0
    assert loaded.get(genome_key(g2, cfg))["mean"] == 11.0

    def failing(genomes, cfg, workers, on_result=None):
        return [{"mean": float("-inf"), "std": 0.0, "error": "boom"} for _ in genomes]

    monkeypatch.setattr("chimera.search._score_many", failing)
    g3 = {"type": "qlearn", "params": {"epsilon": 0.4}}
    result = score_many_cached([g3], cfg, 1, cache)
    assert result[0]["error"] == "boom"
    assert len(cache) == 2


def test_score_many_uses_cache_path(tmp_path, monkeypatch):
    calls = []

    def fake(genomes, cfg, workers, on_result=None):
        calls.append(len(genomes))
        return _inprocess_score_many(genomes, cfg, workers, on_result)

    monkeypatch.setattr("chimera.search._score_many", fake)
    reset_caches()
    cache_file = tmp_path / "c.json"
    cfg = _cfg(cache_path=str(cache_file))
    genome = {"type": "qlearn", "params": {"epsilon": 0.2, "alpha": 0.2, "gamma": 0.9}}
    first = score_many([genome], cfg, 1)
    second = score_many([genome], cfg, 1)
    assert len(calls) == 1
    assert second[0]["mean"] == pytest.approx(first[0]["mean"])
    assert cache_file.exists()
    reset_caches()


def test_config_template_has_cache_path():
    template = config_template()
    assert "cache_path" in template
    assert validate_config({"cache_path": "checkpoints/cache.json"})["cache_path"] == \
        "checkpoints/cache.json"


def test_cli_cache_reuses_scores(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    calls = []

    def fake(genomes, cfg, workers, on_result=None):
        calls.append(len(genomes))
        return _inprocess_score_many(genomes, cfg, workers, on_result)

    monkeypatch.setattr("chimera.search._score_many", fake)
    reset_caches()
    cache_file = tmp_path / "cli_cache.json"
    base = ["chimera", "--env", "forage", "--types", "qlearn", "--population", "2",
            "--generations", "1", "--budget", "30", "--episodes", "1", "--max-steps", "10",
            "--workers", "1", "--no-baseline", "--cache", str(cache_file)]
    monkeypatch.setattr("sys.argv", base + ["--out", str(tmp_path / "run1.json")])
    main()
    capsys.readouterr()
    assert len(calls) == 1
    monkeypatch.setattr("sys.argv", base + ["--out", str(tmp_path / "run2.json")])
    main()
    capsys.readouterr()
    assert len(calls) == 1
    assert cache_file.exists()
    assert len(EvaluationCache(str(cache_file))) == 2
