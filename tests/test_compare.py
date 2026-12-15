import json

import pytest

from chimera import compare
from chimera.compare import (compare_checkpoints, compare_to_markdown, format_compare,
                             load_checkpoints, summarize_checkpoint)


def _write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _checkpoints(tmp_path):
    evo = _write(tmp_path / "evo.json", {
        "mode": "evolution",
        "best": {"type": "qlearn", "params": {"epsilon": 0.2}, "rules": []},
        "best_score": 120.0,
        "log": [{"gen": 1, "best": 100.0, "spent_steps": 200},
                {"gen": 2, "best": 120.0, "spent_steps": 400}],
        "phase": "done",
        "stopped": "generations",
    })
    asha = _write(tmp_path / "asha.json", {
        "mode": "asha",
        "best": {"type": "sarsa", "params": {"epsilon": 0.1}, "rules": ["sticky"]},
        "best_score": 150.0,
        "log": [{"budget": 50, "best": 150.0, "spent_steps": 300}],
        "phase": "done",
        "stopped": "rungs",
    })
    empty = _write(tmp_path / "empty.json", {
        "mode": "pbt",
        "best": None,
        "best_score": None,
        "log": [{"round": 1, "best": 0.0}],
    })
    return evo, asha, empty


def test_summarize_and_compare_checkpoints(tmp_path):
    evo, asha, empty = _checkpoints(tmp_path)
    report = compare_checkpoints([evo, asha, empty])
    assert report["count"] == 3
    assert len(report["ranking"]) == 2
    assert report["best"]["path"] == asha
    assert report["best"]["best_score"] == 150.0
    assert [row["rank"] for row in report["ranking"]] == [1, 2]

    by_path = {row["path"]: row for row in report["checkpoints"]}
    assert by_path[evo]["generations"] == 2
    assert by_path[evo]["spent_steps"] == 400
    assert by_path[evo]["best_rules"] == []
    assert by_path[asha]["mode"] == "asha"
    assert by_path[asha]["best_rules"] == ["sticky"]
    assert by_path[asha]["spent_steps"] == 300
    assert by_path[empty]["best_score"] is None
    assert by_path[empty]["best_type"] is None


def test_compare_reports_text_markdown_json(tmp_path):
    evo, asha, empty = _checkpoints(tmp_path)
    report = compare_checkpoints([evo, asha, empty])
    text = format_compare(report)
    assert "Сравнение чекпоинтов (3)" in text
    assert "Лучший:" in text and asha in text

    md = compare_to_markdown(report)
    assert md.startswith("# Сравнение чекпоинтов")
    assert "## Лучший чекпоинт" in md
    assert "150.0" in md
    assert "```json" in md

    empty_report = compare_checkpoints([empty])
    assert empty_report["best"] is None
    assert "нет конечных оценок" in format_compare(empty_report)
    assert "Конечных оценок нет." in compare_to_markdown(empty_report)


def test_compare_errors(tmp_path):
    with pytest.raises(ValueError) as missing:
        load_checkpoints([str(tmp_path / "нет.json")])
    assert "не найден" in str(missing.value)

    broken = tmp_path / "broken.json"
    broken.write_text("{не json", encoding="utf-8")
    with pytest.raises(ValueError) as bad:
        load_checkpoints([str(broken)])
    assert "некорректный JSON" in str(bad.value)

    not_object = tmp_path / "list.json"
    not_object.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError) as not_obj:
        load_checkpoints([str(not_object)])
    assert "JSON-объектом" in str(not_obj.value)

    with pytest.raises(ValueError):
        compare_checkpoints([])


def test_cli_compare_flags(tmp_path, monkeypatch, capsys):
    from chimera.cli import main

    evo, asha, empty = _checkpoints(tmp_path)
    md_path = tmp_path / "compare.md"
    json_path = tmp_path / "compare.json"
    monkeypatch.setattr("sys.argv", [
        "chimera", "--compare", evo, asha, empty,
        "--compare-md", str(md_path), "--compare-json", str(json_path),
    ])
    main()
    out = capsys.readouterr().out
    assert "Сравнение чекпоинтов (3)" in out
    assert "Лучший:" in out
    assert md_path.exists() and "Лучший чекпоинт" in md_path.read_text(encoding="utf-8")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["best"]["best_score"] == 150.0

    monkeypatch.setattr("sys.argv", ["chimera", "--compare", str(tmp_path / "нет.json")])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert "ошибка --compare" in capsys.readouterr().err


def test_compare_module_main(tmp_path, monkeypatch):
    evo, asha, empty = _checkpoints(tmp_path)
    out_md = tmp_path / "report.md"
    out_json = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", [
        "chimera-compare", evo, asha, "--md", str(out_md), "--json", str(out_json),
    ])
    compare.main()
    assert out_md.exists() and "# Сравнение чекпоинтов" in out_md.read_text(encoding="utf-8")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["count"] == 2
    assert summarize_checkpoint({"path": evo, "data": json.loads(open(evo, encoding="utf-8").read())})["best_type"] == "qlearn"
