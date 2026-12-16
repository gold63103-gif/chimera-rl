"""Сравнение нескольких JSON-чекпоинтов прогонов Chimera."""

import argparse
import json
import os


def load_checkpoints(paths: list[str]) -> list[dict]:
    """Функция load_checkpoints. Параметры: paths. Возвращает: list[dict]."""
    entries: list[dict] = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except FileNotFoundError:
            raise ValueError("файл чекпоинта не найден: %s" % path)
        except json.JSONDecodeError as exc:
            raise ValueError("некорректный JSON в %s: строка %d, столбец %d: %s"
                             % (path, exc.lineno, exc.colno, exc.msg))
        except OSError as exc:
            raise ValueError("не удалось прочитать %s: %s" % (path, exc))
        if not isinstance(data, dict):
            raise ValueError("чекпоинт %s не является JSON-объектом" % path)
        entries.append({"path": path, "data": data})
    return entries


def summarize_checkpoint(entry: dict) -> dict:
    """Функция summarize_checkpoint. Параметры: entry. Возвращает: dict."""
    data = entry["data"]
    best = data.get("best") if isinstance(data.get("best"), dict) else {}
    log = data.get("log") or []
    spent = data.get("spent_steps")
    if spent is None and log:
        spent = log[-1].get("spent_steps")
    score = data.get("best_score")
    try:
        score = float(score) if score is not None else None
    except (TypeError, ValueError):
        score = None
    return {
        "path": entry["path"],
        "mode": data.get("mode") or data.get("search_mode") or "unknown",
        "best_score": score,
        "best_type": best.get("type"),
        "best_rules": list(best.get("rules") or []),
        "best_genome": best,
        "log_rows": len(log),
        "generations": sum(1 for row in log if isinstance(row, dict) and "gen" in row),
        "rounds": sum(1 for row in log if isinstance(row, dict) and "round" in row),
        "spent_steps": spent,
        "stopped": data.get("stopped"),
        "phase": data.get("phase"),
    }


def compare_checkpoints(paths: list[str]) -> dict:
    """Функция compare_checkpoints. Параметры: paths. Возвращает: dict."""
    if not paths:
        raise ValueError("не передано ни одного чекпоинта")
    entries = load_checkpoints(paths)
    summaries = [summarize_checkpoint(entry) for entry in entries]
    scored = [row for row in summaries if row.get("best_score") is not None]
    ranked = sorted(scored, key=lambda row: -float(row["best_score"]))
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    return {"count": len(summaries), "checkpoints": summaries,
            "ranking": ranked, "best": ranked[0] if ranked else None}


def format_compare(report: dict) -> str:
    """Функция format_compare. Параметры: report. Возвращает: str."""
    lines = ["Сравнение чекпоинтов (%d):" % report.get("count", 0),
             "место | режим      | оценка | тип-лидер | файл"]
    ranks = {row["path"]: row.get("rank", "—") for row in report.get("ranking") or []}
    for row in report.get("checkpoints") or []:
        score = row.get("best_score")
        score_text = "%.1f" % score if score is not None else "нет"
        lines.append("%5s | %-10s | %6s | %-9s | %s" % (
            ranks.get(row["path"], "—"), row.get("mode"), score_text,
            row.get("best_type") or "—", row.get("path")))
    best = report.get("best")
    if best:
        lines.append("Лучший: %s (%.1f, %s)" % (best["path"], best["best_score"],
                                                best.get("best_type") or "—"))
    else:
        lines.append("Лучший: нет конечных оценок")
    return "\n".join(lines)


def compare_to_markdown(report: dict) -> str:
    """Функция compare_to_markdown. Параметры: report. Возвращает: str."""
    lines = ["# Сравнение чекпоинтов Chimera", ""]
    ranks = {row["path"]: row.get("rank", "—") for row in report.get("ranking") or []}
    lines.append("| место | файл | режим | лучшая оценка | тип | лог, строк | шагов |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in report.get("checkpoints") or []:
        score = row.get("best_score")
        lines.append("| %s | %s | %s | %s | %s | %d | %s |" % (
            ranks.get(row["path"], "—"), row["path"], row.get("mode"),
            "%.1f" % score if score is not None else "—",
            row.get("best_type") or "—", row.get("log_rows", 0),
            row.get("spent_steps") if row.get("spent_steps") is not None else "—"))
    best = report.get("best")
    if best:
        lines += ["", "## Лучший чекпоинт", "",
                  "Файл: `%s`, оценка **%.1f**, тип `%s`."
                  % (best["path"], best["best_score"], best.get("best_type") or "—"), "",
                  "```json",
                  json.dumps(best.get("best_genome") or {}, ensure_ascii=False, indent=2),
                  "```"]
    else:
        lines += ["", "Конечных оценок нет."]
    return "\n".join(lines) + "\n"


def write_report(path: str, text: str) -> str:
    """Функция write_report. Параметры: path, text. Возвращает: str."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def main() -> None:
    """Функция main. Параметры: нет. Возвращает: None."""
    ap = argparse.ArgumentParser(description="Сравнение JSON-чекпоинтов Chimera")
    ap.add_argument("checkpoints", nargs="+", help="пути к JSON-чекпоинтам")
    ap.add_argument("--md", default="", help="сохранить сравнение в markdown")
    ap.add_argument("--json", dest="json_out", default="", help="сохранить сравнение в JSON")
    args = ap.parse_args()
    try:
        report = compare_checkpoints(args.checkpoints)
    except ValueError as exc:
        raise SystemExit("ошибка сравнения: %s" % exc)
    print(format_compare(report))
    if args.md:
        write_report(args.md, compare_to_markdown(report))
        print("отчёт markdown:", args.md)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print("отчёт JSON:", args.json_out)


if __name__ == "__main__":
    main()
