"""Метрики эффективности: время особи, скорость (steps/sec) и учёт бюджета шагов."""

from typing import Any


def summarize_scores(scores: list[dict] | None) -> dict:
    """Сводка по оценкам особей: время, шаги, скорость, ошибки."""
    scores = list(scores or [])
    train_time = 0.0
    eval_time = 0.0
    total_time = 0.0
    steps = 0
    train_steps = 0
    eval_steps = 0
    for row in scores:
        row_train = float(row.get("train_time_sec", 0.0) or 0.0)
        row_eval = float(row.get("eval_time_sec", 0.0) or 0.0)
        row_total = row.get("time_sec")
        if row_total is None:
            row_total = row_train + row_eval
        train_time += row_train
        eval_time += row_eval
        total_time += float(row_total or 0.0)
        steps += int(row.get("steps", 0) or 0)
        train_steps += int(row.get("train_steps", 0) or 0)
        eval_steps += int(row.get("eval_steps", 0) or 0)
    return {
        "individuals": len(scores),
        "time_sec": round(total_time, 6),
        "train_time_sec": round(train_time, 6),
        "eval_time_sec": round(eval_time, 6),
        "steps": steps,
        "train_steps": train_steps,
        "eval_steps": eval_steps,
        "steps_per_sec": (steps / total_time) if total_time > 0 else 0.0,
        "errors": sum(1 for row in scores if row.get("error")),
    }


def budget_summary(spent_steps: Any, cap_steps: Any = 0) -> dict:
    """Учёт бюджета: потрачено, лимит, остаток, доля использования, исчерпание."""
    try:
        spent = int(spent_steps or 0)
    except (TypeError, ValueError):
        spent = 0
    try:
        cap = int(cap_steps or 0)
    except (TypeError, ValueError):
        cap = 0
    exhausted = bool(cap > 0 and spent >= cap)
    remaining = max(0, cap - spent) if cap > 0 else None
    used_ratio = (spent / cap) if cap > 0 else None
    return {
        "cap_steps": cap,
        "spent_steps": spent,
        "remaining_steps": remaining,
        "used_ratio": used_ratio,
        "exhausted": exhausted,
    }


def performance_summary(result: dict, cap_steps: Any = 0) -> dict:
    """Собирает сводку эффективности из результата поиска (scores/log/spent_steps)."""
    scores = result.get("scores") or []
    timing = summarize_scores(scores)
    spent = result.get("spent_steps")
    if spent is None:
        spent = sum(int(row.get("spent_steps", 0) or 0) for row in (result.get("log") or [])[-1:])
    log = result.get("log") or []
    if timing["steps"] == 0 and log:
        timing["steps"] = int(log[-1].get("genome_steps", 0) or 0)
        timing["time_sec"] = round(float(log[-1].get("genome_time_sec", 0.0) or 0.0), 6)
        timing["steps_per_sec"] = float(log[-1].get("steps_per_sec", 0.0) or 0.0)
    return {
        "timing": timing,
        "budget": budget_summary(spent, cap_steps),
        "log_rows": len(log),
    }


def format_performance(summary: dict) -> str:
    """Функция format_performance. Параметры: summary. Возвращает: str."""
    timing = summary.get("timing") or {}
    budget = summary.get("budget") or {}
    lines = ["Эффективность: особей %d, шагов %d, время %.3f с, скорость %.0f шагов/с"
             % (timing.get("individuals", 0), timing.get("steps", 0),
                timing.get("time_sec", 0.0), timing.get("steps_per_sec", 0.0))]
    if budget.get("cap_steps"):
        ratio = budget.get("used_ratio") or 0.0
        lines.append("Бюджет: потрачено %d из %d шагов (%.1f%%), осталось %d%s"
                     % (budget["spent_steps"], budget["cap_steps"], 100.0 * ratio,
                        budget.get("remaining_steps", 0),
                        ", лимит исчерпан" if budget.get("exhausted") else ""))
    else:
        lines.append("Бюджет: потрачено %d шагов (лимит не задан)" % budget.get("spent_steps", 0))
    return "\n".join(lines)
