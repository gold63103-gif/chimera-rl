"""Командный интерфейс Chimera."""

import argparse
import json
import os
import sys

from . import __version__
from .config_tools import (ConfigValidationError, config_template, config_to_dict,
                           dump_config, load_config_file)
from .diagnostics import collect_diagnostics, format_diagnostics
from .export import export_multiseed, export_result
from .logging_utils import setup_logging
from .metrics import format_performance, performance_summary
from .search import ASHA, Config, Evolution, make_env, score_worker

_CONFIG_TO_ARGS = {
    "budget_steps": "budget",
    "eval_episodes": "episodes",
    "out_path": "out",
    "worker_ca": "ca_file",
    "worker_insecure": "insecure_tls",
    "constraints": "constraint",
}


def parse_types(value: str) -> tuple[str, ...]:
    """Функция parse_types. Параметры: value. Возвращает: tuple[str, ...]."""
    return tuple(t.strip() for t in value.split(",") if t.strip())


def parse_envs(value: str) -> tuple[str, ...]:
    """Функция parse_envs. Параметры: value. Возвращает: tuple[str, ...]."""
    return parse_types(value)


def apply_config(args) -> None:
    """Загружает и валидирует --config; флаги командной строки имеют приоритет."""
    args._config_extra = {}
    if not args.config:
        return
    try:
        data = load_config_file(args.config)
    except ConfigValidationError as exc:
        print("ошибка конфигурации %s:" % args.config, file=sys.stderr)
        for error in exc.errors:
            print("  - %s" % error, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "strict_config", False):
        from .search import Config
        from .validate import validate_config_document
        full = config_to_dict(Config(**data))
        violations = validate_config_document(full)
        if violations:
            print("ошибка строгой проверки конфигурации %s:" % args.config, file=sys.stderr)
            for v in violations:
                print("  - %s: %s" % (v.rule_id, v.message), file=sys.stderr)
            raise SystemExit(2)
    seen = {a.split("=")[0].lstrip("-").replace("-", "_")
            for a in sys.argv[1:] if a.startswith("--")}
    for key, value in data.items():
        if key in seen:
            continue
        arg_name = _CONFIG_TO_ARGS.get(key, key)
        if arg_name in seen:
            continue
        if hasattr(args, arg_name):
            setattr(args, arg_name, value)
        else:
            args._config_extra[key] = value


def build_config(args) -> Config:
    """Собирает Config из аргументов CLI, --config и дополнительных полей конфига."""
    reward_weights = args.reward_weights
    if isinstance(reward_weights, str):
        reward_weights = tuple(float(w) for w in reward_weights.split(",") if w.strip())
    else:
        reward_weights = tuple(float(w) for w in (reward_weights or ()))
    types = args.types
    if isinstance(types, str):
        types = parse_types(types)
    envs = args.envs
    if isinstance(envs, str):
        envs = parse_envs(envs)
    extra = dict(getattr(args, "_config_extra", {}) or {})
    kwargs = dict(
        env=args.env, envs=tuple(envs or ()), population=args.population,
        generations=args.generations, budget_steps=args.budget,
        eval_episodes=args.episodes, max_steps=args.max_steps, obs_bins=args.obs_bins,
        workers=args.workers, seed=args.seed, types=tuple(types),
        out_path=args.out, cache_path=getattr(args, "cache_path", ""),
        reward_weights=reward_weights,
        reward_plugin=getattr(args, "reward_plugin", ""),
        min_mean=args.min_mean, constraints=tuple(args.constraint),
        lagrange_lr=args.lagrange_lr, ray_address=args.ray_address,
        worker_hosts=tuple(args.worker_hosts or ()), worker_token=args.worker_token,
        worker_ca=args.ca_file, worker_insecure=args.insecure_tls,
        hard_constraints=args.hard_constraints,
    )
    kwargs.update(extra)
    return Config(**kwargs)


def write_report(path: str, result: dict, args, mode: str) -> None:
    """Функция write_report. Параметры: path, result, args, mode. Возвращает: None."""
    lines = ["# Прогон Chimera", ""]
    lines.append("| параметр | значение |")
    lines.append("|---|---|")
    lines.append("| режим | %s |" % mode)
    lines.append("| среда | %s |" % (args.envs or args.env))
    lines.append("| бюджет | %d шагов |" % args.budget)
    lines.append("| эпизодов на оценку | %d |" % args.episodes)
    lines.append("| поколений | %d |" % args.generations)
    lines.append("| популяция | %d |" % args.population)
    lines.append("| сид | %d |" % args.seed)
    lines.append("")
    lines.append("## Лог")
    lines.append("")
    rows = result.get("log") or []
    if rows and "gen" in rows[0]:
        lines.append("| ген | лучший | средний | тип-лидер |")
        lines.append("|---|---|---|---|")
        for row in rows:
            lines.append("| %s | %.1f | %.1f | %s |" % (
                row.get("gen"), row["best"], row["mean"], row["best_type"]))
    elif rows and "round" in rows[0]:
        lines.append("| раунд | лучший | средний | тип-лидер |")
        lines.append("|---|---|---|---|")
        for row in rows:
            lines.append("| %s | %.1f | %.1f | %s |" % (
                row.get("round"), row["best"], row["mean"], row["best_type"]))
    else:
        lines.append("| бюджет | лучший | средний |")
        lines.append("|---|---|---|")
        for row in rows:
            lines.append("| %s | %.1f | %.1f |" % (row.get("budget"), row["best"], row["mean"]))
    lines.append("")
    lines.append("## Лучший геном")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(result.get("best"), ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("Оценка: **%.1f**" % float(result.get("best_score", 0.0)))
    lines.append("")
    lines.append("Чекпоинт: `%s`" % args.out)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def write_multiseed_report(path: str, summary: dict, args, mode: str) -> None:
    """Функция write_multiseed_report. Параметры: path, summary, args, mode. Возвращает: None."""
    lines = ["# Прогон Chimera: несколько сидов", ""]
    lines.append("| параметр | значение |")
    lines.append("|---|---|")
    lines.append("| режим | %s |" % mode)
    lines.append("| среда | %s |" % (args.envs or args.env))
    lines.append("| бюджет | %d шагов |" % args.budget)
    lines.append("| сиды | %s |" % ", ".join(str(s) for s in summary.get("seeds", [])))
    lines.append("")
    lines.append("| сид | лучшая оценка | шагов |")
    lines.append("|---|---|---|")
    for row in summary.get("per_seed") or []:
        score = row.get("best_score")
        lines.append("| %s | %s | %s |" % (
            row.get("seed"), "%.1f" % score if score is not None else "нет",
            row.get("spent_steps", 0)))
    agg = summary.get("aggregate") or {}
    lines.append("")
    if agg.get("runs"):
        lines.append("Итого: mean=%.1f, std=%.1f, min=%.1f, max=%.1f, сидов %d."
                     % (agg["mean"], agg["std"], agg["min"], agg["max"], agg["runs"]))
    else:
        lines.append("Итого: нет конечных оценок.")
    lines.append("")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def print_log(rows: list[dict]) -> None:
    """Функция print_log. Параметры: rows. Возвращает: None."""
    if not rows:
        return
    if "round" in rows[0]:
        print("раунд | лучший | средний | тип-лидер")
        for row in rows:
            print(f'{row["round"]:>5} | {row["best"]:>6.1f} | {row["mean"]:>7.1f} | {row["best_type"]}')
        return
    if "gen" in rows[0]:
        print("ген | лучший | средний | худший | типов | тип-лидер")
        for row in rows:
            print(f'{row["gen"]:>3} | {row["best"]:>6.1f} | {row["mean"]:>7.1f} | '
                  f'{row["worst"]:>6.1f} | {row["types"]:>5} | {row["best_type"]}')
    elif "bracket" in rows[0]:
        print("корзина | ступень | бюджет | лучший | средний | отсеяно | осталось")
        for row in rows:
            print(f'{row["bracket"]:>7} | {row["rung"]:>7} | {row["budget"]:>6} | '
                  f'{row["best"]:>6.1f} | {row["mean"]:>7.1f} | '
                  f'{row.get("eliminated", 0):>7} | {row["kept"]:>8}')
    else:
        print("бюджет | лучший | средний | оставлено")
        for row in rows:
            print(f'{row["budget"]:>6} | {row["best"]:>6.1f} | {row["mean"]:>7.1f} | {row["kept"]:>9}')


def main() -> None:
    """Функция main. Параметры: нет. Возвращает: None."""
    ap = argparse.ArgumentParser(description="Эволюция конфигураций обучения с подкреплением")
    ap.add_argument("--version", action="version", version="chimera-rl %s" % __version__)
    ap.add_argument("--list-recipes", action="store_true",
                    help="показать 100 встроенных рецептов экспериментов и выйти")
    ap.add_argument("--list-recipes-v4", action="store_true",
                    help="показать 1000 встроенных рецептов v4 и выйти")
    ap.add_argument("--recipe", default="",
                    help="применить встроенный рецепт эксперимента по имени (см. --list-recipes)")
    ap.add_argument("--doctor", action="store_true",
                    help="диагностика окружения: версии пакетов, torch/CUDA/gymnasium")
    ap.add_argument("--config-template", action="store_true",
                    help="напечатать шаблон JSON-конфига и выйти")
    ap.add_argument("--dump-config", default="",
                    help="записать итоговый конфиг в JSON (или - для stdout) и выйти")
    ap.add_argument("--dry-run", action="store_true",
                    help="показать детерминированный план запуска и выйти без обучения")
    ap.add_argument("--plan-out", default="", help="сохранить план запуска в JSON")
    ap.add_argument("--verbose", action="store_true", help="подробное логирование (DEBUG)")
    ap.add_argument("--quiet", action="store_true", help="только ошибки в логе")
    ap.add_argument("--log-file", default="", help="дублировать лог в файл (UTF-8)")
    ap.add_argument("--sensitivity", default="",
                    help="анализ чувствительности гиперпараметров по JSON-чекпоинту и выйти")
    ap.add_argument("--compare", nargs="+", default=[],
                    help="сравнить несколько JSON-чекпоинтов и выйти")
    ap.add_argument("--compare-md", default="",
                    help="сохранить сравнение чекпоинтов в markdown")
    ap.add_argument("--compare-json", default="",
                    help="сохранить сравнение чекпоинтов в JSON")
    ap.add_argument("--env", default="forage", help="forage | cartpole")
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--budget", type=int, default=5000, help="шагов среды на одну особь")
    ap.add_argument("--episodes", type=int, default=20, help="эпизодов на оценку")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--obs-bins", type=int, default=3,
                    help="бинов дискретизации для Box-наблюдений (mountaincar и др.)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", default="",
                    help="несколько сидов через запятую (1,2,3): прогон на каждом и mean/std")
    ap.add_argument("--types", type=parse_types,
                    default=("small", "universal", "large"))
    ap.add_argument("--out", default=os.path.join("checkpoints", "run.json"))
    ap.add_argument("--cache", dest="cache_path", default="",
                    help="JSON-файл кэша оценок: одинаковые геном и конфиг не пересчитываются")
    ap.add_argument("--asha", action="store_true", help="режим последовательного halving")
    ap.add_argument("--hyperband", action="store_true",
                    help="режим Hyperband: несколько корзин с разными стартовыми бюджетами")
    ap.add_argument("--hb-eta", type=int, default=0,
                    help="параметр eta Hyperband (0 = eta из Config)")
    ap.add_argument("--hb-max-configs", type=int, default=0,
                    help="ограничить число конфигураций в корзине Hyperband (0 = по формуле)")
    ap.add_argument("--pbt", action="store_true", help="режим population based training")
    ap.add_argument("--rounds", type=int, default=6, help="раундов в режиме PBT")
    ap.add_argument("--steps-per-round", type=int, default=500,
                    help="шагов среды на особь за раунд (PBT)")
    ap.add_argument("--resume", default="", help="продолжить с чекпоинта")
    ap.add_argument("--train-genome", default="",
                    help="обучить одну особь: геном JSON (файл или строка)")
    ap.add_argument("--train-steps", type=int, default=0,
                    help="целевое число шагов обучения особи (0 = budget)")
    ap.add_argument("--train-chunk", type=int, default=0,
                    help="шагов между внутренними чекпоинтами особи (0 = без дробления)")
    ap.add_argument("--train-out", default="",
                    help="JSON-чекпоинт особи; модель сохраняется рядом")
    ap.add_argument("--fresh", action="store_true",
                    help="при --train-genome начать обучение заново, не продолжая с чекпоинта")
    ap.add_argument("--envs", type=parse_envs, default=(),
                    help="оценка по нескольким средам: forage,cartpole,mountaincar")
    ap.add_argument("--config", default="", help="JSON с полями Config")
    ap.add_argument("--strict-config", action="store_true",
                    help="дополнительно проверить --config по 89 правилам chimera.validate")
    ap.add_argument("--report", default="", help="путь markdown-отчёта")
    ap.add_argument("--export", default="",
                    help="каталог экспорта: summary.json, best_genome.json, log.csv, population.csv")
    ap.add_argument("--reward-weights", default="",
                    help="веса многоцелевой награды через запятую: 1,0.5")
    ap.add_argument("--reward-plugin", default="",
                    help="имя зарегистрированного плагина награды (см. --plugin)")
    ap.add_argument("--plugin", action="append", default=[],
                    help="python-файл плагина (регистрирует среды/награды); можно несколько")
    ap.add_argument("--min-mean", type=float, default=None,
                    help="порог: особи с меньшей средней наградой отбрасываются")
    ap.add_argument("--constraint", action="append", default=[],
                    help="ограничение metric:op:value, можно несколько")
    ap.add_argument("--lagrange-lr", type=float, default=0.1,
                    help="шаг адаптации множителей Лагранжа")
    ap.add_argument("--ray-address", default="",
                    help="адрес кластера Ray (auto или host:port) для распределённой оценки")
    ap.add_argument("--worker-hosts", type=parse_envs, default=(),
                    help="HTTP-воркеры через запятую: host1:8765,host2:8765")
    ap.add_argument("--serve", action="store_true", help="запустить HTTP-воркер и ждать")
    ap.add_argument("--api", action="store_true",
                    help="запустить HTTP API (stdlib http.server) для запуска поиска и статуса")
    ap.add_argument("--api-token", default="",
                    help="Bearer-токен для HTTP API (или переменная CHIMERA_API_TOKEN)")
    ap.add_argument("--worker-token", default="", help="общий токен HTTP-воркеров")
    ap.add_argument("--ca-file", default="", help="CA-сертификат для HTTPS-воркеров")
    ap.add_argument("--insecure-tls", action="store_true", help="не проверять сертификат")
    ap.add_argument("--hard-constraints", action="store_true",
                    help="нарушение ограничения сразу отбрасывает особь")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    if args.list_recipes:
        from .recipes import format_recipe_table
        print(format_recipe_table())
        return
    if args.list_recipes_v4:
        from .recipes_v4 import format_recipe_table_v4
        print(format_recipe_table_v4())
        return
    if args.recipe:
        applied = False
        try:
            from .recipes import apply_recipe_to_args
            apply_recipe_to_args(args, args.recipe)
            applied = True
        except KeyError:
            pass
        if not applied:
            from .recipes_v4 import apply_recipe_v4_to_args
            try:
                apply_recipe_v4_to_args(args, args.recipe)
            except KeyError as exc:
                print("ошибка --recipe: %s" % (exc.args[0] if exc.args else exc), file=sys.stderr)
                raise SystemExit(2)
    try:
        logger = setup_logging(verbose=args.verbose, quiet=args.quiet,
                               log_file=args.log_file)
    except OSError as exc:
        print("ошибка --log-file: %s" % exc, file=sys.stderr)
        raise SystemExit(2)
    logger.debug("аргументы: %s", vars(args))
    if args.compare:
        from .compare import (compare_checkpoints, compare_to_markdown,
                              format_compare, write_report)
        try:
            report = compare_checkpoints(args.compare)
        except ValueError as exc:
            print("ошибка --compare: %s" % exc, file=sys.stderr)
            raise SystemExit(2)
        print(format_compare(report))
        if args.compare_md:
            write_report(args.compare_md, compare_to_markdown(report))
            print("отчёт markdown:", args.compare_md)
        if args.compare_json:
            os.makedirs(os.path.dirname(args.compare_json) or ".", exist_ok=True)
            with open(args.compare_json, "w", encoding="utf-8") as fh:
                json.dump(report, fh, ensure_ascii=False, indent=2)
            print("отчёт JSON:", args.compare_json)
        return
    if args.sensitivity:
        from .sensitivity import analyze_checkpoint, format_sensitivity
        try:
            summary = analyze_checkpoint(args.sensitivity)
        except (OSError, json.JSONDecodeError) as exc:
            print("ошибка --sensitivity: %s" % exc, file=sys.stderr)
            raise SystemExit(2)
        print(format_sensitivity(summary))
        return
    if args.config_template:
        dump_config("-", config_template())
        return
    if args.doctor:
        print(format_diagnostics(collect_diagnostics()))
        return
    apply_config(args)
    if args.dump_config:
        dump_config(args.dump_config, config_to_dict(build_config(args)))
        if args.dump_config not in ("-", "stdout"):
            print("конфиг сохранён:", args.dump_config)
        return

    if args.plugin:
        from .plugins import load_plugin_file
        for plugin_path in args.plugin:
            try:
                load_plugin_file(plugin_path)
            except Exception as exc:
                print("ошибка плагина %s: %s" % (plugin_path, exc), file=sys.stderr)
                raise SystemExit(2)
    if args.reward_plugin:
        from .plugins import list_rewards
        if args.reward_plugin not in list_rewards():
            print("ошибка --reward-plugin: неизвестный плагин награды %r "
                  "(зарегистрированы: %s)"
                  % (args.reward_plugin, ", ".join(list_rewards()) or "нет"),
                  file=sys.stderr)
            raise SystemExit(2)

    if args.api:
        from .server import serve_api
        serve_api(args.host, args.port,
                  api_token=args.api_token or os.environ.get("CHIMERA_API_TOKEN", ""))
        return

    if args.serve:
        from .worker import serve
        serve(args.host, args.port, args.worker_token)
        return

    cfg = build_config(args)

    if args.dry_run or args.plan_out:
        from .plan import format_plan, seed_plan
        from .seeds import parse_seeds
        plan_seeds = ()
        if args.seeds:
            try:
                plan_seeds = parse_seeds(args.seeds)
            except ValueError as exc:
                print("ошибка --seeds: %s" % exc, file=sys.stderr)
                raise SystemExit(2)
        plan_mode = "pbt" if args.pbt else (
            "hyperband" if args.hyperband else ("asha" if args.asha else "evolution"))
        plan = seed_plan(cfg, mode=plan_mode, seeds=plan_seeds or None,
                         pbt_rounds=args.rounds,
                         pbt_steps_per_round=args.steps_per_round,
                         hyperband_eta=args.hb_eta or None,
                         hyperband_max_configs=args.hb_max_configs or None)
        if args.plan_out:
            os.makedirs(os.path.dirname(args.plan_out) or ".", exist_ok=True)
            with open(args.plan_out, "w", encoding="utf-8") as fh:
                json.dump(plan, fh, ensure_ascii=False, indent=2)
        if args.dry_run:
            print(format_plan(plan))
            if args.plan_out:
                print("план сохранён:", args.plan_out)
            logger.info("dry-run: режим=%s среда=%s отпечаток=%s",
                        plan_mode, cfg.env, plan.get("digest"))
            return
        if args.plan_out:
            print("план сохранён:", args.plan_out)
            logger.info("план сохранён: %s", args.plan_out)

    env_names = list(cfg.envs or ()) or [cfg.env]
    try:
        for env_name in env_names:
            make_env(env_name, max(1, min(int(cfg.max_steps), 5)), cfg.obs_bins)
    except Exception as exc:
        from .plugins import list_envs
        available = ["forage", "cartpole", "mountaincar", "acrobot", "frozenlake",
                     "gym:<EnvId>"] + list_envs()
        print("ошибка среды: %s" % exc, file=sys.stderr)
        print("доступные среды: %s" % ", ".join(available), file=sys.stderr)
        raise SystemExit(2)
    logger.debug("среды проверены: %s", ", ".join(env_names))
    logger.info("старт: среда=%s типы=%s seed=%d бюджет=%d",
                cfg.env, ",".join(cfg.types), cfg.seed, cfg.budget_steps)

    if args.train_genome:
        from .individual import IndividualTrainer
        try:
            if os.path.exists(args.train_genome):
                with open(args.train_genome, encoding="utf-8") as fh:
                    genome = json.load(fh)
            else:
                genome = json.loads(args.train_genome)
        except (OSError, json.JSONDecodeError) as exc:
            print("ошибка --train-genome: %s" % exc, file=sys.stderr)
            raise SystemExit(2)
        if not isinstance(genome, dict) or not genome.get("type"):
            print("ошибка --train-genome: ожидается геном вида "
                  "{\"type\": ..., \"params\": {...}}", file=sys.stderr)
            raise SystemExit(2)
        out = args.train_out or os.path.join(cfg.checkpoint_dir, "individual.json")
        trainer = IndividualTrainer(genome, cfg, env_name=args.env, out=out,
                                    chunk_steps=args.train_chunk)
        result = trainer.train(steps=args.train_steps or None, resume=not args.fresh)
        print("особь: %s" % genome.get("type"))
        print("шагов обучения: %d" % result["trained_steps"])
        mean, std = result.get("mean"), result.get("std")
        print("оценка: mean=%s std=%s" % (
            "%.1f" % mean if mean is not None else "нет",
            "%.1f" % std if std is not None else "нет"))
        print("модель:", result["model_path"])
        print("чекпоинт:", result["checkpoint"])
        return

    if args.seeds:
        if args.resume:
            print("ошибка: --seeds несовместим с --resume", file=sys.stderr)
            raise SystemExit(2)
        if args.pbt:
            print("ошибка: --seeds несовместим с --pbt", file=sys.stderr)
            raise SystemExit(2)
        from .seeds import format_seed_summary, parse_seeds, run_seeds
        try:
            seeds = parse_seeds(args.seeds)
        except ValueError as exc:
            print("ошибка --seeds: %s" % exc, file=sys.stderr)
            raise SystemExit(2)
        if not seeds:
            print("ошибка --seeds: не задано ни одного сида", file=sys.stderr)
            raise SystemExit(2)
        mode = "hyperband" if args.hyperband else ("asha" if args.asha else "evolution")
        summary = run_seeds(cfg, seeds, mode=mode)
        print(format_seed_summary(summary))
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        if args.report:
            write_multiseed_report(args.report, summary, args, mode)
        if args.export:
            export_multiseed(summary, args.export)
            print("экспорт:", args.export)
        print("")
        print("чекпоинт:", args.out)
        return

    if args.resume:
        search = Evolution.load(args.resume)
        search.cfg = cfg
        result = search.run(resume=True)
        print("продолжение:", args.resume)
    elif args.pbt:
        from .pbt import run_pbt
        result = run_pbt(cfg, rounds=args.rounds, steps_per_round=args.steps_per_round,
                         population=args.population, seed=args.seed)
        print_log(result["log"])
        print("")
        print("Лучший геном:", json.dumps(result["best"], ensure_ascii=False))
        print("Оценка: %.1f" % result["best_score"])
        print(format_performance(performance_summary(result, cfg.total_budget_steps)))
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        if args.report:
            write_report(args.report, result, args, "pbt")
        if args.export:
            export_result(result, args.export, "pbt")
            print("экспорт:", args.export)
        print("")
        print("чекпоинт:", args.out)
        return
    elif args.hyperband:
        from .hyperband import Hyperband
        search = Hyperband(cfg, eta=args.hb_eta or None,
                           max_configs=args.hb_max_configs or None)
        result = search.run()
    elif args.asha:
        search = ASHA(cfg)
        result = search.run()
    else:
        search = Evolution(cfg)
        result = search.run()

    print_log(result["log"])
    print("")
    print("Лучший геном:", json.dumps(result["best"], ensure_ascii=False))
    print("Оценка: %.1f" % result["best_score"])
    print(format_performance(performance_summary(result, cfg.total_budget_steps)))

    if not args.no_baseline and result["best"]:
        if args.env == "forage":
            base = {"type": "small", "params": {}}
        else:
            base = {"type": "universal", "params": {}}
        baseline = score_worker((base, cfg))
        diff = result["best_score"] - baseline["mean"]
        print("")
        print("При равном бюджете (%d шагов):" % cfg.budget_steps)
        print("эволюция | базовая модель | разница")
        print("%8.1f | %14.1f | %+.1f" % (result["best_score"], baseline["mean"], diff))

    search.save(args.out)
    run_mode = "hyperband" if args.hyperband else ("asha" if args.asha else "evolution")
    if args.report:
        write_report(args.report, result, args, run_mode)
    if args.export:
        export_result(result, args.export, run_mode)
        print("экспорт:", args.export)
    print("")
    print("чекпоинт:", args.out)
    logger.info("готово: режим=%s чекпоинт=%s лучшая оценка=%s",
                run_mode, args.out, result.get("best_score"))


if __name__ == "__main__":
    main()
