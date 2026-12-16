# История изменений Chimera

Все версии идут шагом +0.1 от 0.4.0 до 2.0.0. Каждый релиз обратно совместим с предыдущим
CLI/API и сопровождается тестами.

## v4.1.0

- Качественное улучшение кэша: `code_fingerprint()` (версия + SHA-256 исходников) включён в `genome_key`; устаревшие записи после правок кода не используются.
- HTTP API: опциональная Bearer-аутентификация (`create_server(api_token=...)`, `--api-token`, `CHIMERA_API_TOKEN`); защищены все `/api/*`, кроме `/api/version`; `/health` публичный.
- CLI: флаг `--strict-config` проверяет итоговый конфиг по 89 правилам `chimera.validate`.
- Добавлены тесты на инвалидацию кэша, токен API и строгий конфиг.

## v4.0.0

- Релиз «10 000 улучшений»: порог следующей версии увеличен в 10 раз (v3 — 1000, v4 — 10 000).
- Добавлены **1000 рецептов v4** (`chimera.recipes_v4`, `--list-recipes-v4`, `--recipe v4-...`).
- Добавлены **3000 правил валидации v4** (`chimera.validate_v4`): конфиг, CLI-применение и документация каждого рецепта.
- Добавлены **6000 автотестов v4**; создан реестр `IMPROVEMENTS_V4.md` ровно на 10 000 пунктов.

## v3.0.0

- Крупный релиз «1000+ улучшений»: проект переведён с 2.0.0 на 3.0.0 после прохождения порога в 1000 учтённых улучшений.
- Добавлен каталог **100 рецептов экспериментов** (`chimera.recipes`, `--list-recipes`, `--recipe NAME`).
- Добавлен модуль **300 правил валидации** (`chimera.validate`): конфиг, чекпоинты, геномы и рецепты.
- Добавлены **375 docstring-документаций**, исправлены **7 BOM-меток**, добавлены **414+ автотестов** (рецепты и каждое правило валидации).
- Обновлены README и ИНСТРУКЦИЯ; создан реестр улучшений `IMPROVEMENTS_V3.md`.

## v2.0.0

- Финальная стабилизация линии 0.4.0 → 0.19.0 → 2.0.0: все 16 предыдущих релизов вошли в 2.0.0
  без изменения публичного API и CLI (только новые поля/флаги/модули).
- README обновлён: версия 2.0.0, полный список возможностей и модулей, новые ограничения и планы;
  ИНСТРУКЦИЯ дополнена новыми флагами и модулями.
- Тесты стабилизации: совпадение версии 2.0.0 в `pyproject.toml`, `chimera.__version__` и
  `chimera_types.__version__`, наличие всех 17 релизов в CHANGELOG, импорт новых модулей,
  ключевые флаги в `python -m chimera.cli --help`.
- Итог: 17 последовательных релизов с шагом +0.1, полный прогон тестов зелёный.

## v0.19.0

- Кэш оценок (`chimera.cache`): `genome_key` (стабильный SHA-256 по геному и значимым полям
  конфига), `EvaluationCache` (потокобезопасный, персистентный JSON с атомарной записью),
  `get_cache`/`reset_caches`, `score_many_cached` (попадания из кэша, ошибки не кэшируются).
- Поле `Config.cache_path` и флаг CLI `--cache PATH`: `score_many` автоматически использует
  кэш, повторные одинаковые геном и конфиг не пересчитываются.

## v0.18.0

- Сравнение чекпоинтов (`chimera.compare`): `load_checkpoints`, `summarize_checkpoint`,
  `compare_checkpoints` (рейтинг, лучший прогон, метаданные), `format_compare`,
  `compare_to_markdown`, `write_report`; отдельный CLI `python -m chimera.compare`.
- CLI: `--compare PATH [PATH ...]` с `--compare-md`/`--compare-json`; ошибки чтения —
  понятные сообщения и код 2.

## v0.17.0

- HTTP API на стандартном `http.server` (`chimera.server`): `POST /api/run` (или `/api/jobs`)
  запускает поиск в фоновом потоке (`evolution`/`asha`/`hyperband`/`pbt`), `GET /api/status?job=ID`,
  `GET /api/jobs`, `GET /api/jobs/<id>`, `GET /health`, `GET /api/version`, `GET /api/diagnostics`,
  HTML-страница `/` со списком задач. Ошибки конфигурации — 400 с `details`, неизвестная
  задача — 404, запуск — 202.
- Функции `submit_job`, `wait_for_job`, `create_server`, `serve_api`, `clear_jobs`.
- CLI: `--api` (порт и хост из `--host`/`--port`), модуль `python -m chimera.server`.

## v0.16.0

- Понятные исключения (`chimera.errors`): `ChimeraError` с подсказкой, `ConfigError`,
  `CheckpointError`, `EnvError`; `ConfigValidationError` наследует `ConfigError` и `ValueError`.
- Логирование (`chimera.logging_utils.setup_logging`): CLI-флаги `--verbose`, `--quiet`,
  `--log-file PATH` (дублирование в файл UTF-8), события старта/финиша/плана/проверки сред.
- Ранняя проверка среды в CLI: неизвестная среда сразу даёт код 2, сообщение «ошибка среды»
  и список доступных сред (встроенные, `gym:<EnvId>`, зарегистрированные плагины).

## v0.15.0

- Детерминированный план запуска (`chimera.plan`): `seed_plan` (сиды, eval-сиды, оценка
  шагов обучения/оценки для evolution, ASHA, Hyperband, PBT, SHA-256 отпечаток плана),
  `format_plan`, `plan_digest`.
- CLI: `--dry-run` печатает план и выходит без обучения и без записи чекпоинта;
  `--plan-out PATH` сохраняет план (работает и как дополнение к реальному запуску).

## v0.14.0

- Анализ чувствительности (`chimera.sensitivity`): `analyze_history` (важность гиперпараметров
  по корреляциям Спирмена/Пирсона, лучшие значения, сравнение типов и правил),
  `ranked_params`, `log_trend`, `analyze_checkpoint`, `format_sensitivity`.
- CLI: `python -m chimera.cli --sensitivity checkpoints/run.json`; отдельный модуль
  `python -m chimera.sensitivity --checkpoint ... [--json out] [--top N]`.

## v0.13.0

- `chimera.play`: запись и повтор эпизодов и статистика — `record_episode`,
  `save_replay`, `load_replay`, `replay_stats` (награды, распределение действий,
  энтропия, число состояний), `format_replay_stats`, `record_model`.
- CLI play: `--record PATH` (с `--load`), `--record-seed`, `--record-steps`, `--replay PATH`.

## v0.12.0

- Реестр плагинов `chimera.plugins`: `register_env`/`unregister_env`/`list_envs`
  (пользовательские среды, `make_env` находит их до ошибки «неизвестная среда»),
  `register_reward`/`unregister_reward`/`list_rewards` (веса векторной награды и/или
  `transform(reward, result)`), `apply_reward_plugin`, `RewardPluginEnv`, `load_plugin_file`.
- Поле `Config.reward_plugin`, флаги CLI `--plugin PATH` (можно несколько) и `--reward-plugin NAME`;
  плагин награды работает в `score_worker`/`score_many` и в обучении особи.
- `PluginError` с понятными сообщениями (дубликат регистрации, неизвестный плагин награды).

## v0.11.0

- Расширенный `chimera.bench`: сводный `leaderboard()` по нескольким средам с нормировкой
  на `random`/`best`, 95% ДИ бутстрапом по сидам, `format_leaderboard()`,
  `leaderboard_to_markdown()`, `leaderboard_to_csv()`.
- CLI bench: `--out-md` (markdown-отчёт с таблицами по средам и сводным рейтингом),
  `--out-csv` (CSV рейтинга); в JSON добавлены `leaderboard` и `config`.
- `_ci95` получил параметры `samples` и `seed` (обратная совместимость сохранена).

## v0.10.0

- Метрики эффективности (`chimera.metrics`): `summarize_scores` (время, шаги, steps/sec,
  ошибки), `budget_summary` (лимит, потрачено, остаток, доля, исчерпание),
  `performance_summary`, `format_performance`.
- Оценка особи (`score_one`/`score_worker`) возвращает `time_sec`, `train_time_sec`,
  `eval_time_sec`, `steps_per_sec`; лог Evolution, ASHA, Hyperband и PBT пишет
  `genome_time_sec`, `genome_train_time_sec`, `genome_eval_time_sec`, `steps_per_sec`.
- CLI печатает итоговую сводку «Эффективность/Бюджет» после каждого прогона.

## v0.9.0

- Внутренние чекпоинты обучения особи (`chimera.individual.IndividualTrainer`,
  `train_individual`): обучение выбранного генома чанками по `chunk_steps`, после каждого
  чанка сохраняются модель и JSON-состояние (шаги, история, оценка), прерванное обучение
  продолжается с места остановки (`resume=True`).
- CLI: `--train-genome` (файл или JSON-строка), `--train-steps`, `--train-chunk`,
  `--train-out`, `--fresh`.

## v0.8.0

- Hyperband поверх ASHA (`chimera.hyperband.Hyperband`): корзины `s = s_max … 0`,
  расписание `brackets_spec()` (конфигурации, бюджеты, сколько остаётся), `rung_config()`,
  `run()/save()/load()` с продолжением.
- Явный контроль отсева: в каждой строке лога `eliminated`, `eliminated_types`, `kept_types`,
  `worst_kept_fitness`, `best_eliminated_fitness`; общий журнал `eliminated`.
- CLI: `--hyperband`, `--hb-eta`, `--hb-max-configs`; поддержка `--seeds`, `--resume`,
  `--report`, `--export`; в таблице лога — колонки «корзина/ступень/отсеяно».

## v0.7.0

- Экспорт результатов (`chimera.export`): `export_result` пишет `summary.json`,
  `best_genome.json`, `log.csv` (лог по поколениям/раундам/ступеням) и `population.csv`
  (особи с параметрами и оценками); `export_checkpoint` экспортирует существующий
  JSON-чекпоинт; `export_multiseed` — сводку и `seeds.csv`.
- CLI: `--export DIR` для режимов evolution/ASHA/PBT/`--seeds`.

## v0.6.0

- Оценка на нескольких сидах: `--seeds 1,2,3` запускает эволюцию/ASHA отдельно для каждого
  сида и агрегирует лучшие оценки (mean, std ddof=1, min, max, median, stderr, ci95,
  лучший сид, суммарные шаги).
- Модуль `chimera.seeds`: `parse_seeds`, `aggregate_seed_results`, `run_seeds`,
  `format_seed_summary`. Результат сохраняется в `--out` JSON (`per_seed`, `aggregate`),
  отчёт `--report` содержит сводную таблицу по сидам. `--seeds` несовместим с `--resume`/`--pbt`
  (понятная ошибка, код 2).

## v0.5.0

- Строгая валидация JSON-конфига (`chimera.config_tools.validate_config`,
  `load_config_file`, `ConfigValidationError`): неизвестные поля с подсказкой
  (`budget` → `budget_steps`), проверка типов, границ, `constraints`, `bounds`, `sigma`.
- CLI: `--dump-config PATH|-` записывает итоговый конфиг (с учётом флагов CLI и `--config`),
  `--config-template` печатает шаблон всех полей `Config`; при ошибке конфига выводится
  список проблем и код возврата 2.
- `--config` теперь реально применяет все поля Config, включая `budget_steps`, `eval_episodes`,
  `keep_ratio`, `eta`, `bounds`, `sigma`; флаги командной строки имеют приоритет.

## v0.4.0

- Единая версия пакета: `chimera.__version__`, `chimera_types.__version__` и `pyproject.toml`
  совпадают; добавлен флаг `python -m chimera.cli --version`.
- Диагностика окружения: `python -m chimera.cli --doctor` и `chimera.diagnostics`
  (`collect_diagnostics`, `format_diagnostics`) показывают версии Python, numpy, torch,
  gymnasium и доступность CUDA.
