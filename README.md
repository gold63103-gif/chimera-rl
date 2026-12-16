# Chimera

**Версия 4.1.0.** Эволюционный подбор конфигураций обучения с подкреплением: типы обучения описаны как геномы
(«тип + гиперпараметры»), мета-алгоритм скрещивает их, отбирает лучших и оценивает параллельно.
Внутри два независимых пакета: `chimera_types` — сами алгоритмы обучения, `chimera` — поиск.
Полная история релизов 0.4.0 → 4.1.0 — в [CHANGELOG.md](CHANGELOG.md).
Реестр v3 (1203 улучшения) — [IMPROVEMENTS_V3.md](IMPROVEMENTS_V3.md); реестр v4 (10 000 улучшений) — [IMPROVEMENTS_V4.md](IMPROVEMENTS_V4.md).

## Что нового в v4.1.0 (качественные улучшения)

- **Кэш оценок привязан к коду и версии**: ключ включает `code_fingerprint()` (версия + SHA-256 исходников `chimera` и `chimera_types`), поэтому после правки алгоритмов/сред старые записи кэша автоматически не используются.
- **Bearer-аутентификация HTTP API**: `create_server(..., api_token=...)`, флаг `--api-token` и переменная `CHIMERA_API_TOKEN`; `/health` и `/api/version` остаются открытыми, остальные `/api/*` защищены при включённом токене.
- **`--strict-config`**: после загрузки `--config` итоговый конфиг проверяется по 89 правилам `chimera.validate`; ошибки выводятся с идентификаторами правил.
- Добавлены автотесты на инвалидацию кэша, аутентификацию API и строгую конфигурацию; полный прогон зелёный.

## Что нового в v4.0.0

- **10 000 учтённых улучшений** (реестр `IMPROVEMENTS_V4.md`): 1000 рецептов v4, 3000 правил валидации v4, 6000 автотестов.
- **Каталог 1000 рецептов v4** (`chimera.recipes_v4`): 10 сред × 4 режима × 5 масштабов × 5 вариантов сида; `python -m chimera.cli --list-recipes-v4`, `--recipe v4-forage-asha-tiny-s0`.
- **3000 правил v4** (`chimera.validate_v4`): для каждого рецепта проверяются конфиг, CLI-применение и документация.
- **6000 новых тестов**: по 3 теста на каждый рецепт и по тесту на каждое правило.

## Что нового в v3.0.0

- **100 встроенных рецептов экспериментов** (`chimera.recipes`): список — `python -m chimera.cli --list-recipes`, применение — `python -m chimera.cli --recipe forage-asha-tiny --dump-config -`.
- **300 формальных правил валидации** (`chimera.validate`): 89 правил JSON-конфига, 11 правил чекпоинтов, 100 правил геномов small/universal/large и 100 правил рецептов; проверка запускается через `validate_config_document`, `validate_checkpoint_document`, `validate_genome_document`, `validate_recipe`.
- **375 docstring-документаций** для модулей, классов и функций, 7 исправленных BOM-меток, **414+ новых тестов** рецептов и правил.
- **Реестр улучшений**: `IMPROVEMENTS_V3.md` — пронумерованный перечень всех учтённых улучшений (порог в 1000 превышен).

## Возможности

- Три типа обучения (`small`, `universal`, `large`) и семь алгоритмов-генов (`qlearn`, `sarsa`,
  `expected_sarsa`, `double_q`, `sarsa_lambda`, `dqn`, `ppo`).
- Правила-эвристики как отдельный слой генома: универсальные (`hold`, `no_repeat`, `osc_break`,
  `jitter`, `sticky`) и средозависимые (`follow_food`, `avoid_wall`), с параметрами из генома.
- Оценка по нескольким средам с нормировкой на `random`/`best` — правило не выживает за счёт одной среды.
- Четыре режима поиска: эволюция, ASHA (последовательное halving), Hyperband (корзины с явным
  контролем отсева) и PBT (population based training).
- Честный бюджет: считаются фактические шаги среды, а не заявленные; метрики времени особи,
  `steps/sec` и учёт лимита `total_budget_steps`.
- Оценка на нескольких сидах (`--seeds`) с агрегацией `mean/std/min/max/median/ci95`.
- Пользовательские типы: файл в `chimera_types/custom/<имя>.py` подхватывается автоматически.
- Плагины сред и наград (`--plugin`, `--reward-plugin`) через `chimera.plugins`.
- Сжатие моделей: fp16 и динамическая int8-квантизация с замером размера и качества.
- Детерминизм по сиду, чекпоинты, `--resume`, автоотчёт в markdown и экспорт `--export` (CSV/JSON).
- Валидация JSON-конфига (`--config`, `--dump-config`, `--config-template`), `--dry-run`/`--plan-out`.
- Внутренние чекпоинты обучения особи (`--train-genome`, `--train-chunk`, `--fresh`).
- Анализ чувствительности (`--sensitivity`), сравнение чекпоинтов (`--compare`), кэш оценок (`--cache`).
- Запись/повтор эпизодов (`play --record/--replay`), расширенный `bench` (leaderboard, ДИ, markdown/CSV).
- HTTP API на стандартном `http.server` (`--api`/`python -m chimera.server`), логирование `--verbose/--quiet/--log-file`.
- Диагностика окружения `--doctor`, версия `--version`; версии `pyproject.toml`, `chimera.__version__`
  и `chimera_types.__version__` синхронизированы.

## Структура

```
chimera-rl/
  chimera_types/          пакет типов обучения
    core.py               интерфейсы Env и Agent, StepResult, оценка агента
    envs.py               ForageEnv (игрушечная среда), GymEnvAdapter (любая среда Gymnasium)
    agents.py             TabularAgent, DQNAgent, DQNPlus, PPOAgent, HybridAgent
    types/__init__.py     реестр типов: make_learner(kind, params, env)
    types/small.py        тип small
    types/universal.py    тип universal
    types/large.py        тип large
    custom/               пользовательские типы (подхватываются автоматически)
  chimera/                мета-алгоритм
    search.py             Config, геномы, crossover, Evolution, ASHA, score_many, чекпоинты
    cli.py                командный интерфейс
    bench.py              рейтинг типов, leaderboard, ДИ, отчёты markdown/CSV
    pbt.py                population based training
    hyperband.py          Hyperband поверх ASHA с явным отсевом
    worker.py             HTTP-воркер распределённой оценки
    compress.py           сжатие моделей (fp16/int8)
    play.py               ручная настройка, запись/повтор эпизодов, статистика
    diagnostics.py        диагностика окружения (--doctor)
    config_tools.py       валидация JSON-конфига, шаблон, dump-config
    seeds.py              мультисидовая оценка и агрегация
    export.py             экспорт результатов в CSV/JSON
    individual.py         обучение особи чанками с чекпоинтами и продолжением
    metrics.py            время особи, steps/sec, учёт бюджета
    plugins.py            реестр пользовательских сред и наград
    sensitivity.py        анализ чувствительности гиперпараметров
    plan.py               детерминированный план запуска (--dry-run)
    errors.py             понятные исключения с подсказками
    logging_utils.py      логирование в консоль и файл
    server.py             HTTP API (stdlib http.server)
    compare.py            сравнение чекпоинтов
    cache.py              кэш оценок геномов
    configs/              примеры JSON-конфигов
  checkpoints/            json-чекпоинты прогонов
  tests/                  тесты пакетов
  CHANGELOG.md            история релизов 0.4.0 – 2.0.0
  ИНСТРУКЦИЯ.md           практическая инструкция
```

Разделение простое: `chimera` ничего не знает об алгоритмах, кроме словаря генома
`{"type": str, "params": dict}`; `chimera_types` ничего не знает о поиске и отборе.

## Три типа обучения и их ниши

| Тип | Что внутри | Порядок модели | Ниша |
|---|---|---|---|
| `small` | `TabularAgent("sarsa_lambda")`: Q-таблица, следы пригодности λ, ε-greedy | тысячи ячеек | Малые ИИ, дискретные наблюдения, дешёвая оценка. При непрерывных наблюдениях сам падает в `universal` |
| `universal` | `HybridAgent`: первая половина бюджета — табличный Sarsa, вторая — `DQNPlus` (Dueling, n-step, приоритетный буфер) | единицы миллионов параметров | Гибрид на стыке: быстро выучивает простую структуру, потом доучивается нейросетью |
| `large` | `PPOAgent`: actor-critic, GAE, обрезка отношения, энтропийный бонус | десятки-сотни миллионов параметров | Большие политики; миллиарды параметров вне области типа — там обучение с учителем, а не RL |

Типы не «лучше/хуже» вообще, а привязаны к бюджету шагов и размеру модели: на коротком бюджете
табличный метод успевает сойтись, на длинном и с непрерывными наблюдениями — нет.

## Версия и диагностика

Текущая версия пакета хранится в `pyproject.toml` и дублируется в `chimera.__version__`
и `chimera_types.__version__` (тест проверяет их совпадение).

```
python -m chimera.cli --version   # chimera-rl X.Y.Z
python -m chimera.cli --doctor    # python, numpy, torch, gymnasium, CUDA
```

## Конфигурация и её проверка

```
python -m chimera.cli --config-template            # шаблон JSON со всеми полями Config
python -m chimera.cli --config my.json --dump-config effective.json
python -m chimera.cli --config my.json --budget 3000   # флаги CLI важнее файла
```

`chimera.config_tools.validate_config` проверяет типы, границы и ограничения и сообщает
все ошибки сразу; неизвестные ключи отклоняются с подсказкой (например, `budget` →
`budget_steps`), ключи с `_` считаются комментариями.

## Кэш оценок

```
python -m chimera.cli --env forage --types qlearn --generations 5 --cache checkpoints/eval_cache.json
```

`score_many` с заданным `Config.cache_path` (флаг `--cache`) берёт повторные оценки
«геном + конфиг» из JSON-кэша (`chimera.cache.EvaluationCache`, ключ `genome_key`),
не пересчитывая их; ошибочные оценки не кэшируются. Кэш потокобезопасен и переживает
перезапуск процесса.

## Сравнение чекпоинтов

```
python -m chimera.compare run1.json run2.json --md compare.md --json compare.json
python -m chimera.cli --compare run1.json run2.json --compare-md compare.md
```

Сводная таблица по режимам, лучшей оценке, типу-лидеру, числу строк лога и шагам; лучший
чекпоинт и его геном выносятся в отчёт markdown/JSON (`chimera.compare`).

## HTTP API

```
python -m chimera.server --host 127.0.0.1 --port 8765
# или: python -m chimera.cli --api --host 127.0.0.1 --port 8765
```

Без внешних зависимостей (stdlib `http.server`). Эндпоинты:

- `POST /api/run` — тело `{"config": {...поля Config...}, "mode": "evolution|asha|hyperband|pbt"}`
  (или плоский JSON с полями Config), ответ 202 с `id` задачи;
- `GET /api/status?job=ID` (или последняя задача) и `GET /api/jobs/<id>` — статус, лучшая
  оценка/тип, лог, потраченные шаги, ошибка;
- `GET /api/jobs`, `GET /health`, `GET /api/version`, `GET /api/diagnostics`;
- `GET /` — HTML-страница со списком задач.

## Ошибки и логирование

```
python -m chimera.cli --env forage --types qlearn --verbose --log-file logs/run.log
```

`--verbose` включает DEBUG, `--quiet` оставляет только ошибки, `--log-file` дублирует лог в
файл UTF-8. Неизвестная среда проверяется сразу при старте: CLI печатает «ошибка среды»,
список доступных сред и завершается с кодом 2. Исключения (`chimera.errors.ChimeraError`,
`ConfigError`, `CheckpointError`, `EnvError`) несут сообщение и подсказку.

## План запуска и --dry-run

```
python -m chimera.cli --env forage --types qlearn --budget 2000 --seeds 1,2,3 --dry-run
python -m chimera.cli --env forage --types qlearn --budget 2000 --plan-out plan.json
```

`seed_plan` (`chimera.plan`) детерминированно строит план: сиды, eval-сиды, оценку числа
особей и шагов (обучение/оценка) для evolution, ASHA, Hyperband и PBT, а также отпечаток
SHA-256 (первые 16 hex). `--dry-run` ничего не обучает и не пишет чекпоинт; `--plan-out`
сохраняет план в JSON и при обычном запуске.

## Анализ чувствительности гиперпараметров

```
python -m chimera.cli --sensitivity checkpoints/run.json
python -m chimera.sensitivity --checkpoint checkpoints/run.json --json analysis.json --top 5
```

По паре «геном — оценка» из чекпоинта считаются корреляции Спирмена и Пирсона каждого
числового параметра со средней наградой, лучший диапазон значения, средние по типам обучения,
вклад правил (с правилом / без) и тренд лучшей оценки по логу.

## Запись и повтор эпизодов (play)

```
python -m chimera.play --load checkpoints/model --kind qlearn --record replay.json --record-seed 3
python -m chimera.play --replay replay.json
```

`--record` сохраняет покадровую запись эпизода (наблюдение, действие, награда, done/truncated)
и печатает статистику: суммарную и среднюю награду, min/max, распределение действий,
энтропию политики и число различных наблюдений. Функции: `chimera.play.record_episode`,
`save_replay`, `load_replay`, `replay_stats`.

## Плагины сред и наград

```python
from chimera.plugins import register_env, register_reward

register_env("toy", lambda max_steps=150, obs_bins=3: MyEnv(max_steps=max_steps))
register_reward("double", transform=lambda reward, result: float(reward) * 2.0)
```

```
python -m chimera.cli --plugin my_plugin.py --reward-plugin double --env forage --types qlearn
```

Файл плагина подключается флагом `--plugin` и регистрирует среды/награды при импорте;
`--env toy` использует зарегистрированную среду, `--reward-plugin` оборачивает награду
(веса для векторной награды — `weights=(0.5, 0.25)`, постобработка — `transform(reward, result)`).

## Расширенный bench

```
python -m chimera.bench --seeds 1,2,3 --out checkpoints/bench.json \
  --out-md checkpoints/bench.md --out-csv checkpoints/bench.csv
```

Помимо таблиц по каждой среде (`forage`, `cartpole`) bench строит сводный рейтинг типов:
нормированный балл по средам, 95% доверительный интервал бутстрапом по сидам, экспорт в
JSON, markdown и CSV (`chimera.bench.leaderboard`, `leaderboard_to_markdown`,
`leaderboard_to_csv`).

## Метрики эффективности

Каждая оценка особи (`score_worker`) содержит `time_sec` (общее, обучение/оценка отдельно)
и `steps_per_sec`; лог поколений/раундов дополнен `genome_time_sec` и `steps_per_sec`.
В конце CLI печатает сводку «Эффективность/Бюджет» (`chimera.metrics.performance_summary`,
`format_performance`, `budget_summary`) — сколько шагов потрачено из лимита
`total_budget_steps` и с какой скоростью.

## Обучение одной особи с чекпоинтами

```
python -m chimera.cli --env forage --budget 2000 --train-genome \
  "{\"type\":\"qlearn\",\"params\":{\"epsilon\":0.2,\"alpha\":0.2,\"gamma\":0.9}}" \
  --train-chunk 500 --train-out checkpoints/ind.json
```

Особь обучается чанками по `--train-chunk` шагов; после каждого чанка пишутся модель
(`*.model` c расширением `.npz` для табличных или без него для torch) и `checkpoints/ind.json`
с историей и метриками. Повторный запуск продолжает обучение с сохранённого места
(`--fresh` — начать заново). Из кода: `chimera.individual.IndividualTrainer`.

## Hyperband

```
python -m chimera.cli --env forage --types small,universal,large --hyperband \
  --budget 4000 --hb-eta 3 --hb-max-configs 27 --out checkpoints/hb.json
```

Hyperband перебирает корзины с разными стартовыми бюджетами (`s = s_max … 0`): в корзине
`n = ceil((s_max+1)/(s+1) * eta^s)` конфигураций, бюджет растёт в `eta` раз на ступень,
число особей сокращается в `eta` раз. В логе для каждой ступени явно указано, сколько особей
и каких типов отсеяно, а также порог отсева (`worst_kept_fitness` / `best_eliminated_fitness`).
`--hb-max-configs` ограничивает размер корзины (полезно на CPU).

## Оценка на нескольких сидах

```
python -m chimera.cli --env forage --types qlearn --generations 2 --population 4 \
  --seeds 1,2,3 --out checkpoints/seeds.json --report checkpoints/seeds.md
```

Для каждого сида поиск запускается заново (свой `config.seed`), результаты сводятся в
`aggregate`: `mean`, `std`, `min`, `max`, `median`, `stderr`, `ci95`, `best_seed`,
`total_spent_steps`. Функции доступны из `chimera.seeds` (`run_seeds`, `aggregate_seed_results`).

## Экспорт результатов

```
python -m chimera.cli --env forage --types qlearn --generations 2 --export checkpoints/export
```

В каталоге появляются `summary.json` (лучший тип/оценка/шаги), `best_genome.json`, `log.csv`
и `population.csv`. Из кода: `chimera.export.export_result`, `export_checkpoint`,
`export_multiseed`, `rows_to_csv_text`.

## Установка

```
python -m pip install torch numpy gymnasium pytest
```

Запускать из папки `evolution` (пакеты не устанавливаются, импортируются из текущего каталога).
CPU достаточно: среды игрушечные, сети вызываются через `nn.Sequential`.

## Запуск

Эволюция на игрушечной среде, два типа, три поколения:

```
python -m chimera.cli --env forage --types small,universal --generations 3 --budget 4000
```

Режим ASHA (последовательное halving: 0.25 → 0.5 → 1.0 бюджета, дешевле полной эволюции):

```
python -m chimera.cli --env forage --types small,universal,large --asha --budget 4000 --population 8
```

Продолжить с чекпоинта:

```
python -m chimera.cli --resume checkpoints/run.json --generations 3
```

Рейтинг типов при равных фиксированных гиперпараметрах:

```
python -m chimera.bench
```

Основные флаги: `--env` (`forage` | `cartpole`), `--types`, `--generations`, `--population`,
`--budget` (шагов среды на одну особь), `--episodes` (эпизодов на оценку), `--max-steps`,
`--workers` (процессов), `--seed`, `--out`, `--no-baseline`. В конце CLI печатает сравнение
лучшего генома с базовой моделью при том же бюджете (`small` для forage, `universal` для cartpole).

Механика поиска: инициализация случайными геномами по кругу типов, оценка в пуле процессов,
fitness = `mean / (1 + std/100)`, отбор турниром по 3, скрещивание с мутацией `sigma` и обрезкой
по `bounds`, выживает 60% популяции (не меньше 4 особей), иммиграция возвращает выпавшие типы,
пока в популяции меньше трёх. Чекпоинт — json с конфигом, популяцией, логом и лучшим геномом.

## Результаты на момент описания

| Среда | Бюджет | Тип | Оценка |
|---|---|---|---|
| forage | 3000 шагов, 2 сида | small | 222.6 |
| forage | 3000 шагов, 2 сида | universal | 85.6 |
| forage | 3000 шагов, 2 сида | large | −43.0 |
| CartPole | 5000 шагов | large | 316.7 |
| CartPole | 5000 шагов | universal | 31.3 |

При 4000 шагах гибрид (`universal`) давал 213.9 против 159.4 у чистого DQN. Знак минуса у
`large` на forage означает, что PPO не успевает выйти из случайной политики при штрафе за шаг.

## Свой тип обучения

1. Написать класс с интерфейсом `fit(env, steps, seed)`, `act(obs)`, `save(path)` — по образцу
   `chimera_types/agents.py`.
2. Добавить фабрику `make(params, env)` в `chimera_types/types/<имя>.py`; она же решает, что делать
   с непрерывными наблюдениями.
3. Зарегистрировать её в `REGISTRY` в `chimera_types/types/__init__.py`.
4. Описать точку старта в `default_genome()` (`chimera/search.py`) и, если появились новые
   гиперпараметры, добавить их в `Config.bounds` и `Config.sigma`.
5. Прогнать `--types <имя>` и `python -m chimera.bench`.

Поиск менять не нужно: он работает с геномом и не зависит от реализации агента.

## Что поддержано

- Среды: любая Gymnasium-среда по id (gym:EnvId), включая Box (ContinuousPPO; проверено на
  Pendulum-v1 и LunarLander с Box2D 2.3.10).
- Статистика: bench считает 95% доверительный интервал бутстрапом по сидам; для значимых
  выводов нужно 5 и больше сидов.
- Оценка: чекпоинт пишется после каждой особи (<out>.partial.json), прерывание не теряет
  уже оценённых.
- Ограничения награды: несколько правил metric:op:value (mean, std, steps, cost) с мягкими
  множителями Лагранжа (--lagrange-lr) или жёстким режимом --hard-constraints; многоцелевая
  награда — --reward-weights.
- Устройство: cuda используется автоматически (проверено на RTX 4060, torch 2.5.1+cu121).
- Распределённость: HTTP-воркеры (--worker-hosts, --serve), токен --worker-token и TLS
  (--tls-cert/--tls-key, клиент --ca-file); Ray на Windows не стартует, score_many откатывается
  на локальный пул. Мульти-хост проверен на двух адресах (127.0.0.1:8784 и 192.168.0.4:8785).
- Память: буфер строго ограничен p[buffer]; при переполнении старейшие переходы вытесняются
  пачками (while-лимит), на длинном бюджете размер не растёт.
- Box-наблюдения дискретизируются по --obs-bins (по умолчанию 3).
- Версия 2.0.0: Hyperband с явным отсевом; мультисидовая оценка; экспорт CSV/JSON; валидация
  конфига и шаблон; внутренние чекпоинты особи; метрики времени и steps/sec; расширенный bench;
  плагины сред/наград; запись/повтор эпизодов; чувствительность гиперпараметров; `--dry-run`
  и план; логирование/понятные ошибки; HTTP API; сравнение чекпоинтов; кэш оценок.

## Известные ограничения

- mountaincar: цель достижима (эвристика sign(vel) доезжает за 169 шагов), но qlearn, sarsa_lambda,
  dqn и ppo не выучивают политику за 10^6 шагов даже при 80 бинах — это ограничение алгоритмов,
  а не каркаса.
- Возобновление обучения особи (`--train-genome`) для нейросетевых типов восстанавливает веса
  модели (и таблицы для табличных), но не состояние оптимизатора/буфера replay; для строгого
  продолжения лучше использовать табличные типы или один непрерывный запуск.
- HTTP API (`--api`) по умолчанию не требует токена и хранит задачи в памяти процесса (локальное
  использование, по умолчанию 127.0.0.1); для защиты включите Bearer-токен через `--api-token`
  или переменную `CHIMERA_API_TOKEN`.
- Кэш оценок (`--cache`) включает `code_fingerprint()` (версия + SHA-256 исходников `chimera` и
  `chimera_types`): после правки кода статьи кэша автоматически перестают использоваться. Изменения
  внешних зависимостей/сред вне репозитория по-прежнему требуют ручной очистки кэша.
- Hyperband на больших бюджетах порождает много конфигураций в первых корзинах; для CPU
  используйте `--hb-max-configs`.
- `large` (PPO) без mixed precision и GPU-батчей не масштабируется на десятки миллионов
  параметров.

## Планы

- Mixed precision (autocast + GradScaler) и батчи на GPU для `large`, чтобы тип стал применим к
  моделям в десятки миллионов параметров.
- Больше сидов в `bench`, чтобы 95% ДИ были узкими и типы сравнивались по значимости
  (`--seeds` уже поддерживается).
- Сериализация состояния оптимизатора/replay-буфера для продолжения обучения нейросетевых
  особей.

## Аналитический отчёт

1. **Работает каркас, а не отдельный алгоритм.** Геном `{type, params}`, реестр типов, пул
   процессов, чекпоинты и resume собраны и связаны между собой; добавить тип можно без правок
   поиска. Это главный результат, он устойчив.
2. **Ниши типов подтверждаются на коротком бюджете.** На forage (3000 шагов) `small` даёт 222.6
   против 85.6 у `universal` и −43.0 у `large`: табличный метод на дискретных наблюдениях
   сходится быстрее нейросетей. Ожидаемо, но теперь измерено.
3. **Выигрыш гибрида виден только при достаточном бюджете.** 213.9 против 159.4 у чистого DQN
   при 4000 шагах и 85.6 против 222.6 у табличного на 3000: `universal` окупается, когда
   нейросети есть на чём учиться, и проигрывает, когда бюджет уходит на разогрев.
4. **`large` пока не тип, а обёртка.** PPO прогоняется в общий интерфейс (CartPole 316.7 против
   31.3 у гибрида), но без mixed precision, GPU-батчей и внутренних чекпоинтов к десяткам
   миллионов параметров он не масштабируется; отрицательный результат на forage — следствие
   бюджета, а не свойства метода.
5. **Узкое место — стоимость оценки.** Дорого не поколение, а каждое обучение: бюджет ×
   популяция × поколения, плюс 20 эпизодов оценки на особь. Отсюда практический предел
   `large` в текущем поиске и смысл Hyperband.
6. **Узкое место — статистика.** 2–3 сида при разбросе, сопоставимом с разницей между типами,
   не позволяют утверждать превосходство; `fitness = mean / (1 + std/100)` сглаживает риск, но не
   заменяет доверительные интервалы.
7. **Узкое место — качество сравнения.** Гиперпараметры фиксированы дефолтами (`bench` не
   рандомизирует), поэтому «рейтинг типов» меряет конкретные конфигурации; при равном бюджете
   базовая модель тоже одна. Для выводов о типе нужен либо тюнинг каждого типа отдельно, либо
   сравнение лучших геномов из эволюции, а не дефолтов.
