# История изменений Chimera

Все версии идут шагом +0.1 от 0.4.0 до 2.0.0. Каждый релиз обратно совместим с предыдущим
CLI/API и сопровождается тестами.

## v0.4.0

- Единая версия пакета: `chimera.__version__`, `chimera_types.__version__` и `pyproject.toml`
  совпадают; добавлен флаг `python -m chimera.cli --version`.
- Диагностика окружения: `python -m chimera.cli --doctor` и `chimera.diagnostics`
  (`collect_diagnostics`, `format_diagnostics`) показывают версии Python, numpy, torch,
  gymnasium и доступность CUDA.
