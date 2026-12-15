# Cascade Hunters · ML for Microscopy 2026

Задача 2.3. Восстанавливаем параметры скрученного двухслойного графена по картам спектров и сравниваем расчёты с экспериментами.

## Установка

Понадобятся Git, доступ к приватному репозиторию и [uv](https://docs.astral.sh/uv/). Проверено с uv 0.13.15 и Python 3.12.16 на macOS с Apple Silicon. Версия Python указана в `.python-version`, зависимости зафиксированы в `uv.lock`.

```sh
git clone --recurse-submodules https://github.com/aeskod/microscopy-hack.git
cd microscopy-hack
uv sync --locked --extra notebooks
uv run --locked --extra notebooks python scripts/download_data.py
uv run --locked --extra notebooks python scripts/check_setup.py
```

Если проект уже склонирован, перед установкой выполните `git submodule update --init --recursive`. Для работы без JupyterLab можно убрать `--extra notebooks` из всех команд. При обрыве загрузки повторите команду скачивания. Если Xet недоступен, задайте `HF_HUB_DISABLE_XET=1`.

Проверка читает локальные данные без сети. Ожидаются 86 расчётных карт IPT, 60 примеров с ответами, 240 тестовых примеров и 11 панелей из пяти экспериментальных наборов. Скрипт также проверяет импорт Numba и запуск справки симулятора.

## Работа с данными

В новом терминале из корня проекта выполните следующие команды для macOS или Linux.

```sh
source .venv/bin/activate
export CASCADE_HUNTERS_DATA="$PWD/data/cascade-hunters"
python scripts/check_setup.py
jupyter lab
```

В PowerShell используйте `.venv\Scripts\Activate.ps1` и `$env:CASCADE_HUNTERS_DATA = "$PWD\data\cascade-hunters"`. Переменная направляет библиотеку на локальный снимок. Без неё библиотека может скачать последнюю версию данных.

Примеры организаторов находятся в `external/cascade-hunters/notebooks/`. Для собственных экспериментов копируйте нужный блокнот в папку `notebooks/` в корне проекта. Установочные ячейки для Colab пропускайте. Для симулятора используйте локальный подмодуль вместо команды клонирования в блокноте `03_run_the_solver`.

## Проверочный расчёт на CPU

В активированном окружении запустите расчёт на небольшой сетке. При первом запуске Numba скомпилирует вычислительное ядро.

```sh
python external/tbg-ipt/src/dmft_ipt.py 0 --sample_len 2 --dw 1.0 --maxit 200 --out outputs/setup-check.npz
```

Проверьте, что последняя строка заканчивается на `converged` без `NOT`. Эти настройки предназначены для проверки установки.

## Симуляция на NVIDIA GPU

На Linux или в WSL2 установите окружение командой `uv sync --locked --extra gpu`. Запуск одной точки, серии, пакета заданий на нескольких GPU и проверка точности описаны в [инструкции для GPU](docs/gpu.md). Там же приведены замеры на RTX 4080 Laptop.

## Источники и файлы

| Путь | Содержимое |
| --- | --- |
| `external/cascade-hunters/` | [Официальная библиотека, оценка и примеры](https://github.com/omniscale-ai/cascade-hunters) |
| `external/tbg-ipt/` | [Физический симулятор](https://github.com/omniscale-ai/tbg-ipt) |
| `data/cascade-hunters/` | [Снимок Hugging Face](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/ef23a5e19f3c90fa8114f0d4e3abea8d5b35e693), около 292 МБ |
| `src/`, `tests/` | Код команды и тесты |
| `notebooks/` | Собственные исследовательские блокноты |
| `scripts/` | Загрузка и проверка окружения и данных |
| `outputs/` | Локальные результаты расчётов |

Git хранит версии обоих подмодулей. Данные, окружение и результаты расчётов исключены из Git. Условия использования и ссылки для цитирования приведены в `data/cascade-hunters/README.md` и в описаниях отдельных наборов.
