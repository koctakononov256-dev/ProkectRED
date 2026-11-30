# WorkerEXP для Windows x64

## Редактирование и запуск

1. Установите Python 3.12 x64 с Windows Python Launcher (`py`).
2. Распакуйте архив исходников. Запустите `windows\setup_windows.cmd` для установки зависимостей. Для этого шага нужен интернет.
3. Запустите `windows\run_windows.cmd`. После правок перезапустите приложение.

Точка входа — `WorkerEXP_Qt.py`. Интерфейс и темы находятся в `ui_theme.py`, ручная проверка нарезки — в `cut_review.py`, протокол — в `report_generator.py`. Веса моделей и шрифты входят в архив. Сессии сохраняются в `%USERPROFILE%\.WorkerEXP-model-dev`.

## Пересборка переносимого выпуска

Понадобятся Python с pip, MinGW-w64 с целью x86_64 и официальный архив Python 3.12.10 для встраивания в Windows x64 (`python-3.12.10-embed-amd64.zip`). Из корня исходников выполните:

```text
python -m pip download --no-deps --platform win_amd64 --python-version 3.12 --implementation cp --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu -r windows/requirements-windows.txt -d windows-wheels
python windows/build_windows.py --runtime-zip python-3.12.10-embed-amd64.zip --wheelhouse windows-wheels --output dist
```

На Windows, если компилятор MinGW-w64 установлен под именем `gcc`, добавьте к команде сборки `--cc gcc`. Сценарий создаёт архивы приложения и исходников в указанной папке.

## Проверка полного цикла

После распаковки выпуска выполните в командной строке из папки WorkerEXP:

```bat
runtime\python.exe WorkerEXP_Qt.py --offline-smoke "C:\NDT\569-490.dcm" "C:\NDT\workerexp-check"
```

Проверка загружает DICOM, применяет коррекцию, запускает нарезку и детекцию, создаёт HTML-протокол и экспортирует результаты.
