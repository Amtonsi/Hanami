# Компоненты Hanami 1.0.0

Автор проекта Hanami — [Amtonsi](https://github.com/Amtonsi).

Для запуска из исходников используются библиотеки из [requirements.txt](requirements.txt). Архив Windows содержит интерпретатор, библиотеки и их зависимости. В каталогах `licenses` и `_internal` сохранены уведомления разработчиков компонентов.

| Компонент | Назначение | Исходные тексты |
| --- | --- | --- |
| Python 3.13.18 и Tkinter | Выполнение программы и интерфейс | [CPython](https://github.com/python/cpython/tree/v3.13.18) |
| NumPy 2.6.0 | Массивы координат, расчёт траекторий | [NumPy](https://github.com/numpy/numpy) |
| Pillow 13.0.0 | Текст, работа с кадрами и PNG | [Pillow](https://github.com/python-pillow/Pillow) |
| ModernGL 5.13.0 и glcontext 3.3.0 | Работа с OpenGL | [ModernGL](https://github.com/moderngl/moderngl), [glcontext](https://github.com/moderngl/glcontext) |
| PyAV 19.1.0 | Чтение локального аудио и экспорт MP4 | [PyAV](https://github.com/PyAV-Org/PyAV), [сборки зависимостей](https://github.com/PyAV-Org/pyav-ffmpeg) |
| FFmpeg и x264 | Работа с контейнерами и кодирование H.264 | [FFmpeg](https://ffmpeg.org/download.html), [x264](https://code.videolan.org/videolan/x264) |
| PyInstaller 6.22.3 | Подготовка версии для Windows | [PyInstaller](https://github.com/pyinstaller/pyinstaller) |

Шрифты Consolas и MS Gothic читаются из каталога шрифтов Windows. Файлы шрифтов в проект не включены. При отсутствии MS Gothic программа использует символы из Consolas.

Визуальный ориентир — [Sxnjiq/formflux](https://github.com/Sxnjiq/formflux). Для запуска Hanami этот репозиторий не требуется. Музыка и исходный ролик с розой не распространяются.
