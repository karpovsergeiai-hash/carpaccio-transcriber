#!/bin/bash

# setup_mac.sh — Установка Python-окружения для macOS
# Запуск из терминала: chmod +x setup_mac.sh && ./setup_mac.sh

set -e

echo -e "\033[0;36m=== Установка окружения transcriber-local для macOS ===\033[0m"
echo ""

# 1. Проверка Python3
if ! command -v python3 &> /dev/null; then
    echo -e "\033[0;31mОШИБКА: python3 не найден.\033[0m"
    echo "Установите Python 3.10–3.12 с официального сайта: https://www.python.org/downloads/"
    exit 1
fi

pyVersion=$(python3 --version)
echo "Найден: $pyVersion"

# 2. Проверка FFmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo -e "\033[0;33mПредупреждение: ffmpeg не найден.\033[0m"
    echo "Для работы на macOS требуется установить системный ffmpeg."
    if command -v brew &> /dev/null; then
        echo "Обнаружен Homebrew. Устанавливаем ffmpeg..."
        brew install ffmpeg
    else
        echo "Рекомендуется установить Homebrew (https://brew.sh) и выполнить команду:"
        echo "    brew install ffmpeg"
        echo "Или скачайте ffmpeg вручную и добавьте в PATH."
    fi
else
    echo -e "\033[0;32mFFmpeg уже установлен в системе!\033[0m"
fi

# 3. Создание виртуального окружения
if [ -d ".venv" ]; then
    echo -e "\033[0;33mВиртуальное окружение уже существует. Обновляем его без удаления.\033[0m"
else
    echo -e "\033[0;32mСоздаём виртуальное окружение...\033[0m"
    python3 -m venv .venv
fi

# Активация
source .venv/bin/activate

# 4. Обновление pip
echo -e "\033[0;32mОбновляем pip...\033[0m"
python -m pip install --upgrade pip

# 5. Установка PyTorch (версия для macOS с поддержкой MPS)
echo -e "\033[0;32mУстанавливаем PyTorch...\033[0m"
pip install torch torchvision torchaudio

# 6. Установка зависимостей из requirements.txt
echo -e "\033[0;32mУстанавливаем зависимости из requirements.txt...\033[0m"

# Попытка установить все зависимости
if pip install -r requirements.txt; then
    echo -e "\033[0;32m=== Установка успешно завершена! ===\033[0m"
else
    echo -e "\033[0;33mПредупреждение: установка некоторых пакетов завершилась с ошибкой.\033[0m"
    echo "На Apple Silicon основной локальный движок — Whisper через MLX; NeMo пропускается."
fi

echo ""
echo "Для запуска графического интерфейса используйте:"
echo "    ./start_gui_mac.sh"
echo ""
