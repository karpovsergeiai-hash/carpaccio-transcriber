#!/bin/bash

# start_gui_mac.sh — Запуск графического интерфейса на macOS
# Запуск из терминала: chmod +x start_gui_mac.sh && ./start_gui_mac.sh

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
    echo "Окружение .venv не найдено. Сначала запустите ./setup_mac.sh"
    exit 1
fi

# Активация окружения и запуск
source .venv/bin/activate
python3 gui.py
