#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo "Сначала выполните bash setup_mac.sh"
    exit 1
fi
export PATH="$PWD/.venv/bin:$PATH"
exec .venv/bin/python gui.py
