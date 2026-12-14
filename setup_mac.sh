#!/bin/bash
# Called from the app's read-only Resources directory or a source checkout.
set -euo pipefail
cd "$(dirname "$0")"
source_dir="$PWD"
target="${1:-$source_dir}"
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]] || (( $(sw_vers -productVersion | cut -d. -f1) < 14 )); then
    echo "Нужны macOS 14 или новее и Mac с чипом Apple."
    exit 1
fi
umask 077
mkdir -p "$target"
if [[ "$source_dir" != "$target" ]]; then
    mkdir -p "$target/assets"
    cp gui.py api_transcribe.py transcribe_gigaam.py transcribe_whisper.py transcriber_runtime.py check_install.py "$target/"
    cp assets/icon.png "$target/assets/"
fi
cd "$target"
export UV_PYTHON_INSTALL_DIR="$PWD/runtime-mac/python"
export UV_NO_CONFIG=1 UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=180
export PATH="$PWD/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
mkdir -p runtime-mac models/gigaam

verified() {
    local url="$1" file="$2" expected="$3"
    if [[ -f "$file" && "$(shasum -a 256 "$file" | cut -d' ' -f1)" == "$expected" ]]; then
        return
    fi
    curl -fsSL --retry 3 --connect-timeout 30 "$url" -o "$file.part"
    if [[ "$(shasum -a 256 "$file.part" | cut -d' ' -f1)" != "$expected" ]]; then
        echo "Ошибка проверки SHA-256 для $file"
        exit 1
    fi
    mv "$file.part" "$file"
}

echo "[1/5] Устанавливаем Python 3.12"
verified https://files.pythonhosted.org/packages/d9/1c/6ddd0febcea06cf23e59d9bff90d07025ecfd600238807f41ed2bdafd159/uv-0.11.0-py3-none-macosx_11_0_arm64.whl runtime-mac/uv.zip 4b0ebbd7ae019ea9fc4bff6a07d0c1e1d6784d1842bbdcb941982d30e2391972
unzip -p runtime-mac/uv.zip '*/scripts/uv' > runtime-mac/uv
chmod 700 runtime-mac/uv
uv="$PWD/runtime-mac/uv"
"$uv" python install 3.12.13 --no-bin
if [[ ! -x .venv/bin/python ]]; then
    "$uv" venv --managed-python --python 3.12.13 .venv
fi
py="$PWD/.venv/bin/python"
echo "[2/5] Скачиваем библиотеки распознавания"
"$uv" pip install --python "$py" -r "$source_dir/requirements-mac.txt" -c "$source_dir/constraints-mac.txt"
"$uv" pip check --python "$py"
echo "[3/5] Подключаем FFmpeg и FFprobe"
ln -sf "$("$py" -c 'from imageio_ffmpeg import get_ffmpeg_exe; print(get_ffmpeg_exe())')" .venv/bin/ffmpeg
verified https://registry.npmjs.org/@ffprobe-installer/darwin-arm64/-/darwin-arm64-5.0.1.tgz runtime-mac/ffprobe.tgz 27069fc32879761968823c3ce5353d3c6573f5df7d83d40b60bc2d878e886d39
tar -xzOf runtime-mac/ffprobe.tgz package/ffprobe > .venv/bin/ffprobe
chmod 700 .venv/bin/ffprobe
echo "[4/5] Загружаем русскую модель GigaAM, около 449 МБ"
cdn=https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM
verified "$cdn/v3_e2e_rnnt.ckpt" models/gigaam/v3_e2e_rnnt.ckpt f60c62fe45902d967000770a12f260de7c5ac4d4b8e5e852f1df8c548e3958b5
verified "$cdn/v3_e2e_rnnt_tokenizer.model" models/gigaam/v3_e2e_rnnt_tokenizer.model 828c12c991019eef952a960661f25a92d6ad279591e2ea466b4aeddf1d20a18a
echo "[5/5] Проверяем интерфейс, аудио и модель"
"$py" check_install.py "$PWD/models/gigaam"
echo "Готово"
