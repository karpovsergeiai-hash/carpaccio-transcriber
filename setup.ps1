# setup.ps1 — Установка Python-окружения для локальной транскрибации
# Запускать из директории проекта: .\setup.ps1

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

Write-Host "=== Установка окружения transcriber-local ===" -ForegroundColor Cyan
Write-Host ""

# 1. Проверка Python
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "ОШИБКА: Python не найден. Установите Python 3.10–3.12 с python.org" -ForegroundColor Red
    exit 1
}

$pyVersion = python --version 2>&1
Write-Host "Найден: $pyVersion"

# 2. Создание виртуального окружения
$VenvPath = Join-Path $ProjectDir ".venv"
if (Test-Path $VenvPath) {
    Write-Host "Виртуальное окружение уже существует. Обновляем его без удаления." -ForegroundColor Yellow
} else {
    Write-Host "Создаём виртуальное окружение..." -ForegroundColor Green
    python -m venv .venv
}

# Активация
$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"
. $ActivateScript

# 3. Обновление pip
Write-Host "Обновляем pip..." -ForegroundColor Green
python -m pip install --upgrade pip

# 4. Установка PyTorch под доступное железо
$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidia) {
    Write-Host "Обнаружена NVIDIA GPU. Устанавливаем PyTorch + CUDA 12.6..." -ForegroundColor Green
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
} else {
    Write-Host "NVIDIA GPU не найдена. Устанавливаем CPU-версию PyTorch..." -ForegroundColor Green
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
}

# 5. Установка ffmpeg (через winget)
Write-Host "Проверяем ffmpeg..." -ForegroundColor Green
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    Write-Host "ffmpeg не найден. Пытаемся установить через winget..." -ForegroundColor Yellow
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        winget install Gyan.FFmpeg --accept-source-agreements --accept-package-agreements
        # Обновить PATH для текущей сессии
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
    } else {
        Write-Host "WARN: winget не найден. Установите ffmpeg вручную: https://ffmpeg.org/download.html" -ForegroundColor Yellow
    }
} else {
    Write-Host "ffmpeg уже установлен: $(ffmpeg -version 2>&1 | Select-Object -First 1)" -ForegroundColor Green
}

# 6. Установка зависимостей
Write-Host "Устанавливаем зависимости из requirements.txt..." -ForegroundColor Green
pip install -r requirements.txt

# 7. Проверка CUDA
Write-Host "Проверяем доступность CUDA в PyTorch..." -ForegroundColor Green
python -c "import torch; print('PyTorch CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

Write-Host ""
Write-Host "=== Установка завершена! ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "Активируйте окружение перед использованием:" -ForegroundColor White
Write-Host "    . .venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "Запуск транскрибации:" -ForegroundColor White
Write-Host "    python transcribe.py 'C:\path\to\file.mp4'" -ForegroundColor Yellow
