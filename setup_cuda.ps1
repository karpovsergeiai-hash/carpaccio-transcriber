# setup_cuda.ps1 — Скачивание и установка CUDA Toolkit 12.6 для Windows
# Этот скрипт скачает CUDA Toolkit 12.6.3 с сайта NVIDIA

$ErrorActionPreference = "Stop"

Write-Host "=== Установка CUDA Toolkit 12.6 ===" -ForegroundColor Cyan
Write-Host ""

# Проверяем, есть ли уже CUDA 12.x
$cudaPath = $env:CUDA_PATH
if ($cudaPath -and (Test-Path $cudaPath)) {
    $cudaVersion = (Get-Content "$cudaPath\version.json" | ConvertFrom-Json).cuda.version 2>$null
    if (-not $cudaVersion) {
        $cudaVersion = "unknown"
    }
    Write-Host "Найдена существующая CUDA: $cudaPath (версия: $cudaVersion)" -ForegroundColor Yellow
    $continue = Read-Host "Продолжить установку CUDA 12.6? (y/n)"
    if ($continue -ne "y") {
        Write-Host "Отмена." -ForegroundColor Red
        exit 0
    }
}

# Ссылка на CUDA Toolkit 12.6.3 (Windows 10/11, exe local)
$CudaUrl = "https://developer.download.nvidia.com/compute/cuda/12.6.3/local_installers/cuda_12.6.3_561.17_windows.exe"
$InstallerPath = "$env:TEMP\cuda_12.6.3_561.17_windows.exe"

Write-Host "Скачиваем CUDA Toolkit 12.6.3 (~3.3 GB)..." -ForegroundColor Green
Write-Host "URL: $CudaUrl" -ForegroundColor Gray

# Скачивание
$ProgressPreference = 'Continue'
try {
    Invoke-WebRequest -Uri $CudaUrl -OutFile $InstallerPath -UseBasicParsing
} catch {
    Write-Host "ОШИБКА скачивания: $_" -ForegroundColor Red
    Write-Host "Скачайте вручную с: https://developer.nvidia.com/cuda-12-6-3-download-archive?target_os=Windows&target_arch=x86_64" -ForegroundColor Yellow
    exit 1
}

Write-Host "Загрузка завершена: $InstallerPath" -ForegroundColor Green
Write-Host ""
Write-Host "Запуск установщика..." -ForegroundColor Green
Write-Host "(Следуйте инструкциям установщика. Рекомендуется выбрать 'Express' установку)" -ForegroundColor White

Start-Process -FilePath $InstallerPath -Wait

Write-Host ""
Write-Host "=== Установка CUDA Toolkit завершена ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "ПЕРЕЗАГРУЗИТЕ КОМПЬЮТЕР перед запуском setup.ps1!" -ForegroundColor Red -BackgroundColor Black
Write-Host ""
Write-Host "После перезагрузки запустите: .\setup.ps1" -ForegroundColor Yellow
