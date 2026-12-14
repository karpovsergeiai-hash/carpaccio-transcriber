# Windows PowerShell 5.1 and PowerShell 7
[CmdletBinding()]
param(
    [ValidateSet('cpu','nvidia','auto')][string]$Device = 'cpu',
    [string]$InstallRoot = $PSScriptRoot,
    [switch]$Installer
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
if ($PSVersionTable.PSEdition -eq 'Desktop') {
    $env:PSModulePath = (Join-Path $PSHOME 'Modules') + ';' + $env:PSModulePath
}
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$env:PYTHONUTF8 = '1'
$env:UV_NO_CONFIG = '1'
$env:UV_HTTP_TIMEOUT = '120'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $InstallRoot 'runtime-core\python'
$toolsDir = Join-Path $InstallRoot 'runtime-core'
$envDir = if ($Installer) { Join-Path $toolsDir 'env' } else { Join-Path $InstallRoot '.venv' }
$python = Join-Path $envDir 'Scripts\python.exe'
$uv = Join-Path $toolsDir 'uv.exe'
$log = Join-Path $env:TEMP 'Carpaccio-setup.log'

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Сбой запуска $Executable (код $LASTEXITCODE)" }
}
function Install-Torch([string]$Build) {
    Invoke-Checked $uv @('pip','install','--python',$python,'--index',"https://download.pytorch.org/whl/$Build",
        "torch==2.11.0+$Build","torchaudio==2.11.0+$Build",'-c',(Join-Path $PSScriptRoot 'constraints-windows.txt'))
}
function Get-VerifiedFile($Url, $Path, $Hash) {
    if ((Test-Path -LiteralPath $Path) -and (Get-FileHash -LiteralPath $Path).Hash -eq $Hash) { return }
    $partial = "$Path.partial"
    try {
        $client = New-Object System.Net.WebClient
        try { $client.DownloadFile($Url, $partial) } finally { $client.Dispose() }
        if ((Get-FileHash -LiteralPath $partial).Hash -ne $Hash) { throw "Ошибка проверки загрузки $Url" }
        Move-Item -LiteralPath $partial -Destination $Path -Force
    } finally {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
    }
}

Start-Transcript -LiteralPath $log -Force | Out-Null
try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'Нужна 64-разрядная Windows.' }
    if ((Test-Path -LiteralPath $python) -and !(Test-Path -LiteralPath (Join-Path $toolsDir 'managed.txt'))) {
        throw 'Здесь уже есть другое рабочее окружение. Используйте установщик или распакуйте проект в новую папку.'
    }
    New-Item -ItemType Directory -Force -Path $toolsDir | Out-Null
    Set-Content -LiteralPath (Join-Path $toolsDir 'managed.txt') -Value 'Carpaccio 1.6' -Encoding ascii
    Write-Host '[1/5] Подготовка установщика и Python 3.12'
    $wheel = Join-Path $toolsDir 'uv.zip'
    Get-VerifiedFile 'https://files.pythonhosted.org/packages/8b/86/5449b6cd7530d1f61a77fde6186f438f8a5291cb063a8baa3b4addaa24b9/uv-0.11.0-py3-none-win_amd64.whl' $wheel '7e16194cf933c9803478f83fb140cefe76cd37fc0d9918d922f6f6fbc6ca7297'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($wheel)
    try {
        $entry = $archive.Entries | Where-Object Name -eq 'uv.exe' | Select-Object -First 1
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$uv,$true)
    } finally { $archive.Dispose() }
    Invoke-Checked $uv @('python','install','3.12.13','--no-bin','--no-registry')
    if (!(Test-Path -LiteralPath $python)) {
        Invoke-Checked $uv @('venv','--managed-python','--python','3.12.13',$envDir)
    }
    Write-Host '[2/5] Установка движка распознавания'
    if ($Device -eq 'auto') {
        $Device = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { 'nvidia' } else { 'cpu' }
    }
    if ($Device -eq 'nvidia') {
        try {
            Install-Torch 'cu126'
            Invoke-Checked $uv @('pip','install','--python',$python,'numpy','-c',(Join-Path $PSScriptRoot 'constraints-windows.txt'))
            Invoke-Checked $python @('-c',"import torch, torchaudio; torch.ones(1, device='cuda').sum().item()")
        } catch {
            Write-Warning 'Ускорение NVIDIA недоступно. Устанавливаю версию для процессора.'
            $Device = 'cpu'
        }
    }
    if ($Device -eq 'cpu') { Install-Torch 'cpu' }
    Write-Host '[3/5] Приложение и поддержка аудио и видео'
    Invoke-Checked $uv @('pip','install','--python',$python,'-r',(Join-Path $PSScriptRoot 'requirements-windows.txt'),
        '-c',(Join-Path $PSScriptRoot 'constraints-windows.txt'))
    Invoke-Checked $uv @('pip','check','--python',$python)
    Write-Host '[4/5] Русская модель GigaAM, около 449 МБ. Дождитесь окончания загрузки.'
    $modelDir = Join-Path $InstallRoot 'models\gigaam'
    New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
    $cdn = 'https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM'
    Get-VerifiedFile "$cdn/v3_e2e_rnnt.ckpt" (Join-Path $modelDir 'v3_e2e_rnnt.ckpt') 'F60C62FE45902D967000770A12F260DE7C5AC4D4B8E5E852F1DF8C548E3958B5'
    Get-VerifiedFile "$cdn/v3_e2e_rnnt_tokenizer.model" (Join-Path $modelDir 'v3_e2e_rnnt_tokenizer.model') '828C12C991019EEF952A960661F25A92D6AD279591E2EA466B4AEDDF1D20A18A'
    Write-Host '[5/5] Проверка интерфейса, FFmpeg и модели'
    Invoke-Checked $python @((Join-Path $PSScriptRoot 'check_install.py'),$modelDir)
    Write-Host "Готово. Выбран режим $Device."
} catch {
    Write-Host "Установка не завершена. $_" -ForegroundColor Red
    Write-Host "Журнал установки: $log"
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
