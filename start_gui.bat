@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo ERROR: Virtual environment not found!
    echo Run setup.ps1 first.
    pause
    exit /b 1
)

set "PYTHON=.venv\Scripts\pythonw.exe"
set "FFMPEG_DIR="

rem Find ffmpeg inside bin folder
for /r "bin" %%i in (ffmpeg.exe) do (
    set "FFMPEG_DIR=%%~dpi"
    goto :found
)
:found

if defined FFMPEG_DIR (
    set "PATH=%FFMPEG_DIR%;%PATH%"
)

rem Use pythonw (no console window) and 'start' to detach
start "" "%~dp0%PYTHON%" "%~dp0gui.py"
