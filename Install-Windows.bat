@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -Device cpu
if errorlevel 1 (
    pause
    exit /b 1
)
call "%~dp0start_gui.bat"
