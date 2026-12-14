@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Python environment not found. Run Install-Windows.bat first.
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0transcribe_cli.py" %*
exit /b %errorlevel%
