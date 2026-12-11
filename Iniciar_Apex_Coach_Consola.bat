@echo off
cd /d "%~dp0"
".\.venv\Scripts\python.exe" run.py --lmu --log-file data\live_monitor.log
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Error al ejecutar Apex Coach. Revisa el mensaje arriba.
    pause
)
