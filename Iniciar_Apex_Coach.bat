@echo off
cd /d "%~dp0"
if exist ".\.venv\Scripts\pythonw.exe" (
    start "" ".\.venv\Scripts\pythonw.exe" run.py --lmu --log-file data\live_monitor.log
) else (
    ".\.venv\Scripts\python.exe" run.py --lmu --log-file data\live_monitor.log
)
