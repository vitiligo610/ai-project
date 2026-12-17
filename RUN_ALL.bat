@echo off
cd /d "%~dp0"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
if not exist ".tmp" mkdir ".tmp"
call ".venv\Scripts\activate.bat"
python run_all.py %*
pause
