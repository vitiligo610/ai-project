@echo off
rem One-time setup. Everything stays inside this folder (use it from the D: drive, never from C:).
cd /d "%~dp0"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
set "PIP_CACHE_DIR=%~dp0.pipcache"
if not exist ".tmp" mkdir ".tmp"
if not exist ".venv" python -m venv .venv
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. Next: RUN_ALL.bat  (all tables and figures)   or   START_UI.bat  (dashboard)
pause
