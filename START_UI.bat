@echo off
cd /d "%~dp0"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
if not exist ".tmp" mkdir ".tmp"
call ".venv\Scripts\activate.bat"
echo Opening the dashboard at http://localhost:8501 ...
streamlit run app.py --browser.gatherUsageStats false
pause
