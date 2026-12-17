@echo off
rem Real language-model run of the 10 dispatcher requests with the CLOUD Gemini model
rem (validator ON and OFF, 2 repeats), then refresh the tables.
rem Put GOOGLE_API_KEY=<your key> and GEMINI_MODEL=<model> in the .env file of this folder first.
cd /d "%~dp0"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
if not exist ".tmp" mkdir ".tmp"
if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo Created .env from .env.example - open it and paste your GOOGLE_API_KEY, then run this file again.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python run_llm_eval.py --repeats 2
python run_all.py --only dispatch
echo.
echo Done. Send back the folder outputs\llm and outputs\logs (or the whole outputs folder) to rebuild the report with the real numbers.
pause
