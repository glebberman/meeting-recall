@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    uv venv --python 3.12 .venv || exit /b 1
)
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt || exit /b 1
".venv\Scripts\python.exe" setup_models.py
exit /b %errorlevel%
