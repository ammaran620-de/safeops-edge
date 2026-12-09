@echo off
setlocal
cd /d "%~dp0"
echo Running SafeOps Edge quality checks...
python -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
python -m py_compile server.py edge_engine\risk.py
if errorlevel 1 exit /b 1
node --check app.js
if errorlevel 1 exit /b 1
echo.
echo All available checks passed.
endlocal
