@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  start "SafeOps Edge API" /min cmd /c "py -3 server.py"
) else (
  start "SafeOps Edge API" /min cmd /c "python server.py"
)
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8765"
echo SafeOps Edge is starting. Close the SafeOps Edge API console to stop the local demo server.
endlocal
