@echo off
setlocal
set "PY=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -I "%~dp0control.py" --set-password
if errorlevel 1 (pause) else (echo VAP password updated.)
