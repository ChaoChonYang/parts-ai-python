@echo off
setlocal
cd /d "%~dp0"
set PYCMD=py -3
%PYCMD% -c "import sys" >nul 2>nul
if not errorlevel 1 goto build
set PYCMD=python
%PYCMD% -c "import sys" >nul 2>nul
if not errorlevel 1 goto build
echo Python was not found.
echo Please install Python 3 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during setup.
goto end

:build
%PYCMD% build.py

:end
echo.
pause
