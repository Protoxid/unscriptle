@echo off
rem Double-click this file to open Unscriptle Studio. It installs what is needed into the folder .venv next to it, and starts no character.
title Unscriptle Studio
cd /d "%~dp0"
set "VENV=.venv\Scripts\python.exe"
set "NEW_ENOUGH=import sys; sys.exit(sys.version_info < (3, 11))"

"%VENV%" -c "%NEW_ENOUGH%" >nul 2>nul
if not errorlevel 1 goto install

set "PY=py -3"
%PY% -c "%NEW_ENOUGH%" >nul 2>nul
if not errorlevel 1 goto prepare
set "PY=python"
%PY% -c "%NEW_ENOUGH%" >nul 2>nul
if not errorlevel 1 goto prepare
echo Unscriptle needs Python 3.11 or newer, and this computer has none yet.
echo Get it from https://www.python.org/downloads/ and install it, then double-click this file again.
goto failed

:prepare
echo Preparing Unscriptle. This happens only once.
%PY% -m venv --clear .venv
if errorlevel 1 goto broken

:install
fc /b requirements.txt .venv\installed.txt >nul 2>nul
if not errorlevel 1 goto open
echo Installing what Unscriptle needs. This can take a few minutes.
"%VENV%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 goto broken
copy /y requirements.txt .venv\installed.txt >nul

:open
"%VENV%" studio.py %*
if errorlevel 1 goto failed
exit /b 0

:broken
echo.
echo That did not work. Check your internet connection, then double-click this file again.

:failed
echo.
pause
exit /b 1
