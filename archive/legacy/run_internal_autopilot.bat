@echo off
setlocal

cd /d "%~dp0"

if not exist "emulator\bird_autopilot_logged.swf" (
    echo [ERROR] emulator\bird_autopilot_logged.swf was not found.
    pause
    exit /b 1
)

set "CONDA_ACTIVATE=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not exist "%CONDA_ACTIVATE%" set "CONDA_ACTIVATE=%USERPROFILE%\anaconda3\Scripts\activate.bat"
if exist "%CONDA_ACTIVATE%" call "%CONDA_ACTIVATE%" walk-the-stork
if errorlevel 1 exit /b 1
python "%~dp0launch_logged_autopilot.py"
pause
