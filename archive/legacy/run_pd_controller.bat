@echo off
setlocal

cd /d "%~dp0"

set "CONDA_ACTIVATE=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not exist "%CONDA_ACTIVATE%" set "CONDA_ACTIVATE=%USERPROFILE%\anaconda3\Scripts\activate.bat"

if not exist "%CONDA_ACTIVATE%" (
    echo [ERROR] Conda activation script was not found.
    echo Expected Miniconda or Anaconda under %USERPROFILE%.
    pause
    exit /b 1
)

call "%CONDA_ACTIVATE%" walk-the-stork
if errorlevel 1 (
    echo [ERROR] Could not activate the walk-the-stork environment.
    pause
    exit /b 1
)

tasklist /FI "IMAGENAME eq ruffle.exe" 2>NUL | find /I "ruffle.exe" >NUL
if errorlevel 1 (
    start "" "%~dp0emulator\ruffle.exe" "%~dp0emulator\bird.swf"
    timeout /t 3 /nobreak >NUL
)

set "MAX_STEPS=%~1"
if "%MAX_STEPS%"=="" set "MAX_STEPS=2000"

echo Starting PD controller with max_steps=%MAX_STEPS%...
echo Keep the Ruffle window visible. Press Ctrl+C to stop.
echo.

python "%~dp0controller.py" --max-steps "%MAX_STEPS%"
set "EXIT_CODE=%ERRORLEVEL%"

if "%~1"=="" pause
exit /b %EXIT_CODE%
