@echo off
setlocal
cd /d "%~dp0"
set "STORK_ACTIVATE=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not exist "%STORK_ACTIVATE%" set "STORK_ACTIVATE=%USERPROFILE%\anaconda3\Scripts\activate.bat"
if not exist "%STORK_ACTIVATE%" goto fail
call "%STORK_ACTIVATE%" walk-the-stork
if errorlevel 1 goto fail
if not exist "emulator\bird_feedback_beam.swf" (
    python build_feedback_autopilot.py
    if errorlevel 1 goto fail
)
python launch_logged_autopilot.py --swf emulator/bird_feedback_beam.swf
if errorlevel 1 goto fail
echo Game closed. Analyze the printed log folder using analyze_playthrough.py.
pause
exit /b 0
:fail
echo [ERROR] Test setup failed. Please share this console output.
pause
exit /b 1
