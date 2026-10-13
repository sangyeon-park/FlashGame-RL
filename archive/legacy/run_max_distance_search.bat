@echo off
setlocal
cd /d "%~dp0"
set "STORK_ACTIVATE=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not exist "%STORK_ACTIVATE%" set "STORK_ACTIVATE=%USERPROFILE%\anaconda3\Scripts\activate.bat"
if not exist "%STORK_ACTIVATE%" goto fail
call "%STORK_ACTIVATE%" walk-the-stork
if errorlevel 1 goto fail
python search_survival_path.py --width 2048 --target 200000 --margin 1 --arithmetic swf --prefix-frames 60000 --cell-size 1
if errorlevel 1 goto fail
echo Results: measurements\viability. This is a MODEL search, not real gameplay.
pause
exit /b 0
:fail
echo [ERROR] Search failed. Please share this console output.
pause
exit /b 1
