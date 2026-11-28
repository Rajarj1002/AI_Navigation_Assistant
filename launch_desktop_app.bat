@echo off
title AI Navigation Assistant - Desktop App
cd /d "%~dp0"

echo ========================================================
echo   Launching AI Navigation Assistant Desktop App...
echo ========================================================

REM Try activating conda ainavi environment if present
if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" (
    call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate ainavi 2>nul
) else if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" (
    call "%USERPROFILE%\anaconda3\condabin\conda.bat" activate ainavi 2>nul
)

python desktop_app.py

if errorlevel 1 (
    echo.
    echo Application exited with error. Press any key to close.
    pause >nul
)
