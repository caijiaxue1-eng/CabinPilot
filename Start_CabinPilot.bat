@echo off
setlocal
set "PYTHONUTF8=1"

if not exist "%~dp0scripts\start_web.py" (
    echo Please extract the entire CabinPilot ZIP before running this file.
    goto missing
)

if defined VIRTUAL_ENV goto python
if /i "%CONDA_DEFAULT_ENV%"=="cabinpilot" goto python

set "CABINPILOT_CONDA="
for /f "delims=" %%I in ('where conda.bat 2^>nul') do if not defined CABINPILOT_CONDA set "CABINPILOT_CONDA=%%I"
if defined CONDA_EXE for %%I in ("%CONDA_EXE%") do if exist "%%~dpI..\condabin\conda.bat" set "CABINPILOT_CONDA=%%~dpI..\condabin\conda.bat"
for %%I in ("%USERPROFILE%" "%LOCALAPPDATA%" "%ProgramData%") do for %%J in (miniconda3 anaconda3 miniforge3) do if not defined CABINPILOT_CONDA if exist "%%~I\%%J\condabin\conda.bat" set "CABINPILOT_CONDA=%%~I\%%J\condabin\conda.bat"

if defined CABINPILOT_CONDA call "%CABINPILOT_CONDA%" activate cabinpilot
if /i "%CONDA_DEFAULT_ENV%"=="cabinpilot" goto python

where py.exe >nul 2>nul
if not errorlevel 1 (
    py -3 "%~dp0scripts\start_web.py" %*
    goto done
)

where python.exe >nul 2>nul
if not errorlevel 1 goto python
echo Python 3.11 or later is required. Install Python or open Anaconda Prompt and activate cabinpilot.
goto missing

:python
python "%~dp0scripts\start_web.py" %*

:done
set "CABINPILOT_STATUS=%errorlevel%"
if not "%CABINPILOT_STATUS%"=="0" pause
exit /b %CABINPILOT_STATUS%

:missing
pause
exit /b 1
