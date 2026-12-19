@echo off
setlocal
cd /d "%~dp0"

if not exist "data\train.csv" (
    echo [ERROR] File not found: data\train.csv
    echo Put train.csv, test.csv and sample_submission.csv into data\ folder.
    pause
    exit /b 1
)

if not exist "data\sample_submission.csv" (
    echo [ERROR] File not found: data\sample_submission.csv
    echo Put train.csv, test.csv and sample_submission.csv into data\ folder.
    pause
    exit /b 1
)

if exist "venv\Scripts\python.exe" goto :run_script

echo Creating virtual environment venv...
where uv >nul 2>&1
if not errorlevel 1 (
    uv venv venv --seed
) else (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv venv
    ) else (
        py -3 -m venv venv
    )
)
if errorlevel 1 (
    echo [ERROR] Failed to create venv. Make sure Python is installed and in PATH.
    pause
    exit /b 1
)

echo Installing dependencies from requirements.txt...
where uv >nul 2>&1
if not errorlevel 1 (
    uv pip install --python "venv\Scripts\python.exe" -r requirements.txt
) else (
    "venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-input --only-binary=:all: -q -r requirements.txt
)
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

:run_script
echo Running make_submission.py...
"venv\Scripts\python.exe" make_submission.py
if errorlevel 1 (
    echo.
    echo [ERROR] make_submission.py failed.
    pause
    exit /b 1
)

echo.
echo Done! submission.csv has been saved.
pause
