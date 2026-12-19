@echo off
setlocal
set "PYTHONUTF8=1"
if not defined TATR_PYTHON set "TATR_PYTHON=%~dp0.venv-tatr\Scripts\python.exe"
if not exist "%TATR_PYTHON%" (
    for /d %%D in ("%~dp0..\PubTables-1M*") do (
        if exist "%%~fD\.venv-download\Scripts\python.exe" set "TATR_PYTHON=%%~fD\.venv-download\Scripts\python.exe"
    )
)
if not exist "%TATR_PYTHON%" (
    echo Python environment not found. Follow README.md to run scripts/setup.ps1 first.
    exit /b 1
)
if "%~1"=="" (
    "%TATR_PYTHON%" -X utf8 -u "%~dp0run_enhanced_table.py" --image-dir "%~dp0sample_images" --out "%~dp0outputs\enhanced-demo"
) else (
    "%TATR_PYTHON%" -X utf8 -u "%~dp0run_enhanced_table.py" %*
)
exit /b %ERRORLEVEL%
