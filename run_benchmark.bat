@echo off
setlocal
set "PYTHONUTF8=1"
if not defined TATR_PYTHON set "TATR_PYTHON=%~dp0.venv-tatr\Scripts\python.exe"
if not exist "%TATR_PYTHON%" (
    for /d %%D in ("%~dp0..\PubTables-1M*") do (
        if exist "%%~fD\.venv-download\Scripts\python.exe" set "TATR_PYTHON=%%~fD\.venv-download\Scripts\python.exe"
    )
)
if "%~1"=="diagram" goto diagram
if not exist "%TATR_PYTHON%" (
    echo Python environment not found. Follow README.md to run scripts/setup.ps1 first.
    exit /b 1
)
pushd "%~dp0"
set "DEFAULT_STAGE=all"
if "%~1"=="all" set "DEFAULT_STAGE="
if "%~1"=="study" set "DEFAULT_STAGE="
if "%~1"=="ablate" set "DEFAULT_STAGE="
if "%~1"=="cell-ablate" set "DEFAULT_STAGE="
if "%~1"=="validation" set "DEFAULT_STAGE="
if "%~1"=="final-test" set "DEFAULT_STAGE="
"%TATR_PYTHON%" -u -X utf8 "%~dp0run_benchmark.py" %DEFAULT_STAGE% %*
set "TATR_EXIT=%ERRORLEVEL%"
popd
exit /b %TATR_EXIT%

:diagram
if not exist "%TATR_PYTHON%" (
    set "TATR_PYTHON="
    python -B -u -X utf8 "%~dp0run_diagram_ablation.py" %*
) else (
    "%TATR_PYTHON%" -B -u -X utf8 "%~dp0run_diagram_ablation.py" %*
)
exit /b %ERRORLEVEL%
