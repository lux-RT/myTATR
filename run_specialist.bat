@echo off
setlocal
set "PYTHONUTF8=1"
if not defined TATR_PYTHON if exist "%~dp0.venv-tatr\Scripts\python.exe" set "TATR_PYTHON=%~dp0.venv-tatr\Scripts\python.exe"
if not defined TATR_PYTHON (
    for /d %%D in ("%~dp0..\PubTables-1M*") do (
        if exist "%%~fD\.venv-download\Scripts\python.exe" set "TATR_PYTHON=%%~fD\.venv-download\Scripts\python.exe"
    )
)
if not defined TATR_PYTHON set "TATR_PYTHON=python"
"%TATR_PYTHON%" -B -X utf8 -u "%~dp0specialist_cli.py" %*
exit /b %ERRORLEVEL%
