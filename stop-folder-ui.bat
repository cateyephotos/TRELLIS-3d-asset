@echo off
setlocal EnableExtensions

set "SERVICE_NAME=folder-ui"
set "ROOT_DIR=%~dp0"

pushd "%ROOT_DIR%" >nul 2>nul
if errorlevel 1 (
    echo Failed to enter launcher directory: %ROOT_DIR%
    exit /b 1
)

if /I "%~1"=="--check" goto check

where docker >nul 2>nul
if errorlevel 1 (
    echo Docker CLI was not found on PATH.
    goto fail
)

echo Stopping TRELLIS folder UI...
docker compose stop %SERVICE_NAME%
if errorlevel 1 goto fail

echo TRELLIS folder UI stopped.
goto done

:check
where docker >nul 2>nul
if errorlevel 1 goto fail
docker compose config --quiet
if errorlevel 1 goto fail
echo Stop launcher check passed for %SERVICE_NAME%.
goto done

:fail
echo.
echo Stop launcher failed.
popd >nul 2>nul
exit /b 1

:done
popd >nul 2>nul
exit /b 0
