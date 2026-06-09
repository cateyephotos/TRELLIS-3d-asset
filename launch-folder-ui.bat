@echo off
setlocal EnableExtensions

set "SERVICE_NAME=folder-ui"
set "DEFAULT_PORT=7861"
set "ROOT_DIR=%~dp0"

if "%TRELLIS_FOLDER_UI_PORT%"=="" (
    set "UI_PORT=%DEFAULT_PORT%"
) else (
    set "UI_PORT=%TRELLIS_FOLDER_UI_PORT%"
)
set "UI_URL=http://localhost:%UI_PORT%"

pushd "%ROOT_DIR%" >nul 2>nul
if errorlevel 1 (
    echo Failed to enter launcher directory: %ROOT_DIR%
    exit /b 1
)

if /I "%~1"=="--check" goto check

call :require_docker || goto fail
call :ensure_docker_running || goto fail

if not exist "inputs" mkdir "inputs"
if not exist "outputs" mkdir "outputs"

echo Starting TRELLIS folder UI with Docker Compose...
docker compose up -d %SERVICE_NAME%
if errorlevel 1 goto fail

echo Waiting for %UI_URL% ...
call :wait_for_ui
if errorlevel 1 (
    echo.
    echo The container started, but the UI did not answer before the timeout.
    echo Recent logs:
    docker compose logs --tail=120 %SERVICE_NAME%
    goto fail
)

echo Opening %UI_URL%
start "" "%UI_URL%"

echo.
echo TRELLIS folder UI is running.
echo Inputs:  %ROOT_DIR%inputs
echo Outputs: %ROOT_DIR%outputs
echo.
echo Press Ctrl+C to stop watching logs. The Docker container will keep running.
echo To stop the UI later, run: docker compose stop %SERVICE_NAME%
echo.
docker compose logs -f %SERVICE_NAME%
goto done

:check
call :require_docker || goto fail
docker compose config --quiet
if errorlevel 1 goto fail
echo Launcher check passed for %SERVICE_NAME% at %UI_URL%.
goto done

:require_docker
where docker >nul 2>nul
if errorlevel 1 (
    echo Docker CLI was not found on PATH.
    exit /b 1
)
docker compose version >nul 2>nul
if errorlevel 1 (
    echo Docker Compose is not available through the Docker CLI.
    exit /b 1
)
exit /b 0

:ensure_docker_running
docker info >nul 2>nul
if not errorlevel 1 exit /b 0

echo Docker is not responding. Trying to start Docker Desktop...
if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" (
    start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
) else if exist "%LocalAppData%\Docker\Docker Desktop.exe" (
    start "" "%LocalAppData%\Docker\Docker Desktop.exe"
)

for /L %%I in (1,1,60) do (
    docker info >nul 2>nul
    if not errorlevel 1 exit /b 0
    timeout /t 2 /nobreak >nul
)

echo Docker did not become ready within two minutes.
exit /b 1

:wait_for_ui
for /L %%I in (1,1,90) do (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri '%UI_URL%' -TimeoutSec 2; if ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500) { exit 0 } } catch { }; exit 1" >nul 2>nul
    if not errorlevel 1 exit /b 0
    timeout /t 2 /nobreak >nul
)
exit /b 1

:fail
echo.
echo Launcher failed.
popd >nul 2>nul
exit /b 1

:done
popd >nul 2>nul
exit /b 0
