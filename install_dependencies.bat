@echo off
setlocal EnableExtensions

set "ROOT_DIR=%~dp0"
pushd "%ROOT_DIR%"

echo [1/3] Installing Python dependencies...
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m pip install --upgrade pip
    if errorlevel 1 goto :py_fallback
    py -3 -m pip install -r "%ROOT_DIR%requirements.txt"
    if errorlevel 1 goto :fail
) else (
    goto :py_fallback
)
goto :node_install

:py_fallback
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo Python was not found. Install Python 3 first.
    goto :fail
)
python -m pip install --upgrade pip
if errorlevel 1 goto :fail
python -m pip install -r "%ROOT_DIR%requirements.txt"
if errorlevel 1 goto :fail

:node_install
echo [2/3] Installing Node / React / Electron dependencies...
pushd "%ROOT_DIR%desktop"
where npm >nul 2>nul
if %errorlevel% neq 0 (
    echo npm was not found. Install Node.js first.
    popd
    goto :fail
)
npm install
if errorlevel 1 (
    popd
    goto :fail
)
popd

echo [3/3] Done.
echo Python and desktop dependencies are installed.
popd
exit /b 0

:fail
echo.
echo Dependency installation failed.
popd
exit /b 1
