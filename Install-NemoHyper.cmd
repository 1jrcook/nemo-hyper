@echo off
setlocal
title Nemo-Hyper One-Click Installer (Snapdragon X2 Elite / Windows ARM64)
echo.
echo ============================================================================
echo   nemo-hyper v3.5 - Mistral 5 Nano (95B-A7B) One-Click Installer
echo   Built specifically for Windows 11 ARM64 (Snapdragon X2 Elite)
echo ============================================================================
echo.

set "LOCAL_SCRIPT=%~dp0install.ps1"
if exist "%LOCAL_SCRIPT%" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%LOCAL_SCRIPT%" %*
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/1jrcook/nemo-hyper/main/install.ps1 | iex"
)

echo.
pause
