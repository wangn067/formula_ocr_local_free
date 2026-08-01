@echo off
rem Alias for start.bat (kept for backward compatibility).
chcp 65001 >nul
setlocal
cd /d "%~dp0"
call start.bat
