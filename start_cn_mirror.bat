@echo off
rem Start with China PyPI mirror for faster dependency installation.
rem Note: hf-mirror.com no longer serves model files, so model downloads
rem use the official huggingface.co repo through auto-detected local proxy.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple"
call start.bat
