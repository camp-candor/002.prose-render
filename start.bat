@echo off
setlocal
cd /d "%~dp0"

:: Set environment paths
set "PYTHON=%~dp0ComfyUI_windows_portable\python_embeded\python.exe"
set "COMFY_DIR=%~dp0ComfyUI_windows_portable\ComfyUI"
set "FLAG_FILE=%~dp0.installed_flag"

:: 1. Run dependency installation once
if not exist "%FLAG_FILE%" (
    echo ========================================================
    echo First-time setup: Installing dependencies...
    echo ========================================================

    echo Aligning CUDA PyTorch...
    "%PYTHON%" -m pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

    echo Installing Node Dependencies...
    "%PYTHON%" -m pip install diffusers transformers accelerate safetensors huggingface_hub peft sentencepiece tiktoken protobuf --prefer-binary

    echo Setup complete > "%FLAG_FILE%"
    echo Installation finished and locked.
) else (
    echo [INFO] Dependencies already verified. Skipping installation.
)

:: 2. Sync default workflow on startup
echo ========================================================
echo Syncing default workflow...
echo ========================================================
set "TARGET_DEFAULT=%COMFY_DIR%\user\default"
if not exist "%TARGET_DEFAULT%\workflows" mkdir "%TARGET_DEFAULT%\workflows"

if exist "%~dp0workflow\image_anima_preview" (
    copy /Y "%~dp0workflow\image_anima_preview" "%TARGET_DEFAULT%\default.json" >nul
    copy /Y "%~dp0workflow\image_anima_preview" "%TARGET_DEFAULT%\workflows\default.json" >nul
    copy /Y "%~dp0workflow\image_anima_preview" "%TARGET_DEFAULT%\workflows\image_anima_preview.json" >nul
)
if exist "%~dp0workflow\image_anima_preview.json" (
    copy /Y "%~dp0workflow\image_anima_preview.json" "%TARGET_DEFAULT%\default.json" >nul
    copy /Y "%~dp0workflow\image_anima_preview.json" "%TARGET_DEFAULT%\workflows\default.json" >nul
    copy /Y "%~dp0workflow\image_anima_preview.json" "%TARGET_DEFAULT%\workflows\image_anima_preview.json" >nul
)

:: 3. Launch ComfyUI on dedicated port 8190
echo ========================================================
echo Launching ComfyUI on Port 8190...
echo ========================================================
cd /d "%~dp0ComfyUI_windows_portable"

"%PYTHON%" -s ComfyUI\main.py --windows-standalone-build --force-fp16 --port 8190 --auto-launch

pause