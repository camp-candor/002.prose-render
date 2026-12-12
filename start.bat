@echo off
setlocal
cd /d "%~dp0"

:: Set environment paths
set "PYTHON=%~dp0ComfyUI_windows_portable\python_embeded\python.exe"
set "COMFY_DIR=%~dp0ComfyUI_windows_portable\ComfyUI"
set "FLAG_FILE=%~dp0.installed_flag"
set "PROSE_RENDER_ROOT=%~dp0"
set "PROSE_RENDER_LLM_DIR=%~dp0models\LLM"
set "PROSE_RENDER_ARTIFACT_DIR=%~dp0artifact"
set "PATH=%~dp0ComfyUI_windows_portable\python_embeded\Lib\site-packages\torch\lib;%PATH%"
if "%COMFYUI_PORT%"=="" set "COMFYUI_PORT=8190"

set "LAUNCH_ARGS=--windows-standalone-build --force-fp16 --port %COMFYUI_PORT%"
if /I "%~1"=="--headless" (
    set "LAUNCH_ARGS=%LAUNCH_ARGS% --disable-auto-launch"
) else (
    set "LAUNCH_ARGS=%LAUNCH_ARGS% --auto-launch"
)

:: 1. Ensure LLM model directories exist (both repo-root and ComfyUI/models/LLM)
if not exist "%PROSE_RENDER_LLM_DIR%\loras" mkdir "%PROSE_RENDER_LLM_DIR%\loras"
if not exist "%COMFY_DIR%\models\LLM\loras" mkdir "%COMFY_DIR%\models\LLM\loras"

:: 2. Run base dependency installation once
if not exist "%FLAG_FILE%" (
    echo ========================================================
    echo First-time setup: Installing base dependencies...
    echo ========================================================

    echo Aligning CUDA PyTorch...
    "%PYTHON%" -m pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

    echo Installing Node Dependencies...
    "%PYTHON%" -m pip install diffusers transformers accelerate safetensors huggingface_hub peft sentencepiece tiktoken protobuf --prefer-binary

    echo Setup complete > "%FLAG_FILE%"
    echo Installation finished and locked.
) else (
    echo [INFO] Base dependencies already verified. Skipping installation.
)

:: 3. Ensure llama-cpp-python (CUDA 12.6 pre-built cp312 Windows wheel) is installed
"%PYTHON%" -c "import llama_cpp" >nul 2>&1
if errorlevel 1 (
    echo ========================================================
    echo Installing llama-cpp-python ^(CUDA 12.6 pre-built cp312 wheel^)...
    echo ========================================================
    "%PYTHON%" -m pip install "https://github.com/JamePeng/llama-cpp-python/releases/download/v0.4.9-cu126-win-20261201/llama_cpp_python-0.4.9%%2Bcu126-cp312-cp312-win_amd64.whl"
    if errorlevel 1 (
        echo [ERROR] Failed to install llama-cpp-python CUDA wheel.
        pause
        exit /b 1
    )
) else (
    echo [INFO] llama-cpp-python already installed.
)

:: 4. Sync tracked GGUF custom nodes into ComfyUI_windows_portable
echo ========================================================
echo Syncing prose_render_gguf custom nodes...
echo ========================================================
set "SRC_NODE=%~dp0custom_nodes\prose_render_gguf"
set "DST_NODE=%COMFY_DIR%\custom_nodes\prose_render_gguf"
if not exist "%DST_NODE%" mkdir "%DST_NODE%"
xcopy /E /I /Y /Q "%SRC_NODE%\*" "%DST_NODE%\" >nul

:: 5. Sync default Prose Render & Gemma+Qwen+Anima workflows on startup
echo ========================================================
echo Syncing Prose Render workflows...
echo ========================================================
set "TARGET_DEFAULT=%COMFY_DIR%\user\default"
if not exist "%TARGET_DEFAULT%\workflows" mkdir "%TARGET_DEFAULT%\workflows"

if exist "%~dp0workflow\gemma_qwen_anima_gui.json" (
    copy /Y "%~dp0workflow\gemma_qwen_anima_gui.json" "%TARGET_DEFAULT%\default.json" >nul
    copy /Y "%~dp0workflow\gemma_qwen_anima_gui.json" "%TARGET_DEFAULT%\workflows\default.json" >nul
    copy /Y "%~dp0workflow\gemma_qwen_anima_gui.json" "%TARGET_DEFAULT%\workflows\gemma_qwen_anima_gui.json" >nul
)
if exist "%~dp0workflow\prose_render_gui.json" (
    copy /Y "%~dp0workflow\prose_render_gui.json" "%TARGET_DEFAULT%\workflows\prose_render_gui.json" >nul
)
if exist "%~dp0workflow\gemma_to_qwen_gui.json" (
    copy /Y "%~dp0workflow\gemma_to_qwen_gui.json" "%TARGET_DEFAULT%\workflows\gemma_to_qwen_gui.json" >nul
)
if exist "%~dp0workflow\stheno_pulp_gui.json" (
    copy /Y "%~dp0workflow\stheno_pulp_gui.json" "%TARGET_DEFAULT%\workflows\stheno_pulp_gui.json" >nul
)
if exist "%~dp0workflow\gemma3_horror_to_qwen_gui.json" (
    copy /Y "%~dp0workflow\gemma3_horror_to_qwen_gui.json" "%TARGET_DEFAULT%\workflows\gemma3_horror_to_qwen_gui.json" >nul
)
if exist "%~dp0workflow\gemma3_vision_gui.json" (
    copy /Y "%~dp0workflow\gemma3_vision_gui.json" "%TARGET_DEFAULT%\workflows\gemma3_vision_gui.json" >nul
)
if exist "%~dp0workflow\gemma3_vision_batch_gui.json" (
    copy /Y "%~dp0workflow\gemma3_vision_batch_gui.json" "%TARGET_DEFAULT%\workflows\gemma3_vision_batch_gui.json" >nul
)
if exist "%~dp0workflow\gemma3_horror_chapter_gui.json" (
    copy /Y "%~dp0workflow\gemma3_horror_chapter_gui.json" "%TARGET_DEFAULT%\workflows\gemma3_horror_chapter_gui.json" >nul
)
if exist "%~dp0workflow\gemma3_horror_chapter_strict_gui.json" (
    copy /Y "%~dp0workflow\gemma3_horror_chapter_strict_gui.json" "%TARGET_DEFAULT%\workflows\gemma3_horror_chapter_strict_gui.json" >nul
)
if exist "%~dp0workflow\gemma3_horror_graphic_novel_gui.json" (
    copy /Y "%~dp0workflow\gemma3_horror_graphic_novel_gui.json" "%TARGET_DEFAULT%\workflows\gemma3_horror_graphic_novel_gui.json" >nul
)
if exist "%~dp0workflow\gemma4_ortenzya_31b_graphic_novel_gui.json" (
    copy /Y "%~dp0workflow\gemma4_ortenzya_31b_graphic_novel_gui.json" "%TARGET_DEFAULT%\workflows\gemma4_ortenzya_31b_graphic_novel_gui.json" >nul
)
if exist "%~dp0workflow\gemma3_horror_panels_to_chapter_gui.json" (
    copy /Y "%~dp0workflow\gemma3_horror_panels_to_chapter_gui.json" "%TARGET_DEFAULT%\workflows\gemma3_horror_panels_to_chapter_gui.json" >nul
)
if exist "%~dp0workflow\music_flamingo_audio_gui.json" (
    copy /Y "%~dp0workflow\music_flamingo_audio_gui.json" "%TARGET_DEFAULT%\workflows\music_flamingo_audio_gui.json" >nul
)

:: 6. Disable CMD QuickEdit mode so clicking the console never pauses ComfyUI
"%PYTHON%" -c "import ctypes; k=ctypes.windll.kernel32; h=k.GetStdHandle(-10); m=ctypes.c_uint(); k.GetConsoleMode(h, ctypes.byref(m)); k.SetConsoleMode(h, (m.value & ~0x0040) | 0x0080)" >nul 2>&1

:: 7. Launch ComfyUI
echo ========================================================
echo Launching ComfyUI on Port %COMFYUI_PORT%...
echo LLM Model Directory: %PROSE_RENDER_LLM_DIR%
echo ========================================================
cd /d "%~dp0ComfyUI_windows_portable"

"%PYTHON%" -s ComfyUI\main.py %LAUNCH_ARGS%

if /I not "%~1"=="--headless" pause
