# 002.prose-render

Headless, deterministic local LLM prose-rendering engine backed by ComfyUI direct GGUF execution (`llama-cpp-python`) with automatic VRAM yielding.

## Architecture

1. **ComfyUI GGUF Custom Node Pack** (`custom_nodes/prose_render_gguf/`):
   - `ProseGGUFLoader` — Lazy-loading GGUF model & LoRA configuration node (supports `n_gpu_layers`, `n_ctx`, `chat_format` presets including `auto` and `gemma`, and optional GGUF LoRA / `mmproj` adapters).
   - `ProseGGUFModelSwitch` — Route between multiple `ProseGGUFLoader` configs without rebuilding the graph.
   - `ProsePromptAssembler` — Separates static system instructions & negative constraints from dynamic POV, character state, and scene beat payloads.
   - `ProseGGUFGenerate` — Runs deterministic seeded generation (`llama-cpp-python`) and enforces `unload_llm_after_run=True` / `keep_model_loaded=False` to reclaim 100% of VRAM back to ComfyUI immediately after inference.
   - `ProseTextOutput` — `OUTPUT_NODE` that writes the generated prose directly into ComfyUI's `/history/{prompt_id}` API payload.

2. **Workflow Templates** (`workflow/`):
   - `workflow/prose_render_api.json` — Headless API-format graph template (no visual coordinates) injected at runtime.
   - `workflow/prose_render_gui.json` — Visual ComfyUI graph synced automatically on startup.

3. **Headless HTTP/WebSocket Client & Runner** (`prose_render/`, `render_prose.py`):
   - Zero-dependency Python stdlib HTTP + WebSocket bridge (`/system_stats`, `/object_info`, `/prompt`, `/ws`, `/history/{prompt_id}`).
   - Strict single-worker concurrency (`concurrency = 1`) for safe VRAM sharing alongside video/image pipelines (e.g., Wan 2.2 on 6 GB GPUs).
   - Post-generation invariant validation (length bounds, chat-template token leakage, encoding checks) with deterministic seed-increment retries.

## Quick Start

1. **Stage a GGUF model** (e.g. Gemma 4 `Q4_K_M` or a merged fine-tune) into either:
   - `models/LLM/` (repo root), or
   - `ComfyUI_windows_portable/ComfyUI/models/LLM/`
   - Optional unmerged GGUF LoRA adapters go in `models/LLM/loras/`.

2. **Start ComfyUI**:
   ```bat
   start.bat
   ```
   Or headless (no browser tab) / custom port (e.g. `8188` if sharing an existing ComfyUI server):
   ```bat
   start.bat --headless
   ```

3. **Run Preflight Check**:
   ```powershell
   python render_prose.py preflight --model gemma-4-e4b-it-Q4_K_M.gguf
   ```

4. **Render a Single Scene Beat**:
   ```powershell
   python render_prose.py render --input examples/sample_beat.json --out output
   ```
   Or inline:
   ```powershell
   python render_prose.py render --model gemma-4-e4b-it-Q4_K_M.gguf --beat "Mara steps onto the fog-bound pier." --seed 42
   ```

5. **Render a Sequential Batch (`concurrency = 1`)**:
   ```powershell
   python render_prose.py batch --input beats.json --out output
   ```

> **Note:** Point `render_prose.py` at a different ComfyUI server (such as `http://127.0.0.1:8188`) via `--url http://127.0.0.1:8188` or the `COMFYUI_URL` environment variable.
