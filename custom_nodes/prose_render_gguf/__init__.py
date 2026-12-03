import os
from pathlib import Path

try:
    import folder_paths

    _comfy_llm_dir = Path(folder_paths.models_dir) / "LLM"
    _comfy_llm_dir.mkdir(parents=True, exist_ok=True)
    (_comfy_llm_dir / "loras").mkdir(parents=True, exist_ok=True)
    folder_paths.add_model_folder_path("LLM", str(_comfy_llm_dir))

    _env_llm_dir = os.environ.get("PROSE_RENDER_LLM_DIR")
    if _env_llm_dir:
        Path(_env_llm_dir).mkdir(parents=True, exist_ok=True)
        (Path(_env_llm_dir) / "loras").mkdir(parents=True, exist_ok=True)
        folder_paths.add_model_folder_path("LLM", _env_llm_dir)
except Exception:
    pass

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
