import base64
import gc
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import torch
except ImportError:
    torch = None

try:
    import folder_paths
    import comfy.model_management as model_management
except ImportError:
    folder_paths = None
    model_management = None


# ---------------------------------------------------------------------------
# Model directory discovery
# ---------------------------------------------------------------------------

def _get_llm_search_dirs() -> List[Path]:
    """Return candidate directories for GGUF LLM models."""
    dirs: List[Path] = []

    # 1. Explicit environment override
    env_dir = os.environ.get("PROSE_RENDER_LLM_DIR")
    if env_dir:
        dirs.append(Path(env_dir))

    # 2. ComfyUI registered LLM / llm folders
    if folder_paths is not None:
        base_models = Path(folder_paths.models_dir)
        dirs.append(base_models / "LLM")
        dirs.append(base_models / "llm")
        for key in ("LLM", "llm"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    dirs.append(Path(p))
            except Exception:
                pass

    # 3. Repo-level models/LLM (walk up from custom_nodes/prose_render_gguf)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "models" / "LLM"
        if candidate.parent.is_dir():
            dirs.append(candidate)
            if (parent / "start.bat").exists() or (parent / ".git").exists():
                break

    # Deduplicate preserving order
    seen = set()
    unique: List[Path] = []
    for d in dirs:
        try:
            resolved = d.resolve()
        except Exception:
            resolved = d
        if str(resolved).lower() not in seen:
            seen.add(str(resolved).lower())
            unique.append(resolved)
    return unique


def _scan_gguf_files(subdir: Optional[str] = None, exclude_mmproj: bool = False, only_mmproj: bool = False) -> List[str]:
    """Scan all LLM search directories for .gguf (or .bin for LoRAs) files."""
    found: List[str] = []
    seen = set()
    exts = {".gguf", ".bin"} if subdir == "loras" else {".gguf"}

    for base_dir in _get_llm_search_dirs():
        root = base_dir / subdir if subdir else base_dir
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            # Skip loras subdirectory when scanning base models
            if subdir is None and "loras" in [p.lower() for p in path.relative_to(root).parts[:-1]]:
                continue
            name_lower = path.name.lower()
            is_mmproj = "mmproj" in name_lower
            if exclude_mmproj and is_mmproj:
                continue
            if only_mmproj and not is_mmproj:
                continue
            rel = path.relative_to(root).as_posix()
            if rel.lower() not in seen:
                seen.add(rel.lower())
                found.append(rel)

    return found


def _resolve_gguf_path(filename: str, subdir: Optional[str] = None) -> Path:
    """Resolve a relative or absolute GGUF filename to an existing Path."""
    p = Path(filename)
    if p.is_absolute() and p.is_file():
        return p

    for base_dir in _get_llm_search_dirs():
        root = base_dir / subdir if subdir else base_dir
        candidate = root / filename
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(d / subdir if subdir else d) for d in _get_llm_search_dirs())
    raise FileNotFoundError(
        f"GGUF file '{filename}' not found. Searched: {searched}"
    )


def _release_vram() -> None:
    """Explicitly reclaim GPU VRAM and yield memory back to ComfyUI."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    if model_management is not None:
        try:
            model_management.soft_empty_cache()
        except Exception:
            pass


def _yield_comfy_vram_before_llm() -> None:
    """Ask ComfyUI to unload diffusion/CLIP models before loading a GGUF LLM."""
    if model_management is not None:
        try:
            model_management.unload_all_models()
            model_management.soft_empty_cache()
        except Exception:
            pass
    _release_vram()


# ---------------------------------------------------------------------------
# Process-level cache (only used when keep_model_loaded=True and
# unload_llm_after_run=False)
# ---------------------------------------------------------------------------

_LOADED_CACHE: Dict[str, Any] = {
    "key": None,
    "llm": None,
}


def _close_cached_llm() -> None:
    llm = _LOADED_CACHE.get("llm")
    if llm is not None:
        try:
            llm.close()
        except Exception:
            pass
    _LOADED_CACHE["llm"] = None
    _LOADED_CACHE["key"] = None
    _release_vram()


# ---------------------------------------------------------------------------
# Chat formatting helpers
# ---------------------------------------------------------------------------

CHAT_FORMATS = [
    "auto",
    "gemma",
    "chatml",
    "llama-3",
    "mistral-instruct",
    "qwen",
    "raw",
]


def _format_manual_prompt(
    chat_format: str, system_prompt: str, user_prompt: str
) -> Tuple[str, List[str]]:
    """Build explicit turn-delimited prompt & stop tokens for manual presets."""
    sys_text = (system_prompt or "").strip()
    usr_text = (user_prompt or "").strip()

    if chat_format == "gemma":
        combined_user = f"{sys_text}\n\n{usr_text}" if sys_text else usr_text
        prompt = (
            f"<start_of_turn>user\n{combined_user}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        return prompt, ["<end_of_turn>", "<start_of_turn>"]

    if chat_format in ("chatml", "qwen"):
        parts = []
        if sys_text:
            parts.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{usr_text}<|im_end|>\n<|im_start|>assistant\n")
        return "".join(parts), ["<|im_end|>", "<|im_start|>"]

    if chat_format == "llama-3":
        parts = ["<|begin_of_text|>"]
        if sys_text:
            parts.append(
                f"<|start_header_id|>system<|end_header_id|>\n\n{sys_text}<|eot_id|>"
            )
        parts.append(
            f"<|start_header_id|>user<|end_header_id|>\n\n{usr_text}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        return "".join(parts), ["<|eot_id|>", "<|end_of_text|>"]

    if chat_format == "mistral-instruct":
        combined = f"{sys_text}\n\n{usr_text}" if sys_text else usr_text
        return f"[INST] {combined} [/INST]", ["</s>", "[INST]"]

    # raw
    combined = f"{sys_text}\n\n{usr_text}" if sys_text else usr_text
    return combined, []


# ---------------------------------------------------------------------------
# ComfyUI Nodes
# ---------------------------------------------------------------------------

class ProseGGUFLoader:
    """
    Lazy GGUF model configuration loader.
    Does not allocate VRAM until ProseGGUFGenerate executes, enabling
    multi-model workflows and deterministic VRAM reclamation.
    """

    @classmethod
    def INPUT_TYPES(cls):
        models = _scan_gguf_files(subdir=None, exclude_mmproj=True)
        if not models:
            models = ["(place .gguf files in models/LLM)"]
        loras = ["None"] + _scan_gguf_files(subdir="loras")
        mmprojs = ["None"] + _scan_gguf_files(subdir=None, only_mmproj=True)

        return {
            "required": {
                "model_name": (models,),
                "n_gpu_layers": ("INT", {"default": -1, "min": -1, "max": 256, "step": 1}),
                "n_ctx": ("INT", {"default": 4096, "min": 256, "max": 131072, "step": 256}),
                "chat_format": (CHAT_FORMATS, {"default": "auto"}),
            },
            "optional": {
                "lora_name": (loras, {"default": "None"}),
                "lora_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "mmproj_name": (mmprojs, {"default": "None"}),
                "n_batch": ("INT", {"default": 512, "min": 32, "max": 4096, "step": 32}),
                "flash_attn": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("PROSE_GGUF_CONFIG",)
    RETURN_NAMES = ("gguf_config",)
    FUNCTION = "configure"
    CATEGORY = "ProseRender/GGUF"

    def configure(
        self,
        model_name: str,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
        chat_format: str = "auto",
        lora_name: str = "None",
        lora_scale: float = 1.0,
        mmproj_name: str = "None",
        n_batch: int = 512,
        flash_attn: bool = True,
    ):
        model_path = _resolve_gguf_path(model_name, subdir=None)
        lora_path = None
        if lora_name and lora_name != "None":
            lora_path = str(_resolve_gguf_path(lora_name, subdir="loras"))
        mmproj_path = None
        if mmproj_name and mmproj_name != "None":
            mmproj_path = str(_resolve_gguf_path(mmproj_name, subdir=None))

        config = {
            "model_name": model_name,
            "model_path": str(model_path),
            "n_gpu_layers": int(n_gpu_layers),
            "n_ctx": int(n_ctx),
            "chat_format": chat_format,
            "lora_name": lora_name,
            "lora_path": lora_path,
            "lora_scale": float(lora_scale),
            "mmproj_name": mmproj_name,
            "mmproj_path": mmproj_path,
            "n_batch": int(n_batch),
            "flash_attn": bool(flash_attn),
        }
        return (config,)


class ProseGGUFModelSwitch:
    """Switch between two GGUF model configs without rebuilding the graph."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "select": ("INT", {"default": 1, "min": 1, "max": 2, "step": 1}),
                "config_1": ("PROSE_GGUF_CONFIG",),
            },
            "optional": {
                "config_2": ("PROSE_GGUF_CONFIG",),
            },
        }

    RETURN_TYPES = ("PROSE_GGUF_CONFIG",)
    RETURN_NAMES = ("gguf_config",)
    FUNCTION = "switch"
    CATEGORY = "ProseRender/GGUF"

    def switch(self, select: int, config_1: Dict[str, Any], config_2: Optional[Dict[str, Any]] = None):
        if select == 2 and config_2 is not None:
            return (config_2,)
        return (config_1,)


class ProsePromptAssembler:
    """
    Assemble static system rules and dynamic storyworld inputs (scene beat,
    character state, POV constraints) into system_prompt and user_prompt.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "system_instructions": ("STRING", {"multiline": True, "default": ""}),
                "scene_beat": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "negative_constraints": ("STRING", {"multiline": True, "default": ""}),
                "character_state": ("STRING", {"multiline": True, "default": ""}),
                "pov_constraints": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("system_prompt", "user_prompt")
    FUNCTION = "assemble"
    CATEGORY = "ProseRender/Prompt"

    def assemble(
        self,
        system_instructions: str,
        scene_beat: str,
        negative_constraints: str = "",
        character_state: str = "",
        pov_constraints: str = "",
    ):
        sys_parts = [s.strip() for s in [system_instructions] if s and s.strip()]
        if negative_constraints and negative_constraints.strip():
            sys_parts.append(f"Negative Constraints:\n{negative_constraints.strip()}")
        system_prompt = "\n\n".join(sys_parts)

        usr_parts: List[str] = []
        if pov_constraints and pov_constraints.strip():
            usr_parts.append(f"POV Constraints:\n{pov_constraints.strip()}")
        if character_state and character_state.strip():
            usr_parts.append(f"Character State:\n{character_state.strip()}")
        if scene_beat and scene_beat.strip():
            usr_parts.append(f"Scene Beat:\n{scene_beat.strip()}")
        user_prompt = "\n\n".join(usr_parts)

        return (system_prompt, user_prompt)


class ProseGGUFGenerate:
    """
    Execute deterministic local GGUF inference via llama-cpp-python with
    automatic VRAM yielding back to ComfyUI.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gguf_config": ("PROSE_GGUF_CONFIG",),
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "user_prompt": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 32768, "step": 16}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 200, "step": 1}),
                "repeat_penalty": ("FLOAT", {"default": 1.1, "min": 1.0, "max": 2.0, "step": 0.05}),
                "unload_llm_after_run": ("BOOLEAN", {"default": True}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "stop_tokens": ("STRING", {"default": "", "multiline": False}),
                "image": ("IMAGE",),
                "image_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prose",)
    FUNCTION = "generate"
    CATEGORY = "ProseRender/GGUF"

    @staticmethod
    def _image_to_data_uri(image: Any = None, image_path: str = "") -> Optional[str]:
        if image is None and not (image_path and image_path.strip()):
            return None
        if Image is None:
            raise RuntimeError("Pillow (PIL) is required for vision image encoding.")

        buf = io.BytesIO()
        if image is not None:
            tensor = image
            if hasattr(tensor, "detach"):
                tensor = tensor.detach().cpu().numpy()
            if np is not None:
                arr = np.asarray(tensor)
                if arr.ndim == 4:
                    arr = arr[0]
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                pil_img = Image.fromarray(arr).convert("RGB")
                pil_img.save(buf, format="PNG")
            else:
                raise RuntimeError("NumPy is required to convert ComfyUI IMAGE tensors.")
        else:
            resolved = _resolve_repo_path(image_path.strip())
            if not resolved.is_file():
                raise FileNotFoundError(f"Vision image not found: {resolved}")
            with Image.open(resolved) as pil_img:
                pil_img.convert("RGB").save(buf, format="PNG")

        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    @staticmethod
    def _build_vision_chat_handler(gguf_config: Dict[str, Any]):
        mmproj_path = gguf_config.get("mmproj_path")
        if not mmproj_path:
            return None

        import llama_cpp.llama_chat_format as cf

        name_hint = f"{gguf_config.get('model_name', '')} {gguf_config.get('mmproj_name', '')}".lower()
        use_gpu = int(gguf_config.get("n_gpu_layers", -1)) != 0

        if "gemma-4" in name_hint or "gemma4" in name_hint:
            handler_cls = getattr(cf, "Gemma4ChatHandler", None) or getattr(cf, "Gemma3ChatHandler", None)
        elif "gemma" in name_hint:
            handler_cls = getattr(cf, "Gemma3ChatHandler", None)
        elif "qwen3" in name_hint:
            handler_cls = getattr(cf, "Qwen3VLChatHandler", None)
        elif "qwen2" in name_hint:
            handler_cls = getattr(cf, "Qwen25VLChatHandler", None)
        else:
            handler_cls = getattr(cf, "MTMDChatHandler", None)

        if handler_cls is None:
            handler_cls = getattr(cf, "MTMDChatHandler", None) or getattr(cf, "Llava15ChatHandler", None)
        if handler_cls is None:
            raise RuntimeError("No multimodal chat handler found in installed llama-cpp-python.")

        try:
            return handler_cls(mmproj_path=mmproj_path, verbose=False, use_gpu=use_gpu)
        except TypeError:
            return handler_cls(clip_model_path=mmproj_path, verbose=False)

    def generate(
        self,
        gguf_config: Dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        seed: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repeat_penalty: float,
        unload_llm_after_run: bool = True,
        keep_model_loaded: bool = False,
        stop_tokens: str = "",
        image: Any = None,
        image_path: str = "",
    ):
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed in ComfyUI's Python environment. "
                "Run start.bat or install a CUDA wheel matching your PyTorch CUDA version."
            ) from exc

        data_uri = self._image_to_data_uri(image=image, image_path=image_path)
        has_vision = data_uri is not None
        if has_vision and not gguf_config.get("mmproj_path"):
            raise RuntimeError(
                "An image was provided to ProseGGUFGenerate, but mmproj_name is set to 'None' on ProseGGUFLoader."
            )

        should_unload = bool(unload_llm_after_run) or not bool(keep_model_loaded)
        cache_key = (
            gguf_config["model_path"],
            gguf_config["n_gpu_layers"],
            gguf_config["n_ctx"],
            gguf_config.get("lora_path"),
            gguf_config.get("lora_scale"),
            gguf_config.get("mmproj_path") if has_vision else None,
            gguf_config.get("n_batch"),
            gguf_config.get("flash_attn"),
        )

        llm = None
        chat_handler = None
        reused_cache = False

        try:
            if not should_unload and _LOADED_CACHE["key"] == cache_key and _LOADED_CACHE["llm"] is not None:
                llm = _LOADED_CACHE["llm"]
                reused_cache = True
            else:
                _close_cached_llm()
                _yield_comfy_vram_before_llm()

                llama_kwargs: Dict[str, Any] = {
                    "model_path": gguf_config["model_path"],
                    "n_gpu_layers": gguf_config["n_gpu_layers"],
                    "n_ctx": gguf_config["n_ctx"],
                    "n_batch": gguf_config.get("n_batch", 512),
                    "seed": int(seed),
                    "flash_attn": gguf_config.get("flash_attn", True),
                    "verbose": False,
                }
                if gguf_config.get("lora_path"):
                    llama_kwargs["lora_path"] = gguf_config["lora_path"]
                    llama_kwargs["lora_scale"] = gguf_config.get("lora_scale", 1.0)
                if has_vision:
                    chat_handler = self._build_vision_chat_handler(gguf_config)
                    llama_kwargs["chat_handler"] = chat_handler

                llm = Llama(**llama_kwargs)
                if not should_unload:
                    _LOADED_CACHE["key"] = cache_key
                    _LOADED_CACHE["llm"] = llm

            extra_stops = [s.strip() for s in (stop_tokens or "").split(",") if s.strip()]
            chat_format = gguf_config.get("chat_format", "auto")

            if has_vision:
                messages: List[Dict[str, Any]] = []
                if system_prompt and system_prompt.strip():
                    messages.append({"role": "system", "content": system_prompt.strip()})
                prompt_text = (user_prompt or "Describe this image in vivid visual detail.").strip()
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_uri}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                )
                result = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    repeat_penalty=float(repeat_penalty),
                    seed=int(seed),
                    stop=extra_stops if extra_stops else None,
                )
                text = result["choices"][0]["message"]["content"] or ""
            elif chat_format == "auto":
                messages = []
                if system_prompt and system_prompt.strip():
                    messages.append({"role": "system", "content": system_prompt.strip()})
                messages.append({"role": "user", "content": (user_prompt or "").strip()})

                result = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    repeat_penalty=float(repeat_penalty),
                    seed=int(seed),
                    stop=extra_stops if extra_stops else None,
                )
                text = result["choices"][0]["message"]["content"] or ""
            else:
                prompt, preset_stops = _format_manual_prompt(chat_format, system_prompt, user_prompt)
                all_stops = list(dict.fromkeys(preset_stops + extra_stops))
                result = llm.create_completion(
                    prompt=prompt,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    repeat_penalty=float(repeat_penalty),
                    seed=int(seed),
                    stop=all_stops if all_stops else None,
                )
                text = result["choices"][0]["text"] or ""

            return (text.strip(),)

        finally:
            if should_unload:
                if llm is not None and not reused_cache:
                    try:
                        llm.close()
                    except Exception:
                        pass
                    del llm
                if chat_handler is not None:
                    try:
                        if hasattr(chat_handler, "close"):
                            chat_handler.close()
                    except Exception:
                        pass
                    del chat_handler
                _close_cached_llm()


class ProseTextOutput:
    """
    OUTPUT_NODE that records generated prose into ComfyUI's /history/{prompt_id}
    payload (under outputs[node_id]['text']) and optionally writes it to disk.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "save_to_file": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "prose"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "capture"
    OUTPUT_NODE = True
    CATEGORY = "ProseRender/Output"

    def capture(self, text: str, save_to_file: bool = False, filename_prefix: str = "prose"):
        saved_path = ""
        if save_to_file:
            out_dir = Path(folder_paths.get_output_directory()) if folder_paths is not None else Path("output")
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_file = out_dir / f"{filename_prefix}_{ts}.txt"
            out_file.write_text(text, encoding="utf-8")
            saved_path = str(out_file)

        ui_payload: Dict[str, Any] = {"text": [text]}
        if saved_path:
            ui_payload["saved_path"] = [saved_path]

        return {"ui": ui_payload, "result": (text,)}


def _resolve_repo_path(rel_or_abs: str) -> Path:
    """Resolve a path relative to the repository root when not absolute."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p

    env_root = os.environ.get("PROSE_RENDER_ROOT")
    if env_root:
        candidate = (Path(env_root) / p).resolve()
        if candidate.exists():
            return candidate

    here = Path(__file__).resolve()
    # 1. Prefer any ancestor where the target path actually exists
    for parent in here.parents:
        candidate = parent / p
        if candidate.exists():
            return candidate.resolve()

    # 2. Otherwise prefer the repo root containing start.bat (skipping nested ComfyUI/.git)
    for parent in here.parents:
        if (parent / "start.bat").exists():
            return (parent / p).resolve()

    # 3. Fallback to outermost .git or cwd
    for parent in here.parents:
        if (parent / ".git").exists():
            return (parent / p).resolve()

    return p.resolve()


def _resolve_artifact_dir(output_dir: str) -> Path:
    """Resolve artifact directory relative to repo root when not absolute."""
    p = Path(output_dir)
    if p.is_absolute():
        return p

    env_dir = os.environ.get("PROSE_RENDER_ARTIFACT_DIR")
    if env_dir and output_dir.strip().rstrip("/\\").lower() == "artifact":
        return Path(env_dir)

    return _resolve_repo_path(output_dir)


class ProseLoadImagePath:
    """
    Load an image from any repo-relative or absolute file path (e.g. data/image/000.png)
    as a standard ComfyUI IMAGE tensor [1, H, W, 3] float32 in [0, 1].
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_path": ("STRING", {"default": "data/image/000.png", "multiline": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "resolved_path")
    FUNCTION = "load_image"
    CATEGORY = "ProseRender/Vision"

    def load_image(self, image_path: str):
        if Image is None or np is None or torch is None:
            raise RuntimeError("Pillow, NumPy, and PyTorch are required to load images.")
        resolved = _resolve_repo_path(image_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Image file not found: {resolved}")
        with Image.open(resolved) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr)[None, ...]
        return (tensor, str(resolved))


def _next_padded_json_path(directory: Path, zero_pad: int = 3) -> Tuple[Path, str]:
    """Find the next sequential zero-padded NNN.json filename in directory."""
    directory.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(r"^(\d+)\.json$")
    max_idx = -1
    for entry in directory.iterdir():
        if entry.is_file():
            m = pattern.match(entry.name)
            if m:
                idx = int(m.group(1))
                if idx > max_idx:
                    max_idx = idx
    next_idx = max_idx + 1
    index_str = str(next_idx).zfill(max(1, int(zero_pad)))
    return directory / f"{index_str}.json", index_str


def _parse_visual_prose_json(raw_text: str) -> Dict[str, Any]:
    """Parse LLM JSON output (stripping markdown fences) or wrap raw prose."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else cleaned

    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    return {
        "title": "Untitled Scene",
        "prose": cleaned,
        "scene": {
            "setting": "",
            "time_of_day": "",
            "weather_atmosphere": "",
        },
        "subjects": [],
        "visual_direction": {
            "composition": "",
            "camera": "",
            "lighting": "",
            "color_palette": [],
            "textures_materials": [],
        },
        "conditioning_prompt": {
            "positive": cleaned,
            "negative": "",
        },
    }


def _inspect_conditioning(conditioning: Any) -> Dict[str, Any]:
    """Extract lightweight metadata from a ComfyUI CONDITIONING object."""
    if not conditioning:
        return {"encoded": False}
    try:
        first = conditioning[0]
        tensor = first[0] if isinstance(first, (list, tuple)) and first else first
        shape = list(tensor.shape) if hasattr(tensor, "shape") else None
        dtype = str(tensor.dtype) if hasattr(tensor, "dtype") else None
        return {
            "encoded": True,
            "tensor_shape": shape,
            "dtype": dtype,
        }
    except Exception:
        return {"encoded": True}


class ProseArtifactJsonOutput:
    """
    OUTPUT_NODE that formats Gemma visually descriptive prose (and optional Qwen
    conditioning metadata) as a structured JSON object and writes it to a
    zero-padded sequential index file (e.g. artifact/000.json, 001.json, ...).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "output_dir": ("STRING", {"default": "artifact"}),
                "zero_pad": ("INT", {"default": 3, "min": 1, "max": 8, "step": 1}),
            },
            "optional": {
                "qwen_conditioning": ("CONDITIONING",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("json_text", "saved_path")
    FUNCTION = "save_artifact"
    OUTPUT_NODE = True
    CATEGORY = "ProseRender/Output"

    def save_artifact(
        self,
        text: str,
        output_dir: str = "artifact",
        zero_pad: int = 3,
        qwen_conditioning: Any = None,
    ):
        target_dir = _resolve_artifact_dir(output_dir)
        out_path, index_str = _next_padded_json_path(target_dir, zero_pad=zero_pad)

        visual_prose = _parse_visual_prose_json(text)
        document = {
            "index": index_str,
            "schema": "visual-prose/v1",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "visual_prose": visual_prose,
            "qwen_encoding": _inspect_conditioning(qwen_conditioning),
        }

        json_str = json.dumps(document, indent=2, ensure_ascii=False)
        out_path.write_text(json_str + "\n", encoding="utf-8")

        return {
            "ui": {"text": [json_str], "saved_path": [str(out_path)]},
            "result": (json_str, str(out_path)),
        }


class ProseLoadSourceJsonDir:
    """
    Load all *.json files from a repo-relative or absolute directory (e.g. source/)
    and serialize them into a single prompt-ready context string so the LLM has
    complete visibility into every source JSON data object.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_dir": ("STRING", {"default": "source", "multiline": False}),
            }
        }

    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("source_context", "file_count", "source_files_json")
    FUNCTION = "load_sources"
    CATEGORY = "ProseRender/Prompt"

    def load_sources(self, source_dir: str = "source"):
        resolved_dir = _resolve_repo_path(source_dir)
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {resolved_dir}")

        json_files = sorted(p for p in resolved_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json")
        if not json_files:
            raise FileNotFoundError(f"No .json files found in source directory: {resolved_dir}")

        sections: List[str] = []
        filenames: List[str] = []
        total = len(json_files)
        for idx, path in enumerate(json_files, start=1):
            filenames.append(path.name)
            raw = path.read_text(encoding="utf-8", errors="replace").strip()
            try:
                parsed = json.loads(raw)
                body = json.dumps(parsed, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                body = raw
            sections.append(f"=== CHRONOLOGICAL BEAT {idx} OF {total} (SOURCE FILE: {path.name}) ===\n{body}")

        combined = "\n\n".join(sections)
        return (combined, len(filenames), json.dumps(filenames))


class ProseChapterArtifactJsonOutput:
    """
    OUTPUT_NODE that packages a generated Pulp Thriller chapter into a structured
    JSON object containing a list of all lines of prose generated (prose_lines),
    word/line counts, source file manifest, and Qwen conditioning metadata,
    saving it to a 3-zero-padded sequential index file in artifact/ (000.json, ...).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "output_dir": ("STRING", {"default": "artifact"}),
                "zero_pad": ("INT", {"default": 3, "min": 1, "max": 8, "step": 1}),
                "min_words": ("INT", {"default": 2200, "min": 1, "max": 50000, "step": 100}),
                "max_words": ("INT", {"default": 3300, "min": 1, "max": 50000, "step": 100}),
            },
            "optional": {
                "qwen_conditioning": ("CONDITIONING",),
                "source_files_json": ("STRING", {"default": "[]", "forceInput": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("json_text", "saved_path")
    FUNCTION = "save_chapter_artifact"
    OUTPUT_NODE = True
    CATEGORY = "ProseRender/Output"

    def save_chapter_artifact(
        self,
        text: str,
        output_dir: str = "artifact",
        zero_pad: int = 3,
        min_words: int = 2200,
        max_words: int = 3300,
        qwen_conditioning: Any = None,
        source_files_json: str = "[]",
    ):
        target_dir = _resolve_artifact_dir(output_dir)
        out_path, index_str = _next_padded_json_path(target_dir, zero_pad=zero_pad)

        cleaned = (text or "").strip()
        prose_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        word_count = len(cleaned.split())

        title = "Untitled Chapter"
        if prose_lines:
            first_line = prose_lines[0].lstrip("#").strip()
            if len(first_line) <= 120 and (
                prose_lines[0].startswith("#")
                or first_line.lower().startswith("chapter ")
            ):
                title = first_line

        try:
            source_files = json.loads(source_files_json) if source_files_json else []
            if not isinstance(source_files, list):
                source_files = []
        except json.JSONDecodeError:
            source_files = []

        document = {
            "index": index_str,
            "schema": "chapter-prose/v1",
            "genre": "Pulp Thriller",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "title": title,
            "word_count": word_count,
            "target_word_range": [int(min_words), int(max_words)],
            "within_target_range": int(min_words) <= word_count <= int(max_words),
            "line_count": len(prose_lines),
            "source_files": source_files,
            "prose_lines": prose_lines,
            "qwen_encoding": _inspect_conditioning(qwen_conditioning),
        }

        json_str = json.dumps(document, indent=2, ensure_ascii=False)
        out_path.write_text(json_str + "\n", encoding="utf-8")

        return {
            "ui": {"text": [json_str], "saved_path": [str(out_path)]},
            "result": (json_str, str(out_path)),
        }


NODE_CLASS_MAPPINGS = {
    "ProseGGUFLoader": ProseGGUFLoader,
    "ProseGGUFModelSwitch": ProseGGUFModelSwitch,
    "ProsePromptAssembler": ProsePromptAssembler,
    "ProseLoadSourceJsonDir": ProseLoadSourceJsonDir,
    "ProseGGUFGenerate": ProseGGUFGenerate,
    "ProseLoadImagePath": ProseLoadImagePath,
    "ProseTextOutput": ProseTextOutput,
    "ProseArtifactJsonOutput": ProseArtifactJsonOutput,
    "ProseChapterArtifactJsonOutput": ProseChapterArtifactJsonOutput,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ProseGGUFLoader": "Prose Render: GGUF Model Loader",
    "ProseGGUFModelSwitch": "Prose Render: Model Config Switch",
    "ProsePromptAssembler": "Prose Render: Prompt Assembler",
    "ProseLoadSourceJsonDir": "Prose Render: Load Source JSON Directory",
    "ProseGGUFGenerate": "Prose Render: GGUF Text Generator",
    "ProseLoadImagePath": "Prose Render: Load Image From Path",
    "ProseTextOutput": "Prose Render: Text Output",
    "ProseArtifactJsonOutput": "Prose Render: Artifact JSON Output",
    "ProseChapterArtifactJsonOutput": "Prose Render: Chapter Artifact JSON Output",
}
