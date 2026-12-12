import base64
import gc
import io
import json
import os
import re
import subprocess
import time
import wave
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
                "asset_template": ("STRING", {"multiline": True, "default": ""}),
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
        asset_template: str = "",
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
        if asset_template and asset_template.strip():
            usr_parts.append(
                "FORMAT REFERENCE ONLY (DO NOT REVIEW, CRITIQUE, OR COPY ITS STORY — "
                "COPY ONLY ITS PAGE/PANEL STRUCTURE AND MARKDOWN FORMAT):\n"
                f"{asset_template.strip()}"
            )
        if scene_beat and scene_beat.strip():
            usr_parts.append(f"SOURCE MATERIAL TO ADAPT:\n{scene_beat.strip()}")
        if asset_template and asset_template.strip():
            usr_parts.append(
                "EXECUTION DIRECTIVE: Do NOT review, praise, or critique the format reference above. "
                "Write the brand-new 6-page Pulp Thriller graphic novel script NOW using the SOURCE MATERIAL TO ADAPT "
                "and following the exact Markdown page/panel format (---, Title, **THEME:**, **LOGLINE:**, "
                "**PAGE 1 (Splash Page)** through **PAGE 6**, **PANEL N**, **Setting:**, **Visuals:**, "
                "**CAPTION:**, character dialogue, **SFX:**, and **FINAL CAPTION:**). "
                "Start your very first line with `---`."
            )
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
                "audio_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prose",)
    FUNCTION = "generate"
    CATEGORY = "ProseRender/GGUF"

    @staticmethod
    def _extract_wav_b64(audio_path: str, sample_rate: int = 16000) -> Optional[str]:
        if not (audio_path and audio_path.strip()):
            return None
        resolved = _resolve_repo_path(audio_path.strip())
        if not resolved.is_file():
            raise FileNotFoundError(f"Audio/media file not found: {resolved}")

        if resolved.suffix.lower() == ".wav":
            return base64.b64encode(resolved.read_bytes()).decode("ascii")

        # Primary: PyAV (bundled FFmpeg C libraries, no external ffmpeg.exe needed)
        try:
            import av

            resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
            pcm_chunks: List[bytes] = []
            with av.open(str(resolved)) as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                if not audio_streams:
                    raise RuntimeError(f"No audio track found in media file: {resolved}")
                stream = audio_streams[0]
                for frame in container.decode(stream):
                    for resampled in resampler.resample(frame):
                        pcm_chunks.append(resampled.to_ndarray().tobytes())
                for resampled in resampler.resample(None):
                    pcm_chunks.append(resampled.to_ndarray().tobytes())

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(b"".join(pcm_chunks))
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except ImportError:
            pass

        # Fallback: system ffmpeg CLI
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(resolved),
                "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "wav", "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(
                f"Failed to extract WAV audio from {resolved} (PyAV not installed and ffmpeg failed): "
                f"{proc.stderr.decode('utf-8', errors='replace')[:400]}"
            )
        return base64.b64encode(proc.stdout).decode("ascii")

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

        if "flamingo" in name_hint or "audio" in name_hint:
            handler_cls = getattr(cf, "MTMDChatHandler", None) or getattr(cf, "GenericMTMDChatHandler", None)
            # Keep the 1.23 GB audio encoder in system RAM so all 28 Q4_K_M decoder layers
            # stay 100% resident in 6 GB VRAM (eliminates WDDM PCIe paging during token generation).
            use_gpu = False
        elif "gemma-4" in name_hint or "gemma4" in name_hint:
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
        audio_path: str = "",
    ):
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed in ComfyUI's Python environment. "
                "Run start.bat or install a CUDA wheel matching your PyTorch CUDA version."
            ) from exc

        data_uri = self._image_to_data_uri(image=image, image_path=image_path)
        audio_b64 = self._extract_wav_b64(audio_path=audio_path)
        has_vision = data_uri is not None
        has_audio = audio_b64 is not None
        has_multimodal = has_vision or has_audio
        if has_multimodal and not gguf_config.get("mmproj_path"):
            raise RuntimeError(
                "Media (image/audio) was provided to ProseGGUFGenerate, but mmproj_name is set to 'None' on ProseGGUFLoader."
            )

        should_unload = bool(unload_llm_after_run) or not bool(keep_model_loaded)
        cache_key = (
            gguf_config["model_path"],
            gguf_config["n_gpu_layers"],
            gguf_config["n_ctx"],
            gguf_config.get("lora_path"),
            gguf_config.get("lora_scale"),
            gguf_config.get("mmproj_path") if has_multimodal else None,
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
                if has_multimodal:
                    chat_handler = self._build_vision_chat_handler(gguf_config)
                    llama_kwargs["chat_handler"] = chat_handler

                llm = Llama(**llama_kwargs)
                if not should_unload:
                    _LOADED_CACHE["key"] = cache_key
                    _LOADED_CACHE["llm"] = llm

            extra_stops = [s.strip() for s in (stop_tokens or "").split(",") if s.strip()]
            chat_format = gguf_config.get("chat_format", "auto")

            if has_multimodal:
                messages: List[Dict[str, Any]] = []
                if system_prompt and system_prompt.strip():
                    messages.append({"role": "system", "content": system_prompt.strip()})
                content_parts: List[Dict[str, Any]] = []
                if has_vision:
                    content_parts.append({"type": "image_url", "image_url": {"url": data_uri}})
                if has_audio:
                    content_parts.append(
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
                    )
                default_prompt = (
                    "Describe this audio in detail." if has_audio and not has_vision
                    else "Describe this image in vivid visual detail."
                )
                prompt_text = (user_prompt or default_prompt).strip()
                content_parts.append({"type": "text", "text": prompt_text})
                messages.append({"role": "user", "content": content_parts})
                try:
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
                except ValueError as exc:
                    m = re.search(r"Requested tokens \((\d+)\) exceed context window of (\d+)", str(exc))
                    if not m:
                        raise
                    req_tok, ctx_win = int(m.group(1)), int(m.group(2))
                    overflow = req_tok - ctx_win
                    clamped = max(128, int(max_tokens) - overflow - 16)
                    result = llm.create_chat_completion(
                        messages=messages,
                        max_tokens=clamped,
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

                try:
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
                except ValueError as exc:
                    m = re.search(r"Requested tokens \((\d+)\) exceed context window of (\d+)", str(exc))
                    if not m:
                        raise
                    req_tok, ctx_win = int(m.group(1)), int(m.group(2))
                    overflow = req_tok - ctx_win
                    clamped = max(128, int(max_tokens) - overflow - 16)
                    result = llm.create_chat_completion(
                        messages=messages,
                        max_tokens=clamped,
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


class ProseLoadImagesDir:
    """
    Scan a repo-relative or absolute directory (e.g. images/) for image files
    and emit ComfyUI list outputs (OUTPUT_IS_LIST = (True, True)) so downstream
    vision generation and artifact output nodes automatically loop over every
    image in the directory.
    """

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images_dir": ("STRING", {"default": "images", "multiline": False}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("image_path", "filename")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "list_images"
    CATEGORY = "ProseRender/Vision"

    def list_images(self, images_dir: str = "images"):
        resolved_dir = _resolve_repo_path(images_dir)
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Images directory not found: {resolved_dir}")

        files = sorted(
            p for p in resolved_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.IMAGE_EXTS
        )
        if not files:
            raise FileNotFoundError(f"No image files found in directory: {resolved_dir}")

        return ([str(p.resolve()) for p in files], [p.name for p in files])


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
                "source_image": ("STRING", {"default": "", "forceInput": False}),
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
        source_image: str = "",
    ):
        target_dir = _resolve_artifact_dir(output_dir)
        out_path, index_str = _next_padded_json_path(target_dir, zero_pad=zero_pad)

        visual_prose = _parse_visual_prose_json(text)
        document: Dict[str, Any] = {
            "index": index_str,
            "schema": "visual-prose/v1",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if source_image and source_image.strip():
            document["source_image"] = source_image.strip()
        document["visual_prose"] = visual_prose
        document["qwen_encoding"] = _inspect_conditioning(qwen_conditioning)

        json_str = json.dumps(document, indent=2, ensure_ascii=False)
        out_path.write_text(json_str + "\n", encoding="utf-8")

        return {
            "ui": {"text": [json_str], "saved_path": [str(out_path)]},
            "result": (json_str, str(out_path)),
        }


def _strip_comic_script_to_skeleton(markdown_text: str) -> str:
    """
    Extract ONLY the structural page/panel layout skeleton from a comic script
    markdown file (removing all example characters, lore, and story prose so
    small LLMs never copy the example story instead of source/*.json).
    """
    out: List[str] = [
        "---",
        "**[ISSUE TITLE DERIVED FROM SOURCE MATERIAL] - Issue #1**",
        "**THEME:** [Derived from Source Material]",
        "**LOGLINE:** [One-sentence summary of the Source Material beats in sequential order]",
        "---",
    ]
    page_re = re.compile(r"^\*{0,2}\s*(PAGE\s+\d+[^*]*)\*{0,2}\s*$", re.IGNORECASE)
    panel_re = re.compile(r"^\*{0,2}\s*(PANEL\s+\d+[^*]*)\*{0,2}\s*$", re.IGNORECASE)

    for raw_line in (markdown_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        pm = page_re.match(line)
        if pm:
            out.append("")
            out.append("---")
            out.append(f"**{pm.group(1).strip()}**")
            continue
        pnm = panel_re.match(line)
        if pnm:
            out.append(f"**{pnm.group(1).strip()}**")
            out.append("**Setting:** [Location & time grounded in the current Source Beat]")
            out.append("**Visuals:** [Concrete visual action & sensory details from the current Source Beat]")
            out.append("**CAPTION (Narrative):** [Terse pulp thriller narration for this beat]")
            continue
        if line.upper().startswith("**SFX"):
            out.append("**SFX:** [Sound effect grounded in this beat]")
        elif line.upper().startswith("**FINAL CAPTION"):
            out.append("**FINAL CAPTION:** **[Cliffhanger closing line grounded in the final Source Beat]**")

    return "\n".join(out).strip()


class ProseLoadTextFile:
    """
    Load a text or markdown asset file (e.g. data/asset/000.comic-panels.md)
    relative to the repository root so workflows can remap source material
    onto reusable structural templates.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "data/asset/000.comic-panels.md", "multiline": False}),
            },
            "optional": {
                "strip_story_to_skeleton": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "resolved_path")
    FUNCTION = "load_text"
    CATEGORY = "ProseRender/Prompt"

    @classmethod
    def IS_CHANGED(cls, file_path: str = "data/asset/000.comic-panels.md", strip_story_to_skeleton: bool = False):
        resolved = _resolve_repo_path(file_path)
        if resolved.is_file():
            st = resolved.stat()
            return f"{resolved}:{st.st_mtime_ns}:{st.st_size}:{strip_story_to_skeleton}"
        return float("nan")

    def load_text(self, file_path: str = "data/asset/000.comic-panels.md", strip_story_to_skeleton: bool = False):
        resolved = _resolve_repo_path(file_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Asset text file not found: {resolved}")
        content = resolved.read_text(encoding="utf-8", errors="replace").strip()
        if strip_story_to_skeleton:
            content = _strip_comic_script_to_skeleton(content)
        return (content, str(resolved))


def _extract_source_beat_summary(parsed: Any, fallback_raw: str) -> str:
    """Extract the primary prose/beat text from a source JSON object."""
    if isinstance(parsed, dict):
        vp = parsed.get("visual_prose")
        if isinstance(vp, dict) and isinstance(vp.get("prose"), str) and vp["prose"].strip():
            return vp["prose"].strip()
        for key in ("prose", "beat", "scene_beat", "text", "description", "summary"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return fallback_raw.strip()


def _compact_source_json(parsed: Any, fallback_raw: str) -> str:
    """Serialize a source JSON object compactly, dropping non-narrative boilerplate."""
    if not isinstance(parsed, dict):
        return fallback_raw.strip()
    drop_keys = {"schema", "created_at", "qwen_encoding", "index"}
    cleaned = {k: v for k, v in parsed.items() if k not in drop_keys}
    return json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False)


class ProseLoadSourceJsonDir:
    """
    Load all *.json files from a repo-relative or absolute directory (e.g. source/)
    and serialize them compactly into a prompt-ready context string so the LLM has
    complete visibility into every source JSON data object in chronological order
    without wasting context window tokens on indentation or metadata boilerplate.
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

        beat_manifest: List[str] = [
            "=== MANDATORY SEQUENTIAL SOURCE BEATS (MUST APPEAR IN THIS EXACT ORDER) ==="
        ]
        sections: List[str] = []
        filenames: List[str] = []
        total = len(json_files)
        for idx, path in enumerate(json_files, start=1):
            filenames.append(path.name)
            raw = path.read_text(encoding="utf-8", errors="replace").strip()
            try:
                parsed = json.loads(raw)
                body = _compact_source_json(parsed, raw)
            except json.JSONDecodeError:
                parsed = None
                body = raw
            beat_text = _extract_source_beat_summary(parsed, raw)
            short_beat = beat_text if len(beat_text) <= 200 else (beat_text[:197].rstrip() + "...")
            beat_manifest.append(f"BEAT {idx} ({path.name}): {short_beat}")
            sections.append(f"=== CHRONOLOGICAL BEAT {idx} OF {total} (SOURCE FILE: {path.name}) ===\n{body}")

        combined = "\n".join(beat_manifest) + "\n\n" + "\n\n".join(sections)
        return (combined, len(filenames), json.dumps(filenames))


def _extract_panels(prose_lines: List[str]) -> List[Dict[str, Any]]:
    """Parse **PAGE N** and **PANEL M** sections from a comic script into structured panel objects."""
    panels: List[Dict[str, Any]] = []
    current_page: Optional[int] = None
    current_panel: Optional[Dict[str, Any]] = None

    page_re = re.compile(r"^\*{0,2}\s*PAGE\s+(\d+)\b", re.IGNORECASE)
    panel_re = re.compile(r"^\*{0,2}\s*PANEL\s+(\d+)\b", re.IGNORECASE)

    for line in prose_lines:
        pm = page_re.match(line)
        if pm:
            current_page = int(pm.group(1))
            continue

        pnm = panel_re.match(line)
        if pnm:
            if current_panel is not None:
                panels.append(current_panel)
            current_panel = {
                "page": current_page if current_page is not None else 1,
                "panel": int(pnm.group(1)),
                "header": line,
                "lines": [],
            }
            continue

        if current_panel is not None:
            current_panel["lines"].append(line)

    if current_panel is not None:
        panels.append(current_panel)

    return panels


def _parse_critique_json(raw_text: str) -> Dict[str, Any]:
    """Parse critic LLM JSON output, guaranteeing a floating-point source_value_score in [0.0, 1.0]."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else cleaned
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    parsed: Optional[Dict[str, Any]] = None
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            parsed = obj
    except json.JSONDecodeError:
        parsed = None

    def _to_float_score(val: Any) -> Optional[float]:
        try:
            f = float(val)
            if f > 1.0 and f <= 10.0:
                f = f / 10.0
            elif f > 10.0 and f <= 100.0:
                f = f / 100.0
            return round(max(0.0, min(1.0, f)), 4)
        except (TypeError, ValueError):
            return None

    if parsed is not None:
        score = None
        for key in ("source_value_score", "source_fidelity_score", "score", "rating"):
            if key in parsed:
                score = _to_float_score(parsed[key])
                if score is not None:
                    break
        if score is None:
            score = 0.0
        result = dict(parsed)
        result["source_value_score"] = float(score)
        return result

    # Fallback: try to extract a floating-point score from plain critique text
    score_match = re.search(r"(?:score|rating|value)[^\d]{0,16}(\d+(?:\.\d+)?)", cleaned, flags=re.IGNORECASE)
    score = _to_float_score(score_match.group(1)) if score_match else 0.0
    return {
        "source_value_score": float(score if score is not None else 0.0),
        "summary": cleaned,
        "strengths": [],
        "suggestions": [],
        "panel_notes": [],
    }


_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "it", "its", "this", "that", "these", "those", "he", "she",
    "they", "we", "you", "i", "his", "her", "their", "my", "our", "your", "into",
    "onto", "out", "up", "down", "over", "under", "then", "back",
}


def _extract_beat_tokens(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9']+", (text or "").lower())
    filtered = [w.strip("'") for w in words if len(w.strip("'")) >= 2 and w.strip("'") not in _STOPWORDS]
    return filtered if filtered else [w.strip("'") for w in words if w.strip("'")]


def _find_token_pos(token: str, lower_text: str, start_pos: int = 0) -> int:
    """Return earliest match index >= start_pos (or -1) for a token or its inflection."""
    patterns = [rf"\b{re.escape(token)}"]
    if len(token) >= 5 and token.endswith("e"):
        patterns.append(rf"\b{re.escape(token[:-1])}(?:e|ed|ing|es|er)\b")
    for pat in patterns:
        m = re.search(pat, lower_text[start_pos:])
        if m:
            return start_pos + m.start()
    return -1


def _compute_deterministic_source_fidelity(generated_text: str, source_context: str) -> Optional[Dict[str, Any]]:
    """
    Deterministically measure how closely generated_text reflects the sequential
    beats in source_context (term coverage, beat recall, and chronological order).
    """
    if not source_context or not source_context.strip():
        return None

    beat_re = re.compile(r"^BEAT\s+(\d+)\s+\(([^)]+)\):\s*(.+)$")
    beats: List[Tuple[int, str, str]] = []
    for line in source_context.splitlines():
        m = beat_re.match(line.strip())
        if m:
            beats.append((int(m.group(1)), m.group(2).strip(), m.group(3).strip()))

    if not beats:
        return None

    lower_gen = (generated_text or "").lower()
    matched_beats: List[str] = []
    missing_beats: List[str] = []
    beat_ratios: List[float] = []
    ordered_positions: List[int] = []
    cursor = 0
    in_order_count = 0

    for idx, fname, beat_text in beats:
        tokens = _extract_beat_tokens(beat_text)
        if not tokens:
            continue

        # Check overall presence anywhere in generated text
        any_positions = [_find_token_pos(t, lower_gen, 0) for t in tokens]
        matched_count = sum(1 for p in any_positions if p >= 0)
        ratio = matched_count / len(tokens)
        beat_ratios.append(ratio)

        label = f"BEAT {idx} ({fname}): {beat_text}"
        if ratio >= 0.6:
            matched_beats.append(label)
            # Check sequential order relative to previous matched beat
            seq_positions = [_find_token_pos(t, lower_gen, cursor) for t in tokens]
            valid_seq = [p for p in seq_positions if p >= 0]
            if len(valid_seq) >= max(1, int(round(0.6 * len(tokens)))):
                in_order_count += 1
                pos = min(valid_seq)
                ordered_positions.append(pos)
                cursor = pos + 1
            else:
                valid_any = [p for p in any_positions if p >= 0]
                if valid_any:
                    ordered_positions.append(min(valid_any))
        else:
            missing_beats.append(label)

    total_beats = len(beat_ratios)
    if total_beats == 0:
        return None

    term_coverage = sum(beat_ratios) / total_beats
    beat_recall = len(matched_beats) / total_beats
    order_score = (in_order_count / total_beats) if total_beats else 0.0
    det_score = round(0.50 * term_coverage + 0.30 * beat_recall + 0.20 * order_score, 4)

    return {
        "deterministic_source_score": float(det_score),
        "term_coverage": round(term_coverage, 4),
        "beat_recall": round(beat_recall, 4),
        "chronological_order_score": round(order_score, 4),
        "matched_source_beats": matched_beats,
        "missing_source_beats": missing_beats,
    }


class ProseChapterArtifactJsonOutput:
    """
    OUTPUT_NODE that packages a generated Pulp Thriller chapter (or graphic novel
    script + optional critique) into a structured JSON object containing a list
    of all lines of prose generated (prose_lines), parsed panels, critique with
    a floating-point source_value_score grounded in deterministic source-beat
    verification, word/line counts, source file manifest, and Qwen conditioning
    metadata, saving it to a 3-zero-padded sequential index file in artifact/.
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
                "critique_text": ("STRING", {"default": "", "forceInput": False}),
                "source_context": ("STRING", {"default": "", "forceInput": False}),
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
        critique_text: str = "",
        source_context: str = "",
    ):
        target_dir = _resolve_artifact_dir(output_dir)
        out_path, index_str = _next_padded_json_path(target_dir, zero_pad=zero_pad)

        cleaned = (text or "").strip()
        prose_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        word_count = len(cleaned.split())
        panels = _extract_panels(prose_lines)

        title = "Untitled Chapter"
        if prose_lines:
            first_line = prose_lines[0].lstrip("#*- ").rstrip("* ").strip()
            if first_line and len(first_line) <= 120 and (
                prose_lines[0].startswith("#")
                or prose_lines[0].startswith("**")
                or first_line.lower().startswith("chapter ")
            ):
                title = first_line

        try:
            source_files = json.loads(source_files_json) if source_files_json else []
            if not isinstance(source_files, list):
                source_files = []
        except json.JSONDecodeError:
            source_files = []

        document: Dict[str, Any] = {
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
        }

        if panels:
            document["panel_count"] = len(panels)
            document["panels"] = panels

        fidelity = _compute_deterministic_source_fidelity(cleaned, source_context)
        if (critique_text and critique_text.strip()) or fidelity is not None:
            critique_obj = (
                _parse_critique_json(critique_text)
                if (critique_text and critique_text.strip())
                else {
                    "source_value_score": 0.0,
                    "summary": "",
                    "strengths": [],
                    "suggestions": [],
                    "panel_notes": [],
                }
            )
            if fidelity is not None:
                llm_score = float(critique_obj.get("source_value_score", 0.0))
                det_score = float(fidelity["deterministic_source_score"])
                capped_llm = min(llm_score, det_score + 0.10)
                grounded_score = round(0.70 * det_score + 0.30 * capped_llm, 4) if critique_text.strip() else det_score
                critique_obj["llm_critic_score"] = llm_score
                critique_obj.update(fidelity)
                critique_obj["source_value_score"] = float(grounded_score)
            document["critique"] = critique_obj

        document["qwen_encoding"] = _inspect_conditioning(qwen_conditioning)

        json_str = json.dumps(document, indent=2, ensure_ascii=False)
        out_path.write_text(json_str + "\n", encoding="utf-8")

        return {
            "ui": {"text": [json_str], "saved_path": [str(out_path)]},
            "result": (json_str, str(out_path)),
        }


class ProseLoadSoundDir:
    """
    Scan a repo-relative or absolute directory (e.g. sound/) for MP4/audio files
    and emit ComfyUI list outputs (OUTPUT_IS_LIST = (True, True)) so downstream
    Music Flamingo analysis and JSON output nodes automatically process every
    file in the directory.
    """

    MEDIA_EXTS = {".mp4", ".wav", ".mp3", ".flac", ".m4a", ".ogg"}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sound_dir": ("STRING", {"default": "sound", "multiline": False}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("audio_path", "filename")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "list_sounds"
    CATEGORY = "ProseRender/Audio"

    @classmethod
    def IS_CHANGED(cls, sound_dir: str = "sound"):
        resolved_dir = _resolve_repo_path(sound_dir)
        if not resolved_dir.is_dir():
            return float("nan")
        parts = []
        for p in sorted(resolved_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in cls.MEDIA_EXTS:
                st = p.stat()
                parts.append(f"{p.name}:{st.st_mtime_ns}:{st.st_size}")
        return "|".join(parts) if parts else float("nan")

    def list_sounds(self, sound_dir: str = "sound"):
        resolved_dir = _resolve_repo_path(sound_dir)
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Sound directory not found: {resolved_dir}")

        files = sorted(
            p for p in resolved_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.MEDIA_EXTS
        )
        if not files:
            raise FileNotFoundError(f"No MP4/audio files found in directory: {resolved_dir}")

        return ([str(p.resolve()) for p in files], [p.name for p in files])


def _parse_audio_analysis_json(raw_text: str) -> Dict[str, Any]:
    """
    Parse Music Flamingo's two-section output into a structured dictionary
    with (1) acoustic_and_production_grounding and (2) mood_and_narrative_arc.
    Handles direct JSON, labeled key:value sections, and natural musicological
    prose (extracting tempo, key/mode, duration, chords, instruments, and mood).
    """
    cleaned = (raw_text or "").replace("\u202f", " ").replace("\u2011", "-").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else cleaned
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict) and (
            "acoustic_and_production_grounding" in parsed or "mood_and_narrative_arc" in parsed
        ):
            return parsed
    except json.JSONDecodeError:
        pass

    # Parse labeled Key: Value fields if present
    def _extract_label(label_pattern: str) -> str:
        m = re.search(
            rf"(?im)^[\s*\-•]*(?:{label_pattern})\s*[:\-]\s*(.+)$",
            cleaned,
        )
        return m.group(1).strip().strip("*") if m else ""

    tempo_bpm = _extract_label(r"tempo(?:\s*\(bpm\)|\s*/\s*bpm|\s+bpm)?")
    mode_key_feel = _extract_label(r"(?:mode\s*/\s*key|key\s*/\s*mode|key|mode)(?:\s+feel)?")
    chords = _extract_label(r"chords?(?:\s*/\s*harmony)?|harmony|chord\s+progression")
    instruments_raw = _extract_label(r"(?:lead\s+)?instruments?|instrumentation")
    mix_space = _extract_label(r"mix\s+space|mix(?:\s+texture)?|spatial\s+mix")
    production_notes = _extract_label(r"production\s+notes?|production")
    overall_mood = _extract_label(r"overall\s+mood|mood")
    intro = _extract_label(r"intro(?:duction)?")
    body = _extract_label(r"body|development|main\s+section")
    outro = _extract_label(r"outro|ending|resolution")
    narrative_summary = _extract_label(r"narrative\s+summary|narrative\s+arc|summary")

    # Regex fallbacks for natural musicological prose (e.g. Music Flamingo's native style)
    if not tempo_bpm:
        m_bpm = re.search(r"(\d{2,3}(?:\.\d+)?\s*BPM)", cleaned, flags=re.IGNORECASE)
        if m_bpm:
            tempo_bpm = m_bpm.group(1).strip()

    if not mode_key_feel:
        m_key = re.search(
            r"\b(?:in|key\s+of|rooted\s+in)\s+([A-G](?:[#b♯♭])?\s*(?:major|minor|dorian|phrygian|lydian|mixolydian|aeolian|locrian))",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_key:
            mode_key_feel = m_key.group(1).strip()

    duration_seconds: Optional[float] = None
    m_dur = re.search(r"(\d+(?:\.\d+)?)\s*seconds?", cleaned, flags=re.IGNORECASE)
    if m_dur:
        try:
            duration_seconds = float(m_dur.group(1))
        except ValueError:
            duration_seconds = None

    if not chords:
        m_chords = re.search(r"chords?[^.\n]{0,220}", cleaned, flags=re.IGNORECASE)
        if m_chords:
            chords = m_chords.group(0).strip()

    if instruments_raw:
        lead_instruments = [
            item.strip().strip(".")
            for item in re.split(r",|;|\band\b", instruments_raw)
            if item.strip().strip(".")
        ]
    else:
        known_insts = [
            "piano", "electric piano", "rhodes", "synth", "synthesizer", "pad",
            "acoustic guitar", "electric guitar", "guitar", "bass", "upright bass",
            "drums", "percussion", "snare", "kick", "hi-hat", "strings", "violin",
            "cello", "brass", "trumpet", "saxophone", "flute", "organ", "vocals", "voice",
        ]
        lower = cleaned.lower()
        lead_instruments = [inst for inst in known_insts if re.search(rf"\b{re.escape(inst)}\b", lower)]

    if not overall_mood:
        m_mood = re.search(r"(?:overall\s+mood\s+is[^.\n]+|moody[^.\n]+)", cleaned, flags=re.IGNORECASE)
        if m_mood:
            overall_mood = m_mood.group(0).strip()

    # Split two-section prose on section 2 header for details vs narrative summary
    sec2_match = re.search(
        r"(?im)^[#*\s]*(?:\(?2\)?[\.\):-]?\s*)?mood\s*(?:&|and)\s*narrative\s*arc.*$",
        cleaned,
    )
    if sec2_match:
        sec1_text = cleaned[: sec2_match.start()].strip()
        sec2_text = cleaned[sec2_match.start() :].strip()
    else:
        paragraphs = [p.strip() for p in cleaned.splitlines() if p.strip()]
        mid = max(1, len(paragraphs) // 2)
        sec1_text = "\n".join(paragraphs[:mid])
        sec2_text = "\n".join(paragraphs[mid:]) if len(paragraphs) > 1 else cleaned

    grounding: Dict[str, Any] = {
        "tempo_bpm": tempo_bpm,
        "mode_key_feel": mode_key_feel,
        "chords": chords,
        "lead_instruments": lead_instruments,
        "mix_space": mix_space,
        "production_notes": production_notes or sec1_text,
    }
    if duration_seconds is not None:
        grounding["duration_seconds"] = duration_seconds

    return {
        "acoustic_and_production_grounding": grounding,
        "mood_and_narrative_arc": {
            "overall_mood": overall_mood,
            "intro": intro,
            "body": body,
            "outro": outro,
            "narrative_summary": narrative_summary or sec2_text,
        },
    }


class ProseAudioArtifactJsonOutput:
    """
    OUTPUT_NODE that packages Music Flamingo's two-section audio analysis
    ((1) Acoustic & Production Grounding and (2) Mood & Narrative Arc) into a
    structured audio-analysis/v1 JSON object and writes it to a 3-zero-padded
    sequential index file in artifact/ (000.json, 001.json, ...).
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
                "source_audio": ("STRING", {"default": "", "forceInput": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("json_text", "saved_path")
    FUNCTION = "save_audio_artifact"
    OUTPUT_NODE = True
    CATEGORY = "ProseRender/Output"

    def save_audio_artifact(
        self,
        text: str,
        output_dir: str = "artifact",
        zero_pad: int = 3,
        source_audio: str = "",
    ):
        target_dir = _resolve_artifact_dir(output_dir)
        out_path, index_str = _next_padded_json_path(target_dir, zero_pad=zero_pad)

        cleaned = (text or "").strip()
        analysis = _parse_audio_analysis_json(cleaned)

        document: Dict[str, Any] = {
            "index": index_str,
            "schema": "audio-analysis/v1",
            "model_family": "music-flamingo",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if source_audio and source_audio.strip():
            document["source_audio"] = source_audio.strip()
        document["analysis"] = analysis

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
    "ProseLoadTextFile": ProseLoadTextFile,
    "ProseLoadSourceJsonDir": ProseLoadSourceJsonDir,
    "ProseGGUFGenerate": ProseGGUFGenerate,
    "ProseLoadImagePath": ProseLoadImagePath,
    "ProseLoadImagesDir": ProseLoadImagesDir,
    "ProseLoadSoundDir": ProseLoadSoundDir,
    "ProseTextOutput": ProseTextOutput,
    "ProseArtifactJsonOutput": ProseArtifactJsonOutput,
    "ProseChapterArtifactJsonOutput": ProseChapterArtifactJsonOutput,
    "ProseAudioArtifactJsonOutput": ProseAudioArtifactJsonOutput,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ProseGGUFLoader": "Prose Render: GGUF Model Loader",
    "ProseGGUFModelSwitch": "Prose Render: Model Config Switch",
    "ProsePromptAssembler": "Prose Render: Prompt Assembler",
    "ProseLoadTextFile": "Prose Render: Load Text File",
    "ProseLoadSourceJsonDir": "Prose Render: Load Source JSON Directory",
    "ProseGGUFGenerate": "Prose Render: GGUF Text Generator",
    "ProseLoadImagePath": "Prose Render: Load Image From Path",
    "ProseLoadImagesDir": "Prose Render: Load Images From Directory",
    "ProseLoadSoundDir": "Prose Render: Load Sound Files From Directory",
    "ProseTextOutput": "Prose Render: Text Output",
    "ProseArtifactJsonOutput": "Prose Render: Artifact JSON Output",
    "ProseChapterArtifactJsonOutput": "Prose Render: Chapter Artifact JSON Output",
    "ProseAudioArtifactJsonOutput": "Prose Render: Audio Artifact JSON Output",
}
