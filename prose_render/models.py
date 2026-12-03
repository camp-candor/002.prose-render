from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ValidationConfig:
    min_chars: int = 1
    max_chars: Optional[int] = None
    min_words: int = 1
    max_words: Optional[int] = None
    forbidden_substrings: List[str] = field(default_factory=list)
    forbidden_regexes: List[str] = field(default_factory=list)
    required_regexes: List[str] = field(default_factory=list)
    check_chat_token_leakage: bool = True
    check_encoding_artifacts: bool = True


@dataclass
class ProseRequest:
    scene_beat: str
    job_id: str = "scene_001"
    system_instructions: str = (
        "You are a literary prose renderer. Write vivid, grounded narrative prose "
        "that strictly follows the provided POV, character state, and scene beat."
    )
    negative_constraints: str = (
        "Do not include meta-commentary, headings, markdown formatting, or out-of-character remarks."
    )
    character_state: str = ""
    pov_constraints: str = ""
    model_name: str = "gemma-4-E4B-it-Q4_K_M.gguf"
    lora_name: str = "None"
    lora_scale: float = 1.0
    n_gpu_layers: int = -1
    n_ctx: int = 4096
    chat_format: str = "auto"
    seed: int = 42
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    unload_llm_after_run: bool = True
    keep_model_loaded: bool = False
    stop_tokens: str = ""
    max_retries: int = 2
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProseRequest":
        raw = dict(data)
        val_data = raw.pop("validation", None)
        validation = ValidationConfig(**val_data) if isinstance(val_data, dict) else ValidationConfig()
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        filtered["validation"] = validation
        return cls(**filtered)


@dataclass
class PreflightReport:
    ok: bool
    server_url: str
    reachable: bool
    registered_nodes: List[str] = field(default_factory=list)
    missing_nodes: List[str] = field(default_factory=list)
    available_models: List[str] = field(default_factory=list)
    available_loras: List[str] = field(default_factory=list)
    devices: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class ProseResult:
    job_id: str
    prose: str
    prompt_id: str
    seed_used: int
    attempts: int
    model_name: str
    lora_name: str
    elapsed_seconds: float
    valid: bool
    validation_errors: List[str] = field(default_factory=list)
    output_path: Optional[str] = None
