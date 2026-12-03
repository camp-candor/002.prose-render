import re
from typing import List, Tuple

from .models import ValidationConfig

DEFAULT_LEAKED_TOKENS = (
    "<start_of_turn>",
    "<end_of_turn>",
    "<|im_start|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "[INST]",
    "[/INST]",
)


class ProseValidator:
    """Post-generation invariant checker for local GGUF prose output."""

    def validate(self, text: str, config: ValidationConfig) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        cleaned = (text or "").strip()

        if not cleaned:
            errors.append("Output is empty.")
            return False, errors

        if len(cleaned) < config.min_chars:
            errors.append(f"Output length {len(cleaned)} is below min_chars ({config.min_chars}).")
        if config.max_chars is not None and len(cleaned) > config.max_chars:
            errors.append(f"Output length {len(cleaned)} exceeds max_chars ({config.max_chars}).")

        word_count = len(cleaned.split())
        if word_count < config.min_words:
            errors.append(f"Word count {word_count} is below min_words ({config.min_words}).")
        if config.max_words is not None and word_count > config.max_words:
            errors.append(f"Word count {word_count} exceeds max_words ({config.max_words}).")

        if config.check_encoding_artifacts:
            if "\ufffd" in cleaned:
                errors.append("Output contains Unicode replacement character (\\ufffd).")
            if "\x00" in cleaned:
                errors.append("Output contains null byte (\\x00).")

        if config.check_chat_token_leakage:
            for tok in DEFAULT_LEAKED_TOKENS:
                if tok in cleaned:
                    errors.append(f"Detected leaked chat-template token: {tok}")

        for sub in config.forbidden_substrings:
            if sub and sub in cleaned:
                errors.append(f"Output contains forbidden substring: {sub!r}")

        for pattern in config.forbidden_regexes:
            if re.search(pattern, cleaned):
                errors.append(f"Output matched forbidden pattern: {pattern!r}")

        for pattern in config.required_regexes:
            if not re.search(pattern, cleaned):
                errors.append(f"Output did not match required pattern: {pattern!r}")

        return (len(errors) == 0), errors
