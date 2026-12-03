#!/usr/bin/env python3
"""CLI entrypoint for headless ComfyUI GGUF prose rendering."""
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from prose_render.cli import main

if __name__ == "__main__":
    sys.exit(main())
