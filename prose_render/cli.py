import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import List, Optional

from .client import ComfyUIProseClient, ComfyUIClientError
from .models import ProseRequest
from .runner import ProseRunner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_prose",
        description="Headless ComfyUI GGUF prose-rendering engine for 002.prose-render.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="ComfyUI server URL (default: COMFYUI_URL env var or http://127.0.0.1:8190).",
    )
    parser.add_argument(
        "--workflow",
        default=None,
        help="Path to ComfyUI API workflow template JSON (default: workflow/prose_render_api.json).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-job execution timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--no-ws",
        action="store_true",
        help="Disable WebSocket listener and poll /history/{prompt_id} directly.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # preflight
    p_pre = sub.add_parser("preflight", help="Check ComfyUI connectivity, nodes, and staged GGUF models.")
    p_pre.add_argument("--model", default=None, help="Verify a specific .gguf model filename is staged.")
    p_pre.add_argument("--lora", default=None, help="Verify a specific GGUF LoRA filename is staged.")

    # list-models
    sub.add_parser("list-models", help="List .gguf models and LoRAs visible to ComfyUI.")

    # render (single)
    p_ren = sub.add_parser("render", help="Render a single scene beat through ComfyUI.")
    p_ren.add_argument("--input", default=None, help="Path to a JSON file describing a ProseRequest.")
    p_ren.add_argument("--beat", default=None, help="Inline scene beat text (alternative to --input).")
    p_ren.add_argument("--job-id", default=None, help="Job identifier for output filename.")
    p_ren.add_argument("--model", default=None, help="GGUF model filename in models/LLM/.")
    p_ren.add_argument("--lora", default=None, help="Optional GGUF LoRA filename in models/LLM/loras/.")
    p_ren.add_argument("--lora-scale", type=float, default=None, help="LoRA adapter scale (default: 1.0).")
    p_ren.add_argument("--system", default=None, help="Override system instructions.")
    p_ren.add_argument("--pov", default=None, help="POV constraints.")
    p_ren.add_argument("--character-state", default=None, help="Character state context.")
    p_ren.add_argument("--seed", type=int, default=None, help="Deterministic seed (default: 42).")
    p_ren.add_argument("--n-gpu-layers", type=int, default=None, help="GPU offload layers (-1 = all).")
    p_ren.add_argument("--n-ctx", type=int, default=None, help="Context window tokens (default: 4096).")
    p_ren.add_argument("--max-tokens", type=int, default=None, help="Max new tokens to generate.")
    p_ren.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    p_ren.add_argument("--chat-format", default=None, help="Chat template preset (auto, gemma, chatml, llama-3, ...).")
    p_ren.add_argument("--out", default="output", help="Output directory for rendered prose (default: output).")
    p_ren.add_argument("--skip-preflight", action="store_true", help="Skip preflight check before running.")

    # batch
    p_bat = sub.add_parser("batch", help="Render a JSON array or JSONL file of beats sequentially (concurrency=1).")
    p_bat.add_argument("--input", required=True, help="Path to JSON array or JSONL file of ProseRequest objects.")
    p_bat.add_argument("--model", default=None, help="Default GGUF model filename for jobs that omit model_name.")
    p_bat.add_argument("--out", default="output", help="Output directory (default: output).")
    p_bat.add_argument("--skip-preflight", action="store_true", help="Skip preflight check before running.")

    return parser


def _load_batch_file(path: Path, default_model: Optional[str]) -> List[ProseRequest]:
    raw = path.read_text(encoding="utf-8").strip()
    items = []
    if raw.startswith("["):
        items = json.loads(raw)
    else:
        for line in raw.splitlines():
            line = line.strip()
            if line:
                items.append(json.loads(line))

    reqs: List[ProseRequest] = []
    for idx, item in enumerate(items, start=1):
        if default_model and not item.get("model_name"):
            item["model_name"] = default_model
        if not item.get("job_id"):
            item["job_id"] = f"scene_{idx:03d}"
        reqs.append(ProseRequest.from_dict(item))
    return reqs


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    client = ComfyUIProseClient(
        base_url=args.url,
        workflow_path=Path(args.workflow) if args.workflow else None,
        execution_timeout=args.timeout,
        use_websocket=not args.no_ws,
    )

    try:
        if args.command == "preflight":
            report = client.preflight(model_name=args.model, lora_name=args.lora)
            print(json.dumps(dataclasses.asdict(report), indent=2))
            return 0 if report.ok else 1

        if args.command == "list-models":
            models, loras = client.list_models()
            print(json.dumps({"models": models, "loras": loras}, indent=2))
            return 0

        if args.command == "render":
            if args.input:
                data = json.loads(Path(args.input).read_text(encoding="utf-8"))
                req = ProseRequest.from_dict(data)
            elif args.beat:
                req = ProseRequest(scene_beat=args.beat)
            else:
                parser.error("render requires either --input <file.json> or --beat <text>.")
                return 2

            if args.job_id is not None:
                req.job_id = args.job_id
            if args.model is not None:
                req.model_name = args.model
            if args.lora is not None:
                req.lora_name = args.lora
            if args.lora_scale is not None:
                req.lora_scale = args.lora_scale
            if args.system is not None:
                req.system_instructions = args.system
            if args.pov is not None:
                req.pov_constraints = args.pov
            if args.character_state is not None:
                req.character_state = args.character_state
            if args.seed is not None:
                req.seed = args.seed
            if args.n_gpu_layers is not None:
                req.n_gpu_layers = args.n_gpu_layers
            if args.n_ctx is not None:
                req.n_ctx = args.n_ctx
            if args.max_tokens is not None:
                req.max_tokens = args.max_tokens
            if args.temperature is not None:
                req.temperature = args.temperature
            if args.chat_format is not None:
                req.chat_format = args.chat_format

            runner = ProseRunner(client=client, output_dir=Path(args.out))
            res = runner.run_one(req, save=True, run_preflight=not args.skip_preflight)
            print(res.prose)
            print(
                f"\n[prose-render] job={res.job_id} valid={res.valid} seed={res.seed_used} "
                f"attempts={res.attempts} elapsed={res.elapsed_seconds}s saved={res.output_path}",
                file=sys.stderr,
            )
            if not res.valid:
                print(f"[prose-render] validation_errors={res.validation_errors}", file=sys.stderr)
                return 1
            return 0

        if args.command == "batch":
            reqs = _load_batch_file(Path(args.input), default_model=args.model)
            runner = ProseRunner(client=client, output_dir=Path(args.out))
            results = runner.run_batch(reqs, save=True, run_preflight=not args.skip_preflight)
            summary = [
                {
                    "job_id": r.job_id,
                    "valid": r.valid,
                    "seed_used": r.seed_used,
                    "attempts": r.attempts,
                    "elapsed_seconds": r.elapsed_seconds,
                    "output_path": r.output_path,
                    "validation_errors": r.validation_errors,
                }
                for r in results
            ]
            print(json.dumps(summary, indent=2))
            return 0 if all(r.valid for r in results) else 1

    except ComfyUIClientError as exc:
        print(f"[prose-render] ERROR: {exc}", file=sys.stderr)
        return 1

    return 0
