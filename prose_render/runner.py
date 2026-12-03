import dataclasses
import json
import threading
from pathlib import Path
from typing import Iterable, List, Optional

from .client import ComfyUIProseClient, ComfyUIClientError
from .models import ProseRequest, ProseResult
from .validator import ProseValidator


class ProseRunner:
    """
    Strict single-worker (concurrency = 1) prose rendering runner with
    preflight checks, invariant validation, deterministic seed-increment
    retries, and structured output persistence.
    """

    CONCURRENCY = 1

    def __init__(
        self,
        client: ComfyUIProseClient,
        output_dir: Optional[Path] = None,
        validator: Optional[ProseValidator] = None,
    ) -> None:
        self.client = client
        self.output_dir = Path(output_dir) if output_dir else Path("output")
        self.validator = validator or ProseValidator()
        self._lock = threading.Lock()

    def run_one(self, req: ProseRequest, save: bool = True, run_preflight: bool = True) -> ProseResult:
        with self._lock:
            if run_preflight:
                report = self.client.preflight(model_name=req.model_name, lora_name=req.lora_name)
                if not report.ok:
                    raise ComfyUIClientError(
                        "Preflight failed:\n  - " + "\n  - ".join(report.errors)
                    )

            attempts = 0
            last_prose = ""
            last_prompt_id = ""
            last_elapsed = 0.0
            last_errors: List[str] = []
            seed_used = req.seed
            is_valid = False

            max_attempts = max(1, int(req.max_retries) + 1)
            for attempt in range(max_attempts):
                attempts = attempt + 1
                seed_used = int(req.seed) + attempt
                attempt_req = dataclasses.replace(req, seed=seed_used)

                prose, prompt_id, elapsed = self.client.generate(attempt_req)
                last_prose = prose
                last_prompt_id = prompt_id
                last_elapsed = elapsed

                is_valid, last_errors = self.validator.validate(prose, req.validation)
                if is_valid:
                    break

            result = ProseResult(
                job_id=req.job_id,
                prose=last_prose,
                prompt_id=last_prompt_id,
                seed_used=seed_used,
                attempts=attempts,
                model_name=req.model_name,
                lora_name=req.lora_name,
                elapsed_seconds=round(last_elapsed, 3),
                valid=is_valid,
                validation_errors=last_errors,
            )

            if save:
                result.output_path = str(self._save_result(result))

            return result

    def run_batch(
        self,
        requests: Iterable[ProseRequest],
        save: bool = True,
        run_preflight: bool = True,
    ) -> List[ProseResult]:
        """Execute jobs strictly sequentially (concurrency = 1)."""
        results: List[ProseResult] = []
        first = True
        for req in requests:
            res = self.run_one(req, save=save, run_preflight=(run_preflight and first))
            first = False
            results.append(res)
        return results

    def _save_result(self, result: ProseResult) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in result.job_id)
        txt_path = self.output_dir / f"{safe_id}.txt"
        meta_path = self.output_dir / f"{safe_id}.meta.json"

        txt_path.write_text(result.prose, encoding="utf-8")
        meta = dataclasses.asdict(result)
        meta.pop("prose", None)
        meta["output_path"] = str(txt_path)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return txt_path
