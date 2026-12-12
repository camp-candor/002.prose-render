import copy
import json
import os
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urlparse

from .models import PreflightReport, ProseRequest
from .ws_client import SimpleWebSocket, WebSocketError

REQUIRED_NODES = (
    "ProseGGUFLoader",
    "ProsePromptAssembler",
    "ProseGGUFGenerate",
    "ProseTextOutput",
)

DEFAULT_WORKFLOW_PATH = Path(__file__).resolve().parent.parent / "workflow" / "prose_render_api.json"


class ComfyUIClientError(RuntimeError):
    """Raised when ComfyUI API communication or execution fails."""


class ComfyUIProseClient:
    """
    Headless HTTP + WebSocket client for executing GGUF prose-rendering
    workflows through a local ComfyUI server.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        workflow_path: Optional[Path] = None,
        http_timeout: float = 30.0,
        execution_timeout: float = 600.0,
        use_websocket: bool = True,
    ) -> None:
        raw_url = base_url or os.environ.get("COMFYUI_URL", "http://127.0.0.1:8190")
        self.base_url = raw_url.rstrip("/")
        self.workflow_path = Path(workflow_path) if workflow_path else DEFAULT_WORKFLOW_PATH
        self.http_timeout = float(http_timeout)
        self.execution_timeout = float(execution_timeout)
        self.use_websocket = bool(use_websocket)

    @property
    def ws_base_url(self) -> str:
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}"

    def _http_json(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib_request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib_request.urlopen(req, timeout=self.http_timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ComfyUIClientError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            raise ComfyUIClientError(f"Failed to reach ComfyUI at {url}: {exc}") from exc

    def get_system_stats(self) -> Dict[str, Any]:
        return self._http_json("GET", "/system_stats")

    def get_object_info(self, node_name: Optional[str] = None) -> Dict[str, Any]:
        path = f"/object_info/{node_name}" if node_name else "/object_info"
        return self._http_json("GET", path)

    def _extract_loader_choices(self, loader_info: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        inputs = loader_info.get("input", {})
        req = inputs.get("required", {})
        opt = inputs.get("optional", {})

        raw_models = req.get("model_name", [[]])[0]
        models = [
            m for m in raw_models
            if isinstance(m, str) and not m.startswith("(")
        ]

        raw_loras = opt.get("lora_name", [["None"]])[0]
        loras = [l for l in raw_loras if isinstance(l, str) and l != "None"]
        return models, loras

    def list_models(self) -> Tuple[List[str], List[str]]:
        info = self.get_object_info("ProseGGUFLoader")
        if "ProseGGUFLoader" not in info:
            raise ComfyUIClientError("ProseGGUFLoader node is not registered in ComfyUI.")
        return self._extract_loader_choices(info["ProseGGUFLoader"])

    def preflight(
        self,
        model_name: Optional[str] = None,
        lora_name: Optional[str] = None,
    ) -> PreflightReport:
        report = PreflightReport(ok=False, server_url=self.base_url, reachable=False)

        try:
            stats = self.get_system_stats()
            report.reachable = True
            report.devices = stats.get("devices", [])
        except ComfyUIClientError as exc:
            report.errors.append(str(exc))
            return report

        for node_name in REQUIRED_NODES:
            try:
                info = self.get_object_info(node_name)
                if node_name in info:
                    report.registered_nodes.append(node_name)
                    if node_name == "ProseGGUFLoader":
                        models, loras = self._extract_loader_choices(info[node_name])
                        report.available_models = models
                        report.available_loras = loras
                else:
                    report.missing_nodes.append(node_name)
            except ComfyUIClientError as exc:
                report.missing_nodes.append(node_name)
                report.errors.append(f"Error querying {node_name}: {exc}")

        if report.missing_nodes:
            report.errors.append(
                f"Missing required ComfyUI nodes: {', '.join(report.missing_nodes)}. "
                "Ensure custom_nodes/prose_render_gguf is synced and ComfyUI was restarted."
            )

        if model_name:
            if not report.available_models:
                report.errors.append(
                    f"Requested model '{model_name}', but no .gguf files were found in models/LLM."
                )
            elif model_name not in report.available_models:
                report.errors.append(
                    f"Requested model '{model_name}' not found. Available: {report.available_models}"
                )

        if lora_name and lora_name != "None":
            if lora_name not in report.available_loras:
                report.errors.append(
                    f"Requested LoRA '{lora_name}' not found. Available: {report.available_loras}"
                )

        report.ok = report.reachable and not report.missing_nodes and not report.errors
        return report

    def load_workflow_template(self) -> Dict[str, Any]:
        if not self.workflow_path.is_file():
            raise ComfyUIClientError(f"Workflow template not found: {self.workflow_path}")
        return json.loads(self.workflow_path.read_text(encoding="utf-8"))

    @staticmethod
    def _find_node_id(workflow: Dict[str, Any], class_type: str) -> Optional[str]:
        for node_id, node in workflow.items():
            if isinstance(node, dict) and node.get("class_type") == class_type:
                return str(node_id)
        return None

    def build_workflow(self, req: ProseRequest) -> Tuple[Dict[str, Any], str]:
        workflow = copy.deepcopy(self.load_workflow_template())

        loader_id = self._find_node_id(workflow, "ProseGGUFLoader")
        assembler_id = self._find_node_id(workflow, "ProsePromptAssembler")
        gen_id = self._find_node_id(workflow, "ProseGGUFGenerate")
        out_id = (
            self._find_node_id(workflow, "ProseAudioArtifactJsonOutput")
            or self._find_node_id(workflow, "ProseChapterArtifactJsonOutput")
            or self._find_node_id(workflow, "ProseArtifactJsonOutput")
            or self._find_node_id(workflow, "ProseTextOutput")
        )

        if not loader_id or not gen_id or not out_id:
            raise ComfyUIClientError(
                "API workflow template must contain ProseGGUFLoader, ProseGGUFGenerate, and "
                "a Prose*Output node."
            )

        loader_inputs = workflow[loader_id]["inputs"]
        loader_inputs["model_name"] = req.model_name
        loader_inputs["n_gpu_layers"] = int(req.n_gpu_layers)
        loader_inputs["n_ctx"] = int(req.n_ctx)
        loader_inputs["chat_format"] = req.chat_format
        loader_inputs["lora_name"] = req.lora_name or "None"
        loader_inputs["lora_scale"] = float(req.lora_scale)

        if assembler_id:
            asm_inputs = workflow[assembler_id]["inputs"]
            if not isinstance(asm_inputs.get("system_instructions"), list) and req.system_instructions:
                asm_inputs["system_instructions"] = req.system_instructions
            if not isinstance(asm_inputs.get("negative_constraints"), list) and req.negative_constraints:
                asm_inputs["negative_constraints"] = req.negative_constraints
            if not isinstance(asm_inputs.get("character_state"), list) and req.character_state:
                asm_inputs["character_state"] = req.character_state
            if not isinstance(asm_inputs.get("pov_constraints"), list) and req.pov_constraints:
                asm_inputs["pov_constraints"] = req.pov_constraints
            if not isinstance(asm_inputs.get("scene_beat"), list):
                asm_inputs["scene_beat"] = req.scene_beat
        else:
            gen_inputs = workflow[gen_id]["inputs"]
            gen_inputs["system_prompt"] = req.system_instructions
            gen_inputs["user_prompt"] = req.scene_beat

        gen_inputs = workflow[gen_id]["inputs"]
        gen_inputs["seed"] = int(req.seed)
        gen_inputs["max_tokens"] = int(req.max_tokens)
        gen_inputs["temperature"] = float(req.temperature)
        gen_inputs["top_p"] = float(req.top_p)
        gen_inputs["top_k"] = int(req.top_k)
        gen_inputs["repeat_penalty"] = float(req.repeat_penalty)
        gen_inputs["unload_llm_after_run"] = bool(req.unload_llm_after_run)
        gen_inputs["keep_model_loaded"] = bool(req.keep_model_loaded)
        gen_inputs["stop_tokens"] = req.stop_tokens or ""

        return workflow, out_id

    def queue_prompt(self, workflow: Dict[str, Any], client_id: str) -> str:
        resp = self._http_json("POST", "/prompt", {"prompt": workflow, "client_id": client_id})
        if resp.get("node_errors"):
            raise ComfyUIClientError(f"ComfyUI rejected workflow: {json.dumps(resp['node_errors'])}")
        prompt_id = resp.get("prompt_id")
        if not prompt_id:
            raise ComfyUIClientError(f"Unexpected /prompt response: {resp}")
        return str(prompt_id)

    def get_history(self, prompt_id: str) -> Dict[str, Any]:
        return self._http_json("GET", f"/history/{prompt_id}")

    def _poll_history(self, prompt_id: str, deadline: float, poll_interval: float = 0.5) -> Dict[str, Any]:
        while time.monotonic() < deadline:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyUIClientError(f"ComfyUI execution error for {prompt_id}: {status}")
                if entry.get("outputs") or status.get("completed"):
                    return entry
            time.sleep(poll_interval)
        raise ComfyUIClientError(f"Timed out waiting for prompt_id={prompt_id} after {self.execution_timeout}s.")

    def _wait_via_websocket(self, ws: SimpleWebSocket, prompt_id: str, deadline: float) -> None:
        while time.monotonic() < deadline:
            try:
                raw = ws.recv_text()
            except socket.timeout:
                # Periodically check history in case the completion event was missed
                history = self.get_history(prompt_id)
                if prompt_id in history:
                    return
                continue

            if raw is None:
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")
            data = msg.get("data", {})
            if data.get("prompt_id") != prompt_id:
                continue

            if msg_type == "execution_error":
                exc_msg = data.get("exception_message") or json.dumps(data)
                raise ComfyUIClientError(f"ComfyUI execution error: {exc_msg}")

            if msg_type == "executing" and data.get("node") is None:
                return

            if msg_type == "execution_success":
                return

        raise ComfyUIClientError(f"Timed out on WebSocket waiting for prompt_id={prompt_id}.")

    @staticmethod
    def extract_text_from_history(history_entry: Dict[str, Any], output_node_id: Optional[str] = None) -> str:
        outputs = history_entry.get("outputs", {})
        if not outputs:
            raise ComfyUIClientError("No outputs recorded in ComfyUI history entry.")

        target_nodes = [output_node_id] if output_node_id and output_node_id in outputs else list(outputs.keys())
        for nid in target_nodes:
            node_out = outputs.get(nid, {})
            text_val = node_out.get("text")
            if isinstance(text_val, list) and text_val:
                return str(text_val[0])
            if isinstance(text_val, str):
                return text_val

        raise ComfyUIClientError(f"Could not find 'text' output in history outputs: {outputs}")

    def generate(self, req: ProseRequest) -> Tuple[str, str, float]:
        """
        Execute a single ProseRequest against ComfyUI.
        Returns (prose_text, prompt_id, elapsed_seconds).
        """
        start = time.monotonic()
        deadline = start + self.execution_timeout
        client_id = str(uuid.uuid4())
        workflow, output_node_id = self.build_workflow(req)

        ws: Optional[SimpleWebSocket] = None
        if self.use_websocket:
            try:
                ws = SimpleWebSocket(
                    f"{self.ws_base_url}/ws?clientId={client_id}",
                    timeout=min(10.0, self.execution_timeout),
                )
                ws.connect()
            except (WebSocketError, OSError):
                ws = None

        try:
            prompt_id = self.queue_prompt(workflow, client_id)

            if ws is not None:
                try:
                    self._wait_via_websocket(ws, prompt_id, deadline)
                except (WebSocketError, OSError):
                    pass

            entry = self._poll_history(prompt_id, deadline)
            prose = self.extract_text_from_history(entry, output_node_id=output_node_id)
            elapsed = time.monotonic() - start
            return prose, prompt_id, elapsed
        finally:
            if ws is not None:
                ws.close()
