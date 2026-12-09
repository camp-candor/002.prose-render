import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from custom_nodes.prose_render_gguf.nodes import (
    NODE_CLASS_MAPPINGS,
    ProseArtifactJsonOutput,
    ProseChapterArtifactJsonOutput,
    ProseGGUFGenerate,
    ProseGGUFModelSwitch,
    ProseLoadImagePath,
    ProseLoadSourceJsonDir,
    ProsePromptAssembler,
    ProseTextOutput,
    _format_manual_prompt,
)
from prose_render import (
    ComfyUIProseClient,
    ProseRequest,
    ProseRunner,
    ProseValidator,
    ValidationConfig,
)


class _MockComfyState:
    def __init__(self, responses: List[str]) -> None:
        self.responses = list(responses)
        self.prompts_received: List[Dict[str, Any]] = []
        self.history: Dict[str, Any] = {}


def _start_mock_comfy_server(state: _MockComfyState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/system_stats":
                return self._send_json(
                    200,
                    {"devices": [{"name": "RTX 2060", "vram_total": 6442450944}]},
                )
            if self.path == "/object_info/ProseGGUFLoader":
                return self._send_json(
                    200,
                    {
                        "ProseGGUFLoader": {
                            "input": {
                                "required": {
                                    "model_name": [["gemma-4-e4b-it-Q4_K_M.gguf"]]
                                },
                                "optional": {
                                    "lora_name": [["None", "mara_voice.gguf"]]
                                },
                            }
                        }
                    },
                )
            if self.path.startswith("/object_info/"):
                node = self.path.split("/object_info/", 1)[1]
                return self._send_json(200, {node: {"input": {}}})
            if self.path.startswith("/history/"):
                pid = self.path.split("/history/", 1)[1]
                if pid in state.history:
                    return self._send_json(200, {pid: state.history[pid]})
                return self._send_json(200, {})
            return self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/prompt":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                state.prompts_received.append(body["prompt"])
                pid = f"mock-prompt-{len(state.prompts_received)}"
                text = state.responses.pop(0) if state.responses else "Default prose output."
                state.history[pid] = {
                    "status": {"completed": True, "status_str": "success"},
                    "outputs": {"4": {"text": [text]}},
                }
                return self._send_json(200, {"prompt_id": pid})
            return self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return server, f"http://127.0.0.1:{port}"


class TestCustomNodes(unittest.TestCase):
    def test_node_mappings_complete(self):
        expected = {
            "ProseGGUFLoader",
            "ProseGGUFModelSwitch",
            "ProsePromptAssembler",
            "ProseGGUFGenerate",
            "ProseTextOutput",
        }
        self.assertTrue(expected.issubset(set(NODE_CLASS_MAPPINGS.keys())))
        self.assertTrue(ProseTextOutput.OUTPUT_NODE)

    def test_prompt_assembler(self):
        asm = ProsePromptAssembler()
        sys_p, usr_p = asm.assemble(
            system_instructions="Write noir prose.",
            scene_beat="Rain hits the neon alley.",
            negative_constraints="No markdown.",
            character_state="Tired detective.",
            pov_constraints="First person.",
        )
        self.assertIn("Write noir prose.", sys_p)
        self.assertIn("No markdown.", sys_p)
        self.assertIn("First person.", usr_p)
        self.assertIn("Tired detective.", usr_p)
        self.assertIn("Rain hits the neon alley.", usr_p)

    def test_model_switch(self):
        sw = ProseGGUFModelSwitch()
        c1 = {"model_name": "a.gguf"}
        c2 = {"model_name": "b.gguf"}
        self.assertEqual(sw.switch(1, c1, c2)[0]["model_name"], "a.gguf")
        self.assertEqual(sw.switch(2, c1, c2)[0]["model_name"], "b.gguf")

    def test_gemma_manual_prompt_format(self):
        prompt, stops = _format_manual_prompt("gemma", "Sys rule", "Beat text")
        self.assertIn("<start_of_turn>user\n", prompt)
        self.assertTrue(prompt.endswith("<start_of_turn>model\n"))
        self.assertIn("<end_of_turn>", stops)

    def test_text_output_node_ui_payload(self):
        node = ProseTextOutput()
        out = node.capture("The lantern flickered twice.", save_to_file=False)
        self.assertEqual(out["ui"]["text"], ["The lantern flickered twice."])
        self.assertEqual(out["result"], ("The lantern flickered twice.",))

    def test_artifact_json_output_zero_padded_indexing(self):
        node = ProseArtifactJsonOutput()
        sample_json = (
            "```json\n"
            '{"title": "Fog Pier", "prose": "Lantern light trembled on wet timber.", '
            '"scene": {"setting": "Dock", "time_of_day": "Night", "weather_atmosphere": "Fog"}, '
            '"subjects": [], "visual_direction": {"composition": "Wide", "camera": "35mm", '
            '"lighting": "Warm key", "color_palette": ["amber", "slate"], "textures_materials": ["wet wood"]}, '
            '"conditioning_prompt": {"positive": "foggy dock lantern", "negative": "blurry"}}\n'
            "```"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out0 = node.save_artifact(sample_json, output_dir=tmp, zero_pad=3, qwen_conditioning=None)
            out1 = node.save_artifact("Plain prose fallback.", output_dir=tmp, zero_pad=3, qwen_conditioning=None)

            p0 = Path(out0["result"][1])
            p1 = Path(out1["result"][1])
            self.assertEqual(p0.name, "000.json")
            self.assertEqual(p1.name, "001.json")

            doc0 = json.loads(p0.read_text(encoding="utf-8"))
            self.assertEqual(doc0["index"], "000")
            self.assertEqual(doc0["schema"], "visual-prose/v1")
            self.assertEqual(doc0["visual_prose"]["title"], "Fog Pier")

            doc1 = json.loads(p1.read_text(encoding="utf-8"))
            self.assertEqual(doc1["index"], "001")
            self.assertEqual(doc1["visual_prose"]["prose"], "Plain prose fallback.")

    def test_gemma_to_qwen_api_workflow_has_no_image_nodes(self):
        root = Path(__file__).resolve().parent.parent
        wf = json.loads((root / "workflow" / "gemma_to_qwen_api.json").read_text(encoding="utf-8"))
        class_types = {node["class_type"] for node in wf.values()}
        self.assertIn("ProseGGUFLoader", class_types)
        self.assertIn("ProseGGUFGenerate", class_types)
        self.assertIn("CLIPLoader", class_types)
        self.assertIn("CLIPTextEncode", class_types)
        self.assertIn("ProseArtifactJsonOutput", class_types)
        for forbidden in ("UNETLoader", "KSampler", "VAELoader", "VAEDecode", "SaveImage", "EmptySD3LatentImage"):
            self.assertNotIn(forbidden, class_types)

        gui_wf = json.loads((root / "workflow" / "gemma_to_qwen_gui.json").read_text(encoding="utf-8"))
        gui_types = {node["type"] for node in gui_wf["nodes"]}
        self.assertEqual(gui_types, class_types)

    def test_stheno_pulp_api_and_gui_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "stheno_pulp_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "stheno_pulp_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["1"]["inputs"]["model_name"], "L3-8B-Stheno-v3.2-Q4_K_M.gguf")
        api_types = {node["class_type"] for node in api_wf.values()}
        gui_types = {node["type"] for node in gui_wf["nodes"]}
        self.assertEqual(api_types, gui_types)
        for forbidden in ("CLIPLoader", "CLIPTextEncode", "UNETLoader", "KSampler", "VAEDecode", "SaveImage"):
            self.assertNotIn(forbidden, api_types)

    def test_gemma3_horror_to_qwen_api_and_gui_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "gemma3_horror_to_qwen_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "gemma3_horror_to_qwen_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["1"]["inputs"]["model_name"], "Gemma-3-4b-it-MAX-HORROR-D_AU-Q6_K-imat.gguf")
        self.assertEqual(api_wf["1"]["inputs"]["n_ctx"], 24576)
        api_types = {node["class_type"] for node in api_wf.values()}
        gui_types = {node["type"] for node in gui_wf["nodes"]}
        self.assertEqual(api_types, gui_types)
        for forbidden in ("UNETLoader", "KSampler", "VAELoader", "VAEDecode", "SaveImage", "EmptySD3LatentImage"):
            self.assertNotIn(forbidden, api_types)

    def test_gemma3_vision_node_and_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "gemma3_vision_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "gemma3_vision_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["1"]["inputs"]["model_name"], "mlabonne_gemma-3-4b-it-abliterated-Q6_K.gguf")
        self.assertEqual(api_wf["1"]["inputs"]["mmproj_name"], "mmproj-mlabonne_gemma-3-4b-it-abliterated-f16.gguf")
        self.assertEqual(api_wf["2"]["inputs"]["image_path"], "data/image/000.png")

        api_types = {node["class_type"] for node in api_wf.values()}
        gui_types = {node["type"] for node in gui_wf["nodes"]}
        self.assertEqual(api_types, gui_types)

        loader = ProseLoadImagePath()
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            img_file = Path(tmp) / "test.png"
            Image.new("RGB", (64, 64), color=(12, 34, 56)).save(img_file)
            img_tensor, resolved = loader.load_image(str(img_file))
            self.assertEqual(len(img_tensor.shape), 4)
            self.assertEqual(img_tensor.shape[0], 1)
            self.assertEqual(img_tensor.shape[3], 3)
            self.assertTrue(Path(resolved).is_file())

            uri = ProseGGUFGenerate._image_to_data_uri(image=img_tensor)
            self.assertTrue(uri.startswith("data:image/png;base64,"))

    def test_chapter_source_loader_output_and_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "gemma3_horror_chapter_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "gemma3_horror_chapter_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["1"]["inputs"]["model_name"], "Gemma-3-4b-it-MAX-HORROR-D_AU-Q6_K-imat.gguf")
        self.assertEqual(api_wf["1"]["inputs"]["n_ctx"], 24576)
        self.assertEqual(api_wf["4"]["inputs"]["max_tokens"], 6144)
        self.assertEqual(api_wf["7"]["inputs"]["min_words"], 2200)
        self.assertEqual(api_wf["7"]["inputs"]["max_words"], 3300)

        api_types = {node["class_type"] for node in api_wf.values()}
        gui_types = {node["type"] for node in gui_wf["nodes"]}
        self.assertEqual(api_types, gui_types)

        # Verify source loader loads all JSON objects in sequential order
        loader = ProseLoadSourceJsonDir()
        with tempfile.TemporaryDirectory() as src_tmp:
            for name, beat in [("001.json", "Beat one"), ("002.json", "Beat two")]:
                (Path(src_tmp) / name).write_text(json.dumps({"beat": beat}), encoding="utf-8")
            combined, count, files_json = loader.load_sources(src_tmp)
            self.assertEqual(count, 2)
            files = json.loads(files_json)
            self.assertEqual(files, ["001.json", "002.json"])
            self.assertIn("=== CHRONOLOGICAL BEAT 1 OF 2 (SOURCE FILE: 001.json) ===", combined)
            self.assertIn("=== CHRONOLOGICAL BEAT 2 OF 2 (SOURCE FILE: 002.json) ===", combined)

        # Verify chapter output produces prose_lines list and 3-zero-padded file
        out_node = ProseChapterArtifactJsonOutput()
        sample_chapter = "# Chapter One: Fog on the Pier\n\nRain hammered the iron pilings.\n\nCole gripped the pistol."
        with tempfile.TemporaryDirectory() as tmp:
            res = out_node.save_chapter_artifact(
                sample_chapter,
                output_dir=tmp,
                zero_pad=3,
                min_words=2200,
                max_words=3300,
                source_files_json=files_json,
            )
            saved = Path(res["result"][1])
            self.assertEqual(saved.name, "000.json")
            doc = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "chapter-prose/v1")
            self.assertEqual(doc["title"], "Chapter One: Fog on the Pier")
            self.assertEqual(len(doc["prose_lines"]), 3)
            self.assertEqual(doc["source_files"], files)

        # Verify ComfyUIProseClient preserves the source_dir link in scene_beat
        client = ComfyUIProseClient(workflow_path=root / "workflow" / "gemma3_horror_chapter_api.json")
        wf, out_id = client.build_workflow(ProseRequest(scene_beat=""))
        self.assertEqual(out_id, "7")
        self.assertEqual(wf["3"]["inputs"]["scene_beat"], ["2", 0])

        # Verify strict sequential-canon chapter API & GUI pair
        strict_api = json.loads((root / "workflow" / "gemma3_horror_chapter_strict_api.json").read_text(encoding="utf-8"))
        strict_gui = json.loads((root / "workflow" / "gemma3_horror_chapter_strict_gui.json").read_text(encoding="utf-8"))
        self.assertEqual(
            {node["class_type"] for node in strict_api.values()},
            {node["type"] for node in strict_gui["nodes"]},
        )
        self.assertIn("REFUSE TO INTRODUCE ANYTHING", strict_api["3"]["inputs"]["system_instructions"])
        self.assertIn("CHRONOLOGICAL ORDER", strict_api["3"]["inputs"]["system_instructions"])


class TestWorkflowTemplates(unittest.TestCase):
    def test_api_workflow_format(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "prose_render_api.json").read_text(encoding="utf-8"))
        self.assertNotIn("nodes", api_wf)
        self.assertEqual(api_wf["1"]["class_type"], "ProseGGUFLoader")
        self.assertEqual(api_wf["3"]["class_type"], "ProseGGUFGenerate")
        self.assertTrue(api_wf["3"]["inputs"]["unload_llm_after_run"])
        self.assertFalse(api_wf["3"]["inputs"]["keep_model_loaded"])
        self.assertEqual(api_wf["4"]["class_type"], "ProseTextOutput")

    def test_gui_workflow_valid_json(self):
        root = Path(__file__).resolve().parent.parent
        gui_wf = json.loads((root / "workflow" / "prose_render_gui.json").read_text(encoding="utf-8"))
        self.assertIn("nodes", gui_wf)
        self.assertEqual(len(gui_wf["nodes"]), 4)


class TestValidator(unittest.TestCase):
    def test_detects_leaked_chat_tokens(self):
        v = ProseValidator()
        ok, errs = v.validate("Hello world <end_of_turn> extra", ValidationConfig())
        self.assertFalse(ok)
        self.assertTrue(any("leaked chat-template token" in e for e in errs))

    def test_valid_prose_passes(self):
        v = ProseValidator()
        ok, errs = v.validate(
            "The fog curled around the weathered pilings as the horn sounded.",
            ValidationConfig(min_words=5, max_words=50),
        )
        self.assertTrue(ok)
        self.assertEqual(errs, [])


class TestClientAndRunnerIntegration(unittest.TestCase):
    def test_preflight_and_seed_retry_end_to_end(self):
        state = _MockComfyState(
            responses=[
                "Bad runaway output <end_of_turn>",
                "The rusted freighter horn cut through the harbor fog as Mara stepped forward.",
            ]
        )
        server, url = _start_mock_comfy_server(state)
        try:
            client = ComfyUIProseClient(base_url=url, use_websocket=False)

            report = client.preflight(model_name="gemma-4-e4b-it-Q4_K_M.gguf", lora_name="mara_voice.gguf")
            self.assertTrue(report.ok, msg=f"Unexpected preflight errors: {report.errors}")

            missing_report = client.preflight(model_name="nonexistent.gguf")
            self.assertFalse(missing_report.ok)

            with tempfile.TemporaryDirectory() as tmp:
                runner = ProseRunner(client=client, output_dir=Path(tmp))
                req = ProseRequest(
                    job_id="scene_test",
                    scene_beat="Mara steps out into the fog.",
                    model_name="gemma-4-e4b-it-Q4_K_M.gguf",
                    lora_name="mara_voice.gguf",
                    seed=100,
                    max_retries=2,
                )
                res = runner.run_one(req, save=True, run_preflight=True)

                self.assertTrue(res.valid)
                self.assertEqual(res.attempts, 2)
                self.assertEqual(res.seed_used, 101)
                self.assertEqual(state.prompts_received[0]["3"]["inputs"]["seed"], 100)
                self.assertEqual(state.prompts_received[1]["3"]["inputs"]["seed"], 101)
                self.assertEqual(state.prompts_received[0]["1"]["inputs"]["lora_name"], "mara_voice.gguf")
                self.assertTrue(Path(res.output_path).is_file())
                self.assertTrue((Path(tmp) / "scene_test.meta.json").is_file())
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
