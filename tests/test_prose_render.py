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
    ProseAudioArtifactJsonOutput,
    ProseChapterArtifactJsonOutput,
    ProseGGUFGenerate,
    ProseGGUFModelSwitch,
    ProseLoadImagePath,
    ProseLoadImagesDir,
    ProseLoadSoundDir,
    ProseLoadSourceJsonDir,
    ProseLoadTextFile,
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

    def test_graphic_novel_asset_loader_and_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "gemma3_horror_graphic_novel_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "gemma3_horror_graphic_novel_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["1"]["inputs"]["model_name"], "Gemma-3-4b-it-MAX-HORROR-D_AU-Q6_K-imat.gguf")
        self.assertEqual(api_wf["3"]["inputs"]["file_path"], "data/asset/000.comic-panels.md")
        self.assertEqual(api_wf["4"]["inputs"]["asset_template"], ["3", 0])
        self.assertEqual(api_wf["4"]["inputs"]["scene_beat"], ["2", 0])

        api_types = {node["class_type"] for node in api_wf.values()}
        gui_types = {node["type"] for node in gui_wf["nodes"]}
        self.assertEqual(api_types, gui_types)

        text_loader = ProseLoadTextFile()
        asset_text, resolved = text_loader.load_text("data/asset/000.comic-panels.md", strip_story_to_skeleton=True)
        self.assertIn("PAGE 1", asset_text)
        self.assertIn("PAGE 6", asset_text)
        self.assertNotIn("Inquisitor Hesh", asset_text)
        self.assertNotIn("Aris Thorne", asset_text)
        self.assertNotIn("Alligator Alley", asset_text)
        self.assertTrue(Path(resolved).is_file())

        asm = ProsePromptAssembler()
        _, usr = asm.assemble("sys", "beat", asset_template=asset_text)
        self.assertIn("FORMAT REFERENCE ONLY", usr)
        self.assertIn("EXECUTION DIRECTIVE:", usr)
        self.assertIn("PAGE 6", usr)

        # Verify panel extraction and floating-point critique score in ProseChapterArtifactJsonOutput
        sample_panels = (
            "---\n**DARK HARBOR**\n"
            "**PAGE 1 (Splash Page)**\n"
            "**PANEL 1 (Full Page Splash)**\n"
            "**Setting:** EXT. DOCK - NIGHT\n"
            "**Visuals:** Fog coils around rusted pilings.\n"
            "**PAGE 2**\n"
            "**PANEL 1**\n"
            "**Setting:** INT. WAREHOUSE - NIGHT\n"
            "**Visuals:** A lantern swings overhead.\n"
        )
        sample_critique = json.dumps(
            {
                "source_value_score": 0.87,
                "summary": "Strong adaptation of the dark harbor beats.",
                "strengths": ["Tight pacing"],
                "suggestions": ["Add more dialogue"],
                "panel_notes": ["Page 1 splash sets tone well"],
            }
        )
        out_node = ProseChapterArtifactJsonOutput()
        with tempfile.TemporaryDirectory() as tmp:
            res = out_node.save_chapter_artifact(
                sample_panels,
                output_dir=tmp,
                zero_pad=3,
                min_words=10,
                max_words=3300,
                critique_text=sample_critique,
            )
            doc = json.loads(Path(res["result"][1]).read_text(encoding="utf-8"))
            self.assertEqual(doc["panel_count"], 2)
            self.assertEqual(len(doc["panels"]), 2)
            self.assertEqual(doc["panels"][0]["page"], 1)
            self.assertEqual(doc["panels"][1]["page"], 2)
            self.assertIsInstance(doc["critique"]["source_value_score"], float)
            self.assertAlmostEqual(doc["critique"]["source_value_score"], 0.87)

            # Verify deterministic source-fidelity grounds an inflated LLM score when beats are missing
            source_ctx = (
                "=== MANDATORY SEQUENTIAL SOURCE BEATS (MUST APPEAR IN THIS EXACT ORDER) ===\n"
                "BEAT 1 (000.json): dark\n"
                "BEAT 2 (001.json): silence.\n"
                "BEAT 3 (002.json): alligator house\n"
                "BEAT 4 (003.json): Detective Brad Henderson does a dance\n"
                "BEAT 5 (004.json): sleep\n"
                "BEAT 6 (005.json): dark\n"
            )
            off_topic_res = out_node.save_chapter_artifact(
                sample_panels,
                output_dir=tmp,
                zero_pad=3,
                min_words=10,
                max_words=3300,
                critique_text=json.dumps({"source_value_score": 0.78, "summary": "Inflated"}),
                source_context=source_ctx,
            )
            off_doc = json.loads(Path(off_topic_res["result"][1]).read_text(encoding="utf-8"))
            self.assertLess(off_doc["critique"]["source_value_score"], 0.45)
            self.assertGreaterEqual(len(off_doc["critique"]["missing_source_beats"]), 4)

            faithful_panels = (
                "**PAGE 1**\n**PANEL 1**\nPitch dark alley.\n"
                "**PAGE 2**\n**PANEL 1**\nTotal silence hangs over the street.\n"
                "**PAGE 3**\n**PANEL 1**\nOutside the rotting alligator house.\n"
                "**PAGE 4**\n**PANEL 1**\nDetective Brad Henderson does a slow, eerie dance in the doorway.\n"
                "**PAGE 5**\n**PANEL 1**\nHe collapses into a dead sleep.\n"
                "**PAGE 6**\n**PANEL 1**\nEverything fades back into dark.\n"
            )
            faithful_res = out_node.save_chapter_artifact(
                faithful_panels,
                output_dir=tmp,
                zero_pad=3,
                min_words=10,
                max_words=3300,
                critique_text=json.dumps({"source_value_score": 0.92, "summary": "Faithful"}),
                source_context=source_ctx,
            )
            faithful_doc = json.loads(Path(faithful_res["result"][1]).read_text(encoding="utf-8"))
            self.assertGreater(faithful_doc["critique"]["source_value_score"], 0.90)
            self.assertEqual(faithful_doc["critique"]["missing_source_beats"], [])

    def test_gemma4_ortenzya_31b_graphic_novel_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "gemma4_ortenzya_31b_graphic_novel_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "gemma4_ortenzya_31b_graphic_novel_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(
            api_wf["1"]["inputs"]["model_name"],
            "gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic.i1-Q3_K_S.gguf",
        )
        self.assertGreater(api_wf["1"]["inputs"]["n_gpu_layers"], 0)
        self.assertEqual(api_wf["1"]["inputs"]["n_ctx"], 8192)
        self.assertEqual(api_wf["11"]["inputs"]["model_name"], "Gemma-3-4b-it-MAX-HORROR-D_AU-Q6_K-imat.gguf")
        self.assertTrue(api_wf["3"]["inputs"]["strip_story_to_skeleton"])
        self.assertEqual(
            {node["class_type"] for node in api_wf.values()},
            {node["type"] for node in gui_wf["nodes"]},
        )

    def test_gemma3_vision_batch_dir_node_and_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "gemma3_vision_batch_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "gemma3_vision_batch_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["2"]["class_type"], "ProseLoadImagesDir")
        self.assertEqual(api_wf["2"]["inputs"]["images_dir"], "images")
        self.assertEqual(api_wf["4"]["inputs"]["image_path"], ["2", 0])
        self.assertEqual(api_wf["5"]["inputs"]["source_image"], ["2", 1])
        self.assertEqual(
            {node["class_type"] for node in api_wf.values()},
            {node["type"] for node in gui_wf["nodes"]},
        )

        from PIL import Image

        dir_loader = ProseLoadImagesDir()
        self.assertEqual(ProseLoadImagesDir.OUTPUT_IS_LIST, (True, True))
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / "imgs"
            out_dir = Path(tmp) / "out"
            img_dir.mkdir()
            for fname in ("a.png", "b.jpg"):
                Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_dir / fname)

            paths, names = dir_loader.list_images(str(img_dir))
            self.assertEqual(names, ["a.png", "b.jpg"])
            self.assertEqual(len(paths), 2)

            out_node = ProseArtifactJsonOutput()
            for name in names:
                res = out_node.save_artifact('{"title": "T", "prose": "P"}', output_dir=str(out_dir), zero_pad=3, source_image=name)
                doc = json.loads(Path(res["result"][1]).read_text(encoding="utf-8"))
                self.assertEqual(doc["source_image"], name)
            self.assertTrue((out_dir / "000.json").is_file())
            self.assertTrue((out_dir / "001.json").is_file())

    def test_panels_to_chapter_api_and_gui_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "gemma3_horror_panels_to_chapter_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "gemma3_horror_panels_to_chapter_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["1"]["inputs"]["model_name"], "Gemma-3-4b-it-MAX-HORROR-D_AU-Q6_K-imat.gguf")
        self.assertEqual(api_wf["2"]["inputs"]["file_path"], "panels/000.json")
        self.assertEqual(api_wf["3"]["inputs"]["scene_beat"], ["2", 0])
        self.assertEqual(api_wf["7"]["inputs"]["min_words"], 2200)
        self.assertEqual(api_wf["7"]["inputs"]["max_words"], 3300)
        self.assertEqual(
            {node["class_type"] for node in api_wf.values()},
            {node["type"] for node in gui_wf["nodes"]},
        )

        # Verify ProseLoadTextFile.IS_CHANGED detects changes on a file
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "000.json"
            p.write_text('{"a": 1}', encoding="utf-8")
            sig1 = ProseLoadTextFile.IS_CHANGED(str(p))
            p.write_text('{"a": 12345}', encoding="utf-8")
            sig2 = ProseLoadTextFile.IS_CHANGED(str(p))
            self.assertNotEqual(sig1, sig2)

    def test_music_flamingo_audio_nodes_and_workflows(self):
        root = Path(__file__).resolve().parent.parent
        api_wf = json.loads((root / "workflow" / "music_flamingo_audio_api.json").read_text(encoding="utf-8"))
        gui_wf = json.loads((root / "workflow" / "music_flamingo_audio_gui.json").read_text(encoding="utf-8"))

        self.assertEqual(api_wf["1"]["inputs"]["model_name"], "music-flamingo-hf.Q4_K_M.gguf")
        self.assertEqual(api_wf["1"]["inputs"]["mmproj_name"], "music-flamingo-hf.mmproj-f16.gguf")
        self.assertEqual(api_wf["2"]["inputs"]["sound_dir"], "sound")
        self.assertEqual(api_wf["4"]["inputs"]["audio_path"], ["2", 0])
        self.assertEqual(api_wf["5"]["inputs"]["source_audio"], ["2", 1])
        self.assertEqual(
            {node["class_type"] for node in api_wf.values()},
            {node["type"] for node in gui_wf["nodes"]},
        )

        # Test ProseLoadSoundDir + ProseAudioArtifactJsonOutput
        sound_loader = ProseLoadSoundDir()
        self.assertEqual(ProseLoadSoundDir.OUTPUT_IS_LIST, (True, True))
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sound"
            odir = Path(tmp) / "artifact"
            sdir.mkdir()
            (sdir / "000.mp4").write_bytes(b"fake")
            paths, names = sound_loader.list_sounds(str(sdir))
            self.assertEqual(names, ["000.mp4"])
            self.assertEqual(len(paths), 1)

            sample_out = json.dumps(
                {
                    "acoustic_and_production_grounding": {
                        "tempo_bpm": "92 BPM",
                        "mode_key_feel": "D minor",
                        "lead_instruments": ["muted upright bass", "brush snare", "detuned upright piano"],
                        "mix_space": "Dark, close-mic room reverb",
                        "production_notes": "Analog tape warmth with subtle sub-bass swell",
                    },
                    "mood_and_narrative_arc": {
                        "overall_mood": "Brooding noir suspense",
                        "intro": "Sparse bass pulses establish quiet dread",
                        "body": "Brush drums and dissonant piano chords build relentless tension",
                        "outro": "Drums cut out, leaving a single decaying minor chord",
                        "narrative_summary": "A slow-burn descent into nocturnal paranoia.",
                    },
                }
            )
            out_node = ProseAudioArtifactJsonOutput()
            res = out_node.save_audio_artifact(sample_out, output_dir=str(odir), zero_pad=3, source_audio="000.mp4")
            saved = Path(res["result"][1])
            self.assertEqual(saved.name, "000.json")
            doc = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "audio-analysis/v1")
            self.assertEqual(doc["source_audio"], "000.mp4")
            self.assertNotIn("raw_lines", doc)
            self.assertIn("acoustic_and_production_grounding", doc["analysis"])
            self.assertIn("mood_and_narrative_arc", doc["analysis"])

            # Test natural musicological prose extraction (like artifact/041.json)
            prose_out = (
                "The track moves at a steady\u202f120\u202fBPM and is rooted in A\u202fminor. "
                "Its harmonic palette cycles through chords Bb/D, Dm6, E7/G#.\n"
                "The duration of the piece is 103.62 seconds.\n"
                "The overall mood is therefore one of subdued tension and lingering longing."
            )
            res2 = out_node.save_audio_artifact(prose_out, output_dir=str(odir), zero_pad=3, source_audio="000.mp4")
            doc2 = json.loads(Path(res2["result"][1]).read_text(encoding="utf-8"))
            self.assertEqual(doc2["analysis"]["acoustic_and_production_grounding"]["tempo_bpm"], "120 BPM")
            self.assertEqual(doc2["analysis"]["acoustic_and_production_grounding"]["mode_key_feel"], "A minor")
            self.assertEqual(doc2["analysis"]["acoustic_and_production_grounding"]["duration_seconds"], 103.62)
            self.assertIn("subdued tension", doc2["analysis"]["mood_and_narrative_arc"]["overall_mood"])

            # Test labeled two-section extraction
            labeled_out = (
                "(1) Acoustic & Production Grounding\n"
                "Tempo: 96 BPM steady pulse\n"
                "Key / Mode: D minor\n"
                "Chords / Harmony: Dm - Bb - Gm - A7\n"
                "Lead Instruments: upright bass, piano, brush snare\n"
                "Mix Space: dark intimate room reverb\n"
                "Production Notes: warm tape saturation\n\n"
                "(2) Mood & Narrative Arc\n"
                "Overall Mood: tense noir dread\n"
                "Intro: solo bass enters quietly\n"
                "Body: piano and snare escalate pressure\n"
                "Outro: fades to a lone minor chord\n"
                "Narrative Summary: relentless nocturnal suspense."
            )
            res3 = out_node.save_audio_artifact(labeled_out, output_dir=str(odir), zero_pad=3, source_audio="000.mp4")
            doc3 = json.loads(Path(res3["result"][1]).read_text(encoding="utf-8"))
            self.assertEqual(doc3["analysis"]["acoustic_and_production_grounding"]["tempo_bpm"], "96 BPM steady pulse")
            self.assertEqual(doc3["analysis"]["acoustic_and_production_grounding"]["lead_instruments"], ["upright bass", "piano", "brush snare"])
            self.assertEqual(doc3["analysis"]["mood_and_narrative_arc"]["intro"], "solo bass enters quietly")
            self.assertEqual(doc3["analysis"]["mood_and_narrative_arc"]["outro"], "fades to a lone minor chord")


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
