# Running Gemma in ComfyUI

_Gemini · 8 messages · exported Dec 2, 2026_

### You

refresh my memory on how you get local llm like gemma to run in comfy ui

### Gemini

There are three main ways to run a local LLM like Gemma inside ComfyUI, depending on whether you want zero external apps, easier VRAM management, or maximum format flexibility.

### 1. Native ComfyUI Support (Easiest for Gemma 4)

Recent versions of ComfyUI natively support **Gemma 4** (including multimodal text, image, audio, and video inputs) out of the box without needing third-party custom nodes.

- **Model Placement:** Download the Gemma 4 weights (such as the E2B or E4B FP8 safetensors variants) and drop them into `ComfyUI/models/text_encoders/`.
- **Nodes:** Use the built-in **CLIPLoader** to load the Gemma model, then connect it to the native **TextGenerate** node.
- **Quick Start:** Open ComfyUI's built-in **Workflow Templates** library and search for `Gemma4: Text Generation` to load a pre-wired graph.

### 2. Local Backend Bridge via Ollama or LM Studio (Cleanest Setup)

If you already run models locally outside of ComfyUI, bridging via a local API server avoids Python dependency conflicts (`llama-cpp-python` build issues) inside your ComfyUI environment.

- **Setup:** Install **Ollama** (or LM Studio) and pull the model via terminal (`ollama pull gemma4:e4b` or `gemma3`), ensuring the background server is running.
- **ComfyUI Nodes:** Open **ComfyUI Manager** and install a bridge pack like **ComfyUI-BasicOllama** or **ComfyUI-Ollama**.
- **Usage:** Add the Ollama node to your graph, point it to `[http://127.0.0.1:11434](http://127.0.0.1:11434)`, select your pulled Gemma tag from the dropdown, and pipe its text output straight into your `CLIPTextEncode` node.

### 3. Direct GGUF Execution Inside ComfyUI (Best VRAM Control)

If you want self-contained workflows using quantized `.gguf` files—and want ComfyUI to automatically unload the LLM from VRAM before your diffusion model runs—use a `llama.cpp`-based custom node pack.

- **ComfyUI Nodes:** Install **ComfyUI-Local-GGUF-LLM** or **Kinburg-Nodes** via ComfyUI Manager. *(Note: These rely on `llama-cpp-python` matching your CUDA version).*
- **Model Placement:** Put your `.gguf` file inside `ComfyUI/models/LLM/` (or `ComfyUI/models/llm/` depending on the pack).
- **VRAM Tip:** In the node's settings, enable **Auto Yield to ComfyUI** or **unload_llm_after_run** so the LLM releases GPU memory immediately after generating your prompt, preventing Out-Of-Memory (OOM) errors during image sampling.

Want a prompt-enhancer workflow that turns basic tags into detailed image prompts?

### You

{{FOCUS : 3 Direct GGUF Execution Inside ComfyUI (Best VRAM Control) }}

extreme-detail-without-code-00

### Gemini

Direct GGUF execution inside ComfyUI embeds a quantized large language model runtime directly into the node graph's execution pipeline, giving ComfyUI's internal memory manager full visibility and control over GPU allocation before diffusion sampling begins.

### Architectural Mechanics & VRAM Lifecycle

When running an external server like Ollama or LM Studio, two separate processes compete blindly for GPU memory—often causing Out-Of-Memory (OOM) crashes when the diffusion sampler attempts to allocate tensor space while the LLM weights remain pinned in VRAM. Direct GGUF execution eliminates this split-process contention by coupling the LLM lifecycle to ComfyUI's sequential node execution:

1. **Lazy Loading on Trigger:** The GGUF weights stay completely dormant on disk (or in system RAM) until the workflow reaches the LLM inference node.
2. **Scoped Tensor Allocation:** The runtime allocates only the VRAM required for the quantized weights, the , and the active context window.
3. **Explicit Memory Reclamation:** Once text generation finishes and passes the prompt string downstream to the conditioning encoder, the node triggers an explicit garbage collection and CUDA cache purge—releasing 100% of the LLM's VRAM footprint back to ComfyUI before the UNet/diffusion model loads.

### Understanding GGUF Quantization & Hardware Fit

The `.gguf` (GPT-Generated Unified Format) binary container bundles model metadata, tokenizer vocabulary, and compressed weight tensors into a single self-contained file. Choosing the right quantization scheme determines both prompt-expansion quality and inference speed:

| Quantization Tier | Bits per Weight | Memory Footprint (Approx. 9B Model) | Behavior & Trade-offs |
| --- | --- | --- | --- |
| **Q8_0** | 8-bit | ~9.5 GB | Near-lossless precision compared to FP16; ideal if you have 16 GB+ VRAM and prioritize nuanced instruction following. |
| **Q6_K** | 6-bit | ~7.4 GB | High fidelity with minimal perplexity degradation; strong sweet spot for 12 GB–16 GB cards. |
| **Q4_K_M** | 4-bit (Medium) | ~5.5 GB | Allocates higher precision to critical attention and feed-forward layers while compressing others; best balance for 8 GB–12 GB GPUs. |
| **IQ4_XS / Q3_K_M** | 3- to 4-bit | ~4.0–4.8 GB | Uses importance-matrix calibration to preserve coherence at ultra-low footprints; slight drop in complex formatting adherence. |

### Step-by-Step Setup & Execution Workflow

1

Install a GGUF Inference Node Pack

ComfyUI Manager

**1.Install a GGUF Inference Node Pack:**ComfyUI Manager.

Open ComfyUI Manager, navigate to **Custom Nodes Manager**, and install a `llama.cpp`-backed pack such as **ComfyUI-Local-GGUF-LLM** or **Kinburg-Nodes**. Restart ComfyUI completely so the underlying compiled C++ bindings initialize inside your active Python environment. *Verification:* Search the node menu (double-click on the canvas) for "GGUF" or "LLM" and confirm the loader and generator nodes appear without red missing-node warnings.

2

Stage the Model & Multimodal Projector Files

Local Storage

**2.Stage the Model & Multimodal Projector Files:**Local Storage.

Place your downloaded `.gguf` model weights into the designated directory (`ComfyUI/models/LLM/` or `ComfyUI/models/llm/`, depending on the specific pack's folder mapping). If running a vision-capable Gemma variant for image-to-prompt workflows, place the matching `mmproj` (multimodal projector) GGUF file into the exact same folder. *Verification:* Refresh the ComfyUI browser tab and confirm your exact `.gguf` filename populates inside the model loader node's dropdown selector.

3

Configure GPU Layer Offloading & Context Limits

Node Parameters

**3.Configure GPU Layer Offloading & Context Limits:**Node Parameters.

Add the GGUF Loader node to your canvas and tune its hardware parameters to match your GPU headroom:

- **n_gpu_layers:** Set to `-1` to offload every transformer layer onto the GPU for maximum token speed, or enter a specific positive integer to split layers between VRAM and system RAM if your card is capacity-constrained.
- **n_ctx (Context Window):** Cap this between `2048` and `4096` tokens. Oversized context buffers reserve large contiguous blocks of VRAM even when your system prompt and output are short. *Verification:* Run a short test prompt and watch your GPU monitor confirm weights load cleanly onto VRAM without spilling into shared system memory.

4

Enable Automatic Memory Unloading

VRAM Hand-off

**4.Enable Automatic Memory Unloading:**VRAM Hand-off.

In the LLM generator or loader node settings, toggle **unload_llm_after_run** (or **Auto Yield to ComfyUI**) to **True**, and set **keep_model_loaded** to **False**. Connect the string output directly into the text input widget of your `CLIPTextEncode` node. *Verification:* Queue a full image-generation workflow and observe VRAM usage drop immediately after text generation completes, right before the KSampler begins denoising.

### Troubleshooting Common Bottlenecks

- **Pre-compiled Wheel vs. Source Compilation Failures:** Because `llama-cpp-python` bridges Python to native C++/CUDA kernels, installing the custom node pack on Windows or Linux can fail if your system lacks a matching C++ build toolchain or CUDA toolkit version. Resolving this typically requires pointing your environment to a pre-built CUDA wheel that matches your exact PyTorch CUDA version and Python release.
- **System Prompt & Chat Template Alignment:** Gemma models expect strict conversational turn delimiters (`start_of_turn` and `end_of_turn` tokens). Most modern GGUF node packs parse the model's embedded GGUF metadata automatically, but if the model outputs runaway text or repeats your instructions, manually select the **gemma** chat template preset in the node's formatting dropdown.
- **CPU Fallback Slowdowns:** If token generation crawls at 1–2 tokens per second despite having an NVIDIA or AMD GPU, the underlying `llama-cpp-python` library was installed as a CPU-only build. Reinstalling the GPU-accelerated wheel restores full tensor core offloading.

Want a breakdown of how to structure system prompts for Gemma inside ComfyUI?

### You

so could i swap out different LLMs models between different nodes

### Gemini

Yes—you can swap out and chain completely different GGUF LLM models across different nodes within a single ComfyUI workflow.

Because each GGUF Loader node instantiates its own independent model configuration and respects the sequential execution order of the graph, you can assign specialized models to different stages of a pipeline.

### How Multi-Model Swapping Works in Practice

1. **Parallel or Sequential Node Branching:**
  - **Node Group A (e.g., Gemma 4 E4B):** Configured with a system prompt specialized in visual composition, lighting, and artistic style to generate your positive image prompt.
  - **Node Group B (e.g., Qwen or Mistral):** Configured with a completely different system prompt to generate negative prompts, camera metadata, or narrative captions—or to critique and refine the output of Node Group A.
2. **VRAM Safety Through Sequential Unloading:**
  - ComfyUI executes nodes sequentially along dependency wires rather than loading the entire graph into VRAM at once.
  - As long as **unload_llm_after_run** (or **Auto Yield to ComfyUI**) is enabled on every GGUF generator node, ComfyUI will load Model A, generate its text, flush Model A completely out of VRAM, load Model B, generate its text, flush Model B out of VRAM, and finally load your diffusion model.
  - Even on an 8 GB or 12 GB GPU, you can chain multiple large models in one run without stacking their memory footprints.
3. **Dynamic Model Switching Without Rebuilding Graphs:**
  - **Multiple Loaders + Switch Node:** You can place two or three separate GGUF Loader nodes on the canvas—each pre-loaded with a different model and layer-offload setting—and route them through a string switch or bypass toggle to A/B test how different LLMs interpret the exact same seed concept.
  - **Single Loader Queue Batching:** Because the `.gguf` filename is an exposed widget parameter on the loader node, you can change the dropdown selection between runs—or use an input list/primitive node to automatically iterate through several different `.gguf` models in a single batch queue.

### Important Caveats When Mixing Different Model Families

- **Chat Template Mismatches:** Different model families require distinct formatting tokens (for example, Gemma uses `<start_of_turn>` tags, Llama 3 uses `<|start_header_id|>`, and Qwen/Mistral use ChatML `<|im_start|>`). If you swap models inside a single loader node—or route multiple loaders into one generator node—ensure the node's chat template setting is set to **Auto** (reading from the GGUF file's internal metadata) rather than hardcoded to a single family.
- **Disk-to-VRAM Latency:** Unloading Model A and loading Model B incurs a brief disk-read delay between nodes (typically 1 to 4 seconds on an NVMe SSD). If you have abundant VRAM (e.g., 24 GB+) and are running two small 4B–8B quantized models alongside a lightweight image model, you can keep `keep_model_loaded` enabled to eliminate reload latency between batch iterations; otherwise, always leave auto-unloading active.

Want to know how to pass structured variables (like character sheets or scene beats) between multiple LLM nodes?

### You

could i run fine tuned models on a node as well

### Gemini

Yes—you can run your own fine-tuned LLM models directly inside ComfyUI nodes, provided the model architecture matches a supported base family (such as Gemma, Llama, Qwen, or Mistral) and is converted into a compatible format.

How you load and swap them depends on whether you merged your fine-tune into standalone weights or kept it as a separate LoRA adapter.

### 1. Merged Fine-Tunes (Standalone `.gguf` Files)

Once your LoRA adapter is merged back into the base weights (e.g., via Unsloth, Axolotl, or `llama.cpp`'s conversion scripts) and quantized to `.gguf`, ComfyUI treats it identically to an official base release:

- **Drop-in Placement:** Place the custom `.gguf` file into `ComfyUI/models/LLM/` (or `ComfyUI/models/llm/` depending on the node pack) and refresh the browser. It will appear alongside base models in the loader's dropdown menu.
- **Multi-Node Specialization:** You can load two different fine-tunes in the same graph—for example, a POV/dialogue fine-tuned Gemma 4 model generating character monologue in Node 1, and a cinematographer/prompt-enhancer fine-tune translating that beat into visual staging tags in Node 2.
- **Preserve Chat Template Metadata:** When converting your fine-tune to `.gguf`, ensure the tokenizer's chat template metadata is preserved in the GGUF header (or manually select the base family's template preset in the node's settings) so your fine-tune's stop tokens and turn delimiters trigger cleanly.

### 2. Unmerged LoRA Adapters (Swapping Adapters Over One Base Model)

If you trained multiple lightweight LoRA adapters on top of the exact same base model (such as different character voices, styles, or camera directors) and want to swap adapters without storing multiple full-sized GGUF files on disk:

- **GGUF LoRA Side-Loading:** Certain `llama.cpp`-based node packs and `llama-server` bridge nodes expose a `lora_path` or `lora_name` input on the loader node. You convert your adapter into a `.gguf` LoRA file (`ggml-adapter-model.bin` / `.gguf`) and pair it with the base `.gguf` at runtime.
- **Native Safetensors LoRA Stacking:** If you load a fine-tuned model in native `.safetensors` format via ComfyUI's built-in **CLIPLoader** (which supports Gemma 4 architectures), you can attach standard **LoraLoaderModelOnly** nodes inline—allowing you to toggle, blend weights, or batch-sweep different fine-tuned LoRAs dynamically inside the node graph.

### Practical Checklist for Fine-Tuned GGUFs in ComfyUI

1

Merge & Quantize to GGUF

Export

**1.Merge & Quantize to GGUF:**Export.

Export your fine-tuned model as a merged 16-bit checkpoint and convert it to a quantized `.gguf` (such as `Q4_K_M` or `Q6_K`), verifying that the base model's chat template is embedded in the GGUF metadata. *Verification:* Confirm the resulting single `.gguf` file opens cleanly in a local GGUF runner or inspects without missing-tensor errors.

2

Stage in the ComfyUI LLM Directory

File Path

**2.Stage in the ComfyUI LLM Directory:**File Path.

Move the custom `.gguf` file into `ComfyUI/models/LLM/` (creating a subfolder per project or base family if you want clean organization in the node dropdown). *Verification:* Reload the ComfyUI web interface and confirm your custom filename appears in the GGUF Loader node's model list.

3

Verify Stop Tokens & Memory Yielding

Inference

**3.Verify Stop Tokens & Memory Yielding:**Inference.

Run a single test prompt with `unload_llm_after_run` (or **Auto Yield to ComfyUI**) enabled. Check that the model stops cleanly at the end of its response rather than hallucinating extra conversational turns. *Verification:* Output text terminates cleanly at your expected stop token, and GPU VRAM drops back to baseline before diffusion sampling starts.

Let me know how your fine-tune is packaged if you want exact setup details:

Want to see how to feed different fine-tuned LLM outputs into multi-shot video or image workflows?
