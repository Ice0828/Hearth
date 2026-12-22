Hearth multilingual native speech. No model weights or network clients. ARM64 CPU, optional explicit Vulkan and Cohere Transcribe 2 NPU.
The NPU runtime links the shared unified libggml*.so family from the whisper-hexagon build (one ggml-hexagon registry and one HTP session per process; it shares the staged libggml-htp-v<arch>.so DSP skeletons for Hexagon v69, v73, v75, v79, v81 and v85).
Cohere Arabic, Transcribe 2 (Nano or full), and Fun-ASR: bounded finals. Optional NVIDIA Nemotron 3 speaker labels with Nano. Voxtral: bounded windowed partials.
Primary runtime backend is checked; this does not claim every graph operation executes on GPU. Frontends remain CPU.
Not measured on the owner phone. Exact source, recipe, compiler, ABI and artifact hashes: runtime-build.json.
