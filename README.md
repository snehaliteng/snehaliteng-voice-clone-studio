# VoiceClone Studio

A local, open-source voice cloning website that runs on your **NVIDIA GPU** using **Qwen3-TTS** (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`), **PyTorch CUDA**, and **FastAPI**.

## Features
- **Record or Upload Your Voice Sample**:
  - Record directly in your browser with a live waveform visualizer and suggested reading scripts (lossless 16-bit WAV capture).
  - Or upload `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, or `.webm` files (decoded locally via `soundfile` / `PyAV`, no external `ffmpeg` binary required).
- **Zero-Shot Voice Cloning**:
  - **High-Fidelity ICL Mode** when you provide the transcript of your voice sample.
  - **Transcript-Free Speaker Embedding Mode** (`x_vector_only_mode`) when no transcript is provided.
- **NVIDIA GPU Accelerated**:
  - Runs in `bfloat16`/`float16` on CUDA (designed to fit comfortably in 6 GB VRAM such as the RTX 3050).
  - Live GPU name & VRAM usage monitor in the UI, plus cached voice clone prompts and automatic sentence chunking for long text.

## Running the Website

```powershell
cd C:\Users\sneha\.gemini\antigravity\scratch\voice-clone-studio
.\start.ps1
```

Then open **http://127.0.0.1:8000** in your browser.
