from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio_utils import prepare_reference_wav

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
VOICES_DIR = BASE_DIR / "voices"
OUTPUTS_DIR = BASE_DIR / "outputs"
VOICES_META_PATH = VOICES_DIR / "voices.json"
OUTPUTS_META_PATH = OUTPUTS_DIR / "outputs.json"

MODEL_ID = os.environ.get("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-Base")

VOICES_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VoiceClone Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _split_text_chunks(text: str, max_chars: int = 240) -> List[str]:
    """Split long text along sentence boundaries to keep VRAM usage low on 6GB GPUs."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?。！？])\s+", cleaned)
    chunks: List[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Split overly long sentences by commas or spaces
            words = sent.split(" ")
            part = ""
            for w in words:
                candidate = f"{part} {w}".strip()
                if len(candidate) <= max_chars:
                    part = candidate
                else:
                    if part:
                        chunks.append(part)
                    part = w
            if part:
                chunks.append(part)
        elif len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        chunks.append(current)
    return chunks


class TTSManager:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._lock = threading.Lock()
        self._model = None
        self.loading = False
        self.error: Optional[str] = None
        self.prompt_cache: Dict[tuple[str, bool], Any] = {}

    def get_gpu_stats(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            allocated_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
            reserved_mb = torch.cuda.memory_reserved(0) / (1024 * 1024)
            total_mb = props.total_memory / (1024 * 1024)
            return {
                "cuda_available": True,
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_allocated_mb": round(max(allocated_mb, reserved_mb), 1),
                "vram_total_mb": round(total_mb, 1),
            }
        return {
            "cuda_available": False,
            "gpu_name": "CPU",
            "vram_allocated_mb": 0.0,
            "vram_total_mb": 0.0,
        }

    def status(self) -> Dict[str, Any]:
        stats = self.get_gpu_stats()
        stats.update(
            {
                "model_id": self.model_id,
                "model_loaded": self._model is not None,
                "loading": self.loading,
                "error": self.error,
            }
        )
        return stats

    def ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            self.loading = True
            self.error = None
            try:
                from huggingface_hub import snapshot_download
                from qwen_tts import Qwen3TTSModel

                if torch.cuda.is_available():
                    device_map = "cuda:0"
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                else:
                    device_map = "cpu"
                    dtype = torch.float32

                model_path = self.model_id
                if not Path(self.model_id).exists():
                    try:
                        model_path = snapshot_download(self.model_id, local_files_only=True)
                    except Exception:
                        model_path = snapshot_download(self.model_id)

                self._model = Qwen3TTSModel.from_pretrained(
                    model_path,
                    device_map=device_map,
                    dtype=dtype,
                )
                return self._model
            except Exception as exc:
                self.error = str(exc)
                raise
            finally:
                self.loading = False

    def invalidate_voice(self, voice_id: str) -> None:
        self.prompt_cache.pop((voice_id, True), None)
        self.prompt_cache.pop((voice_id, False), None)

    def synthesize(
        self,
        voice: Dict[str, Any],
        text: str,
        language: str,
        mode: str,
    ) -> Dict[str, Any]:
        model = self.ensure_loaded()
        wav_path = VOICES_DIR / voice["filename"]
        if not wav_path.exists():
            raise FileNotFoundError("Voice reference WAV file is missing.")

        ref_text = (voice.get("ref_text") or "").strip()
        if mode == "xvector":
            use_xvec = True
        elif mode == "icl":
            if not ref_text:
                raise ValueError(
                    "High Fidelity ICL mode requires a transcript for the voice sample. "
                    "Use Auto or Fast Speaker Vector mode, or add a transcript to your voice."
                )
            use_xvec = False
        else:
            use_xvec = len(ref_text) == 0

        cache_key = (voice["id"], use_xvec)
        chunks = _split_text_chunks(text, max_chars=240)
        if not chunks:
            raise ValueError("Please enter non-empty text to synthesize.")

        start_t = time.perf_counter()
        with self._lock:
            prompt_items = self.prompt_cache.get(cache_key)
            if prompt_items is None:
                ref_audio_np, ref_sr = sf.read(str(wav_path), dtype="float32")
                prompt_items = model.create_voice_clone_prompt(
                    ref_audio=(ref_audio_np, int(ref_sr)),
                    ref_text=None if use_xvec else ref_text,
                    x_vector_only_mode=use_xvec,
                )
                self.prompt_cache[cache_key] = prompt_items

            generated_parts: List[np.ndarray] = []
            sample_rate = 24000
            for idx, chunk in enumerate(chunks):
                wavs, sr = model.generate_voice_clone(
                    text=chunk,
                    language=language or "Auto",
                    voice_clone_prompt=prompt_items,
                )
                sample_rate = int(sr)
                wav_arr = np.asarray(wavs[0], dtype=np.float32)
                generated_parts.append(wav_arr)
                if idx < len(chunks) - 1:
                    generated_parts.append(np.zeros(int(0.12 * sample_rate), dtype=np.float32))

            if torch.cuda.is_available():
                torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_t
        full_audio = np.concatenate(generated_parts) if len(generated_parts) > 1 else generated_parts[0]

        # Normalize softly if clipping
        peak = float(np.max(np.abs(full_audio))) if full_audio.size else 0.0
        if peak > 0.98:
            full_audio = (full_audio / peak) * 0.95

        out_id = uuid.uuid4().hex[:10]
        out_filename = f"{out_id}.wav"
        out_path = OUTPUTS_DIR / out_filename
        sf.write(str(out_path), full_audio, sample_rate, subtype="PCM_16")

        duration_sec = float(full_audio.size) / float(sample_rate)
        rtf = elapsed / duration_sec if duration_sec > 0 else 0.0
        gpu_stats = self.get_gpu_stats()

        return {
            "id": out_id,
            "filename": out_filename,
            "audio_url": f"/api/outputs/{out_id}",
            "voice_id": voice["id"],
            "voice_name": voice["name"],
            "text": text,
            "language": language,
            "mode_used": "xvector" if use_xvec else "icl",
            "duration_sec": round(duration_sec, 3),
            "generation_time_sec": round(elapsed, 3),
            "rtf": round(rtf, 3),
            "sample_rate": sample_rate,
            "device": gpu_stats["gpu_name"] if gpu_stats["cuda_available"] else "CPU",
            "vram_allocated_mb": gpu_stats["vram_allocated_mb"],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }


tts_manager = TTSManager(MODEL_ID)
meta_lock = threading.Lock()


class SynthesizeRequest(BaseModel):
    voice_id: str
    text: str = Field(..., min_length=1, max_length=5000)
    language: str = "English"
    mode: str = "auto"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
async def get_status() -> JSONResponse:
    return JSONResponse(tts_manager.status())


@app.post("/api/model/load")
async def load_model() -> JSONResponse:
    try:
        await asyncio.to_thread(tts_manager.ensure_loaded)
        return JSONResponse(tts_manager.status())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {exc}") from exc


@app.get("/api/voices")
async def list_voices() -> List[Dict[str, Any]]:
    with meta_lock:
        return _read_json(VOICES_META_PATH, [])


@app.post("/api/voices")
async def create_voice(
    file: UploadFile = File(...),
    name: str = Form(...),
    ref_text: str = Form(""),
) -> Dict[str, Any]:
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Voice profile name is required.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    voice_id = uuid.uuid4().hex[:10]
    wav_filename = f"{voice_id}.wav"
    dest_path = VOICES_DIR / wav_filename

    try:
        duration_sec, sr = await asyncio.to_thread(
            prepare_reference_wav,
            raw_bytes,
            file.filename or "audio.wav",
            dest_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio processing error: {exc}") from exc

    entry = {
        "id": voice_id,
        "name": clean_name,
        "filename": wav_filename,
        "duration_sec": round(duration_sec, 2),
        "sample_rate": sr,
        "ref_text": ref_text.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with meta_lock:
        voices = _read_json(VOICES_META_PATH, [])
        voices.insert(0, entry)
        _write_json(VOICES_META_PATH, voices)

    return entry


@app.get("/api/voices/{voice_id}/audio")
async def get_voice_audio(voice_id: str) -> FileResponse:
    with meta_lock:
        voices = _read_json(VOICES_META_PATH, [])
    voice = next((v for v in voices if v["id"] == voice_id), None)
    if not voice:
        raise HTTPException(status_code=404, detail="Voice not found.")
    wav_path = VOICES_DIR / voice["filename"]
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Voice audio file not found.")
    return FileResponse(str(wav_path), media_type="audio/wav")


@app.delete("/api/voices/{voice_id}")
async def delete_voice(voice_id: str) -> Dict[str, str]:
    with meta_lock:
        voices = _read_json(VOICES_META_PATH, [])
        remaining = [v for v in voices if v["id"] != voice_id]
        target = next((v for v in voices if v["id"] == voice_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Voice not found.")
        _write_json(VOICES_META_PATH, remaining)

    tts_manager.invalidate_voice(voice_id)
    wav_path = VOICES_DIR / target["filename"]
    if wav_path.exists():
        wav_path.unlink(missing_ok=True)
    return {"status": "deleted"}


@app.post("/api/synthesize")
async def synthesize_speech(req: SynthesizeRequest) -> Dict[str, Any]:
    with meta_lock:
        voices = _read_json(VOICES_META_PATH, [])
    voice = next((v for v in voices if v["id"] == req.voice_id), None)
    if not voice:
        raise HTTPException(status_code=404, detail="Selected voice sample not found.")

    try:
        result = await asyncio.to_thread(
            tts_manager.synthesize,
            voice,
            req.text,
            req.language,
            req.mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc

    with meta_lock:
        outputs = _read_json(OUTPUTS_META_PATH, [])
        outputs.insert(0, result)
        outputs = outputs[:30]
        _write_json(OUTPUTS_META_PATH, outputs)

    return result


@app.get("/api/outputs")
async def list_outputs() -> List[Dict[str, Any]]:
    with meta_lock:
        return _read_json(OUTPUTS_META_PATH, [])


@app.get("/api/outputs/{output_id}")
async def get_output_audio(output_id: str) -> FileResponse:
    out_path = OUTPUTS_DIR / f"{output_id}.wav"
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Generated audio not found.")
    return FileResponse(str(out_path), media_type="audio/wav")


@app.delete("/api/outputs/{output_id}")
async def delete_output(output_id: str) -> Dict[str, str]:
    with meta_lock:
        outputs = _read_json(OUTPUTS_META_PATH, [])
        remaining = [o for o in outputs if o["id"] != output_id]
        _write_json(OUTPUTS_META_PATH, remaining)

    out_path = OUTPUTS_DIR / f"{output_id}.wav"
    if out_path.exists():
        out_path.unlink(missing_ok=True)
    return {"status": "deleted"}
