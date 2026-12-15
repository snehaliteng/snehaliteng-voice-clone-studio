from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import av
import numpy as np
import soundfile as sf
from scipy import signal


def load_audio_bytes(raw_bytes: bytes, filename: str = "") -> Tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG/MP3/M4A/WebM bytes into mono float32 audio and sample rate."""
    # Try soundfile first (fast path for WAV, FLAC, OGG)
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        audio = _to_mono(np.asarray(data, dtype=np.float32))
        return audio, int(sr)
    except Exception:
        pass

    # Fallback to PyAV (bundled FFmpeg codecs) for MP3, M4A, WebM, AAC, etc.
    try:
        container = av.open(io.BytesIO(raw_bytes))
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in uploaded file.")

        resampler = av.AudioResampler(format="flt", layout="mono", rate=audio_stream.rate or 24000)
        chunks = []
        target_sr = audio_stream.rate or 24000

        for frame in container.decode(audio_stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                arr = rf.to_ndarray()
                chunks.append(arr.reshape(-1))

        # Flush resampler
        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rf in flushed:
                chunks.append(rf.to_ndarray().reshape(-1))

        if not chunks:
            raise ValueError("Decoded audio contains zero samples.")

        audio = np.concatenate(chunks).astype(np.float32)
        return audio, int(target_sr)
    except Exception as exc:
        raise ValueError(f"Could not decode audio file '{filename}': {exc}") from exc


def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        # soundfile returns (samples, channels); PyAV planar may be (channels, samples)
        if audio.shape[0] <= 8 and audio.shape[1] > audio.shape[0]:
            return np.mean(audio, axis=0, dtype=np.float32)
        return np.mean(audio, axis=1, dtype=np.float32)
    return audio.reshape(-1)


def prepare_reference_wav(
    raw_bytes: bytes,
    filename: str,
    dest_path: Path,
    target_sr: int = 24000,
    max_duration_sec: float = 25.0,
) -> Tuple[float, int]:
    """Decode, normalize, trim silence, resample to 24kHz mono WAV, and save."""
    audio, sr = load_audio_bytes(raw_bytes, filename=filename)

    if audio.size == 0 or not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    # Remove DC offset
    if audio.size > 0:
        audio = audio - float(np.mean(audio))

    # Resample to target_sr if different
    if sr != target_sr and audio.size > 0:
        gcd = np.gcd(sr, target_sr)
        up = target_sr // gcd
        down = sr // gcd
        audio = signal.resample_poly(audio, up, down).astype(np.float32)
        sr = target_sr

    # Lightly trim leading/trailing silence (below -38 dB of peak)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-5:
        raise ValueError("Audio appears to be silent. Please record or upload audible speech.")

    threshold = peak * (10 ** (-38 / 20))
    non_silent = np.where(np.abs(audio) > threshold)[0]
    if non_silent.size > 0:
        pad = int(0.15 * sr)
        start = max(0, int(non_silent[0]) - pad)
        end = min(audio.size, int(non_silent[-1]) + pad)
        audio = audio[start:end]

    duration_sec = float(audio.size) / float(sr)
    if duration_sec < 1.0:
        raise ValueError("Speech sample is too short (under 1 second). Please provide 3–15 seconds of clear speech.")

    # Cap overly long samples to keep VRAM & prompt encoding fast
    max_samples = int(max_duration_sec * sr)
    if audio.size > max_samples:
        audio = audio[:max_samples]
        duration_sec = float(audio.size) / float(sr)

    # Peak normalize to -1 dBFS (~0.89)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = (audio / peak) * 0.89

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_path), audio, sr, subtype="PCM_16")
    return duration_sec, sr
