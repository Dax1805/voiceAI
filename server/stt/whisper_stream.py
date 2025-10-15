from __future__ import annotations
import os
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

DEFAULT_SR = 16000


@dataclass
class Segment:
    start: float
    end: float
    text: str


class WhisperSTT:
    def __init__(self):
        model_name   = os.getenv("WHISPER_MODEL", "base.en")
        want_device  = os.getenv("WHISPER_DEVICE", "cuda")  # try cuda first
        want_compute = os.getenv("WHISPER_COMPUTE", "float16")

        try:
            # Try GPU first
            self.model = WhisperModel(
                model_name,
                device="cuda" if want_device == "cuda" else "auto",
                compute_type=want_compute,
                download_root=os.getenv("WHISPER_CACHE")  # optional
            )
            # quick probe (loads model and runs a no-op)
            _ = self.model.transcribe(np.zeros(16000, dtype="float32"), language="en", vad_filter=False)
            print("[Whisper] Using CUDA:", want_compute)
        except Exception as e:
            print("[Whisper] CUDA unavailable -> falling back to CPU. Reason:", e)
            self.model = WhisperModel(
                model_name,
                device="cpu",
                compute_type=os.getenv("WHISPER_COMPUTE_CPU", "int8")
            )

    def _ensure_mono_16k(self, audio: np.ndarray, sr: int) -> np.ndarray:
        # Convert stereo -> mono
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        # Resample to 16k if needed (quick linear resampler to avoid heavy deps)
        if sr != DEFAULT_SR:
            # simple linear resample
            x_old = np.linspace(0, 1, num=len(audio), endpoint=False)
            x_new = np.linspace(0, 1, num=int(len(audio) * DEFAULT_SR / sr), endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(audio.dtype)
        return audio

    def transcribe_file(self, path: str, vad: bool = True) -> dict:
        """Return a dict with 'text' and 'segments' list."""
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        audio = self._ensure_mono_16k(audio, sr)

        segments, info = self.model.transcribe(
            audio=audio,
            language="en",  # set None for auto
            vad_filter=vad,
            vad_parameters={"min_silence_duration_ms": 250},
            beam_size=1
        )

        collected: List[Segment] = []
        full_text = []
        for seg in segments:
            collected.append(Segment(start=seg.start, end=seg.end, text=seg.text))
            full_text.append(seg.text.strip())

        return {
            "text": " ".join(full_text).strip(),
            "segments": [s.__dict__ for s in collected],
            "duration": info.duration,
            "language": getattr(info, "language", "en")
        }
