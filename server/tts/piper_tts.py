import asyncio
import io
import numpy as np
import os
import wave

from piper.voice import PiperVoice

from server.utils.audio import frameize_pcm16
from .interface import ITTS

SAMPLE_RATE = 16000


class PiperTTS(ITTS):
    def __init__(self):
        model = os.getenv("PIPER_MODEL_PATH")
        cfg = os.getenv("PIPER_CONFIG_PATH")

        if not model or not cfg:
            raise RuntimeError("PiperTTS: PIPER_MODEL_PATH and/or PIPER_CONFIG_PATH not set.")
        if not os.path.isfile(model):
            raise FileNotFoundError(f"PiperTTS: model not found at {model}")
        if not os.path.isfile(cfg):
            raise FileNotFoundError(f"PiperTTS: config not found at {cfg}")

        # Load model
        self.voice = PiperVoice.load(model, cfg)
        # Warm-up once (small dummy sentence)
        self.voice.synthesize("warm-up complete")

    async def synth_stream(self, text_chunks):
        """
        Convert streaming text chunks to 20-ms PCM16 frames.
        Compatible with current Piper versions.
        """
        async for chunk in text_chunks:
            pcm = b""
            for audio_array in self.voice.synthesize(chunk):
                if isinstance(audio_array, np.ndarray):
                    pcm += audio_array.tobytes()
                elif isinstance(audio_array, (bytes, bytearray)):
                    pcm += audio_array
            for frame in frameize_pcm16(pcm, ms=20, sample_rate=SAMPLE_RATE):
                yield frame
                await asyncio.sleep(0)

    def synth_wav_bytes(self, text: str) -> bytes:
        """
        Generate a playable WAV entirely in memory.

        First, try PiperVoice.synthesize_wav() with a proper wave.Wave_write
        (some versions require this). If unavailable, fall back to collecting
        PCM from synthesize() and wrapping it in a WAV header.
        """
        # --- Attempt 1: use synthesize_wav with a real wave writer ---
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                # synthesize_wav will set framerate/format itself on wf
                self.voice.synthesize_wav(text, wf)  # <- preferred path
            return buf.getvalue()
        except Exception:
            pass  # fall back

        # --- Attempt 2: collect PCM via synthesize() and build WAV header ---
        pcm = b""
        for chunk in self.voice.synthesize(text):
            if isinstance(chunk, np.ndarray):
                pcm += chunk.tobytes()
            elif isinstance(chunk, (bytes, bytearray)):
                pcm += chunk
        # If still empty, return empty to signal upstream
        if not pcm:
            return b""

        # Default to 16k mono; you can read actual sample_rate from config if needed
        sample_rate = 16000
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
        return buf.getvalue()
