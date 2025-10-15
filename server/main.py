from __future__ import annotations
import os
from typing import Optional, AsyncIterable
from datetime import datetime
from pathlib import Path
import numpy as np
import soundfile as sf

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# ------- Globals (assigned during lifespan) -------
tts = None  # PiperTTS
llm = None  # LlamaClient
transport = None  # LiveKitTransport (stub ok)
stt = None  # WhisperSTT

OUT_DIR = Path(os.getenv("OUT_DIR", r"C:\Users\danny\OneDrive\Desktop\voiceAI\out"))


# ------- helpers -------
async def _tts_stream_to_wav(text_stream: AsyncIterable[str], out_dir: Path,
                             sample_rate: int = 16000) -> Path:
    assert tts is not None, "TTS not initialized"
    pcm = bytearray()
    async for frame in tts.synth_stream(text_stream):
        pcm += frame
    audio_i16 = np.frombuffer(pcm, dtype=np.int16)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tts-{datetime.now():%Y%m%d-%H%M%S}.wav"
    sf.write(str(out_path), audio_i16, samplerate=sample_rate, subtype="PCM_16")
    return out_path


async def _one_chunk(text: str) -> AsyncIterable[str]:
    yield text


async def _synth_to_wav(text: str, out_dir: Path, sample_rate: int = 16000) -> Path:
    assert tts is not None, "TTS not initialized"
    pcm = bytearray()
    async for frame in tts.synth_stream(_one_chunk(text)):
        pcm += frame
    audio_i16 = np.frombuffer(pcm, dtype=np.int16)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tts-{datetime.now():%Y%m%d-%H%M%S}.wav"
    sf.write(str(out_path), audio_i16, samplerate=sample_rate, subtype="PCM_16")
    return out_path


# ------- lifespan (startup/shutdown) -------
@asynccontextmanager
async def lifespan(app: FastAPI):
    os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin")
    os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin")
    os.add_dll_directory(r"C:\Program Files\NVIDIA\CUDNN\v9.14\bin")
    # 1) load env
    load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")
    print("PIPER_MODEL_PATH =", os.getenv("PIPER_MODEL_PATH"))
    print("PIPER_CONFIG_PATH =", os.getenv("PIPER_CONFIG_PATH"))

    # 2) import heavy deps AFTER env
    from server.tts.piper_tts import PiperTTS
    from server.llm.llama_client import LlamaClient
    from server.transport.livekit_transport import LiveKitTransport
    from server.stt.whisper_stream import WhisperSTT

    # 3) instantiate globals
    global tts, llm, transport, stt
    llm = LlamaClient()
    transport = LiveKitTransport()
    tts = PiperTTS()
    stt = WhisperSTT()

    # (debug) list routes
    for r in app.router.routes:
        print("ROUTE:", getattr(r, "path", r), getattr(r, "methods", None))

    yield
    # optional cleanup here


app = FastAPI(lifespan=lifespan)


# ------- routes -------
@app.get("/health")
def health():
    return {"ok": True}


from server.orchestrator.dialogue import text_to_speech_loop


@app.post("/chat_tts")
async def chat_tts(
        text: str = Query(..., description="User text to send to LLM (falls back to echo)")):
    if not (tts and llm):
        raise HTTPException(503, "Service not initialized yet")

    prompt = f"Be concise. Reply to: {text}"

    async def llm_text_iter():
        async for tok in llm.stream(prompt):
            yield tok

    wav_path = await _tts_stream_to_wav(llm_text_iter(), OUT_DIR)
    return {"wav_path": str(wav_path)}


@app.post("/say")
async def say(text: str = Query(..., description="Text to speak")):
    if not (tts and llm and transport):
        raise HTTPException(503, "Service not initialized yet")
    await text_to_speech_loop(
        user_text=text,
        llm_stream_fn=llm.stream,
        tts_stream_fn=tts.synth_stream,
        publish_audio_fn=transport.publish_audio,
    )
    return {"status": "played"}


@app.post("/tts_test")
async def tts_test(text: str = Query(..., description="Text to synthesize to WAV")):
    if not tts:
        raise HTTPException(503, "TTS not initialized yet")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"tts-{datetime.now():%Y%m%d-%H%M%S}.wav"
    wav_bytes = tts.synth_wav_bytes(text)  # uses the fixed method inside PiperTTS
    with open(out_path, "wb") as f:
        f.write(wav_bytes)
    return {"wav_path": str(out_path), "bytes": len(wav_bytes)}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if not stt:
        raise HTTPException(503, "STT not initialized")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_DIR / f"upload-{datetime.now():%Y%m%d-%H%M%S}-{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    try:
        result = stt.transcribe_file(str(tmp_path))
        print(result)
        return result
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


@app.post("/conversation")
async def conversation(file: UploadFile = File(...)):
    """
    Takes an audio file, transcribes it, sends the text to the LLM,
    generates a spoken response via TTS, and returns both text and audio.
    """
    if not (stt and tts and llm):
        raise HTTPException(503, "One or more services not initialized")

    OUT_DIR = Path(os.getenv("OUT_DIR", r"C:\Users\danny\OneDrive\Desktop\voiceAI\out"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_DIR / f"conv-{datetime.now():%Y%m%d-%H%M%S}-{file.filename}"

    # Step 1: Save the uploaded audio file
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    try:
        # Step 2: Transcribe (Speech → Text)
        stt_result = stt.transcribe_file(str(tmp_path))
        user_text = stt_result.get("text", "").strip()
        print(f"[Conversation] Transcribed: {user_text}")

        # Step 3: Generate LLM response (Text → Text)
        system_prompt = (
            "You are a helpful and conversational AI voice assistant. "
            "Respond naturally and concisely in one or two sentences."
        )
        stop = ["\nUser:", "User:", "</s>"]
        options = {"num_ctx": 4096}

        reply_text = await llm.chat_or_generate(system_prompt, user_text)
        if not reply_text or reply_text.lower().startswith(("you are a helpful", "respond naturally", "assistant:", "user:")):
            reply_text = "Looks good—your pipeline is live. What should we try next?"

        # Guards against echo or empty reply
        if not reply_text:
            reply_text = await llm.complete_chat(system_prompt, user_text, stop=stop, options=options)

        # If /api/chat also fails for your server, fall back to /api/generate with a plain prompt:
        if not reply_text:
            legacy_prompt = f"{system_prompt}\n\nUser: {user_text}\nAssistant:"
            reply_text = await llm.complete_generate(legacy_prompt, stop=stop, options=options)

        # Final guard against echo
        if not reply_text or reply_text.strip().startswith(("You are a helpful", "Respond naturally", "Assistant:", "User:")):
            reply_text = "Looks good—your pipeline is working! What would you like to try next?"

        # Step 4: Convert reply to speech (Text → Audio)
        wav_bytes = tts.synth_wav_bytes(reply_text)
        out_wav = OUT_DIR / f"reply-{datetime.now():%Y%m%d-%H%M%S}.wav"
        with open(out_wav, "wb") as wf:
            wf.write(wav_bytes)
        print(f"[Conversation] TTS output saved to {out_wav}")

        return {
            "user_text": user_text,
            "reply_text": reply_text,
            "audio_file": str(out_wav),
            "audio_size_bytes": len(wav_bytes),
        }

    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
