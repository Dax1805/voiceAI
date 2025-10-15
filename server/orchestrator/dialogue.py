from typing import AsyncIterable, Callable


async def text_to_speech_loop(
        user_text: str,
        llm_stream_fn: Callable[[str], AsyncIterable[str]],
        tts_stream_fn: Callable[[AsyncIterable[str]], AsyncIterable[bytes]],
        publish_audio_fn: Callable[[AsyncIterable[bytes]], None],
):
    # 1) Turn user text into a prompt (very basic)
    prompt = f"You are a concise assistant. User said: {user_text}"

    # 2) LLM streaming
    async def token_iter():
        async for tok in llm_stream_fn(prompt):
            yield tok

    # 3) TTS streaming over LLM chunks
    async def audio_iter():
        async for frame in tts_stream_fn(token_iter()):
            yield frame

    # 4) Publish to transport
    await publish_audio_fn(audio_iter())
