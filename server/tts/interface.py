from typing import AsyncIterable, Iterable


class ITTS:
    async def synth_stream(self, text_chunks: AsyncIterable[str]) -> AsyncIterable[bytes]:
        """Yield PCM16 mono 16k frames (e.g., 20ms) for each incoming text chunk."""
        raise NotImplementedError
