from typing import AsyncIterable


class ISTT:
    async def stream(self, pcm_frames: AsyncIterable[bytes]) -> AsyncIterable[dict]:
        """
        Yield transcript events, e.g.:
        {"type":"partial","text":"..."} or {"type":"final","text":"hello there"}
        """
        raise NotImplementedError
