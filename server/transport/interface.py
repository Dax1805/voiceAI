from typing import AsyncIterable


class ITransport:
    async def publish_audio(self, frame_iter: AsyncIterable[bytes]) -> None:
        """Publish PCM16/16k mono frames to the user (bot track)."""
        raise NotImplementedError

    def subscribe_user_audio(self) -> AsyncIterable[bytes]:
        """Get user's PCM frames (already decoded by transport)."""
        raise NotImplementedError
