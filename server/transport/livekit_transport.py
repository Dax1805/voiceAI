from typing import AsyncIterable
from .interface import ITransport


class LiveKitTransport(ITransport):
    def __init__(self):
        # TODO: init server participant and audio track publisher
        pass

    async def publish_audio(self, frame_iter: AsyncIterable[bytes]) -> None:
        # TODO: write frames to a LiveKit RemoteAudioTrack
        async for _ in frame_iter:
            pass

    def subscribe_user_audio(self) -> AsyncIterable[bytes]:
        # TODO: yield PCM frames from user mic track
        async def gen():
            while False:
                yield b""

        return gen()
