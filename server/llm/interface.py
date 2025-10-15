from typing import AsyncIterable


class ILLM:
    async def stream(self, prompt: str) -> AsyncIterable[str]:
        """Yield tokens/strings as they are generated."""
        raise NotImplementedError
