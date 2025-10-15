import os, json, httpx, asyncio
from typing import AsyncIterable, Optional, Dict, Any, List


class LlamaClient:
    def __init__(self):
        self.url = os.getenv("LLAMA_ENDPOINT", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("LLAMA_MODEL", "qwen2.5:3b-instruct")
        self.timeout = float(os.getenv("LLAMA_TIMEOUT", "30"))

    def _is_instruct(self) -> bool:
        return "instruct" in (self.model or "").lower()

    async def stream_chat(self, system_prompt: str, user_prompt: str,
                          stop: Optional[List[str]] = None,
                          options: Optional[Dict[str, Any]] = None) -> AsyncIterable[str]:
        """Try /api/chat (stream). If the server 404s, yield nothing and let caller fallback."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
        }
        if stop or options:
            payload["options"] = {**(options or {})}
            if stop: payload["options"]["stop"] = stop
        try:
            timeout = httpx.Timeout(120.0, connect=30.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{self.url}/api/chat", json=payload) as r:
                    if r.status_code == 404:
                        return  # server has no /api/chat; caller will fallback
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line:
                            await asyncio.sleep(0);
                            continue
                        try:
                            ev = json.loads(line)
                        except Exception:
                            continue
                        if "message" in ev and ev["message"].get("role") == "assistant":
                            chunk = ev["message"].get("content") or ""
                            if chunk: yield chunk
                        elif "delta" in ev:
                            chunk = ev.get("delta") or ""
                            if chunk: yield chunk
        except Exception as e:
            print(f"[LlamaClient] stream_chat failed: {e}")

    async def complete_chat(self, system_prompt: str, user_prompt: str,
                            stop: Optional[List[str]] = None,
                            options: Optional[Dict[str, Any]] = None) -> str:
        """Try /api/chat (non-stream). If 404, return '' and let caller fallback."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }
        if stop or options:
            payload["options"] = {**(options or {})}
            if stop: payload["options"]["stop"] = stop

        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout)) as client:
            resp = await client.post(f"{self.url}/api/chat", json=payload)
            if resp.status_code == 404:
                return ""
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message") or {}
            text = msg.get("content") or data.get("response") or ""
            return text.strip()

    async def complete_generate(self, prompt: str,
                                stop: Optional[List[str]] = None,
                                options: Optional[Dict[str, Any]] = None) -> str:
        """Fallback for servers without /api/chat."""
        payload: Dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        if stop or options:
            payload["options"] = {**(options or {})}
            if stop: payload["options"]["stop"] = stop
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout)) as client:
            resp = await client.post(f"{self.url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return (data.get("response") or "").strip()

    async def chat_or_generate(self, system_prompt: str, user_prompt: str) -> str:
        """Unified entrypoint: try chat (if available), else generate with a template."""
        # Prefer chat if server supports it and model is instruct.
        if self._is_instruct():
            txt = await self.complete_chat(system_prompt, user_prompt,
                                           stop=["User:", "\nUser:", "</s>"],
                                           options={"num_ctx": 4096})
            if txt:
                return txt

        # Template for models (incl. base) via /api/generate
        # Qwen instructs are fine with a simple merged prompt too.
        prompt = f"{system_prompt}\n\nUser: {user_prompt}\nAssistant:"
        return await self.complete_generate(prompt,
                                            stop=["\nUser:", "User:", "</s>"],
                                            options={"num_ctx": 4096})
