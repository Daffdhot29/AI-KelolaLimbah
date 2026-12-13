import json
from collections.abc import AsyncIterator
import httpx
from core.config import LLM_BASE_URL, LLM_MAX_NEW_TOKENS, LLM_SERVER_MODEL, LLM_TIMEOUT_SECONDS


def _payload(messages: list, stream: bool) -> dict:
    if not messages:
        raise ValueError("Pesan untuk model tidak boleh kosong.")
    return {
        "model": LLM_SERVER_MODEL,
        "messages": messages,
        "max_tokens": LLM_MAX_NEW_TOKENS,
        "temperature": 0,
        "stream": stream,
    }


def _error(exc: httpx.HTTPError) -> RuntimeError:
    if isinstance(exc, httpx.HTTPStatusError):
        return RuntimeError(
            f"Server GGUF mengembalikan HTTP {exc.response.status_code}. "
            "Periksa log llama-server: model mungkin belum siap atau prompt melebihi konteks."
        )
    if isinstance(exc, httpx.TimeoutException):
        return RuntimeError("Server GGUF melewati batas waktu. Periksa beban CPU dan panjang konteks.")
    return RuntimeError(
        "Server GGUF tidak dapat dihubungi. Jalankan llama-server terlebih dahulu; "
        "lihat README.md dan periksa LLM_BASE_URL."
    )


def generate_answer(messages: list) -> str:
    try:
        with httpx.Client(timeout=httpx.Timeout(LLM_TIMEOUT_SECONDS, connect=5), trust_env=False) as client:
            response = client.post(f"{LLM_BASE_URL}/chat/completions", json=_payload(messages, False))
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"].get("content") or ""
    except httpx.HTTPError as exc:
        raise _error(exc) from exc
    if not answer.strip():
        raise RuntimeError("Server GGUF tidak menghasilkan jawaban.")
    return answer.strip()


async def generate_answer_stream(messages: list) -> AsyncIterator[str]:
    received = False
    finished = False
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(LLM_TIMEOUT_SECONDS, connect=5), trust_env=False,
        ) as client:
            async with client.stream(
                "POST", f"{LLM_BASE_URL}/chat/completions", json=_payload(messages, True),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        finished = True
                        break
                    event = json.loads(data)
                    if "error" in event:
                        raise RuntimeError("Server GGUF melaporkan kegagalan saat streaming. Periksa log server.")
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    chunk = choices[0].get("delta", {}).get("content") or ""
                    if chunk:
                        received = True
                        yield chunk
    except httpx.HTTPError as exc:
        raise _error(exc) from exc
    if not finished:
        raise RuntimeError("Stream GGUF terputus sebelum selesai.")
    if not received:
        raise RuntimeError("Server GGUF tidak menghasilkan jawaban.")
