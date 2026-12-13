"""Contract tests without downloading or loading an LLM."""

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from app import gguf_backend as backend


class GGUFBackendTests(unittest.TestCase):
    def test_sync_request_and_response(self):
        def handler(request):
            body = json.loads(request.content)
            self.assertFalse(body["stream"])
            self.assertEqual(body["messages"][0]["content"], "Halo")
            self.assertEqual(request.url.path, "/v1/chat/completions")
            return httpx.Response(200, json={"choices": [{"message": {"content": "Halo juga"}}]})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with patch.object(backend.httpx, "Client", return_value=client):
            self.assertEqual(backend.generate_answer([{"role": "user", "content": "Halo"}]), "Halo juga")

    def test_stream_unicode_and_completion(self):
        def handler(request):
            self.assertTrue(json.loads(request.content)["stream"])
            events = [
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": "Daur "}}]},
                {"choices": [{"delta": {"content": "ulang ♻"}}]},
                {"choices": [], "usage": {}},
            ]
            body = "\n\n".join("data: " + json.dumps(e) for e in events) + "\n\ndata: [DONE]\n\n"
            return httpx.Response(200, text=body)

        async def run():
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            with patch.object(backend.httpx, "AsyncClient", return_value=client):
                return "".join([part async for part in backend.generate_answer_stream([{"role": "user", "content": "Halo"}])])

        self.assertEqual(asyncio.run(run()), "Daur ulang ♻")

    def test_stream_disconnect_is_not_success(self):
        async def run():
            client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
                200, text='data: {"choices":[{"delta":{"content":"Sebagian"}}]}\n\n',
            )))
            with patch.object(backend.httpx, "AsyncClient", return_value=client):
                return [part async for part in backend.generate_answer_stream([{"role": "user", "content": "Halo"}])]

        with self.assertRaisesRegex(RuntimeError, "terputus"):
            asyncio.run(run())

    def test_server_error_and_missing_server(self):
        for status in (400, 503):
            with self.subTest(status=status):
                client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status)))
                with patch.object(backend.httpx, "Client", return_value=client):
                    with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                        backend.generate_answer([{"role": "user", "content": "Halo"}])

        def disconnected(request):
            raise httpx.ConnectError("refused", request=request)

        client = httpx.Client(transport=httpx.MockTransport(disconnected))
        with patch.object(backend.httpx, "Client", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "Jalankan llama-server"):
                backend.generate_answer([{"role": "user", "content": "Halo"}])


if __name__ == "__main__":
    unittest.main()
