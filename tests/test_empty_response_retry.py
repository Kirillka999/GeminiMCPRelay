import unittest
from types import SimpleNamespace

import httpx
from google.genai import types

from gemini_mcp_relay.formatters import parse_request_payload
from gemini_mcp_relay.orchestrator import generate_content_loop, stream_generate_content_loop
from gemini_mcp_relay.server.api import _initialize_client_and_config


def _text_resp(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                index=0,
                finish_reason=types.FinishReason.STOP,
                content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
            )
        ]
    )


def _empty_parts_resp() -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                index=0,
                finish_reason=types.FinishReason.STOP,
                content=types.Content(role="model", parts=[]),
            )
        ]
    )


class EmptyResponseRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_retries_on_zero_chunks_empty_parts_and_whitespace(self):
        attempts = [
            [],  # 0 chunks
            [_empty_parts_resp()],  # empty parts list
            [_text_resp("   \n\t ")],  # whitespace-only text
            [_text_resp("recovered answer")],
        ]
        call_count = 0

        async def fake_stream(**_kwargs):
            nonlocal call_count
            chunks = attempts[call_count]
            call_count += 1

            async def _gen():
                for c in chunks:
                    yield c

            return _gen()

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=fake_stream))
        )

        collected = []
        async for chunk in stream_generate_content_loop(
            fake_client,
            "gemini-smartest",
            [types.Content(role="user", parts=[types.Part.from_text(text="hi")])],
            types.GenerateContentConfig(),
            {},
        ):
            collected.append(chunk)

        self.assertEqual(call_count, 4)
        self.assertEqual(len(collected), 1)
        self.assertEqual(collected[0].candidates[0].content.parts[0].text, "recovered answer")

    async def test_stream_yields_error_when_retries_exhausted_empty(self):
        call_count = 0

        async def fake_stream(**_kwargs):
            nonlocal call_count
            call_count += 1

            async def _gen():
                if False:
                    yield None

            return _gen()

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=fake_stream))
        )

        collected = []
        async for chunk in stream_generate_content_loop(
            fake_client,
            "gemini-smartest",
            [types.Content(role="user", parts=[types.Part.from_text(text="hi")])],
            types.GenerateContentConfig(),
            {},
        ):
            collected.append(chunk)

        self.assertEqual(call_count, 6)  # 1 initial + 5 retries
        self.assertEqual(len(collected), 1)
        self.assertIn("empty response", collected[0].candidates[0].content.parts[0].text.lower())

    async def test_nonstream_retries_on_empty_parts_and_whitespace(self):
        attempts = [_empty_parts_resp(), _text_resp("   "), _text_resp("ok")]
        idx = 0

        async def fake_generate(**_kwargs):
            nonlocal idx
            resp = attempts[idx]
            idx += 1
            return resp

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )

        res = await generate_content_loop(
            fake_client,
            "gemini-smartest",
            [types.Content(role="user", parts=[types.Part.from_text(text="hi")])],
            types.GenerateContentConfig(),
            {},
        )
        self.assertEqual(idx, 3)
        self.assertEqual(res.candidates[0].content.parts[0].text, "ok")

    async def test_routed_model_hook_captures_header(self):
        routed_state: dict[str, str] = {}
        client, _, _ = _initialize_client_and_config(
            api_key="test-key",
            base_url="http://127.0.0.1:8400",
            payload={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            mcp_declarations=[],
            routed_model_ref=routed_state,
        )
        try:
            hooks = client._api_client._async_httpx_client.event_hooks["response"]
            self.assertEqual(len(hooks), 1)
            fake_resp = httpx.Response(200, headers={"x-routed-model": "gemini-4-hydrogen"})
            await hooks[0](fake_resp)
            self.assertEqual(routed_state.get("model"), "gemini-4-hydrogen")
        finally:
            await client.aio.aclose()

    def test_parse_request_payload_preserves_include_thoughts_with_thinking_level(self):
        _, config = parse_request_payload({
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "config": {"thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True}},
        })
        self.assertIsNotNone(config.thinking_config)
        self.assertTrue(config.thinking_config.include_thoughts)
        self.assertEqual(str(config.thinking_config.thinking_level.value), "HIGH")


if __name__ == "__main__":
    unittest.main()
