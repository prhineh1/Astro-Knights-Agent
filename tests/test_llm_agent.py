"""Unit tests for structured-output LLMAgent, clients, and pre-masking telemetry."""

from __future__ import annotations

from http.client import BadStatusLine, IncompleteRead
import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from astro_knights_engine import (
    GameOutcome,
    GameState,
    TurnPhase,
    apply_action,
    build_initial_mvp_state,
    get_legal_actions,
)

from astro_knights_agent import (
    DECISION_SCHEMA_NAME,
    DEFAULT_SYSTEM_PROMPT,
    DecisionTrace,
    EngineAdapter,
    FewShotExample,
    LLMAgent,
    LLMClientError,
    LLMResponse,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    TokenUsage,
    build_decision_schema,
    build_decision_schema_for_prompt,
    serialize_decision_prompt,
    summarize_traces,
    validate_decision_response,
)


def _advance_to_player_main(seed: int = 42) -> GameState:
    state = build_initial_mvp_state(rng_seed=seed)
    while state.phase != TurnPhase.PLAYER_MAIN or state.pending_resolution is not None:
        legal = get_legal_actions(state)
        state = apply_action(state, legal[0].action_id)
    return state


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class TestDecisionSchemaAndValidation(unittest.TestCase):
    def test_build_decision_schema_strict_and_sorted(self) -> None:
        schema = build_decision_schema([3, 1, 2, 2])
        self.assertEqual(schema["type"], "object")
        self.assertEqual(schema["required"], ["action_id", "reasoning"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["action_id"]["type"], "integer")
        self.assertEqual(schema["properties"]["action_id"]["enum"], [1, 2, 3])
        self.assertEqual(schema["properties"]["reasoning"]["type"], "string")
        self.assertNotIn("minLength", schema["properties"]["reasoning"])

    def test_build_decision_schema_for_prompt_matches_prompt_keys(self) -> None:
        state = _advance_to_player_main()
        prompt = serialize_decision_prompt(state)
        schema = build_decision_schema_for_prompt(prompt)
        expected = list(range(1, len(prompt.actions) + 1))
        self.assertEqual(schema["properties"]["action_id"]["enum"], expected)

    def test_build_decision_schema_rejects_invalid_numbers(self) -> None:
        with self.assertRaises(ValueError):
            build_decision_schema([])
        with self.assertRaises(ValueError):
            build_decision_schema([True, 1])
        with self.assertRaises(ValueError):
            build_decision_schema(["1"])  # type: ignore[list-item]

    def test_validate_decision_response_cases(self) -> None:
        legal = [1, 2, 3]

        ok = validate_decision_response(
            '{"action_id": 2, "reasoning": "Play Fuel for energy."}',
            legal,
        )
        self.assertTrue(ok.json_parse_ok)
        self.assertTrue(ok.schema_valid)
        self.assertTrue(ok.is_legal)
        self.assertEqual(ok.parsed_action_number, 2)
        self.assertEqual(ok.reasoning, "Play Fuel for energy.")
        self.assertIsNone(ok.error)

        # Malformed JSON, markdown fences (no repair!), and non-standard constants.
        for bad_json in (
            "{not valid json",
            '```json\n{"action_id": 1, "reasoning": "fenced"}\n```',
            '{"action_id": 1, "reasoning": "nan", "extra": NaN}',
            '{"action_id": 1, "action_id": 2, "reasoning": "dup"}',
        ):
            with self.subTest(raw=bad_json):
                res = validate_decision_response(bad_json, legal)
                self.assertFalse(res.json_parse_ok)
                self.assertFalse(res.schema_valid)
                self.assertFalse(res.is_legal)
                assert res.error is not None
                self.assertTrue(res.error.startswith("invalid_json:"))

        # Non-object, missing fields, extra fields, and wrong types -> schema_invalid.
        for schema_bad in (
            "[1, 2, 3]",
            '"hello"',
            '{"action_id": 1}',
            '{"reasoning": "missing action"}',
            '{"action_id": 1, "reasoning": "ok", "confidence": 0.9}',
            '{"action_id": "1", "reasoning": "string id"}',
            '{"action_id": true, "reasoning": "bool id"}',
            '{"action_id": 1.0, "reasoning": "float id"}',
            '{"action_id": 1, "reasoning": 42}',
            '{"action_id": 1, "reasoning": null}',
        ):
            with self.subTest(raw=schema_bad):
                res = validate_decision_response(schema_bad, legal)
                self.assertTrue(res.json_parse_ok)
                self.assertFalse(res.schema_valid)
                self.assertFalse(res.is_legal)
                assert res.error is not None
                self.assertTrue(res.error.startswith("schema_invalid:"))

        # Structurally valid JSON but out-of-range action_id -> schema_valid=True, is_legal=False.
        for illegal_id in (0, 4, -1):
            with self.subTest(illegal_id=illegal_id):
                res = validate_decision_response(
                    json.dumps({"action_id": illegal_id, "reasoning": "out of range"}),
                    legal,
                )
                self.assertTrue(res.json_parse_ok)
                self.assertTrue(res.schema_valid)
                self.assertFalse(res.is_legal)
                self.assertEqual(res.parsed_action_number, illegal_id)
                assert res.error is not None
                self.assertTrue(res.error.startswith("illegal_action:"))

        # Non-contiguous legal action numbers list sorted values instead of a misleading range.
        non_contig = validate_decision_response(
            '{"action_id": 2, "reasoning": "gap pick"}',
            [1, 3],
        )
        self.assertTrue(non_contig.json_parse_ok)
        self.assertTrue(non_contig.schema_valid)
        self.assertFalse(non_contig.is_legal)
        self.assertEqual(
            non_contig.error,
            "illegal_action: action_id 2 is not in legal actions (1, 3)",
        )


class TestLLMClients(unittest.TestCase):
    def test_mock_client_supports_strings_responses_callables_and_exhaustion(self) -> None:
        usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        boom = LLMClientError("simulated outage")
        client = MockLLMClient(
            [
                '{"action_id": 1, "reasoning": "str"}',
                LLMResponse(raw_text='{"action_id": 2, "reasoning": "resp"}', latency_ms=12.5, token_usage=usage, model="custom"),
                lambda idx, _prompt, schema: json.dumps({"action_id": schema["properties"]["action_id"]["enum"][0], "reasoning": f"cb-{idx}"}),
                boom,
            ],
            default_latency_ms=3.0,
            token_usage=usage,
        )
        schema = build_decision_schema([1, 2])

        r0 = client.generate("p0", response_schema=schema, system_prompt="sys")
        self.assertEqual(r0.raw_text, '{"action_id": 1, "reasoning": "str"}')
        self.assertEqual(r0.latency_ms, 3.0)
        self.assertEqual(r0.token_usage, usage)

        r1 = client.generate("p1", response_schema=schema)
        self.assertEqual(r1.latency_ms, 12.5)
        self.assertEqual(r1.model, "custom")

        r2 = client.generate("p2", response_schema=schema)
        self.assertEqual(json.loads(r2.raw_text)["reasoning"], "cb-2")

        with self.assertRaises(LLMClientError):
            client.generate("p3", response_schema=schema)

        with self.assertRaises(IndexError):
            client.generate("p4", response_schema=schema)

        self.assertEqual(len(client.calls), 5)
        self.assertEqual(client.calls[0].prompt, "p0")
        self.assertEqual(client.calls[0].system_prompt, "sys")
        self.assertEqual(client.calls[0].response_schema, schema)

    def test_mock_client_cycle_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            MockLLMClient([], default_latency_ms=-1.0)
        empty = MockLLMClient([])
        with self.assertRaises(IndexError):
            empty.generate("p", response_schema=build_decision_schema([1]))

        cycled = MockLLMClient(["a", "b"], cycle=True)
        schema = build_decision_schema([1])
        self.assertEqual(cycled.generate("p", response_schema=schema).raw_text, "a")
        self.assertEqual(cycled.generate("p", response_schema=schema).raw_text, "b")
        self.assertEqual(cycled.generate("p", response_schema=schema).raw_text, "a")

    def test_openai_compatible_client_from_env(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                OpenAICompatibleLLMClient.from_env()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            with self.assertRaises(ValueError):
                OpenAICompatibleLLMClient.from_env()

        with patch.dict(
            os.environ,
            {
                "ASTRO_KNIGHTS_LLM_API_KEY": "ak-secret",
                "ASTRO_KNIGHTS_LLM_BASE_URL": "https://example.test/v1/",
                "ASTRO_KNIGHTS_LLM_MODEL": "test-model-1",
                "ASTRO_KNIGHTS_LLM_TEMPERATURE": "0.25",
                "ASTRO_KNIGHTS_LLM_TIMEOUT": "15.5",
                "ASTRO_KNIGHTS_LLM_MAX_TOKENS": "256",
            },
            clear=True,
        ):
            client = OpenAICompatibleLLMClient.from_env()
            self.assertEqual(client.api_key, "ak-secret")
            self.assertEqual(client.base_url, "https://example.test/v1")
            self.assertEqual(client.model, "test-model-1")
            self.assertEqual(client.temperature, 0.25)
            self.assertEqual(client.timeout_s, 15.5)
            self.assertEqual(client.max_tokens, 256)

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-fallback", "OPENAI_BASE_URL": "https://fallback.test/v1", "OPENAI_MODEL": "gpt-test"},
            clear=True,
        ):
            client = OpenAICompatibleLLMClient.from_env()
            self.assertEqual(client.api_key, "sk-fallback")
            self.assertEqual(client.base_url, "https://fallback.test/v1")
            self.assertEqual(client.model, "gpt-test")

        with patch.dict(os.environ, {"ASTRO_KNIGHTS_LLM_MODEL": "local-llm"}, clear=True):
            local_client = OpenAICompatibleLLMClient.from_env(allow_empty_api_key=True)
            self.assertEqual(local_client.api_key, "")
            self.assertEqual(local_client.model, "local-llm")

        # Empty or whitespace-only optional numeric env vars are treated as unset.
        with patch.dict(
            os.environ,
            {
                "ASTRO_KNIGHTS_LLM_API_KEY": "ak-secret",
                "ASTRO_KNIGHTS_LLM_MODEL": "test-model-1",
                "ASTRO_KNIGHTS_LLM_TEMPERATURE": "   ",
                "ASTRO_KNIGHTS_LLM_TIMEOUT": "",
                "ASTRO_KNIGHTS_LLM_MAX_TOKENS": " \t ",
            },
            clear=True,
        ):
            ws_client = OpenAICompatibleLLMClient.from_env(
                default_temperature=0.4,
                default_timeout_s=12.0,
            )
            self.assertEqual(ws_client.temperature, 0.4)
            self.assertEqual(ws_client.timeout_s, 12.0)
            self.assertIsNone(ws_client.max_tokens)

    def test_openai_compatible_client_generate_and_errors(self) -> None:
        captured: dict[str, object] = {}
        raw_content = '  {"action_id": 1, "reasoning": "keep whitespace verbatim"}  '

        def fake_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["timeout"] = timeout
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            envelope = {
                "model": "server-model-v2",
                "choices": [{"message": {"content": raw_content}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
            }
            return _FakeHTTPResponse(json.dumps(envelope).encode("utf-8"))

        client = OpenAICompatibleLLMClient(
            model="req-model",
            api_key="secret-key",
            base_url="https://api.example.test/v1/",
            temperature=0.0,
            timeout_s=22.0,
            max_tokens=128,
            extra_headers={"X-Custom": "1"},
            urlopen_fn=fake_urlopen,
        )
        schema = build_decision_schema([1, 2])
        resp = client.generate(
            "board prompt",
            response_schema=schema,
            system_prompt="sys prompt",
            schema_name="custom_schema",
        )

        self.assertEqual(captured["url"], "https://api.example.test/v1/chat/completions")
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["timeout"], 22.0)
        headers = {k.lower(): v for k, v in captured["headers"].items()}  # type: ignore[union-attr]
        self.assertEqual(headers["authorization"], "Bearer secret-key")
        self.assertEqual(headers["content-type"], "application/json")
        self.assertEqual(headers["x-custom"], "1")

        body = captured["body"]
        assert isinstance(body, dict)
        self.assertEqual(body["model"], "req-model")
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["max_tokens"], 128)
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "sys prompt"},
                {"role": "user", "content": "board prompt"},
            ],
        )
        self.assertEqual(
            body["response_format"],
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "custom_schema",
                    "strict": True,
                    "schema": schema,
                },
            },
        )

        # Verbatim raw text preserved without stripping.
        self.assertEqual(resp.raw_text, raw_content)
        self.assertEqual(resp.model, "server-model-v2")
        self.assertGreaterEqual(resp.latency_ms, 0.0)
        self.assertEqual(
            resp.token_usage,
            TokenUsage(prompt_tokens=120, completion_tokens=18, total_tokens=138),
        )

        # HTTP error handling.
        def http_fail(req, timeout=None):  # type: ignore[no-untyped-def]
            raise HTTPError(req.full_url, 429, "Too Many Requests", hdrs=None, fp=io.BytesIO(b"rate limited"))  # type: ignore[arg-type]

        err_client = OpenAICompatibleLLMClient(model="m", api_key="k", urlopen_fn=http_fail)
        with self.assertRaisesRegex(LLMClientError, "HTTP error 429.*rate limited"):
            err_client.generate("p", response_schema=schema)

        # Large HTTP error bodies are bounded and marked truncated.
        oversized_body = b"x" * 6000

        def http_big_fail(req, timeout=None):  # type: ignore[no-untyped-def]
            raise HTTPError(req.full_url, 502, "Bad Gateway", hdrs=None, fp=io.BytesIO(oversized_body))  # type: ignore[arg-type]

        big_err_client = OpenAICompatibleLLMClient(model="m", api_key="k", urlopen_fn=http_big_fail)
        with self.assertRaises(LLMClientError) as ctx:
            big_err_client.generate("p", response_schema=schema)
        self.assertIn("... [truncated]", str(ctx.exception))
        self.assertLess(len(str(ctx.exception)), 4300)

        # Network and mid-stream HTTPException errors are wrapped in LLMClientError.
        for exc_to_raise, pattern in (
            (URLError("connection refused"), "connection refused"),
            (IncompleteRead(b"partial"), "IncompleteRead"),
            (BadStatusLine("garbage"), "garbage"),
        ):
            with self.subTest(exc=type(exc_to_raise).__name__):
                def transport_fail(req, timeout=None, _exc=exc_to_raise):  # type: ignore[no-untyped-def]
                    raise _exc

                net_client = OpenAICompatibleLLMClient(model="m", api_key="k", urlopen_fn=transport_fail)
                with self.assertRaisesRegex(LLMClientError, pattern):
                    net_client.generate("p", response_schema=schema)

        # Bad envelope handling (including refusal / finish_reason details).
        for bad_payload in (b"not-json", b"[]", b"{}", b'{"choices": [{"message": {}}]}'):
            with self.subTest(payload=bad_payload):
                bad_client = OpenAICompatibleLLMClient(
                    model="m",
                    api_key="k",
                    urlopen_fn=lambda _req, timeout=None, data=bad_payload: _FakeHTTPResponse(data),
                )
                with self.assertRaises(LLMClientError):
                    bad_client.generate("p", response_schema=schema)

        refusal_payload = json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "content_filter",
                        "message": {"content": None, "refusal": "Policy refusal"},
                    }
                ]
            }
        ).encode("utf-8")
        refusal_client = OpenAICompatibleLLMClient(
            model="m",
            api_key="k",
            urlopen_fn=lambda _req, timeout=None: _FakeHTTPResponse(refusal_payload),
        )
        with self.assertRaises(LLMClientError) as refusal_ctx:
            refusal_client.generate("p", response_schema=schema)
        self.assertIn("Policy refusal", str(refusal_ctx.exception))
        self.assertIn("content_filter", str(refusal_ctx.exception))

    def test_openai_compatible_client_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            OpenAICompatibleLLMClient(model="", api_key="k")
        with self.assertRaises(ValueError):
            OpenAICompatibleLLMClient(model="m", api_key="k", base_url="")
        for bad_temp in (-0.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(temperature=bad_temp):
                with self.assertRaises(ValueError):
                    OpenAICompatibleLLMClient(model="m", api_key="k", temperature=bad_temp)
        for bad_timeout in (0, -5.0, float("nan"), float("inf")):
            with self.subTest(timeout_s=bad_timeout):
                with self.assertRaises(ValueError):
                    OpenAICompatibleLLMClient(model="m", api_key="k", timeout_s=bad_timeout)
        with self.assertRaises(ValueError):
            OpenAICompatibleLLMClient(model="m", api_key="k", max_tokens=0)
        with self.assertRaises(ValueError):
            OpenAICompatibleLLMClient(model="m", api_key="k", response_format="xml")
        with self.assertRaises(ValueError):
            OpenAICompatibleLLMClient(model="m", api_key="k", response_format=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            OpenAICompatibleLLMClient(model="m", api_key="k", extra_body=["not-a-dict"])  # type: ignore[arg-type]
        for bad_extra in (
            {1: "non-string-key"},
            {"top_p": float("nan")},
            {"presence_penalty": float("inf")},
            {"bad_obj": object()},
            {"bad_set": {1, 2}},
            {"messages": []},
            {"stream": True},
            {"model": "other-model"},
        ):
            with self.subTest(extra_body=bad_extra):
                with self.assertRaises(ValueError):
                    OpenAICompatibleLLMClient(model="m", api_key="k", extra_body=bad_extra)  # type: ignore[arg-type]

    def test_openai_compatible_client_reasoning_fields_and_truncation(self) -> None:
        schema = build_decision_schema([1, 2])

        # 1. reasoning_content + completion_tokens_details.reasoning_tokens + finish_reason.
        payload_with_reasoning_content = {
            "model": "qwen3-thinking",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"action_id": 2, "reasoning": "final pick"}',
                        "reasoning_content": "Let me analyze the boss HP first.",
                        "reasoning": "fallback should be ignored when reasoning_content is present",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 60,
                "total_tokens": 160,
                "completion_tokens_details": {"reasoning_tokens": 45},
            },
        }
        client = OpenAICompatibleLLMClient(
            model="qwen3-thinking",
            api_key="",
            urlopen_fn=lambda _req, timeout=None: _FakeHTTPResponse(
                json.dumps(payload_with_reasoning_content).encode("utf-8")
            ),
        )
        resp = client.generate("p", response_schema=schema)
        self.assertEqual(resp.finish_reason, "stop")
        self.assertEqual(resp.reasoning_content, "Let me analyze the boss HP first.")
        self.assertEqual(
            resp.token_usage,
            TokenUsage(
                prompt_tokens=100,
                completion_tokens=60,
                total_tokens=160,
                reasoning_tokens=45,
            ),
        )

        # 2. Fallback to message.reasoning when reasoning_content is absent/empty,
        #    and token usage containing only reasoning_tokens.
        payload_reasoning_fallback = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"action_id": 1, "reasoning": "done"}',
                        "reasoning_content": "",
                        "reasoning": "fallback thought trace",
                    },
                }
            ],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 12}},
        }
        fallback_client = OpenAICompatibleLLMClient(
            model="r1",
            api_key="k",
            urlopen_fn=lambda _req, timeout=None: _FakeHTTPResponse(
                json.dumps(payload_reasoning_fallback).encode("utf-8")
            ),
        )
        fb_resp = fallback_client.generate("p", response_schema=schema)
        self.assertEqual(fb_resp.reasoning_content, "fallback thought trace")
        self.assertEqual(fb_resp.token_usage, TokenUsage(reasoning_tokens=12))

        # 3. finish_reason="length" with content=null or missing returns empty raw_text
        #    and preserves reasoning_content / reasoning_tokens instead of raising.
        for message_obj in (
            {"content": None, "reasoning_content": "Ran out of budget mid-thought."},
            {"reasoning": "Missing content key while thinking."},
        ):
            with self.subTest(message=message_obj):
                trunc_payload = {
                    "choices": [{"finish_reason": "length", "message": message_obj}],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 512,
                        "total_tokens": 562,
                        "completion_tokens_details": {"reasoning_tokens": 512},
                    },
                }
                trunc_client = OpenAICompatibleLLMClient(
                    model="thinking-model",
                    api_key="k",
                    urlopen_fn=lambda _req, timeout=None, d=trunc_payload: _FakeHTTPResponse(
                        json.dumps(d).encode("utf-8")
                    ),
                )
                trunc_resp = trunc_client.generate("p", response_schema=schema)
                self.assertEqual(trunc_resp.raw_text, "")
                self.assertEqual(trunc_resp.finish_reason, "length")
                self.assertIsNotNone(trunc_resp.reasoning_content)
                assert trunc_resp.token_usage is not None
                self.assertEqual(trunc_resp.token_usage.reasoning_tokens, 512)

        # 4. finish_reason="length" with partial content preserves raw_text verbatim.
        partial_payload = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": '{"action_id": 1, "reas'},
                }
            ]
        }
        partial_client = OpenAICompatibleLLMClient(
            model="thinking-model",
            api_key="k",
            urlopen_fn=lambda _req, timeout=None: _FakeHTTPResponse(
                json.dumps(partial_payload).encode("utf-8")
            ),
        )
        partial_resp = partial_client.generate("p", response_schema=schema)
        self.assertEqual(partial_resp.raw_text, '{"action_id": 1, "reas')
        self.assertEqual(partial_resp.finish_reason, "length")

    def test_openai_compatible_client_payload_config_and_env(self) -> None:
        schema = build_decision_schema([1, 2])
        extra = {
            "reasoning_effort": "medium",
            "max_completion_tokens": 4096,
            "top_p": 0.95,
            "presence_penalty": 1.5,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        client = OpenAICompatibleLLMClient(
            model="o3-mini",
            api_key="k",
            temperature=None,
            response_format="none",
            extra_body=extra,
        )
        # Mutating caller dict must not affect the client.
        extra["chat_template_kwargs"]["enable_thinking"] = False  # type: ignore[index]

        body = client.build_request_body("prompt", response_schema=schema)
        self.assertNotIn("temperature", body)
        self.assertNotIn("response_format", body)
        self.assertEqual(body["reasoning_effort"], "medium")
        self.assertEqual(body["max_completion_tokens"], 4096)
        self.assertEqual(body["top_p"], 0.95)
        self.assertEqual(body["presence_penalty"], 1.5)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})

        # json_object mode omits schema wrapper.
        obj_client = OpenAICompatibleLLMClient(
            model="local-think",
            api_key="",
            temperature=0.6,
            response_format="json_object",
        )
        obj_body = obj_client.build_request_body("prompt", response_schema=schema)
        self.assertEqual(obj_body["temperature"], 0.6)
        self.assertEqual(obj_body["response_format"], {"type": "json_object"})

        # from_env parses temperature=none, response_format, and extra_body.
        with patch.dict(
            os.environ,
            {
                "ASTRO_KNIGHTS_LLM_API_KEY": "k",
                "ASTRO_KNIGHTS_LLM_MODEL": "o3-mini",
                "ASTRO_KNIGHTS_LLM_TEMPERATURE": "none",
                "ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT": "json_object",
                "ASTRO_KNIGHTS_LLM_EXTRA_BODY": '{"reasoning_effort": "high"}',
            },
            clear=True,
        ):
            env_client = OpenAICompatibleLLMClient.from_env()
            self.assertIsNone(env_client.temperature)
            self.assertEqual(env_client.response_format, "json_object")
            self.assertEqual(env_client.extra_body, {"reasoning_effort": "high"})

        # Invalid ASTRO_KNIGHTS_LLM_EXTRA_BODY fails loudly (including NaN/Infinity and reserved keys).
        for bad_json in (
            "not-json",
            "[1, 2]",
            '"str"',
            '{"top_p": NaN}',
            '{"top_p": Infinity}',
            '{"stream": true}',
            '{"messages": []}',
            '{"model": "override"}',
        ):
            with self.subTest(extra_body=bad_json):
                with patch.dict(
                    os.environ,
                    {
                        "ASTRO_KNIGHTS_LLM_API_KEY": "k",
                        "ASTRO_KNIGHTS_LLM_MODEL": "m",
                        "ASTRO_KNIGHTS_LLM_EXTRA_BODY": bad_json,
                    },
                    clear=True,
                ):
                    with self.assertRaises(ValueError):
                        OpenAICompatibleLLMClient.from_env()


class TestLLMAgent(unittest.TestCase):
    def test_valid_decision_composes_prompt_rag_and_logs_trace(self) -> None:
        state = _advance_to_player_main(seed=42)
        legal = get_legal_actions(state)
        prompt = serialize_decision_prompt(state, legal)
        target_num = 1
        raw = json.dumps({"action_id": target_num, "reasoning": "Start main phase cleanly."})
        usage = TokenUsage(prompt_tokens=200, completion_tokens=20, total_tokens=220)

        client = MockLLMClient(
            [LLMResponse(raw_text=raw, latency_ms=42.5, token_usage=usage)]
        )
        seen_by_sink: list[DecisionTrace] = []
        agent = LLMAgent(client, name="test-llm", trace_sink=seen_by_sink.append)

        chosen = agent.select_action(state, legal)
        self.assertEqual(chosen, prompt.action_id_for_number(target_num))

        # Prompt combines Phase 2.2 board snapshot + Phase 2.3 card RAG + Legal Actions.
        self.assertEqual(len(client.calls), 1)
        call = client.calls[0]
        self.assertEqual(call.prompt, prompt.text)
        self.assertIn("Card & Rules Reference (verbatim from GameState catalogs):", call.prompt)
        self.assertEqual(call.system_prompt, DEFAULT_SYSTEM_PROMPT)
        self.assertEqual(call.schema_name, DECISION_SCHEMA_NAME)
        self.assertEqual(
            call.response_schema["properties"]["action_id"]["enum"],
            list(range(1, len(prompt.actions) + 1)),
        )

        # Trace captures all required fields and is JSON-serializable.
        self.assertEqual(len(agent.traces), 1)
        self.assertEqual(seen_by_sink, list(agent.traces))
        trace = agent.traces[0]
        self.assertEqual(trace.turn, state.turn_number)
        self.assertEqual(trace.phase, state.phase.value)
        self.assertIsNone(trace.pending_kind)
        self.assertEqual(trace.legal_action_count, len(legal))
        self.assertEqual(trace.prompt_action_count, len(prompt.actions))
        self.assertEqual(trace.raw_output, raw)
        self.assertTrue(trace.json_parse_ok)
        self.assertTrue(trace.schema_valid)
        self.assertTrue(trace.pre_masking_legal)
        self.assertEqual(trace.retry_count, 0)
        self.assertFalse(trace.used_fallback)
        self.assertEqual(trace.action_id, chosen)
        self.assertEqual(trace.chosen_action_number, target_num)
        self.assertEqual(trace.reasoning, "Start main phase cleanly.")
        self.assertEqual(trace.latency_ms, 42.5)
        self.assertEqual(trace.initial_latency_ms, 42.5)
        self.assertIsNone(trace.initial_error)
        self.assertEqual(trace.token_usage, usage)
        self.assertEqual(len(trace.attempts), 1)

        # JSON round-trip check.
        dumped = json.dumps(trace.to_dict())
        self.assertEqual(json.loads(dumped)["raw_output"], raw)

        # include_card_context=False omits RAG block.
        no_rag_client = MockLLMClient([raw])
        no_rag_agent = LLMAgent(no_rag_client, include_card_context=False)
        no_rag_agent.select_action(state, legal)
        self.assertNotIn("Card & Rules Reference", no_rag_client.calls[0].prompt)

    def test_retry_recovery_never_hides_initial_illegal_output(self) -> None:
        state = _advance_to_player_main(seed=7)
        legal = get_legal_actions(state)
        prompt = serialize_decision_prompt(state, legal)
        illegal_num = len(prompt.actions) + 5

        cases = [
            ("malformed_json", "{broken", False, False, False),
            ("missing_field", '{"action_id": 1}', True, False, False),
            ("illegal_action_id", json.dumps({"action_id": illegal_num, "reasoning": "bad"}), True, True, False),
            ("client_error", LLMClientError("HTTP 502 from https://internal.example/v1: <html>secret</html>"), False, False, True),
        ]

        for label, bad_first, exp_parse_ok, exp_schema_ok, exp_client_err in cases:
            with self.subTest(case=label):
                valid_raw = json.dumps({"action_id": 1, "reasoning": f"recovered-{label}"})
                u0 = TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
                u1 = TokenUsage(prompt_tokens=130, completion_tokens=15, total_tokens=145)
                first_resp = (
                    bad_first
                    if isinstance(bad_first, Exception)
                    else LLMResponse(raw_text=bad_first, latency_ms=20.0, token_usage=u0)
                )
                client = MockLLMClient(
                    [first_resp, LLMResponse(raw_text=valid_raw, latency_ms=30.0, token_usage=u1)]
                )
                agent = LLMAgent(client, max_retries=2)

                chosen = agent.select_action(state, legal)
                self.assertEqual(chosen, prompt.action_id_for_number(1))
                self.assertEqual(len(client.calls), 2)
                if exp_client_err:
                    # Resends base prompt unchanged so infrastructure error details never leak.
                    self.assertEqual(client.calls[1].prompt, prompt.text)
                    self.assertNotIn("internal.example", client.calls[1].prompt)
                    self.assertNotIn("<html>secret</html>", client.calls[1].prompt)
                else:
                    self.assertIn("Retry Feedback (attempt 2):", client.calls[1].prompt)
                    self.assertIn(f"1..{len(prompt.actions)}", client.calls[1].prompt)

                trace = agent.traces[0]
                self.assertEqual(trace.raw_output, "" if exp_client_err else bad_first)
                self.assertEqual(trace.json_parse_ok, exp_parse_ok)
                self.assertEqual(trace.schema_valid, exp_schema_ok)
                self.assertFalse(trace.pre_masking_legal)
                self.assertEqual(trace.initial_client_error, exp_client_err)
                self.assertEqual(trace.retry_count, 1)
                self.assertFalse(trace.used_fallback)
                self.assertEqual(trace.reasoning, f"recovered-{label}")
                self.assertEqual(len(trace.attempts), 2)
                self.assertTrue(trace.attempts[1].is_legal)
                self.assertEqual(agent.pre_masking_illegal_action_rate, 0.0 if exp_client_err else 1.0)

                if not exp_client_err:
                    self.assertEqual(trace.latency_ms, 50.0)
                    self.assertEqual(trace.initial_latency_ms, 20.0)
                    self.assertEqual(
                        trace.token_usage,
                        TokenUsage(prompt_tokens=230, completion_tokens=25, total_tokens=255),
                    )
                else:
                    self.assertEqual(trace.token_usage, u1)

    def test_fallback_policy_when_retries_exhausted(self) -> None:
        state = _advance_to_player_main(seed=11)
        legal = get_legal_actions(state)
        expected_default = min(a.action_id for a in legal)

        client = MockLLMClient(["bad1", "bad2", "bad3"])
        agent = LLMAgent(client, max_retries=2)
        chosen = agent.select_action(state, legal)

        self.assertEqual(chosen, expected_default)
        self.assertEqual(len(client.calls), 3)
        trace = agent.traces[0]
        self.assertEqual(trace.raw_output, "bad1")
        self.assertFalse(trace.json_parse_ok)
        self.assertFalse(trace.schema_valid)
        self.assertFalse(trace.pre_masking_legal)
        self.assertEqual(trace.retry_count, 2)
        self.assertTrue(trace.used_fallback)
        self.assertIn("fallback after 3 failed attempt(s)", trace.reasoning)
        self.assertEqual(trace.action_id, expected_default)

        # max_retries=0 falls back immediately after the first failed attempt.
        zero_client = MockLLMClient(['{"action_id": 999, "reasoning": "nope"}'])
        custom_target = legal[-1].action_id
        zero_agent = LLMAgent(
            zero_client,
            max_retries=0,
            fallback_policy=lambda _s, acts: acts[-1].action_id,
        )
        self.assertEqual(zero_agent.select_action(state, legal), custom_target)
        self.assertEqual(len(zero_client.calls), 1)
        self.assertEqual(zero_agent.traces[0].retry_count, 0)
        self.assertTrue(zero_agent.traces[0].used_fallback)

        # Broken custom fallback returning an illegal action fails loudly.
        bad_fb_agent = LLMAgent(
            MockLLMClient(["oops"]),
            max_retries=0,
            fallback_policy=lambda _s, _acts: "not_a_legal_action",
        )
        with self.assertRaises(ValueError):
            bad_fb_agent.select_action(state, legal)

    def test_pre_masking_illegal_action_rate_accounting(self) -> None:
        state = _advance_to_player_main(seed=3)
        legal = get_legal_actions(state)
        prompt = serialize_decision_prompt(state, legal)
        oob = len(prompt.actions) + 1

        # 5 decisions:
        # 1. Valid on first try.
        # 2. Malformed JSON -> recovered on retry 1.
        # 3. Missing schema field -> recovered on retry 1.
        # 4. Illegal action_id -> exhausted retries -> fallback.
        # 5. Client error -> recovered on retry 1.
        client = MockLLMClient(
            [
                LLMResponse('{"action_id": 1, "reasoning": "ok"}', latency_ms=10.0, token_usage=TokenUsage(10, 5, 15)),
                LLMResponse("oops", latency_ms=10.0),
                LLMResponse('{"action_id": 1, "reasoning": "fixed json"}', latency_ms=10.0),
                LLMResponse('{"action_id": 1}', latency_ms=10.0),
                LLMResponse('{"action_id": 1, "reasoning": "fixed schema"}', latency_ms=10.0),
                LLMResponse(json.dumps({"action_id": oob, "reasoning": "bad1"}), latency_ms=10.0),
                LLMResponse(json.dumps({"action_id": oob, "reasoning": "bad2"}), latency_ms=10.0),
                LLMClientError("timeout"),
                LLMResponse('{"action_id": 1, "reasoning": "fixed err"}', latency_ms=10.0, token_usage=TokenUsage(20, 8, 28)),
            ]
        )
        agent = LLMAgent(client, max_retries=1)
        for _ in range(5):
            chosen = agent.select_action(state, legal)
            self.assertIn(chosen, {a.action_id for a in legal})

        summary = agent.telemetry_summary()
        self.assertEqual(summary.total_decisions, 5)
        self.assertEqual(summary.pre_masking_legal_count, 1)
        # Client errors are tracked separately so outages do not skew model illegal rate.
        self.assertEqual(summary.pre_masking_illegal_count, 3)
        self.assertAlmostEqual(summary.pre_masking_illegal_rate, 0.75)
        self.assertAlmostEqual(agent.pre_masking_illegal_action_rate, 0.75)
        self.assertEqual(summary.json_parse_error_count, 1)
        self.assertEqual(summary.schema_invalid_count, 1)
        self.assertEqual(summary.illegal_action_id_count, 1)
        self.assertEqual(summary.client_error_count, 1)
        self.assertEqual(summary.retry_recovered_count, 3)
        self.assertEqual(summary.fallback_count, 1)
        self.assertEqual(summary.total_retries, 4)
        self.assertEqual(summary.total_prompt_tokens, 30)
        self.assertEqual(summary.total_completion_tokens, 13)
        self.assertEqual(summary.total_tokens, 43)
        self.assertGreater(summary.total_latency_ms, 0.0)
        self.assertEqual(json.loads(json.dumps(summary.to_dict()))["pre_masking_illegal_rate"], 0.75)

        # When all decisions are client errors, model-only illegal rate is 0.0 (no ZeroDivisionError).
        err_only_agent = LLMAgent(MockLLMClient([LLMClientError("down")]), max_retries=0)
        err_only_agent.select_action(state, legal)
        err_only_summary = err_only_agent.telemetry_summary()
        self.assertEqual(err_only_summary.client_error_count, 1)
        self.assertEqual(err_only_summary.pre_masking_illegal_count, 0)
        self.assertEqual(err_only_summary.pre_masking_illegal_rate, 0.0)

        agent.reset_traces()
        self.assertEqual(agent.traces, ())
        self.assertEqual(agent.telemetry_summary().total_decisions, 0)
        self.assertEqual(summarize_traces(()).pre_masking_illegal_rate, 0.0)

    def test_completes_full_solo_game_clean_and_adversarial(self) -> None:
        adapter = EngineAdapter()

        # 1. Clean valid LLM always choosing the last legal action (for variety).
        clean_client = MockLLMClient(
            [
                lambda _i, _p, schema: json.dumps(
                    {
                        "action_id": schema["properties"]["action_id"]["enum"][-1],
                        "reasoning": "Pick final legal option.",
                    }
                )
            ],
            default_latency_ms=5.0,
            cycle=True,
        )
        clean_agent = LLMAgent(clean_client, name="clean-llm")
        clean_run = adapter.run_game(clean_agent, seed=3)

        self.assertFalse(clean_run.stalled)
        self.assertNotEqual(clean_run.outcome, GameOutcome.IN_PROGRESS)
        self.assertEqual(clean_run.final_state.phase, TurnPhase.GAME_OVER)
        self.assertEqual(len(clean_agent.traces), clean_run.agent_decisions)
        self.assertEqual(clean_agent.pre_masking_illegal_action_rate, 0.0)
        self.assertEqual(clean_agent.telemetry_summary().fallback_count, 0)
        self.assertEqual(clean_agent.telemetry_summary().total_retries, 0)

        # 2. Adversarial client failing the first attempt of every 3rd decision.
        decision_counter = {"calls": 0}
        injected_faults = 0

        def adversarial_fn(_call_idx: int, prompt_text: str, schema: dict) -> str:
            nonlocal injected_faults
            is_retry = "Retry Feedback (" in prompt_text
            if not is_retry:
                decision_counter["calls"] += 1
                idx = decision_counter["calls"]
                if idx % 3 == 0:
                    injected_faults += 1
                    fault_kind = (idx // 3) % 3
                    if fault_kind == 0:
                        return "not valid json"
                    if fault_kind == 1:
                        return '{"action_id": 1}'
                    max_num = max(schema["properties"]["action_id"]["enum"])
                    return json.dumps({"action_id": max_num + 99, "reasoning": "illegal"})
            return json.dumps(
                {
                    "action_id": schema["properties"]["action_id"]["enum"][0],
                    "reasoning": "Legal recovery or clean turn.",
                }
            )

        adv_client = MockLLMClient([adversarial_fn], default_latency_ms=2.0, cycle=True)
        adv_agent = LLMAgent(adv_client, name="adversarial-llm", max_retries=1)
        adv_run = adapter.run_game(adv_agent, seed=3)

        self.assertFalse(adv_run.stalled)
        self.assertNotEqual(adv_run.outcome, GameOutcome.IN_PROGRESS)
        self.assertEqual(adv_run.final_state.phase, TurnPhase.GAME_OVER)
        summary = adv_agent.telemetry_summary()
        self.assertEqual(summary.total_decisions, adv_run.agent_decisions)
        self.assertGreater(injected_faults, 0)
        self.assertEqual(summary.pre_masking_illegal_count, injected_faults)
        self.assertEqual(summary.retry_recovered_count, injected_faults)
        self.assertEqual(summary.fallback_count, 0)
        self.assertAlmostEqual(
            summary.pre_masking_illegal_rate,
            injected_faults / adv_run.agent_decisions,
        )

        # 3. Persistent invalid outputs exhausting retries verify full-game fallback completion.
        broken_client = MockLLMClient(["not json"], default_latency_ms=1.0, cycle=True)
        fallback_agent = LLMAgent(broken_client, name="fallback-llm", max_retries=0)
        fallback_run = adapter.run_game(fallback_agent, seed=3)

        self.assertFalse(fallback_run.stalled)
        self.assertNotEqual(fallback_run.outcome, GameOutcome.IN_PROGRESS)
        self.assertEqual(fallback_run.final_state.phase, TurnPhase.GAME_OVER)
        fb_summary = fallback_agent.telemetry_summary()
        self.assertGreater(fb_summary.total_decisions, 0)
        self.assertEqual(fb_summary.total_decisions, fallback_run.agent_decisions)
        self.assertEqual(fb_summary.fallback_count, fallback_run.agent_decisions)
        self.assertEqual(fb_summary.pre_masking_illegal_count, fallback_run.agent_decisions)
        self.assertEqual(fb_summary.pre_masking_illegal_rate, 1.0)

    def test_invalid_agent_configuration_and_empty_actions(self) -> None:
        client = MockLLMClient([])
        with self.assertRaises(ValueError):
            LLMAgent(client, max_retries=-1)
        with self.assertRaises(ValueError):
            LLMAgent(client, name="")

        state = _advance_to_player_main()
        agent = LLMAgent(client)
        with self.assertRaises(ValueError):
            agent.select_action(state, [])

    def test_truncation_telemetry_and_retry_feedback(self) -> None:
        state = _advance_to_player_main(seed=19)
        legal = get_legal_actions(state)
        prompt = serialize_decision_prompt(state, legal)

        # Decision 1: truncated with empty content -> retried with truncation feedback -> succeeds.
        # Decision 2: truncated with partial content -> retried with truncation feedback -> succeeds.
        # Decision 3: finish_reason="length" with complete valid legal JSON counts as legal and not truncated.
        # Decision 4: finish_reason="length" with complete-but-illegal JSON is classified as illegal_action
        #             (not truncated) and retried with the legality error feedback.
        # Decision 5: finish_reason="length" with complete-but-schema-invalid JSON is classified as
        #             schema_invalid (not truncated) and retried with the schema error feedback.
        illegal_num = len(prompt.actions) + 5
        client = MockLLMClient(
            [
                LLMResponse(
                    raw_text="",
                    latency_ms=100.0,
                    token_usage=TokenUsage(50, 200, 250, reasoning_tokens=200),
                    finish_reason="length",
                    reasoning_content="Deep initial thought truncated",
                ),
                LLMResponse(
                    raw_text='{"action_id": 1, "reasoning": "concise recovery"}',
                    latency_ms=40.0,
                    token_usage=TokenUsage(70, 50, 120, reasoning_tokens=30),
                    finish_reason="stop",
                    reasoning_content="Quick thought",
                ),
                LLMResponse(
                    raw_text='{"action_id": 1, "reasoning": "partial',
                    latency_ms=80.0,
                    token_usage=TokenUsage(60, 150, 210, reasoning_tokens=120),
                    finish_reason="length",
                    reasoning_content="Partial output thought",
                ),
                LLMResponse(
                    raw_text='{"action_id": 1, "reasoning": "second recovery"}',
                    latency_ms=30.0,
                    token_usage=TokenUsage(80, 40, 120, reasoning_tokens=20),
                    finish_reason="stop",
                ),
                LLMResponse(
                    raw_text='{"action_id": 1, "reasoning": "complete despite length"}',
                    latency_ms=25.0,
                    token_usage=TokenUsage(40, 30, 70, reasoning_tokens=10),
                    finish_reason="length",
                    reasoning_content="Finished just in time",
                ),
                LLMResponse(
                    raw_text=json.dumps({"action_id": illegal_num, "reasoning": "oob at length"}),
                    latency_ms=20.0,
                    finish_reason="length",
                ),
                LLMResponse(
                    raw_text='{"action_id": 1, "reasoning": "fixed illegal"}',
                    latency_ms=15.0,
                    finish_reason="stop",
                ),
                LLMResponse(
                    raw_text='{"action_id": 1}',
                    latency_ms=18.0,
                    finish_reason="length",
                ),
                LLMResponse(
                    raw_text='{"action_id": 1, "reasoning": "fixed schema"}',
                    latency_ms=14.0,
                    finish_reason="stop",
                ),
            ]
        )
        agent = LLMAgent(client, max_retries=1)
        for _ in range(5):
            chosen = agent.select_action(state, legal)
            self.assertEqual(chosen, prompt.action_id_for_number(1))

        # Retry feedback prompts concise reasoning on truncation.
        self.assertIn("truncated at the token limit", client.calls[1].prompt)
        self.assertIn("Keep your reasoning concise", client.calls[1].prompt)
        self.assertIn("truncated at the token limit", client.calls[3].prompt)
        # Retry feedback preserves actual illegal_action / schema_invalid errors
        # when JSON completed right on finish_reason="length".
        self.assertNotIn("truncated at the token limit", client.calls[6].prompt)
        self.assertIn("illegal_action:", client.calls[6].prompt)
        self.assertNotIn("truncated at the token limit", client.calls[8].prompt)
        self.assertIn("schema_invalid:", client.calls[8].prompt)

        t0 = agent.traces[0]
        self.assertTrue(t0.initial_truncated)
        self.assertFalse(t0.initial_client_error)
        self.assertFalse(t0.pre_masking_legal)
        self.assertEqual(t0.finish_reason, "length")
        self.assertEqual(t0.reasoning_content, "Deep initial thought truncated")
        self.assertEqual(t0.retry_count, 1)
        self.assertFalse(t0.used_fallback)
        assert t0.token_usage is not None
        self.assertEqual(t0.token_usage.reasoning_tokens, 230)
        self.assertEqual(t0.attempts[1].reasoning_content, "Quick thought")
        self.assertEqual(t0.attempts[1].finish_reason, "stop")
        dumped = json.loads(json.dumps(t0.to_dict()))
        self.assertEqual(dumped["reasoning_content"], "Deep initial thought truncated")
        self.assertEqual(dumped["finish_reason"], "length")
        self.assertTrue(dumped["initial_truncated"])
        self.assertEqual(dumped["token_usage"]["reasoning_tokens"], 230)

        t2 = agent.traces[2]
        self.assertTrue(t2.pre_masking_legal)
        self.assertFalse(t2.initial_truncated)
        self.assertEqual(t2.finish_reason, "length")

        t3 = agent.traces[3]
        self.assertTrue(t3.json_parse_ok)
        self.assertTrue(t3.schema_valid)
        self.assertFalse(t3.pre_masking_legal)
        self.assertFalse(t3.initial_truncated)
        self.assertEqual(t3.finish_reason, "length")

        t4 = agent.traces[4]
        self.assertTrue(t4.json_parse_ok)
        self.assertFalse(t4.schema_valid)
        self.assertFalse(t4.pre_masking_legal)
        self.assertFalse(t4.initial_truncated)
        self.assertEqual(t4.finish_reason, "length")

        summary = agent.telemetry_summary()
        self.assertEqual(summary.total_decisions, 5)
        self.assertEqual(summary.pre_masking_legal_count, 1)
        self.assertEqual(summary.pre_masking_illegal_count, 4)
        self.assertEqual(summary.truncated_count, 2)
        self.assertEqual(summary.json_parse_error_count, 0)
        self.assertEqual(summary.schema_invalid_count, 1)
        self.assertEqual(summary.illegal_action_id_count, 1)
        self.assertEqual(summary.client_error_count, 0)
        self.assertEqual(summary.retry_recovered_count, 4)
        self.assertEqual(summary.total_reasoning_tokens, 380)
        self.assertAlmostEqual(summary.pre_masking_illegal_rate, 4 / 5)

    def test_strip_markdown_fences_opt_in_preserves_strict_telemetry(self) -> None:
        state = _advance_to_player_main(seed=23)
        legal = get_legal_actions(state)
        prompt = serialize_decision_prompt(state, legal)
        fenced = '```json\n{"action_id": 1, "reasoning": "wrapped in fence"}\n```'

        # Strict validator remains unchanged.
        strict_val = validate_decision_response(fenced, list(prompt.number_to_action_id))
        self.assertFalse(strict_val.json_parse_ok)
        self.assertFalse(strict_val.is_legal)

        # Default (strip_markdown_fences=False) retries on fenced JSON.
        default_client = MockLLMClient(
            [fenced, '{"action_id": 1, "reasoning": "unwrapped"}']
        )
        default_agent = LLMAgent(default_client, max_retries=1)
        default_agent.select_action(state, legal)
        self.assertEqual(len(default_client.calls), 2)
        self.assertEqual(default_agent.traces[0].retry_count, 1)
        self.assertFalse(default_agent.traces[0].fence_recovered)

        # Opt-in (strip_markdown_fences=True) accepts without retrying while
        # still logging raw strict pre-masking telemetry as illegal/invalid_json.
        optin_client = MockLLMClient(
            [
                LLMResponse(
                    raw_text=fenced,
                    latency_ms=15.0,
                    reasoning_content="Thought before fenced output",
                )
            ]
        )
        optin_agent = LLMAgent(optin_client, max_retries=1, strip_markdown_fences=True)
        chosen = optin_agent.select_action(state, legal)
        self.assertEqual(chosen, prompt.action_id_for_number(1))
        self.assertEqual(len(optin_client.calls), 1)
        trace = optin_agent.traces[0]
        self.assertEqual(trace.raw_output, fenced)
        self.assertFalse(trace.json_parse_ok)
        self.assertFalse(trace.schema_valid)
        self.assertFalse(trace.pre_masking_legal)
        self.assertTrue(trace.fence_recovered)
        self.assertEqual(trace.retry_count, 0)
        self.assertFalse(trace.used_fallback)
        self.assertEqual(trace.reasoning, "wrapped in fence")
        self.assertEqual(trace.reasoning_content, "Thought before fenced output")

        summary = optin_agent.telemetry_summary()
        self.assertEqual(summary.pre_masking_illegal_count, 1)
        self.assertEqual(summary.json_parse_error_count, 1)
        self.assertEqual(summary.fence_recovered_count, 1)
        self.assertEqual(summary.retry_recovered_count, 0)
        self.assertEqual(summary.fallback_count, 0)

        # Non-JSON fenced blocks are not stripped.
        py_fenced = '```python\n{"action_id": 1, "reasoning": "wrong lang"}\n```'
        py_client = MockLLMClient([py_fenced])
        py_agent = LLMAgent(py_client, max_retries=0, strip_markdown_fences=True)
        py_agent.select_action(state, legal)
        self.assertFalse(py_agent.traces[0].fence_recovered)
        self.assertTrue(py_agent.traces[0].used_fallback)
        self.assertEqual(py_agent.telemetry_summary().fence_recovered_count, 0)

    def test_openai_client_few_shot_message_ordering(self) -> None:
        client = OpenAICompatibleLLMClient(
            model="test-model",
            api_key="test-key",
        )
        schema = build_decision_schema([1, 2])
        few_shot = [
            {"role": "user", "content": "example prompt 1"},
            {"role": "assistant", "content": '{"action_id": 2, "reasoning": "ex1"}'},
            {"role": "user", "content": "example prompt 2"},
            {"role": "assistant", "content": '{"action_id": 1, "reasoning": "ex2"}'},
        ]
        body = client.build_request_body(
            "live prompt",
            response_schema=schema,
            system_prompt="custom system",
            few_shot_messages=few_shot,
        )
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "custom system"},
                {"role": "user", "content": "example prompt 1"},
                {"role": "assistant", "content": '{"action_id": 2, "reasoning": "ex1"}'},
                {"role": "user", "content": "example prompt 2"},
                {"role": "assistant", "content": '{"action_id": 1, "reasoning": "ex2"}'},
                {"role": "user", "content": "live prompt"},
            ],
        )

        # Without system prompt, few-shot pairs still precede the live user turn.
        body_no_sys = client.build_request_body(
            "live prompt",
            response_schema=schema,
            system_prompt=None,
            few_shot_messages=few_shot[:2],
        )
        self.assertEqual(
            body_no_sys["messages"],
            [
                {"role": "user", "content": "example prompt 1"},
                {"role": "assistant", "content": '{"action_id": 2, "reasoning": "ex1"}'},
                {"role": "user", "content": "live prompt"},
            ],
        )

        # Wire payload via generate() preserves exact message ordering.
        captured: dict = {}

        def _fake_urlopen(req, timeout=60.0):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            resp = {
                "model": "test-model",
                "choices": [{"message": {"content": '{"action_id": 1, "reasoning": "ok"}'}}],
            }
            return _FakeHTTPResponse(json.dumps(resp).encode("utf-8"))

        wire_client = OpenAICompatibleLLMClient(
            model="test-model",
            api_key="test-key",
            urlopen_fn=_fake_urlopen,
        )
        wire_client.generate(
            "live prompt",
            response_schema=schema,
            system_prompt="sys",
            few_shot_messages=few_shot[:2],
        )
        self.assertEqual(
            [m["role"] for m in captured["body"]["messages"]],
            ["system", "user", "assistant", "user"],
        )

    def test_llm_agent_few_shot_static_phase_custom_system_and_telemetry(self) -> None:
        state = _advance_to_player_main(seed=17)
        legal = get_legal_actions(state)
        ex_main = FewShotExample(
            id="ex-main",
            prompt="ex main prompt\n\nLegal Actions (choose 1..2):\n  1. A\n  2. B",
            response='{"action_id": 2, "reasoning": "pick B"}',
            action_id=2,
            reasoning="pick B",
            phase="player_main",
            pending_kind=None,
        )
        ex_draw = FewShotExample(
            id="ex-draw",
            prompt="ex draw prompt\n\nLegal Actions (choose 1..2):\n  1. A\n  2. B",
            response='{"action_id": 2, "reasoning": "discard B"}',
            action_id=2,
            reasoning="discard B",
            phase="player_draw",
            pending_kind=None,
        )

        # Static mode sends all examples on initial attempt and retry, preserving strict telemetry.
        static_client = MockLLMClient(
            [
                "not json",
                '{"action_id": 1, "reasoning": "recovered"}',
            ]
        )
        static_agent = LLMAgent(
            static_client,
            max_retries=1,
            system_prompt="CUSTOM SYSTEM",
            few_shot_examples=(ex_main, ex_draw),
            few_shot_mode="static",
        )
        static_agent.select_action(state, legal)
        self.assertEqual(len(static_client.calls), 2)
        for call in static_client.calls:
            self.assertEqual(call.system_prompt, "CUSTOM SYSTEM")
            self.assertEqual(len(call.few_shot_messages), 4)
            self.assertEqual(call.few_shot_messages[0]["content"], ex_main.prompt)
            self.assertEqual(call.few_shot_messages[2]["content"], ex_draw.prompt)
        trace = static_agent.traces[0]
        self.assertFalse(trace.pre_masking_legal)
        self.assertFalse(trace.json_parse_ok)
        self.assertEqual(trace.retry_count, 1)
        self.assertFalse(trace.used_fallback)

        # Phase mode sends only the matching player_main example.
        phase_client = MockLLMClient(['{"action_id": 1, "reasoning": "ok"}'])
        phase_agent = LLMAgent(
            phase_client,
            few_shot_examples=(ex_main, ex_draw),
            few_shot_mode="phase",
        )
        phase_agent.select_action(state, legal)
        self.assertEqual(len(phase_client.calls[0].few_shot_messages), 2)
        self.assertEqual(phase_client.calls[0].few_shot_messages[0]["content"], ex_main.prompt)

        # Phase mode with no matching examples omits few-shot prefix cleanly.
        empty_phase_client = MockLLMClient(['{"action_id": 1, "reasoning": "ok"}'])
        empty_phase_agent = LLMAgent(
            empty_phase_client,
            few_shot_examples=(ex_draw,),
            few_shot_mode="phase",
        )
        empty_phase_agent.select_action(state, legal)
        self.assertEqual(empty_phase_client.calls[0].few_shot_messages, ())

        # Invalid configuration fails fast.
        with self.assertRaises(ValueError):
            LLMAgent(static_client, few_shot_mode="random")
        with self.assertRaises(ValueError):
            LLMAgent(static_client, few_shot_examples=["bad"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            LLMAgent(static_client, system_prompt=123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
