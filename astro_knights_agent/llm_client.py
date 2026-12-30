"""Provider-agnostic LLM client interface, scripted mock, and API adapter.

Provides:
- ``TokenUsage`` and ``LLMResponse`` records for raw model outputs, latency
  (ms), and optional token usage metadata.
- ``LLMClient`` protocol supporting JSON-schema constrained decoding.
- ``MockLLMClient`` deterministic offline client for testing valid, malformed
  JSON, schema-invalid, illegal-action, and error scenarios.
- ``OpenAICompatibleLLMClient`` stdlib-only HTTP adapter configurable via
  constructor arguments or environment variables.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.client import HTTPException
import json
import math
import os
import time
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_MAX_ERROR_BODY_BYTES = 4096


class LLMClientError(RuntimeError):
    """Raised when an LLM client call fails (network, HTTP, or bad envelope)."""


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Optional token-usage metadata returned by an LLM provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Raw provider response, measured latency (ms), and optional usage metadata."""

    raw_text: str
    latency_ms: float
    token_usage: TokenUsage | None = None
    model: str | None = None


ScriptedOutput = (
    str
    | LLMResponse
    | Exception
    | Callable[[int, str, dict[str, Any]], str | LLMResponse]
)


@dataclass(frozen=True, slots=True)
class LLMCallRecord:
    """Captured request details recorded by ``MockLLMClient`` for test assertions."""

    call_index: int
    prompt: str
    system_prompt: str | None
    response_schema: dict[str, Any]
    schema_name: str


class LLMClient(Protocol):
    """Provider-agnostic LLM client interface supporting JSON-schema output."""

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None = None,
        schema_name: str = "astro_knights_decision",
    ) -> LLMResponse:
        """Generate a raw response constrained by ``response_schema``."""
        ...


class MockLLMClient:
    """Deterministic offline/scripted ``LLMClient`` for unit and integration tests.

    Each entry in ``responses`` may be:
    - ``str``: returned verbatim as ``LLMResponse.raw_text``.
    - ``LLMResponse``: returned directly (preserving latency, usage, and model).
    - ``Exception``: raised to simulate transport or API failures.
    - ``Callable[[call_index, prompt, response_schema], str | LLMResponse]``:
      invoked dynamically to compute the response.
    """

    def __init__(
        self,
        responses: Sequence[ScriptedOutput],
        *,
        default_latency_ms: float = 1.0,
        token_usage: TokenUsage | None = None,
        model: str = "mock-llm",
        cycle: bool = False,
    ) -> None:
        if default_latency_ms < 0:
            raise ValueError(
                f"default_latency_ms must be non-negative, got {default_latency_ms}"
            )
        self._responses = list(responses)
        self._default_latency_ms = float(default_latency_ms)
        self._token_usage = token_usage
        self._model = model
        self._cycle = cycle
        self._call_index = 0
        self.calls: list[LLMCallRecord] = []

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None = None,
        schema_name: str = "astro_knights_decision",
    ) -> LLMResponse:
        call_idx = self._call_index
        self.calls.append(
            LLMCallRecord(
                call_index=call_idx,
                prompt=prompt,
                system_prompt=system_prompt,
                response_schema=response_schema,
                schema_name=schema_name,
            )
        )

        if not self._responses:
            raise IndexError("MockLLMClient has no scripted responses configured.")
        if call_idx >= len(self._responses):
            if not self._cycle:
                raise IndexError(
                    f"MockLLMClient exhausted {len(self._responses)} scripted response(s) "
                    f"on call {call_idx}."
                )
            item = self._responses[call_idx % len(self._responses)]
        else:
            item = self._responses[call_idx]

        self._call_index += 1

        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(call_idx, prompt, response_schema)
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(
            raw_text=item,
            latency_ms=self._default_latency_ms,
            token_usage=self._token_usage,
            model=self._model,
        )


def _optional_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _parse_token_usage(payload: dict[str, Any]) -> TokenUsage | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt_tokens = _optional_int(usage.get("prompt_tokens"))
    completion_tokens = _optional_int(usage.get("completion_tokens"))
    total_tokens = _optional_int(usage.get("total_tokens"))
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _extract_raw_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMClientError("LLM API response missing non-empty 'choices' list.")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMClientError("LLM API response 'choices[0]' must be an object.")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMClientError("LLM API response 'choices[0].message' must be an object.")
    content = message.get("content")
    if isinstance(content, str):
        return content
    details: list[str] = []
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal:
        details.append(f"refusal={refusal!r}")
    finish_reason = first.get("finish_reason")
    if isinstance(finish_reason, str) and finish_reason:
        details.append(f"finish_reason={finish_reason!r}")
    suffix = f" ({'; '.join(details)})" if details else ""
    raise LLMClientError(
        f"LLM API response 'choices[0].message.content' must be a string{suffix}."
    )


class OpenAICompatibleLLMClient:
    """OpenAI-compatible Chat Completions client using strict JSON Schema output.

    Implemented with the Python standard library so no extra third-party SDK
    dependency is required. Works with OpenAI and any OpenAI-compatible endpoint
    supporting ``response_format={"type": "json_schema", ...}`` (for example,
    vLLM, Ollama, LiteLLM, OpenRouter, or Gemini's OpenAI-compatible endpoint).
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        max_tokens: int | None = None,
        strict_schema: bool = True,
        extra_headers: dict[str, str] | None = None,
        urlopen_fn: Callable[..., Any] = urlopen,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if not base_url or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError(
                f"temperature must be finite and non-negative, got {temperature}"
            )
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(
                f"timeout_s must be finite and positive, got {timeout_s}"
            )
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive or None, got {max_tokens}")

        self.model = model.strip()
        self.api_key = api_key
        self.base_url = base_url.strip().rstrip("/")
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.max_tokens = max_tokens
        self.strict_schema = strict_schema
        self.extra_headers = dict(extra_headers) if extra_headers is not None else {}
        self._urlopen = urlopen_fn

    @classmethod
    def from_env(
        cls,
        *,
        default_base_url: str = "https://api.openai.com/v1",
        default_model: str | None = None,
        default_temperature: float = 0.0,
        default_timeout_s: float = 60.0,
        allow_empty_api_key: bool = False,
        urlopen_fn: Callable[..., Any] = urlopen,
    ) -> OpenAICompatibleLLMClient:
        """Build a client configured from environment variables.

        Reads:
        - ``ASTRO_KNIGHTS_LLM_API_KEY`` or ``OPENAI_API_KEY``
        - ``ASTRO_KNIGHTS_LLM_BASE_URL`` or ``OPENAI_BASE_URL``
        - ``ASTRO_KNIGHTS_LLM_MODEL`` or ``OPENAI_MODEL``
        - ``ASTRO_KNIGHTS_LLM_TEMPERATURE`` (optional float)
        - ``ASTRO_KNIGHTS_LLM_TIMEOUT`` (optional float, seconds)
        - ``ASTRO_KNIGHTS_LLM_MAX_TOKENS`` (optional int)
        """
        api_key = os.getenv("ASTRO_KNIGHTS_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        if not api_key and not allow_empty_api_key:
            raise ValueError(
                "Missing API key. Set ASTRO_KNIGHTS_LLM_API_KEY or OPENAI_API_KEY."
            )

        base_url = (
            os.getenv("ASTRO_KNIGHTS_LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or default_base_url
        )
        model = (
            os.getenv("ASTRO_KNIGHTS_LLM_MODEL")
            or os.getenv("OPENAI_MODEL")
            or default_model
        )
        if not model:
            raise ValueError(
                "Missing model name. Set ASTRO_KNIGHTS_LLM_MODEL or OPENAI_MODEL."
            )

        raw_temp = (os.getenv("ASTRO_KNIGHTS_LLM_TEMPERATURE") or "").strip()
        temperature = float(raw_temp) if raw_temp else default_temperature

        raw_timeout = (os.getenv("ASTRO_KNIGHTS_LLM_TIMEOUT") or "").strip()
        timeout_s = float(raw_timeout) if raw_timeout else default_timeout_s

        raw_max_tokens = (os.getenv("ASTRO_KNIGHTS_LLM_MAX_TOKENS") or "").strip()
        max_tokens = int(raw_max_tokens) if raw_max_tokens else None

        return cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            urlopen_fn=urlopen_fn,
        )

    def build_request_body(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None = None,
        schema_name: str = "astro_knights_decision",
    ) -> dict[str, Any]:
        """Construct the Chat Completions JSON request payload."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": self.strict_schema,
                    "schema": response_schema,
                },
            },
        }
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        return body

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None = None,
        schema_name: str = "astro_knights_decision",
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        payload = self.build_request_body(
            prompt,
            response_schema=response_schema,
            system_prompt=system_prompt,
            schema_name=schema_name,
        )
        data = json.dumps(payload, allow_nan=False).encode("utf-8")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)

        request = Request(endpoint, data=data, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with self._urlopen(request, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
        except HTTPError as exc:
            error_body = ""
            try:
                chunk = exc.read(_MAX_ERROR_BODY_BYTES + 1)
                truncated = len(chunk) > _MAX_ERROR_BODY_BYTES
                if truncated:
                    chunk = chunk[:_MAX_ERROR_BODY_BYTES]
                error_body = chunk.decode("utf-8", errors="replace")
                if truncated:
                    error_body += "... [truncated]"
            except Exception:
                pass
            finally:
                exc.close()
            detail = f": {error_body}" if error_body else ""
            raise LLMClientError(
                f"LLM API HTTP error {exc.code} from {endpoint}{detail}"
            ) from exc
        except (URLError, HTTPException, TimeoutError, OSError) as exc:
            raise LLMClientError(f"LLM API request failed for {endpoint}: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMClientError(f"LLM API returned invalid JSON envelope: {exc}") from exc
        if not isinstance(parsed, dict):
            raise LLMClientError("LLM API response envelope must be a JSON object.")

        raw_text = _extract_raw_content(parsed)
        usage = _parse_token_usage(parsed)
        response_model = parsed.get("model")
        model_name = response_model if isinstance(response_model, str) else self.model

        return LLMResponse(
            raw_text=raw_text,
            latency_ms=latency_ms,
            token_usage=usage,
            model=model_name,
        )
