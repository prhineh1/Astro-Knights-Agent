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
import copy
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

SUPPORTED_RESPONSE_FORMATS: tuple[str, ...] = ("json_schema", "json_object", "none")

_RESERVED_EXTRA_BODY_KEYS: frozenset[str] = frozenset({"model", "messages", "stream"})


def _reject_non_standard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not permitted.")


def _validate_extra_body(extra_body: dict[str, Any]) -> None:
    if not isinstance(extra_body, dict):
        raise ValueError(
            f"extra_body must be a dict or None, got {type(extra_body).__name__}."
        )
    if not all(isinstance(k, str) for k in extra_body):
        raise ValueError("extra_body keys must be strings.")
    reserved = sorted(_RESERVED_EXTRA_BODY_KEYS & extra_body.keys())
    if reserved:
        raise ValueError(
            f"extra_body cannot override reserved key(s): {', '.join(reserved)}."
        )
    try:
        json.dumps(extra_body, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"extra_body must be strictly JSON-serializable: {exc}"
        ) from exc


class LLMClientError(RuntimeError):
    """Raised when an LLM client call fails (network, HTTP, or bad envelope)."""


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Optional token-usage metadata returned by an LLM provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Raw provider response, measured latency (ms), and optional usage metadata."""

    raw_text: str
    latency_ms: float
    token_usage: TokenUsage | None = None
    model: str | None = None
    finish_reason: str | None = None
    reasoning_content: str | None = None


ScriptedOutput = (
    str
    | LLMResponse
    | Exception
    | Callable[[int, str, dict[str, Any]], str | LLMResponse]
)


def validate_few_shot_messages(
    few_shot_messages: Sequence[dict[str, str]] | None,
) -> tuple[dict[str, str], ...]:
    """Validate optional alternating ``user``/``assistant`` few-shot message pairs."""
    if few_shot_messages is None:
        return ()
    if isinstance(few_shot_messages, (str, bytes, dict)) or not isinstance(
        few_shot_messages, Sequence
    ):
        raise ValueError(
            "few_shot_messages must be a sequence of message dicts or None, "
            f"got {type(few_shot_messages).__name__}."
        )
    if len(few_shot_messages) % 2 != 0:
        raise ValueError(
            "few_shot_messages must contain an even number of messages "
            f"(alternating user/assistant pairs), got {len(few_shot_messages)}."
        )

    normalized: list[dict[str, str]] = []
    for idx, entry in enumerate(few_shot_messages):
        if not isinstance(entry, dict):
            raise ValueError(
                f"few_shot_messages[{idx}] must be a dict, got {type(entry).__name__}."
            )
        expected_role = "user" if idx % 2 == 0 else "assistant"
        role = entry.get("role")
        content = entry.get("content")
        if role != expected_role:
            raise ValueError(
                f"few_shot_messages[{idx}] must have role {expected_role!r}, got {role!r}."
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"few_shot_messages[{idx}]['content'] must be a non-empty string, "
                f"got {content!r}."
            )
        extra_keys = sorted(set(entry.keys()) - {"role", "content"})
        if extra_keys:
            raise ValueError(
                f"few_shot_messages[{idx}] has unexpected key(s): {', '.join(extra_keys)}."
            )
        normalized.append({"role": role, "content": content})
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class LLMCallRecord:
    """Captured request details recorded by ``MockLLMClient`` for test assertions."""

    call_index: int
    prompt: str
    system_prompt: str | None
    response_schema: dict[str, Any]
    schema_name: str
    few_shot_messages: tuple[dict[str, str], ...] = ()


class LLMClient(Protocol):
    """Provider-agnostic LLM client interface supporting JSON-schema output."""

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None = None,
        schema_name: str = "astro_knights_decision",
        few_shot_messages: Sequence[dict[str, str]] | None = None,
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
        few_shot_messages: Sequence[dict[str, str]] | None = None,
    ) -> LLMResponse:
        validated_few_shot = validate_few_shot_messages(few_shot_messages)
        call_idx = self._call_index
        self.calls.append(
            LLMCallRecord(
                call_index=call_idx,
                prompt=prompt,
                system_prompt=system_prompt,
                response_schema=response_schema,
                schema_name=schema_name,
                few_shot_messages=validated_few_shot,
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


def token_usage_to_dict(usage: TokenUsage | None) -> dict[str, int | None] | None:
    """Convert an optional ``TokenUsage`` record to a JSON-serializable dict."""
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
    }


def aggregate_token_usages(usages: Sequence[TokenUsage | None]) -> TokenUsage | None:
    """Sum token-usage counters across multiple responses, preserving ``None`` when absent."""
    prompt_sum = 0
    completion_sum = 0
    total_sum = 0
    reasoning_sum = 0
    saw_prompt = False
    saw_completion = False
    saw_total = False
    saw_reasoning = False

    for usage in usages:
        if usage is None:
            continue
        if usage.prompt_tokens is not None:
            prompt_sum += usage.prompt_tokens
            saw_prompt = True
        if usage.completion_tokens is not None:
            completion_sum += usage.completion_tokens
            saw_completion = True
        if usage.total_tokens is not None:
            total_sum += usage.total_tokens
            saw_total = True
        if usage.reasoning_tokens is not None:
            reasoning_sum += usage.reasoning_tokens
            saw_reasoning = True

    if not (saw_prompt or saw_completion or saw_total or saw_reasoning):
        return None
    return TokenUsage(
        prompt_tokens=prompt_sum if saw_prompt else None,
        completion_tokens=completion_sum if saw_completion else None,
        total_tokens=total_sum if saw_total else None,
        reasoning_tokens=reasoning_sum if saw_reasoning else None,
    )


def parse_temperature_env(
    raw_value: str | None,
    *,
    default: float | None = 0.0,
) -> float | None:
    """Parse ``ASTRO_KNIGHTS_LLM_TEMPERATURE`` supporting ``"none"`` to omit temperature."""
    text = (raw_value or "").strip()
    if not text:
        return default
    if text.lower() == "none":
        return None
    return float(text)


def parse_extra_body_json(raw_value: str | None) -> dict[str, Any] | None:
    """Parse ``ASTRO_KNIGHTS_LLM_EXTRA_BODY`` or ``--extra-body`` as a JSON object."""
    text = (raw_value or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text, parse_constant=_reject_non_standard_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"extra_body must be valid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"extra_body must be a JSON object, got {type(parsed).__name__}."
        )
    _validate_extra_body(parsed)
    return parsed


def _parse_token_usage(payload: dict[str, Any]) -> TokenUsage | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt_tokens = _optional_int(usage.get("prompt_tokens"))
    completion_tokens = _optional_int(usage.get("completion_tokens"))
    total_tokens = _optional_int(usage.get("total_tokens"))
    reasoning_tokens: int | None = None
    completion_details = usage.get("completion_tokens_details")
    if isinstance(completion_details, dict):
        reasoning_tokens = _optional_int(completion_details.get("reasoning_tokens"))
    if (
        prompt_tokens is None
        and completion_tokens is None
        and total_tokens is None
        and reasoning_tokens is None
    ):
        return None
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _extract_reasoning_content(message: dict[str, Any]) -> str | None:
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _extract_response_content(
    payload: dict[str, Any],
) -> tuple[str, str | None, str | None]:
    """Extract ``(raw_text, finish_reason, reasoning_content)`` from a response payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMClientError("LLM API response missing non-empty 'choices' list.")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMClientError("LLM API response 'choices[0]' must be an object.")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMClientError("LLM API response 'choices[0].message' must be an object.")

    raw_finish_reason = first.get("finish_reason")
    finish_reason = (
        raw_finish_reason
        if isinstance(raw_finish_reason, str) and raw_finish_reason
        else None
    )
    reasoning_content = _extract_reasoning_content(message)

    content = message.get("content")
    if isinstance(content, str):
        return content, finish_reason, reasoning_content

    # Reasoning models hitting max_tokens mid-thought commonly return
    # message.content: null (or omitted) with finish_reason="length".
    # Surface that as an empty raw_text with finish_reason preserved so
    # LLMAgent classifies it as a model truncation rather than a transport error.
    if content is None and finish_reason == "length":
        return "", finish_reason, reasoning_content

    details: list[str] = []
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal:
        details.append(f"refusal={refusal!r}")
    if finish_reason is not None:
        details.append(f"finish_reason={finish_reason!r}")
    suffix = f" ({'; '.join(details)})" if details else ""
    raise LLMClientError(
        f"LLM API response 'choices[0].message.content' must be a string{suffix}."
    )


class OpenAICompatibleLLMClient:
    """OpenAI-compatible Chat Completions client with configurable structured output.

    Implemented with the Python standard library so no extra third-party SDK
    dependency is required. Works with OpenAI and any OpenAI-compatible endpoint
    supporting Chat Completions (for example, llama-server, vLLM, Ollama,
    LiteLLM, OpenRouter, or Gemini's OpenAI-compatible endpoint).
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float | None = 0.0,
        timeout_s: float = 60.0,
        max_tokens: int | None = None,
        strict_schema: bool = True,
        response_format: str = "json_schema",
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        urlopen_fn: Callable[..., Any] = urlopen,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if not base_url or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if temperature is not None and (not math.isfinite(temperature) or temperature < 0):
            raise ValueError(
                f"temperature must be finite and non-negative or None, got {temperature}"
            )
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(
                f"timeout_s must be finite and positive, got {timeout_s}"
            )
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive or None, got {max_tokens}")
        if not isinstance(response_format, str):
            raise ValueError(
                f"response_format must be a string ({', '.join(SUPPORTED_RESPONSE_FORMATS)}), "
                f"got {type(response_format).__name__}."
            )
        normalized_format = response_format.strip().lower()
        if normalized_format not in SUPPORTED_RESPONSE_FORMATS:
            raise ValueError(
                f"response_format must be one of {', '.join(SUPPORTED_RESPONSE_FORMATS)}, "
                f"got {response_format!r}"
            )
        if extra_body is not None:
            _validate_extra_body(extra_body)

        self.model = model.strip()
        self.api_key = api_key
        self.base_url = base_url.strip().rstrip("/")
        self.temperature = float(temperature) if temperature is not None else None
        self.timeout_s = float(timeout_s)
        self.max_tokens = max_tokens
        self.strict_schema = strict_schema
        self.response_format = normalized_format
        self.extra_body = copy.deepcopy(extra_body) if extra_body is not None else {}
        self.extra_headers = dict(extra_headers) if extra_headers is not None else {}
        self._urlopen = urlopen_fn

    @classmethod
    def from_env(
        cls,
        *,
        default_base_url: str = "https://api.openai.com/v1",
        default_model: str | None = None,
        default_temperature: float | None = 0.0,
        default_timeout_s: float = 60.0,
        default_response_format: str = "json_schema",
        default_extra_body: dict[str, Any] | None = None,
        allow_empty_api_key: bool = False,
        urlopen_fn: Callable[..., Any] = urlopen,
    ) -> OpenAICompatibleLLMClient:
        """Build a client configured from environment variables.

        Reads:
        - ``ASTRO_KNIGHTS_LLM_API_KEY`` or ``OPENAI_API_KEY``
        - ``ASTRO_KNIGHTS_LLM_BASE_URL`` or ``OPENAI_BASE_URL``
        - ``ASTRO_KNIGHTS_LLM_MODEL`` or ``OPENAI_MODEL``
        - ``ASTRO_KNIGHTS_LLM_TEMPERATURE`` (optional float, or ``"none"`` to omit)
        - ``ASTRO_KNIGHTS_LLM_TIMEOUT`` (optional float, seconds)
        - ``ASTRO_KNIGHTS_LLM_MAX_TOKENS`` (optional int)
        - ``ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT`` (``json_schema``, ``json_object``, or ``none``)
        - ``ASTRO_KNIGHTS_LLM_EXTRA_BODY`` (optional JSON object merged into request payload)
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

        temperature = parse_temperature_env(
            os.getenv("ASTRO_KNIGHTS_LLM_TEMPERATURE"),
            default=default_temperature,
        )

        raw_timeout = (os.getenv("ASTRO_KNIGHTS_LLM_TIMEOUT") or "").strip()
        timeout_s = float(raw_timeout) if raw_timeout else default_timeout_s

        raw_max_tokens = (os.getenv("ASTRO_KNIGHTS_LLM_MAX_TOKENS") or "").strip()
        max_tokens = int(raw_max_tokens) if raw_max_tokens else None

        raw_response_format = (os.getenv("ASTRO_KNIGHTS_LLM_RESPONSE_FORMAT") or "").strip()
        response_format = (
            raw_response_format if raw_response_format else default_response_format
        )

        env_extra_body = parse_extra_body_json(os.getenv("ASTRO_KNIGHTS_LLM_EXTRA_BODY"))
        extra_body = env_extra_body if env_extra_body is not None else default_extra_body

        return cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            response_format=response_format,
            extra_body=extra_body,
            urlopen_fn=urlopen_fn,
        )

    def build_request_body(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None = None,
        schema_name: str = "astro_knights_decision",
        few_shot_messages: Sequence[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Construct the Chat Completions JSON request payload."""
        validated_few_shot = validate_few_shot_messages(few_shot_messages)
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(validated_few_shot)
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": self.strict_schema,
                    "schema": response_schema,
                },
            }
        elif self.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.extra_body:
            body.update(copy.deepcopy(self.extra_body))
        return body

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None = None,
        schema_name: str = "astro_knights_decision",
        few_shot_messages: Sequence[dict[str, str]] | None = None,
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        payload = self.build_request_body(
            prompt,
            response_schema=response_schema,
            system_prompt=system_prompt,
            schema_name=schema_name,
            few_shot_messages=few_shot_messages,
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

        raw_text, finish_reason, reasoning_content = _extract_response_content(parsed)
        usage = _parse_token_usage(parsed)
        response_model = parsed.get("model")
        model_name = response_model if isinstance(response_model, str) else self.model

        return LLMResponse(
            raw_text=raw_text,
            latency_ms=latency_ms,
            token_usage=usage,
            model=model_name,
            finish_reason=finish_reason,
            reasoning_content=reasoning_content,
        )
