"""Structured-output ``LLMAgent`` with pre-masking telemetry and fallback.

Implements an ``astro_knights_engine.agents.Agent``-compatible decision loop
that:
- Composes the compact serialized board prompt (Phase 2.2) and verbatim
  card-text/rules RAG reference (Phase 2.3).
- Enforces the strict JSON Schema ``{"action_id": <int 1..N>, "reasoning": <str>}``
  aligned with the prompt's numbered legal action identifiers.
- Logs the **raw model output before any masking, repair, or retry** into a
  ``DecisionTrace`` record so the true pre-masking illegal-action rate is
  always measured accurately.
- Retries up to ``max_retries`` with corrective feedback on parse, schema,
  legality, or client errors, and applies a deterministic safe fallback policy
  when retries are exhausted so simulations never crash.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import re
import time
from typing import Any

from astro_knights_engine import Action, GameState

from .few_shot import (
    FewShotDataset,
    FewShotExample,
    SUPPORTED_FEW_SHOT_MODES,
    format_few_shot_messages,
    select_few_shot_examples,
)
from .llm_client import (
    LLMClient,
    LLMClientError,
    TokenUsage,
    aggregate_token_usages,
    token_usage_to_dict,
)
from .prompt_serializer import DecisionPrompt, serialize_decision_prompt

_MARKDOWN_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?[ \t]*(?:\r?\n)?(.*?)(?:\r?\n)?[ \t]*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

DECISION_SCHEMA_NAME = "astro_knights_decision"

DEFAULT_SYSTEM_PROMPT = (
    "You are an Astro Knights game-playing agent.\n"
    "Analyze the serialized board state, verbatim card and rules reference, "
    "and numbered legal actions.\n"
    "Respond with ONLY a single JSON object matching:\n"
    '{"action_id": <integer from 1..N>, "reasoning": "<concise explanation>"}\n'
    "Do not include markdown code fences or any text outside the JSON object."
)

FallbackPolicy = Callable[[GameState, Sequence[Action]], str]


def _default_fallback_policy(state: GameState, legal_actions: Sequence[Action]) -> str:
    """Deterministic safe fallback selecting the lexicographically smallest legal action."""
    del state
    return min(a.action_id for a in legal_actions)


def build_decision_schema(legal_action_numbers: Sequence[int]) -> dict[str, Any]:
    """Build the strict JSON Schema for ``{"action_id": ..., "reasoning": "..."}``.

    Constrains ``action_id`` to the exact sorted integer identifiers present in
    the prompt's numbered legal action list (``1..N``). Omits keywords such as
    ``minLength`` so the schema remains compatible with strict constrained
    decoding APIs.
    """
    if not legal_action_numbers:
        raise ValueError("legal_action_numbers must be non-empty.")

    unique_numbers: list[int] = []
    seen: set[int] = set()
    for num in legal_action_numbers:
        if not isinstance(num, int) or isinstance(num, bool):
            raise ValueError(
                f"legal_action_numbers entries must be integers, got {num!r}"
            )
        if num not in seen:
            seen.add(num)
            unique_numbers.append(num)
    unique_numbers.sort()

    return {
        "type": "object",
        "properties": {
            "action_id": {
                "type": "integer",
                "enum": unique_numbers,
                "description": (
                    "Integer identifier of one legal action from the prompt's "
                    "numbered Legal Actions list."
                ),
            },
            "reasoning": {
                "type": "string",
                "description": "Concise explanation for selecting this action.",
            },
        },
        "required": ["action_id", "reasoning"],
        "additionalProperties": False,
    }


def build_decision_schema_for_prompt(prompt: DecisionPrompt) -> dict[str, Any]:
    """Build the strict JSON Schema aligned with ``prompt.number_to_action_id``."""
    return build_decision_schema(list(prompt.number_to_action_id.keys()))


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of parsing and validating one raw model output before masking.

    Separates structural ``schema_valid`` (JSON object with exact required keys
    ``{"action_id", "reasoning"}`` and types ``int`` / ``str``) from
    ``is_legal`` (whether ``action_id`` belongs to the prompt's legal action set)
    so telemetry distinguishes schema failures from out-of-range/illegal picks.
    """

    json_parse_ok: bool
    schema_valid: bool
    is_legal: bool
    parsed_action_number: int | None
    reasoning: str | None
    error: str | None


def _reject_non_standard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not permitted.")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r} is not permitted.")
        obj[key] = value
    return obj


def _format_legal_numbers(legal_numbers: Sequence[int] | set[int]) -> str:
    if not legal_numbers:
        return "empty"
    unique_sorted = sorted(set(legal_numbers))
    min_num = unique_sorted[0]
    max_num = unique_sorted[-1]
    if len(unique_sorted) == max_num - min_num + 1:
        return f"{min_num}..{max_num}"
    return ", ".join(str(num) for num in unique_sorted)


def validate_decision_response(
    raw_text: str,
    legal_action_numbers: Sequence[int] | set[int],
) -> ValidationResult:
    """Strictly parse and validate a raw LLM output without repair or masking."""
    legal_set = (
        legal_action_numbers
        if isinstance(legal_action_numbers, set)
        else set(legal_action_numbers)
    )

    try:
        parsed = json.loads(
            raw_text,
            parse_constant=_reject_non_standard_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        return ValidationResult(
            json_parse_ok=False,
            schema_valid=False,
            is_legal=False,
            parsed_action_number=None,
            reasoning=None,
            error=f"invalid_json: {exc}",
        )

    if not isinstance(parsed, dict):
        return ValidationResult(
            json_parse_ok=True,
            schema_valid=False,
            is_legal=False,
            parsed_action_number=None,
            reasoning=None,
            error=f"schema_invalid: expected JSON object, got {type(parsed).__name__}",
        )

    required_keys = {"action_id", "reasoning"}
    missing = sorted(required_keys - parsed.keys())
    if missing:
        return ValidationResult(
            json_parse_ok=True,
            schema_valid=False,
            is_legal=False,
            parsed_action_number=None,
            reasoning=None,
            error=f"schema_invalid: missing required field(s): {', '.join(missing)}",
        )

    extra = sorted(set(parsed.keys()) - required_keys)
    if extra:
        return ValidationResult(
            json_parse_ok=True,
            schema_valid=False,
            is_legal=False,
            parsed_action_number=None,
            reasoning=None,
            error=f"schema_invalid: unexpected field(s): {', '.join(extra)}",
        )

    raw_action = parsed["action_id"]
    raw_reasoning = parsed["reasoning"]

    if not isinstance(raw_action, int) or isinstance(raw_action, bool):
        return ValidationResult(
            json_parse_ok=True,
            schema_valid=False,
            is_legal=False,
            parsed_action_number=None,
            reasoning=raw_reasoning if isinstance(raw_reasoning, str) else None,
            error=(
                "schema_invalid: field 'action_id' must be an integer, "
                f"got {type(raw_action).__name__}"
            ),
        )

    if not isinstance(raw_reasoning, str):
        return ValidationResult(
            json_parse_ok=True,
            schema_valid=False,
            is_legal=False,
            parsed_action_number=raw_action,
            reasoning=None,
            error=(
                "schema_invalid: field 'reasoning' must be a string, "
                f"got {type(raw_reasoning).__name__}"
            ),
        )

    if raw_action not in legal_set:
        range_hint = _format_legal_numbers(legal_set)
        return ValidationResult(
            json_parse_ok=True,
            schema_valid=True,
            is_legal=False,
            parsed_action_number=raw_action,
            reasoning=raw_reasoning,
            error=f"illegal_action: action_id {raw_action} is not in legal actions ({range_hint})",
        )

    return ValidationResult(
        json_parse_ok=True,
        schema_valid=True,
        is_legal=True,
        parsed_action_number=raw_action,
        reasoning=raw_reasoning,
        error=None,
    )


def _strip_markdown_code_fence(raw_text: str) -> str | None:
    """Extract content inside a single outer `````json`` / ````` markdown fence."""
    match = _MARKDOWN_JSON_FENCE_RE.match(raw_text)
    if match is None:
        return None
    inner = match.group(1)
    return inner if inner != raw_text else None


@dataclass(frozen=True, slots=True)
class DecisionAttempt:
    """Telemetry for a single raw LLM call (initial attempt or retry)."""

    attempt_index: int
    raw_output: str
    json_parse_ok: bool
    schema_valid: bool
    is_legal: bool
    parsed_action_number: int | None
    reasoning: str | None
    error: str | None
    latency_ms: float
    token_usage: TokenUsage | None = None
    client_error: bool = False
    finish_reason: str | None = None
    reasoning_content: str | None = None
    truncated: bool = False
    fence_recovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_index": self.attempt_index,
            "raw_output": self.raw_output,
            "json_parse_ok": self.json_parse_ok,
            "schema_valid": self.schema_valid,
            "is_legal": self.is_legal,
            "parsed_action_number": self.parsed_action_number,
            "reasoning": self.reasoning,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "token_usage": token_usage_to_dict(self.token_usage),
            "client_error": self.client_error,
            "finish_reason": self.finish_reason,
            "reasoning_content": self.reasoning_content,
            "truncated": self.truncated,
            "fence_recovered": self.fence_recovered,
        }


@dataclass(frozen=True, slots=True)
class DecisionTrace:
    """Structured trace record for one agent decision point.

    The top-level ``raw_output``, ``json_parse_ok``, ``schema_valid``,
    ``pre_masking_legal``, ``initial_error``, ``initial_truncated``,
    ``finish_reason``, and ``reasoning_content`` fields **always** reflect the
    first raw model response before any masking, repair, retry, or fallback.
    """

    turn: int
    phase: str
    pending_kind: str | None
    legal_action_count: int
    prompt_action_count: int
    raw_output: str
    json_parse_ok: bool
    schema_valid: bool
    pre_masking_legal: bool
    retry_count: int
    used_fallback: bool
    action_id: str
    chosen_action_number: int | None
    reasoning: str
    latency_ms: float
    initial_latency_ms: float
    initial_error: str | None = None
    initial_client_error: bool = False
    token_usage: TokenUsage | None = None
    attempts: tuple[DecisionAttempt, ...] = ()
    reasoning_content: str | None = None
    finish_reason: str | None = None
    initial_truncated: bool = False
    fence_recovered: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert this trace into a JSON-serializable dictionary."""
        return {
            "turn": self.turn,
            "phase": self.phase,
            "pending_kind": self.pending_kind,
            "legal_action_count": self.legal_action_count,
            "prompt_action_count": self.prompt_action_count,
            "raw_output": self.raw_output,
            "json_parse_ok": self.json_parse_ok,
            "schema_valid": self.schema_valid,
            "pre_masking_legal": self.pre_masking_legal,
            "retry_count": self.retry_count,
            "used_fallback": self.used_fallback,
            "action_id": self.action_id,
            "chosen_action_number": self.chosen_action_number,
            "reasoning": self.reasoning,
            "latency_ms": self.latency_ms,
            "initial_latency_ms": self.initial_latency_ms,
            "initial_error": self.initial_error,
            "initial_client_error": self.initial_client_error,
            "token_usage": token_usage_to_dict(self.token_usage),
            "attempts": [a.to_dict() for a in self.attempts],
            "reasoning_content": self.reasoning_content,
            "finish_reason": self.finish_reason,
            "initial_truncated": self.initial_truncated,
            "fence_recovered": self.fence_recovered,
        }


@dataclass(frozen=True, slots=True)
class TelemetrySummary:
    """Aggregate pre-masking legality, retry, fallback, and latency metrics.

    Initial transport/API failures are tracked separately in ``client_error_count``
    and excluded from ``pre_masking_illegal_count`` and
    ``pre_masking_illegal_rate`` so outages do not inflate model error rates.
    Token-limit truncations (``finish_reason="length"``) are counted in
    ``truncated_count`` and included in ``pre_masking_illegal_count``.
    """

    total_decisions: int
    pre_masking_legal_count: int
    pre_masking_illegal_count: int
    pre_masking_illegal_rate: float
    json_parse_error_count: int
    schema_invalid_count: int
    illegal_action_id_count: int
    client_error_count: int
    retry_recovered_count: int
    fallback_count: int
    total_retries: int
    total_latency_ms: float
    avg_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    truncated_count: int = 0
    total_reasoning_tokens: int = 0
    fence_recovered_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_decisions": self.total_decisions,
            "pre_masking_legal_count": self.pre_masking_legal_count,
            "pre_masking_illegal_count": self.pre_masking_illegal_count,
            "pre_masking_illegal_rate": self.pre_masking_illegal_rate,
            "json_parse_error_count": self.json_parse_error_count,
            "schema_invalid_count": self.schema_invalid_count,
            "illegal_action_id_count": self.illegal_action_id_count,
            "truncated_count": self.truncated_count,
            "fence_recovered_count": self.fence_recovered_count,
            "client_error_count": self.client_error_count,
            "retry_recovered_count": self.retry_recovered_count,
            "fallback_count": self.fallback_count,
            "total_retries": self.total_retries,
            "total_latency_ms": self.total_latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
        }


def summarize_traces(traces: Sequence[DecisionTrace]) -> TelemetrySummary:
    """Compute aggregate pre-masking telemetry across ``traces``."""
    total = len(traces)
    if total == 0:
        return TelemetrySummary(
            total_decisions=0,
            pre_masking_legal_count=0,
            pre_masking_illegal_count=0,
            pre_masking_illegal_rate=0.0,
            json_parse_error_count=0,
            schema_invalid_count=0,
            illegal_action_id_count=0,
            client_error_count=0,
            retry_recovered_count=0,
            fallback_count=0,
            total_retries=0,
            total_latency_ms=0.0,
            avg_latency_ms=0.0,
            total_prompt_tokens=0,
            total_completion_tokens=0,
            total_tokens=0,
            truncated_count=0,
            total_reasoning_tokens=0,
            fence_recovered_count=0,
        )

    legal_count = 0
    illegal_count = 0
    json_err_count = 0
    schema_err_count = 0
    illegal_id_count = 0
    truncated_count = 0
    fence_recovered_count = 0
    client_err_count = 0
    retry_recovered = 0
    fallback_count = 0
    total_retries = 0
    total_latency = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_reasoning_tokens = 0

    for trace in traces:
        if trace.pre_masking_legal:
            legal_count += 1
        elif trace.initial_client_error:
            client_err_count += 1
            if not trace.used_fallback and trace.retry_count > 0:
                retry_recovered += 1
        else:
            illegal_count += 1
            if trace.initial_truncated:
                truncated_count += 1
            elif not trace.json_parse_ok:
                json_err_count += 1
            elif not trace.schema_valid:
                schema_err_count += 1
            else:
                illegal_id_count += 1

            if not trace.used_fallback and trace.retry_count > 0:
                retry_recovered += 1

        if trace.fence_recovered:
            fence_recovered_count += 1
        if trace.used_fallback:
            fallback_count += 1
        total_retries += trace.retry_count
        total_latency += trace.latency_ms

        if trace.token_usage is not None:
            if trace.token_usage.prompt_tokens is not None:
                total_prompt_tokens += trace.token_usage.prompt_tokens
            if trace.token_usage.completion_tokens is not None:
                total_completion_tokens += trace.token_usage.completion_tokens
            if trace.token_usage.total_tokens is not None:
                total_tokens += trace.token_usage.total_tokens
            if trace.token_usage.reasoning_tokens is not None:
                total_reasoning_tokens += trace.token_usage.reasoning_tokens

    model_decisions = total - client_err_count
    illegal_rate = (illegal_count / model_decisions) if model_decisions > 0 else 0.0

    return TelemetrySummary(
        total_decisions=total,
        pre_masking_legal_count=legal_count,
        pre_masking_illegal_count=illegal_count,
        pre_masking_illegal_rate=illegal_rate,
        json_parse_error_count=json_err_count,
        schema_invalid_count=schema_err_count,
        illegal_action_id_count=illegal_id_count,
        client_error_count=client_err_count,
        retry_recovered_count=retry_recovered,
        fallback_count=fallback_count,
        total_retries=total_retries,
        total_latency_ms=total_latency,
        avg_latency_ms=total_latency / total,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_tokens=total_tokens,
        truncated_count=truncated_count,
        total_reasoning_tokens=total_reasoning_tokens,
        fence_recovered_count=fence_recovered_count,
    )


def _format_retry_prompt(
    base_prompt: str,
    *,
    last_attempt: DecisionAttempt,
    legal_numbers: Sequence[int],
    max_echo_chars: int = 500,
) -> str:
    range_hint = _format_legal_numbers(legal_numbers)
    if last_attempt.truncated:
        feedback = (
            "Your previous response was truncated at the token limit "
            "(finish_reason='length') before producing a complete JSON decision.\n"
            "Keep your reasoning concise so the final JSON object fits within the "
            "token limit.\n"
            "You MUST respond with ONLY a single JSON object matching "
            f'{{"action_id": <integer {range_hint}>, "reasoning": "<string>"}} '
            "with no extra fields and no surrounding text."
        )
    else:
        preview = last_attempt.raw_output
        if len(preview) > max_echo_chars:
            preview = preview[:max_echo_chars] + "... [truncated]"
        feedback = (
            f"Your previous response was invalid and rejected before execution.\n"
            f"Error: {last_attempt.error}\n"
            f"Previous raw response: {preview!r}\n"
            f"You MUST respond with ONLY a single JSON object matching "
            f'{{"action_id": <integer {range_hint}>, "reasoning": "<string>"}} '
            f"with no extra fields and no surrounding text."
        )
    return f"{base_prompt}\n\nRetry Feedback (attempt {last_attempt.attempt_index + 2}):\n{feedback}"


class LLMAgent:
    """``Agent``-compatible LLM decision maker with pre-masking telemetry."""

    def __init__(
        self,
        client: LLMClient,
        *,
        name: str = "llm",
        max_retries: int = 2,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        few_shot_examples: FewShotDataset | Sequence[FewShotExample] | None = None,
        few_shot_mode: str = "static",
        include_card_context: bool = True,
        max_discard_cards: int | None = None,
        strip_markdown_fences: bool = False,
        fallback_policy: FallbackPolicy = _default_fallback_policy,
        trace_sink: Callable[[DecisionTrace], None] | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")
        if max_discard_cards is not None and max_discard_cards < 1:
            raise ValueError(
                f"max_discard_cards must be >= 1 or None, got {max_discard_cards}"
            )
        if not name or not name.strip():
            raise ValueError("name must be a non-empty string.")
        if not isinstance(system_prompt, str):
            raise ValueError(
                f"system_prompt must be a string, got {type(system_prompt).__name__}."
            )
        normalized_mode = few_shot_mode.strip().lower() if isinstance(few_shot_mode, str) else ""
        if normalized_mode not in SUPPORTED_FEW_SHOT_MODES:
            raise ValueError(
                f"Unsupported few_shot_mode {few_shot_mode!r}. "
                f"Expected one of: {', '.join(SUPPORTED_FEW_SHOT_MODES)}."
            )
        resolved_examples: tuple[FewShotExample, ...]
        if few_shot_examples is None:
            resolved_examples = ()
        elif isinstance(few_shot_examples, FewShotDataset):
            resolved_examples = few_shot_examples.examples
        elif isinstance(few_shot_examples, (str, bytes)) or not isinstance(
            few_shot_examples, Sequence
        ):
            raise ValueError(
                "few_shot_examples must be a FewShotDataset, sequence of FewShotExample, or None."
            )
        else:
            for idx, ex in enumerate(few_shot_examples):
                if not isinstance(ex, FewShotExample):
                    raise ValueError(
                        f"few_shot_examples[{idx}] must be a FewShotExample, "
                        f"got {type(ex).__name__}."
                    )
            resolved_examples = tuple(few_shot_examples)

        self.name = name
        self._client = client
        self._max_retries = max_retries
        self._system_prompt = system_prompt
        self._few_shot_examples = resolved_examples
        self._few_shot_mode = normalized_mode
        self._include_card_context = include_card_context
        self._max_discard_cards = max_discard_cards
        self._strip_markdown_fences = strip_markdown_fences
        self._fallback_policy = fallback_policy
        self._trace_sink = trace_sink
        self._traces: list[DecisionTrace] = []

    @property
    def client(self) -> LLMClient:
        """Return the underlying ``LLMClient`` instance."""
        return self._client

    @property
    def system_prompt(self) -> str:
        """Return the configured system prompt."""
        return self._system_prompt

    @property
    def few_shot_examples(self) -> tuple[FewShotExample, ...]:
        """Return the configured few-shot examples tuple."""
        return self._few_shot_examples

    @property
    def few_shot_mode(self) -> str:
        """Return the configured few-shot selection mode (``static`` or ``phase``)."""
        return self._few_shot_mode

    @property
    def traces(self) -> tuple[DecisionTrace, ...]:
        """Immutable snapshot of all recorded ``DecisionTrace`` entries."""
        return tuple(self._traces)

    @property
    def pre_masking_illegal_action_rate(self) -> float:
        """Fraction of model-answered decisions whose initial raw output was not legal."""
        return summarize_traces(self._traces).pre_masking_illegal_rate

    def reset_traces(self) -> None:
        """Clear accumulated decision traces."""
        self._traces.clear()

    def telemetry_summary(self) -> TelemetrySummary:
        """Return aggregate telemetry across all recorded decisions."""
        return summarize_traces(self._traces)

    def _record_trace(self, trace: DecisionTrace) -> None:
        self._traces.append(trace)
        if self._trace_sink is not None:
            self._trace_sink(trace)

    def _invoke_attempt(
        self,
        attempt_index: int,
        prompt_text: str,
        response_schema: dict[str, Any],
        legal_numbers: set[int],
        *,
        few_shot_messages: Sequence[dict[str, str]] | None = None,
    ) -> tuple[DecisionAttempt, ValidationResult | None]:
        started = time.perf_counter()
        try:
            if few_shot_messages:
                response = self._client.generate(
                    prompt_text,
                    response_schema=response_schema,
                    system_prompt=self._system_prompt,
                    schema_name=DECISION_SCHEMA_NAME,
                    few_shot_messages=few_shot_messages,
                )
            else:
                response = self._client.generate(
                    prompt_text,
                    response_schema=response_schema,
                    system_prompt=self._system_prompt,
                    schema_name=DECISION_SCHEMA_NAME,
                )
        except LLMClientError as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return (
                DecisionAttempt(
                    attempt_index=attempt_index,
                    raw_output="",
                    json_parse_ok=False,
                    schema_valid=False,
                    is_legal=False,
                    parsed_action_number=None,
                    reasoning=None,
                    error=f"client_error: {exc}",
                    latency_ms=elapsed_ms,
                    token_usage=None,
                    client_error=True,
                ),
                None,
            )

        validation = validate_decision_response(response.raw_text, legal_numbers)
        truncated = response.finish_reason == "length" and not validation.json_parse_ok
        error = validation.error
        if truncated:
            if not response.raw_text.strip():
                error = (
                    "truncated: response hit token limit (finish_reason='length') "
                    "before completing a JSON decision"
                )
            else:
                error = (
                    "truncated: response hit token limit (finish_reason='length'); "
                    f"{validation.error}"
                )

        recovered_result: ValidationResult | None = None
        if (
            self._strip_markdown_fences
            and not truncated
            and not validation.json_parse_ok
        ):
            stripped = _strip_markdown_code_fence(response.raw_text)
            if stripped is not None:
                candidate = validate_decision_response(stripped, legal_numbers)
                if candidate.is_legal:
                    recovered_result = candidate

        attempt = DecisionAttempt(
            attempt_index=attempt_index,
            raw_output=response.raw_text,
            json_parse_ok=validation.json_parse_ok,
            schema_valid=validation.schema_valid,
            is_legal=validation.is_legal,
            parsed_action_number=validation.parsed_action_number,
            reasoning=validation.reasoning,
            error=error,
            latency_ms=response.latency_ms,
            token_usage=response.token_usage,
            client_error=False,
            finish_reason=response.finish_reason,
            reasoning_content=response.reasoning_content,
            truncated=truncated,
            fence_recovered=recovered_result is not None,
        )
        return attempt, recovered_result

    def select_action(self, state: GameState, legal_actions: Sequence[Action]) -> str:
        """Choose a legal engine ``action_id`` while recording pre-masking telemetry."""
        if not legal_actions:
            raise ValueError("Cannot select an action from an empty legal_actions list.")

        prompt = serialize_decision_prompt(
            state,
            legal_actions,
            max_discard_cards=self._max_discard_cards,
            include_card_context=self._include_card_context,
        )
        legal_numbers = sorted(prompt.number_to_action_id.keys())
        legal_number_set = set(legal_numbers)
        schema = build_decision_schema(legal_numbers)

        selected_examples = (
            select_few_shot_examples(
                self._few_shot_examples,
                mode=self._few_shot_mode,
                phase=prompt.phase.value,
                pending_kind=prompt.pending_kind,
            )
            if self._few_shot_examples
            else ()
        )
        few_shot_messages = (
            format_few_shot_messages(selected_examples) if selected_examples else None
        )

        attempts: list[DecisionAttempt] = []
        accepted_action_number: int | None = None
        accepted_reasoning: str | None = None
        accepted_via_fence = False
        current_prompt = prompt.text

        for attempt_index in range(self._max_retries + 1):
            attempt, recovered = self._invoke_attempt(
                attempt_index,
                current_prompt,
                schema,
                legal_number_set,
                few_shot_messages=few_shot_messages,
            )
            attempts.append(attempt)
            if attempt.is_legal and attempt.parsed_action_number is not None:
                accepted_action_number = attempt.parsed_action_number
                accepted_reasoning = attempt.reasoning
                break
            if recovered is not None and recovered.parsed_action_number is not None:
                accepted_action_number = recovered.parsed_action_number
                accepted_reasoning = recovered.reasoning
                accepted_via_fence = True
                break
            if attempt_index < self._max_retries:
                if attempt.client_error:
                    # Resend base prompt unchanged on transport errors to avoid
                    # leaking endpoint/HTTP details and to preserve prompt caching.
                    current_prompt = prompt.text
                else:
                    current_prompt = _format_retry_prompt(
                        prompt.text,
                        last_attempt=attempt,
                        legal_numbers=legal_numbers,
                    )

        initial = attempts[0]
        retry_count = len(attempts) - 1
        total_latency_ms = sum(a.latency_ms for a in attempts)
        aggregated_usage = aggregate_token_usages([a.token_usage for a in attempts])

        if accepted_action_number is not None:
            chosen_num: int | None = accepted_action_number
            final_action_id = prompt.action_id_for_number(chosen_num)
            reasoning = accepted_reasoning if accepted_reasoning is not None else ""
            used_fallback = False
        else:
            legal_id_set = {a.action_id for a in legal_actions}
            fallback_action_id = self._fallback_policy(state, legal_actions)
            if fallback_action_id not in legal_id_set:
                raise ValueError(
                    f"Fallback policy returned illegal action_id {fallback_action_id!r}."
                )
            final_action_id = fallback_action_id
            chosen_num = prompt.action_id_to_number.get(final_action_id)
            reasoning = f"fallback after {len(attempts)} failed attempt(s): {attempts[-1].error}"
            used_fallback = True

        trace = DecisionTrace(
            turn=prompt.turn_number,
            phase=prompt.phase.value,
            pending_kind=prompt.pending_kind,
            legal_action_count=prompt.raw_legal_action_count,
            prompt_action_count=len(prompt.actions),
            raw_output=initial.raw_output,
            json_parse_ok=initial.json_parse_ok,
            schema_valid=initial.schema_valid,
            pre_masking_legal=initial.is_legal,
            retry_count=retry_count,
            used_fallback=used_fallback,
            action_id=final_action_id,
            chosen_action_number=chosen_num,
            reasoning=reasoning,
            latency_ms=total_latency_ms,
            initial_latency_ms=initial.latency_ms,
            initial_error=initial.error,
            initial_client_error=initial.client_error,
            token_usage=aggregated_usage,
            attempts=tuple(attempts),
            reasoning_content=initial.reasoning_content,
            finish_reason=initial.finish_reason,
            initial_truncated=initial.truncated,
            fence_recovered=accepted_via_fence,
        )
        self._record_trace(trace)
        return final_action_id
