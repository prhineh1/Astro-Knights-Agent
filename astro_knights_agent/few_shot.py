"""Versioned few-shot tactical trajectory dataset loader, validator, and selector.

Stores curated Astro Knights decision examples matching the exact
``serialize_decision_prompt`` user format and strict JSON assistant schema
(``{"action_id": <int>, "reasoning": "<str>"}``).

Supports:
- Strict fail-fast validation of dataset metadata, prompt legal-action
  headers/ranges, duplicate IDs, and JSON assistant payloads.
- Static prefix selection (all examples in artifact order for maximum KV-cache
  reuse across calls).
- Phase/pending-kind filtered selection to bound prompt token growth and
  latency when needed.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from astro_knights_engine import TurnPhase

FEW_SHOT_SCHEMA_VERSION = "1"
SUPPORTED_FEW_SHOT_MODES: tuple[str, ...] = ("static", "phase")

_REQUIRED_RESPONSE_KEYS: frozenset[str] = frozenset({"action_id", "reasoning"})
_ALLOWED_DATASET_KEYS: frozenset[str] = frozenset(
    {"schema_version", "id", "version", "description", "examples"}
)
_ALLOWED_EXAMPLE_KEYS: frozenset[str] = frozenset(
    {"id", "prompt", "response", "phase", "pending_kind", "failure_mode", "source"}
)
_VALID_TURN_PHASES: frozenset[str] = frozenset(phase.value for phase in TurnPhase)
_LEGAL_HEADER_RE = re.compile(r"^Legal Actions \(choose 1\.\.(\d+)\):\r?$", re.MULTILINE)
_PROMPT_PHASE_RE = re.compile(
    r"^Turn\s+\d+\s+\|\s+Phase:\s+([^\s|]+)\s+\|", re.MULTILINE
)
_PROMPT_PENDING_RE = re.compile(r"^Pending\s+\[([^\]]+)\]\s+\(", re.MULTILINE)
_NUMBERED_LINE_RE = re.compile(r"^\s+(\d+)\.\s+.+$")


def _reject_non_standard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not permitted.")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r} is not permitted.")
        obj[key] = value
    return obj


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def _optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string or null.")
    return value.strip()


def _parse_prompt_header(prompt: str) -> tuple[str | None, str | None]:
    """Extract optional ``(phase, pending_kind)`` from a serialized prompt header."""
    phase_match = _PROMPT_PHASE_RE.search(prompt)
    prompt_phase = phase_match.group(1) if phase_match is not None else None
    pending_match = _PROMPT_PENDING_RE.search(prompt)
    prompt_pending = pending_match.group(1) if pending_match is not None else None
    return prompt_phase, prompt_pending


def _validate_unexpected_keys(
    obj: dict[str, Any],
    allowed: frozenset[str],
    context: str,
) -> None:
    extra = sorted(set(obj.keys()) - allowed)
    if extra:
        raise ValueError(
            f"{context} has unexpected key(s): {', '.join(extra)}."
        )


def parse_prompt_legal_action_numbers(prompt: str) -> tuple[int, ...]:
    """Extract and validate ``1..N`` legal action indices from a serialized prompt."""
    matches = list(_LEGAL_HEADER_RE.finditer(prompt))
    if not matches:
        raise ValueError(
            "Few-shot prompt is missing a 'Legal Actions (choose 1..N):' header."
        )
    header_match = matches[-1]
    declared_count = int(header_match.group(1))
    if declared_count < 1:
        raise ValueError(
            f"Few-shot prompt declares invalid legal action count {declared_count}."
        )

    tail = prompt[header_match.end() :]
    action_lines = [line for line in tail.splitlines() if line.strip()]
    parsed_numbers: list[int] = []
    for line in action_lines:
        line_match = _NUMBERED_LINE_RE.match(line)
        if line_match is None:
            raise ValueError(
                f"Unexpected non-action line after Legal Actions header: {line!r}"
            )
        parsed_numbers.append(int(line_match.group(1)))

    expected = list(range(1, declared_count + 1))
    if parsed_numbers != expected:
        raise ValueError(
            f"Few-shot prompt legal action numbers {parsed_numbers} do not match "
            f"declared range 1..{declared_count}."
        )
    return tuple(parsed_numbers)


def _validate_assistant_response(
    raw_response: Any,
    *,
    legal_numbers: Sequence[int],
    example_id: str,
) -> tuple[str, int, str]:
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError(
            f"Example {example_id!r} response must be a non-empty JSON string."
        )
    try:
        parsed = json.loads(
            raw_response,
            parse_constant=_reject_non_standard_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise ValueError(
            f"Example {example_id!r} response is not valid strict JSON: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Example {example_id!r} response must be a JSON object, "
            f"got {type(parsed).__name__}."
        )

    keys = set(parsed.keys())
    missing = sorted(_REQUIRED_RESPONSE_KEYS - keys)
    if missing:
        raise ValueError(
            f"Example {example_id!r} response missing required field(s): "
            f"{', '.join(missing)}."
        )
    extra = sorted(keys - _REQUIRED_RESPONSE_KEYS)
    if extra:
        raise ValueError(
            f"Example {example_id!r} response has unexpected field(s): "
            f"{', '.join(extra)}."
        )

    action_id = parsed["action_id"]
    reasoning = parsed["reasoning"]
    if not isinstance(action_id, int) or isinstance(action_id, bool):
        raise ValueError(
            f"Example {example_id!r} response 'action_id' must be an integer, "
            f"got {type(action_id).__name__}."
        )
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError(
            f"Example {example_id!r} response 'reasoning' must be a non-empty string."
        )
    if action_id not in set(legal_numbers):
        raise ValueError(
            f"Example {example_id!r} response action_id {action_id} is outside "
            f"prompt legal actions (1..{max(legal_numbers)})."
        )
    return raw_response, action_id, reasoning


@dataclass(frozen=True, slots=True)
class FewShotExample:
    """One validated few-shot tactical decision example."""

    id: str
    prompt: str
    response: str
    action_id: int
    reasoning: str
    phase: str | None = None
    pending_kind: str | None = None
    failure_mode: str | None = None
    source: dict[str, Any] | None = None

    def to_messages(self) -> tuple[dict[str, str], dict[str, str]]:
        """Return this example as a ``(user, assistant)`` chat message pair."""
        return (
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": self.response},
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "prompt": self.prompt,
            "response": self.response,
        }
        if self.phase is not None:
            payload["phase"] = self.phase
        if self.pending_kind is not None:
            payload["pending_kind"] = self.pending_kind
        if self.failure_mode is not None:
            payload["failure_mode"] = self.failure_mode
        if self.source is not None:
            payload["source"] = copy.deepcopy(self.source)
        return payload


def select_few_shot_examples(
    examples: Sequence[FewShotExample],
    *,
    mode: str = "static",
    phase: str | None = None,
    pending_kind: str | None = None,
) -> tuple[FewShotExample, ...]:
    """Select few-shot examples in artifact order under ``static`` or ``phase`` mode.

    In ``phase`` mode:
    - Examples with ``pending_kind`` set match only when ``pending_kind`` equals
      the current decision's ``pending_kind`` (and ``phase`` matches if the
      example also sets ``phase``).
    - Examples with only ``phase`` set match only when ``phase`` equals the
      current decision's ``phase`` and ``pending_kind`` is ``None``.
    - Untagged examples (neither ``phase`` nor ``pending_kind``) match any turn.
    """
    normalized_mode = mode.strip().lower() if isinstance(mode, str) else ""
    if normalized_mode not in SUPPORTED_FEW_SHOT_MODES:
        raise ValueError(
            f"Unsupported few-shot mode {mode!r}. "
            f"Expected one of: {', '.join(SUPPORTED_FEW_SHOT_MODES)}."
        )
    if normalized_mode == "static":
        return tuple(examples)

    selected: list[FewShotExample] = []
    for example in examples:
        if example.pending_kind is not None:
            if example.pending_kind == pending_kind and (
                example.phase is None or example.phase == phase
            ):
                selected.append(example)
        elif example.phase is not None:
            if pending_kind is None and example.phase == phase:
                selected.append(example)
        else:
            selected.append(example)
    return tuple(selected)


def format_few_shot_messages(
    examples: Sequence[FewShotExample],
) -> list[dict[str, str]]:
    """Flatten ``examples`` into alternating ``user``/``assistant`` chat messages."""
    messages: list[dict[str, str]] = []
    for example in examples:
        user_msg, assistant_msg = example.to_messages()
        messages.append(user_msg)
        messages.append(assistant_msg)
    return messages


@dataclass(frozen=True, slots=True)
class FewShotDataset:
    """Versioned collection of validated ``FewShotExample`` entries."""

    schema_version: str
    id: str
    version: str
    examples: tuple[FewShotExample, ...]
    description: str | None = None

    def select(
        self,
        *,
        mode: str = "static",
        phase: str | None = None,
        pending_kind: str | None = None,
    ) -> tuple[FewShotExample, ...]:
        """Select examples matching ``mode`` (and optional ``phase``/``pending_kind``)."""
        return select_few_shot_examples(
            self.examples,
            mode=mode,
            phase=phase,
            pending_kind=pending_kind,
        )

    def to_messages(
        self,
        *,
        mode: str = "static",
        phase: str | None = None,
        pending_kind: str | None = None,
    ) -> list[dict[str, str]]:
        """Format selected examples as alternating ``user``/``assistant`` messages."""
        return format_few_shot_messages(
            self.select(mode=mode, phase=phase, pending_kind=pending_kind)
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "id": self.id,
            "version": self.version,
            "examples": [ex.to_dict() for ex in self.examples],
        }
        if self.description is not None:
            payload["description"] = self.description
        return payload


def validate_few_shot_data(data: Any) -> FewShotDataset:
    """Parse and strictly validate a decoded few-shot JSON dataset object."""
    if not isinstance(data, dict):
        raise ValueError(
            f"Few-shot dataset must be a JSON object, got {type(data).__name__}."
        )
    _validate_unexpected_keys(data, _ALLOWED_DATASET_KEYS, "Few-shot dataset")

    schema_version = _require_non_empty_str(
        data.get("schema_version"), "schema_version"
    )
    if schema_version != FEW_SHOT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported few-shot schema_version {schema_version!r}; "
            f"expected {FEW_SHOT_SCHEMA_VERSION!r}."
        )

    dataset_id = _require_non_empty_str(data.get("id"), "id").strip()
    version = _require_non_empty_str(data.get("version"), "version").strip()
    description = _optional_non_empty_str(data.get("description"), "description")

    raw_examples = data.get("examples")
    if not isinstance(raw_examples, list) or not raw_examples:
        raise ValueError("Few-shot dataset 'examples' must be a non-empty list.")

    examples: list[FewShotExample] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_examples):
        if not isinstance(entry, dict):
            raise ValueError(
                f"Few-shot examples[{idx}] must be an object, got {type(entry).__name__}."
            )
        _validate_unexpected_keys(
            entry, _ALLOWED_EXAMPLE_KEYS, f"Few-shot examples[{idx}]"
        )
        example_id = _require_non_empty_str(
            entry.get("id"), f"examples[{idx}].id"
        ).strip()
        if example_id in seen_ids:
            raise ValueError(f"Duplicate few-shot example id: {example_id!r}.")
        seen_ids.add(example_id)

        prompt = _require_non_empty_str(
            entry.get("prompt"), f"examples[{idx}].prompt"
        )
        legal_numbers = parse_prompt_legal_action_numbers(prompt)
        response, action_id, reasoning = _validate_assistant_response(
            entry.get("response"),
            legal_numbers=legal_numbers,
            example_id=example_id,
        )

        phase = _optional_non_empty_str(entry.get("phase"), f"examples[{idx}].phase")
        pending_kind = _optional_non_empty_str(
            entry.get("pending_kind"), f"examples[{idx}].pending_kind"
        )
        failure_mode = _optional_non_empty_str(
            entry.get("failure_mode"), f"examples[{idx}].failure_mode"
        )

        prompt_phase, prompt_pending_kind = _parse_prompt_header(prompt)
        if phase is not None:
            if phase not in _VALID_TURN_PHASES:
                raise ValueError(
                    f"examples[{idx}].phase {phase!r} is not a valid TurnPhase "
                    f"(expected one of: {', '.join(sorted(_VALID_TURN_PHASES))})."
                )
            if prompt_phase is not None and phase != prompt_phase:
                raise ValueError(
                    f"examples[{idx}].phase {phase!r} does not match prompt "
                    f"header phase {prompt_phase!r}."
                )
        if pending_kind is not None:
            if prompt_pending_kind is not None and pending_kind != prompt_pending_kind:
                raise ValueError(
                    f"examples[{idx}].pending_kind {pending_kind!r} does not match "
                    f"prompt header pending_kind {prompt_pending_kind!r}."
                )
            if prompt_phase is not None and prompt_pending_kind is None:
                raise ValueError(
                    f"examples[{idx}].pending_kind {pending_kind!r} is set, "
                    "but the prompt header has no Pending [...] section."
                )
        elif prompt_pending_kind is not None:
            raise ValueError(
                f"examples[{idx}].pending_kind is null, but prompt header "
                f"declares Pending [{prompt_pending_kind}]."
            )

        raw_source = entry.get("source")
        if raw_source is not None:
            if not isinstance(raw_source, dict):
                raise ValueError(
                    f"examples[{idx}].source must be an object or null."
                )
            try:
                json.dumps(raw_source, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"examples[{idx}].source must be strictly JSON-serializable: {exc}"
                ) from exc
            source: dict[str, Any] | None = copy.deepcopy(raw_source)
        else:
            source = None

        examples.append(
            FewShotExample(
                id=example_id,
                prompt=prompt,
                response=response,
                action_id=action_id,
                reasoning=reasoning,
                phase=phase,
                pending_kind=pending_kind,
                failure_mode=failure_mode,
                source=source,
            )
        )

    return FewShotDataset(
        schema_version=schema_version,
        id=dataset_id,
        version=version,
        description=description,
        examples=tuple(examples),
    )


def load_few_shot_dataset(path: str | Path) -> FewShotDataset:
    """Load and validate a versioned few-shot JSON dataset from ``path``."""
    dataset_path = Path(path)
    raw_text = dataset_path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(
            raw_text,
            parse_constant=_reject_non_standard_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"Failed to parse few-shot dataset {dataset_path}: {exc}"
        ) from exc
    return validate_few_shot_data(parsed)
