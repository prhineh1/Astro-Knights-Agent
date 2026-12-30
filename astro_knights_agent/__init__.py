"""LLM agent interface and evaluation harness for Astro Knights."""

from .engine_adapter import (
    FORCED_SINGLE_ACTION_PHASES,
    AdvanceResult,
    EngineAdapter,
    ForcedStep,
    RunResult,
    advance_forced_steps,
    is_forced_step,
)
from .prompt_serializer import (
    DecisionPrompt,
    NumberedAction,
    PruneResult,
    prune_legal_actions,
    serialize_board_state,
    serialize_decision_prompt,
)

__version__ = "0.1.0"

__all__ = [
    "FORCED_SINGLE_ACTION_PHASES",
    "AdvanceResult",
    "DecisionPrompt",
    "EngineAdapter",
    "ForcedStep",
    "NumberedAction",
    "PruneResult",
    "RunResult",
    "__version__",
    "advance_forced_steps",
    "is_forced_step",
    "prune_legal_actions",
    "serialize_board_state",
    "serialize_decision_prompt",
]
