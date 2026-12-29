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

__version__ = "0.1.0"

__all__ = [
    "FORCED_SINGLE_ACTION_PHASES",
    "AdvanceResult",
    "EngineAdapter",
    "ForcedStep",
    "RunResult",
    "__version__",
    "advance_forced_steps",
    "is_forced_step",
]
