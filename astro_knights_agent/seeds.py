"""Versioned fixed benchmark seed suites for reproducible evaluation.

All prompt, RAG, and model iterations should be evaluated on the exact same
seed lists passed to ``astro_knights_engine.build_initial_mvp_state(rng_seed=seed)``
so market layouts, boss deck ordering, and player shuffles remain identical
across runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SEED_SUITE_VERSION = "v1"


@dataclass(frozen=True, slots=True)
class SeedSuite:
    """Named, versioned collection of fixed benchmark RNG seeds."""

    name: str
    version: str
    description: str
    seeds: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "count": len(self.seeds),
            "seeds": list(self.seeds),
        }


# Fixed seed suites (v1):
# - ``dev`` (20 seeds) and ``eval`` (50 seeds) are strictly disjoint so prompt
#   and RAG iteration on ``dev`` never overfits to the held-out ``eval`` set.
# - ``smoke`` is a 5-seed subset of ``dev`` for quick sanity checks.
SEED_SUITES: dict[str, SeedSuite] = {
    "smoke": SeedSuite(
        name="smoke",
        version=SEED_SUITE_VERSION,
        description="5-seed subset of dev for fast smoke checks.",
        seeds=(101, 102, 103, 104, 105),
    ),
    "dev": SeedSuite(
        name="dev",
        version=SEED_SUITE_VERSION,
        description="20-seed development suite for prompt and RAG iteration.",
        seeds=tuple(range(101, 121)),
    ),
    "eval": SeedSuite(
        name="eval",
        version=SEED_SUITE_VERSION,
        description=(
            "50-seed held-out benchmark suite (disjoint from dev) for comparing "
            "agents and collecting lost games for Phase 3 diagnosis."
        ),
        seeds=tuple(range(1001, 1051)),
    ),
}


def get_seed_suite(name: str) -> SeedSuite:
    """Return the named ``SeedSuite``, raising ``ValueError`` if unknown."""
    key = name.strip().lower()
    if key not in SEED_SUITES:
        available = ", ".join(sorted(SEED_SUITES))
        raise ValueError(f"Unknown seed set {name!r}. Available sets: {available}")
    return SEED_SUITES[key]


def resolve_seeds(
    *,
    seed_set: str | None = None,
    seeds: Sequence[int] | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Resolve either a named seed suite or an explicit seed sequence.

    Returns ``(suite_label, seed_tuple)``. Defaults to ``"dev"`` when neither
    argument is supplied. Raises ``ValueError`` if both are provided, if
    ``seeds`` is empty, contains non-integers, or contains duplicates.
    """
    if seed_set is not None and seeds is not None:
        raise ValueError("Specify either 'seed_set' or 'seeds', not both.")

    if seeds is not None:
        if not seeds:
            raise ValueError("seeds must be non-empty.")
        normalized: list[int] = []
        seen: set[int] = set()
        for seed in seeds:
            if not isinstance(seed, int) or isinstance(seed, bool):
                raise ValueError(f"Each seed must be an integer, got {seed!r}")
            if seed in seen:
                raise ValueError(f"Duplicate seed {seed} in explicit seed list.")
            seen.add(seed)
            normalized.append(seed)
        return "custom", tuple(normalized)

    suite = get_seed_suite(seed_set if seed_set is not None else "dev")
    return suite.name, suite.seeds
