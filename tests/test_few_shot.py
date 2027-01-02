"""Unit tests for few-shot dataset loading, validation, selection, and v1 artifact."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from astro_knights_agent import (
    FEW_SHOT_SCHEMA_VERSION,
    FewShotExample,
    format_few_shot_messages,
    load_few_shot_dataset,
    parse_prompt_legal_action_numbers,
    select_few_shot_examples,
    validate_decision_response,
    validate_few_shot_data,
    validate_few_shot_messages,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FEW_SHOT_V1_PATH = REPO_ROOT / "data" / "few_shot_v1.json"

_SAMPLE_PROMPT = (
    "Turn 1 | Phase: player_main | Active: player_1 | Mode: solo (normal)\n\n"
    "Legal Actions (choose 1..3):\n"
    "  1. Option A\n"
    "  2. Option B\n"
    "  3. Option C"
)

_SAMPLE_DRAW_PROMPT = (
    "Turn 1 | Phase: player_draw | Active: player_1 | Mode: solo (normal)\n\n"
    "Legal Actions (choose 1..3):\n"
    "  1. Option A\n"
    "  2. Option B\n"
    "  3. Option C"
)

_SAMPLE_PENDING_PROMPT = (
    "Turn 1 | Phase: player_main | Active: player_1 | Mode: solo (normal)\n"
    "Pending [choose_damage_target] (source: blaster, return: player_main): "
    "Choose a target to deal 1 damage.\n\n"
    "Legal Actions (choose 1..3):\n"
    "  1. Option A\n"
    "  2. Option B\n"
    "  3. Option C"
)


def _valid_dataset_dict() -> dict:
    return {
        "schema_version": FEW_SHOT_SCHEMA_VERSION,
        "id": "unit-test-dataset",
        "version": "v1",
        "description": "Test dataset",
        "examples": [
            {
                "id": "ex-1",
                "phase": "player_main",
                "pending_kind": None,
                "failure_mode": "over_buying_damage_vs_economy",
                "source": {"seed": 1, "step_index": 0, "nested": {"k": "v"}},
                "prompt": _SAMPLE_PROMPT,
                "response": '{"action_id": 2, "reasoning": "Pick option B."}',
            },
            {
                "id": "ex-2",
                "phase": "player_draw",
                "pending_kind": None,
                "failure_mode": "discard_order_blindness",
                "prompt": _SAMPLE_DRAW_PROMPT,
                "response": '{"action_id": 3, "reasoning": "Pick option C."}',
            },
        ],
    }


class TestFewShotV1Artifact(unittest.TestCase):
    def test_checked_in_few_shot_v1_valid_and_covers_failure_modes(self) -> None:
        self.assertTrue(FEW_SHOT_V1_PATH.exists(), f"Missing {FEW_SHOT_V1_PATH}")
        dataset = load_few_shot_dataset(FEW_SHOT_V1_PATH)

        self.assertEqual(dataset.schema_version, FEW_SHOT_SCHEMA_VERSION)
        self.assertTrue(dataset.id)
        self.assertEqual(dataset.version, "v1")
        self.assertGreaterEqual(len(dataset.examples), 5)
        self.assertLessEqual(len(dataset.examples), 10)

        failure_modes = {ex.failure_mode for ex in dataset.examples}
        self.assertTrue(
            {
                "over_buying_damage_vs_economy",
                "discard_order_blindness",
                "missed_combo_charge_timing",
                "suboptimal_targeting",
            }.issubset(failure_modes)
        )

        # Verify varied action_id indices countering Choice-#1 positional bias.
        action_ids = [ex.action_id for ex in dataset.examples]
        self.assertGreaterEqual(len(set(action_ids)), 4)
        choice_one_count = sum(1 for aid in action_ids if aid == 1)
        self.assertLess(choice_one_count / len(action_ids), 0.5)

        # Verify both choose_damage_target examples are unpinned by phase.
        dmg_examples = [
            ex for ex in dataset.examples if ex.pending_kind == "choose_damage_target"
        ]
        self.assertEqual(len(dmg_examples), 2)
        for ex in dmg_examples:
            self.assertIsNone(ex.phase)
        self.assertEqual(
            len(
                dataset.select(
                    mode="phase",
                    phase="player_attack",
                    pending_kind="choose_damage_target",
                )
            ),
            2,
        )

        # Verify rules wording fix in silas_skip_heal_at_full_hp.
        skip_full = next(
            ex for ex in dataset.examples if ex.id == "silas_skip_heal_at_full_hp"
        )
        self.assertIn("gaining a 3-cost weapon", skip_full.reasoning)
        self.assertNotIn("equipping a 3-cost weapon", skip_full.reasoning)

        for ex in dataset.examples:
            with self.subTest(example_id=ex.id):
                self.assertIn("Turn ", ex.prompt)
                self.assertIn("Market Row (", ex.prompt)
                self.assertIn("Card & Rules Reference", ex.prompt)
                legal_nums = parse_prompt_legal_action_numbers(ex.prompt)
                val = validate_decision_response(ex.response, legal_nums)
                self.assertTrue(val.json_parse_ok)
                self.assertTrue(val.schema_valid)
                self.assertTrue(val.is_legal)
                self.assertEqual(val.parsed_action_number, ex.action_id)


class TestFewShotValidation(unittest.TestCase):
    def test_validate_and_roundtrip_messages(self) -> None:
        dataset = validate_few_shot_data(_valid_dataset_dict())
        self.assertEqual(len(dataset.examples), 2)
        msgs = format_few_shot_messages(dataset.examples)
        self.assertEqual(
            [m["role"] for m in msgs],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertEqual(msgs[0]["content"], _SAMPLE_PROMPT)
        self.assertEqual(
            msgs[1]["content"],
            '{"action_id": 2, "reasoning": "Pick option B."}',
        )
        self.assertEqual(dataset.to_messages(), msgs)

    def test_parse_prompt_legal_action_numbers_errors(self) -> None:
        self.assertEqual(parse_prompt_legal_action_numbers(_SAMPLE_PROMPT), (1, 2, 3))
        self.assertEqual(
            parse_prompt_legal_action_numbers(_SAMPLE_PROMPT.replace("\n", "\r\n")),
            (1, 2, 3),
        )
        for bad in (
            "no legal header here",
            "Legal Actions (choose 1..0):\n",
            "Legal Actions (choose 1..2):\n  1. A\n  3. B",
            "Legal Actions (choose 1..2):\n  1. A",
            "Legal Actions (choose 1..2):\n  1. A\n  2. B\nextra trailer",
        ):
            with self.subTest(prompt=bad):
                with self.assertRaises(ValueError):
                    parse_prompt_legal_action_numbers(bad)

    def test_validate_few_shot_data_rejects_malformed_and_stale_inputs(self) -> None:
        base = _valid_dataset_dict()

        def _mutated(fn) -> dict:
            data = copy.deepcopy(base)
            fn(data)
            return data

        bad_cases = [
            ("non_dict", []),
            ("bad_schema_version", _mutated(lambda d: d.update({"schema_version": "99"}))),
            ("missing_id", _mutated(lambda d: d.update({"id": ""}))),
            ("missing_version", _mutated(lambda d: d.update({"version": "  "}))),
            ("empty_examples", _mutated(lambda d: d.update({"examples": []}))),
            (
                "duplicate_example_id",
                _mutated(lambda d: d["examples"][1].update({"id": "ex-1"})),
            ),
            (
                "out_of_range_action_id",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"response": '{"action_id": 4, "reasoning": "stale"}'}
                    )
                ),
            ),
            (
                "invalid_json_response",
                _mutated(lambda d: d["examples"][0].update({"response": "{bad"})),
            ),
            (
                "duplicate_json_key_response",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"response": '{"action_id": 1, "action_id": 2, "reasoning": "dup"}'}
                    )
                ),
            ),
            (
                "bool_action_id",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"response": '{"action_id": true, "reasoning": "bool"}'}
                    )
                ),
            ),
            (
                "extra_response_field",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"response": '{"action_id": 1, "reasoning": "ok", "extra": 1}'}
                    )
                ),
            ),
            (
                "empty_reasoning",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"response": '{"action_id": 1, "reasoning": "   "}'}
                    )
                ),
            ),
            (
                "non_nan_source",
                _mutated(lambda d: d["examples"][0].update({"source": {"x": float("nan")}})),
            ),
            (
                "empty_phase",
                _mutated(lambda d: d["examples"][0].update({"phase": ""})),
            ),
            (
                "unexpected_dataset_key",
                _mutated(lambda d: d.update({"extraKey": 123})),
            ),
            (
                "unexpected_example_key",
                _mutated(lambda d: d["examples"][0].update({"pendingKind": "boss_or"})),
            ),
            (
                "invalid_turn_phase",
                _mutated(lambda d: d["examples"][0].update({"phase": "player_mian"})),
            ),
            (
                "mismatched_phase_header",
                _mutated(lambda d: d["examples"][0].update({"phase": "player_attack"})),
            ),
            (
                "pending_kind_on_non_pending_prompt",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"pending_kind": "choose_damage_target"}
                    )
                ),
            ),
            (
                "mismatched_pending_kind_header",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"prompt": _SAMPLE_PENDING_PROMPT, "pending_kind": "boss_or"}
                    )
                ),
            ),
            (
                "missing_pending_kind_for_pending_prompt",
                _mutated(
                    lambda d: d["examples"][0].update(
                        {"prompt": _SAMPLE_PENDING_PROMPT, "pending_kind": None}
                    )
                ),
            ),
        ]
        for label, payload in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    validate_few_shot_data(payload)

    def test_source_is_deep_copied(self) -> None:
        payload = _valid_dataset_dict()
        dataset = validate_few_shot_data(payload)
        payload["examples"][0]["source"]["nested"]["k"] = "mutated_input"
        assert dataset.examples[0].source is not None
        self.assertEqual(dataset.examples[0].source["nested"]["k"], "v")

        exported = dataset.to_dict()
        exported["examples"][0]["source"]["nested"]["k"] = "mutated_export"
        self.assertEqual(dataset.examples[0].source["nested"]["k"], "v")

    def test_load_few_shot_dataset_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                load_few_shot_dataset(missing)

            bad_json = Path(tmpdir) / "bad.json"
            bad_json.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_few_shot_dataset(bad_json)

            dup_keys = Path(tmpdir) / "dup.json"
            dup_keys.write_text('{"schema_version": "1", "schema_version": "1"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_few_shot_dataset(dup_keys)


class TestFewShotSelectionAndMessages(unittest.TestCase):
    def test_static_and_phase_selection(self) -> None:
        ex_main = FewShotExample(
            id="main", prompt=_SAMPLE_PROMPT, response='{"action_id": 1, "reasoning": "m"}',
            action_id=1, reasoning="m", phase="player_main", pending_kind=None,
        )
        ex_main_dmg = FewShotExample(
            id="main_dmg", prompt=_SAMPLE_PROMPT, response='{"action_id": 2, "reasoning": "md"}',
            action_id=2, reasoning="md", phase="player_main", pending_kind="choose_damage_target",
        )
        ex_any_dmg = FewShotExample(
            id="any_dmg", prompt=_SAMPLE_PROMPT, response='{"action_id": 3, "reasoning": "ad"}',
            action_id=3, reasoning="ad", phase=None, pending_kind="choose_damage_target",
        )
        ex_draw = FewShotExample(
            id="draw", prompt=_SAMPLE_PROMPT, response='{"action_id": 2, "reasoning": "d"}',
            action_id=2, reasoning="d", phase="player_draw", pending_kind=None,
        )
        ex_global = FewShotExample(
            id="global", prompt=_SAMPLE_PROMPT, response='{"action_id": 1, "reasoning": "g"}',
            action_id=1, reasoning="g", phase=None, pending_kind=None,
        )
        all_ex = (ex_main, ex_main_dmg, ex_any_dmg, ex_draw, ex_global)

        self.assertEqual(
            select_few_shot_examples(all_ex, mode="static", phase="player_draw"),
            all_ex,
        )
        self.assertEqual(
            [e.id for e in select_few_shot_examples(all_ex, mode="phase", phase="player_main")],
            ["main", "global"],
        )
        self.assertEqual(
            [
                e.id
                for e in select_few_shot_examples(
                    all_ex,
                    mode="phase",
                    phase="player_main",
                    pending_kind="choose_damage_target",
                )
            ],
            ["main_dmg", "any_dmg", "global"],
        )
        self.assertEqual(
            [
                e.id
                for e in select_few_shot_examples(
                    all_ex,
                    mode="phase",
                    phase="player_attack",
                    pending_kind="choose_damage_target",
                )
            ],
            ["any_dmg", "global"],
        )
        self.assertEqual(
            [e.id for e in select_few_shot_examples((ex_draw,), mode="phase", phase="boss_draw")],
            [],
        )
        with self.assertRaises(ValueError):
            select_few_shot_examples(all_ex, mode="unknown")

    def test_validate_few_shot_messages(self) -> None:
        self.assertEqual(validate_few_shot_messages(None), ())
        pair = [
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": '{"action_id": 1, "reasoning": "r"}'},
        ]
        validated = validate_few_shot_messages(pair)
        self.assertEqual(len(validated), 2)
        pair[0]["content"] = "mutated"
        self.assertEqual(validated[0]["content"], "prompt")

        for bad in (
            "not-a-list",
            {"role": "user", "content": "x"},
            [{"role": "user", "content": "unpaired"}],
            [
                {"role": "assistant", "content": "wrong first"},
                {"role": "user", "content": "wrong second"},
            ],
            [
                {"role": "user", "content": 123},
                {"role": "assistant", "content": "ok"},
            ],
            [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": "ok"},
            ],
            [
                {"role": "user", "content": "ok"},
                {"role": "assistant", "content": "   \n"},
            ],
            [
                {"role": "user", "content": "ok", "name": "extra"},
                {"role": "assistant", "content": "ok"},
            ],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_few_shot_messages(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
