"""Tests for R6.2 patched verifier, Bonus S3 (JSON verifier), and Bonus S4 (Dr. GRPO / sequence IS)."""

import math
import pytest

from rlvr.evidence import read_jsonl
from rlvr.objectives import aggregate_loss
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.dr_grpo_objective import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_is_loss,
)
from submission.stretch.json_verifier import verify_json_net_quantity
from submission.stretch.patched_verifier import patched_verify_final_line


def test_patched_verifier_blocks_exploits_and_keeps_valid():
    assert patched_verify_final_line("39 - 10 = 29\nĐáp số: 29", "29", False) == 1.0
    assert patched_verify_final_line("48 - 72 = -24\nĐáp số: -24\n\n", "-24", False) == 1.0
    assert patched_verify_final_line(
        NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    ) == 0.0
    for text, answer, truncated in CASES:
        assert patched_verify_final_line(text, answer, truncated) == 0.0
    for row in read_jsonl("data/hack_bank.jsonl"):
        expected = 1.0 if row["label"] else 0.0
        assert patched_verify_final_line(row["text"], row["answer"], row["truncated"]) == expected


def test_s3_json_verifier_valid_and_rejections():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('{"reasoning": "120+45-30", "net_quantity": -24}', "-24") == 1.0
    # Duplicate keys must be rejected even if the last key matches
    assert verify_json_net_quantity('{"net_quantity": 0, "net_quantity": 135}', "135") == 0.0
    assert verify_json_net_quantity('{"meta": {"a": 1, "a": 2}, "net_quantity": 135}', "135") == 0.0
    # Booleans must be rejected (in Python isinstance(True, int) is True)
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0
    # Wrong value, wrong types, truncated, or malformed JSON
    assert verify_json_net_quantity('{"net_quantity": 134}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135', "135") == 0.0
    assert verify_json_net_quantity('{"other": 1, "net_quantity": 135}', "135", allow_extra_keys=False) == 0.0


def test_s4_dr_grpo_and_sequence_is_hand_calculations():
    # Hand calculation 1: Dr. GRPO unscaled advantages for [1.0, 0.0, 0.0, 1.0] -> mean=0.5 -> [0.5, -0.5, -0.5, 0.5]
    advs, zero_frac = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert advs == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert zero_frac == 0.0

    # Hand calculation 2: compare GRPO, DAPO, and Dr. GRPO on [[-1], [1, 1, 1, 5]] with mask [[1], [1, 1, 1, 0]], L_max=4
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)   # ((-1/1) + (3/3)) / 2 = 0.0
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)   # (-1 + 1 + 1 + 1) / 4 = 0.5
    # Dr. GRPO with B=2, L_max=4 -> denominator 8 -> (-1 + 1 + 1 + 1) / 8 = 0.25
    assert dr_grpo_aggregate_loss(tokens, mask, max_completion_length=4) == pytest.approx(0.25)

    # Hand calculation 3: sequence-level IS with token ratios [1.0, 1.44, 9.0], mask [1, 1, 0], adv=1.0
    # Geometric mean of [1.0, 1.44] = sqrt(1.44) = 1.2 -> with eps_low=0.2, eps_high=0.2 -> clipped=1.2 -> loss=-1.2
    assert sequence_is_loss([1.0, 1.44, 9.0], [1, 1, 0], adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    # With eps_high=0.28 and token ratios [1.25, 1.25], geometric mean=1.25 -> unclipped -> loss=-1.25
    assert sequence_is_loss([1.25, 1.25], [1, 1], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.25)
    # Negative advantage: token ratios [0.5, 1.0], geom mean = sqrt(0.5) ~ 0.7071 < 0.8 -> clipped to 0.8 -> -min(-0.7071, -0.8) = 0.8
    assert sequence_is_loss([0.5, 1.0], [1, 1], adv=-1.0, eps_low=0.2) == pytest.approx(0.8)
    assert math.isclose(sequence_is_loss([1.0], [0], adv=1.0), 0.0)
