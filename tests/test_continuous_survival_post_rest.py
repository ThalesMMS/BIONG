from __future__ import annotations

import unittest
from types import SimpleNamespace

from spider_cortex_sim.continuous_survival import (
    POST_REST_TRANSITIONS,
    build_continuous_survival_evaluation,
    post_rest_cycle_evidence,
)


def _item(tick: int, role: str, phase: str = "AWAKE", *, ate: bool = False) -> dict[str, object]:
    return {"tick": tick, "ate": ate, "state": {"shelter_role": role, "sleep_phase": phase}}


def _rest_bout(start: int, role: str = "inside", length: int = 3) -> list[dict[str, object]]:
    items = [_item(start, role, "SETTLING")]
    items.extend(_item(start + offset, role, "RESTING") for offset in range(1, length + 1))
    return items


def _valid_cycle() -> list[dict[str, object]]:
    trace = [_item(0, "deep"), _item(1, "inside")]
    trace.extend(_rest_bout(2))  # SETTLING at 2, RESTING at 3-5
    trace.append(_item(6, "inside"))  # wakes: rest completion at tick 6
    trace.append(_item(7, "outside"))  # exit at 7
    trace.append(_item(8, "outside", ate=True))  # feeding at 8
    trace.append(_item(9, "outside"))
    trace.append(_item(10, "inside"))  # return at 10
    return trace


class PostRestCycleEvidenceTest(unittest.TestCase):
    def test_valid_ordered_cycle_passes_with_ticks(self) -> None:
        evidence = post_rest_cycle_evidence(_valid_cycle())
        self.assertTrue(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_missing_transition"], "")
        self.assertEqual(evidence["post_rest_completion_tick"], 6)
        self.assertEqual(evidence["post_rest_exit_tick"], 7)
        self.assertEqual(evidence["post_rest_feeding_tick"], 8)
        self.assertEqual(evidence["post_rest_return_tick"], 10)

    def test_exit_and_completion_on_same_tick_counts(self) -> None:
        trace = [_item(0, "inside")]
        trace.extend(_rest_bout(1))
        trace.append(_item(5, "outside"))  # wakes by leaving shelter
        trace.append(_item(6, "outside", ate=True))
        trace.append(_item(7, "inside"))
        evidence = post_rest_cycle_evidence(trace)
        self.assertTrue(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_completion_tick"], 5)
        self.assertEqual(evidence["post_rest_exit_tick"], 5)

    def test_two_exits_before_only_rest_fail(self) -> None:
        trace = [
            _item(0, "inside"),
            _item(1, "outside"),  # exit 1
            _item(2, "outside", ate=True),
            _item(3, "inside"),
            _item(4, "outside"),  # exit 2
            _item(5, "outside", ate=True),
            _item(6, "inside"),
        ]
        trace.extend(_rest_bout(7))
        trace.append(_item(11, "inside"))  # wakes but never exits again
        trace.append(_item(12, "inside"))
        evidence = post_rest_cycle_evidence(trace)
        self.assertFalse(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_missing_transition"], "exit")
        self.assertEqual(evidence["post_rest_completion_tick"], 11)
        self.assertIsNone(evidence["post_rest_exit_tick"])
        self.assertIsNone(evidence["post_rest_feeding_tick"])
        self.assertIsNone(evidence["post_rest_return_tick"])

    def test_sleeping_until_the_end_is_missing_rest_completion(self) -> None:
        trace = [_item(0, "inside"), _item(1, "outside"), _item(2, "outside", ate=True), _item(3, "inside")]
        trace.extend(_rest_bout(4, length=20))
        evidence = post_rest_cycle_evidence(trace)
        self.assertFalse(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_missing_transition"], "rest_completion")
        self.assertIsNone(evidence["post_rest_completion_tick"])

    def test_settling_only_is_not_a_completed_rest(self) -> None:
        trace = [_item(0, "inside"), _item(1, "inside", "SETTLING"), _item(2, "inside"), _item(3, "outside")]
        trace.append(_item(4, "outside", ate=True))
        trace.append(_item(5, "inside"))
        evidence = post_rest_cycle_evidence(trace)
        self.assertFalse(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_missing_transition"], "rest_completion")

    def test_rest_outside_shelter_does_not_count(self) -> None:
        trace = [_item(0, "outside")]
        trace.extend(_rest_bout(1, role="outside"))
        trace.extend([_item(5, "outside"), _item(6, "outside", ate=True), _item(7, "inside")])
        evidence = post_rest_cycle_evidence(trace)
        self.assertEqual(evidence["post_rest_missing_transition"], "rest_completion")

    def test_boundary_oscillation_without_feeding_is_incomplete(self) -> None:
        trace = [_item(0, "inside")]
        trace.extend(_rest_bout(1))
        trace.append(_item(5, "inside"))
        for tick in range(6, 14, 2):
            trace.append(_item(tick, "outside"))
            trace.append(_item(tick + 1, "inside"))
        evidence = post_rest_cycle_evidence(trace)
        self.assertFalse(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_missing_transition"], "feeding")
        self.assertEqual(evidence["post_rest_completion_tick"], 5)
        self.assertEqual(evidence["post_rest_exit_tick"], 12)  # last exit reached without feeding

    def test_oscillation_then_feeding_reports_the_feeding_excursion(self) -> None:
        trace = [_item(0, "inside")]
        trace.extend(_rest_bout(1))
        trace.append(_item(5, "inside"))
        trace.extend([_item(6, "outside"), _item(7, "inside")])  # empty excursion
        trace.extend([_item(8, "outside"), _item(9, "outside", ate=True), _item(10, "inside")])
        evidence = post_rest_cycle_evidence(trace)
        self.assertTrue(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_exit_tick"], 8)
        self.assertEqual(evidence["post_rest_feeding_tick"], 9)
        self.assertEqual(evidence["post_rest_return_tick"], 10)

    def test_exit_and_feeding_on_same_tick_counts(self) -> None:
        trace = [_item(0, "inside")]
        trace.extend(_rest_bout(1))
        trace.append(_item(5, "inside"))  # rest completion at 5
        trace.append(_item(6, "outside", ate=True))  # exits and eats on the same tick
        trace.append(_item(7, "inside"))
        evidence = post_rest_cycle_evidence(trace)
        self.assertTrue(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_completion_tick"], 5)
        self.assertEqual(evidence["post_rest_exit_tick"], 6)
        self.assertEqual(evidence["post_rest_feeding_tick"], 6)
        self.assertEqual(evidence["post_rest_return_tick"], 7)

    def test_feeding_without_return_is_incomplete(self) -> None:
        trace = [_item(0, "inside")]
        trace.extend(_rest_bout(1))
        trace.extend([_item(5, "inside"), _item(6, "outside"), _item(7, "outside", ate=True), _item(8, "outside")])
        evidence = post_rest_cycle_evidence(trace)
        self.assertFalse(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_missing_transition"], "return")
        self.assertEqual(evidence["post_rest_exit_tick"], 6)
        self.assertEqual(evidence["post_rest_feeding_tick"], 7)
        self.assertIsNone(evidence["post_rest_return_tick"])

    def test_feeding_inside_shelter_does_not_count(self) -> None:
        trace = [_item(0, "inside")]
        trace.extend(_rest_bout(1))
        trace.extend([_item(5, "inside", ate=True), _item(6, "outside"), _item(7, "inside", ate=True)])
        evidence = post_rest_cycle_evidence(trace)
        self.assertEqual(evidence["post_rest_missing_transition"], "feeding")

    def test_empty_or_malformed_trace_is_unverified(self) -> None:
        self.assertEqual(post_rest_cycle_evidence([])["post_rest_missing_transition"], "rest_completion")
        evidence = post_rest_cycle_evidence([{"state": {"shelter_role": "inside"}}, "garbage", {}])  # type: ignore[list-item]
        self.assertFalse(evidence["post_rest_cycle_verified"])

    def test_missing_tick_falls_back_to_index(self) -> None:
        trace = [dict(item) for item in _valid_cycle()]
        for item in trace:
            item.pop("tick")
        evidence = post_rest_cycle_evidence(trace)
        self.assertTrue(evidence["post_rest_cycle_verified"])
        self.assertEqual(evidence["post_rest_completion_tick"], 6)
        self.assertEqual(evidence["post_rest_return_tick"], 10)

    def test_transition_order_constant(self) -> None:
        self.assertEqual(POST_REST_TRANSITIONS, ("rest_completion", "exit", "feeding", "return"))


class BuildEvaluationPostRestFieldsTest(unittest.TestCase):
    def _stats(self) -> SimpleNamespace:
        return SimpleNamespace(
            steps=300,
            final_health=1.0,
            final_hunger=0.4,
            final_fatigue=0.3,
            final_sleep_debt=0.2,
            food_eaten=2,
            sleep_events=1,
            predator_contacts=0,
            predator_escapes=0,
            shelter_entries=2,
            night_ticks=120,
            night_shelter_occupancy_rate=0.8,
            night_stillness_rate=0.5,
            night_role_distribution={"deep": 0.2},
        )

    def test_evaluation_adds_post_rest_fields_without_removing_old_ones(self) -> None:
        evaluation = build_continuous_survival_evaluation(
            stats=self._stats(),
            trace=_valid_cycle(),
            day_length=18,
            night_length=12,
            scenario_name="continuous_survival_canonical",
            reward_profile="ecological",
        )
        for legacy_field in ("rest_cycle_detected", "shelter_exits", "shelter_returns", "continuous_survival_passed"):
            self.assertIn(legacy_field, evaluation)
        self.assertTrue(evaluation["post_rest_cycle_verified"])
        self.assertEqual(evaluation["post_rest_missing_transition"], "")
        self.assertEqual(evaluation["post_rest_completion_tick"], 6)
        self.assertEqual(evaluation["post_rest_return_tick"], 10)

    def test_broad_scoring_can_pass_while_post_rest_cycle_is_unverified(self) -> None:
        # Two exits, a return and a rest, but the rest is last: counters pass,
        # the ordered criterion does not.
        trace = [
            _item(0, "inside"),
            _item(1, "outside"),
            _item(2, "outside", ate=True),
            _item(3, "inside"),
            _item(4, "outside"),
            _item(5, "outside", ate=True),
            _item(6, "inside"),
        ]
        trace.extend(_rest_bout(7, length=5))
        evaluation = build_continuous_survival_evaluation(
            stats=self._stats(),
            trace=trace,
            day_length=18,
            night_length=12,
            scenario_name="continuous_survival_canonical",
            reward_profile="ecological",
        )
        self.assertTrue(evaluation["continuous_survival_passed"])
        self.assertTrue(evaluation["rest_cycle_detected"])
        self.assertEqual(evaluation["shelter_exits"], 2)
        self.assertFalse(evaluation["post_rest_cycle_verified"])
        self.assertEqual(evaluation["post_rest_missing_transition"], "rest_completion")


if __name__ == "__main__":
    unittest.main()
