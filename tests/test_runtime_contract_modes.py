from __future__ import annotations

import unittest

import numpy as np

from spider_cortex_sim.ablations import BrainAblationConfig
from spider_cortex_sim.agent import SpiderBrain
from spider_cortex_sim.bus import MessageBus
from spider_cortex_sim.brain.runtime_control_modes import (
    RUNTIME_HELPER_MODES,
    RUNTIME_REST_CONTRACT_MODES,
)
from spider_cortex_sim.interfaces import ACTION_DELTAS
from spider_cortex_sim.world import ACTIONS
from tests.fixtures.arbitration import _blank_obs, _module_interface, _vector_for

MOVE_ACTIONS = tuple(action for action, delta in ACTION_DELTAS.items() if tuple(delta) != (0, 0))


def _brain(
    name: str = "true_monolithic_runtime_contract",
    *,
    enable_food_direction_bias: bool = True,
) -> SpiderBrain:
    return SpiderBrain(
        seed=5,
        config=BrainAblationConfig(
            name=name,
            architecture="true_monolithic",
            use_learned_arbitration=False,
            warm_start_scale=0.0,
            enable_food_direction_bias=enable_food_direction_bias,
        ),
    )


def _sleep(obs: dict, **updates: float) -> None:
    values = dict(on_shelter=1.0, night=0.0, fatigue=0.0, sleep_debt=0.0, hunger=0.12)
    values.update(updates)
    obs["sleep"] = _vector_for(_module_interface("sleep_center"), **values)


def _threat(obs: dict, **updates: float) -> None:
    values = dict(predator_memory_age=1.0)
    values.update(updates)
    obs["threat"] = _vector_for(_module_interface("threat_center"), **values)


def _resting_obs(**sleep_updates: float) -> dict:
    """Sheltered spider currently in RESTING with the STAY preference active."""
    obs = _blank_obs()
    _sleep(obs, sleep_phase_level=2.0 / 3.0, rest_streak_norm=0.5, shelter_role_level=2.0 / 3.0, **sleep_updates)
    _threat(obs)
    return obs


class RestCompletionContractTest(unittest.TestCase):
    def test_modes_are_declared(self) -> None:
        self.assertEqual(RUNTIME_REST_CONTRACT_MODES, ("baseline", "explicit_completion"))
        self.assertEqual(RUNTIME_HELPER_MODES, ("bias", "threat_safety_mask"))
        brain = _brain()
        self.assertEqual(brain.runtime_rest_contract_mode, "baseline")
        self.assertEqual(brain.runtime_helper_mode, "bias")
        with self.assertRaises(ValueError):
            brain.set_runtime_rest_contract_mode("nope")
        with self.assertRaises(ValueError):
            brain.set_runtime_helper_mode("nope")

    def test_baseline_keeps_stay_after_recovery(self) -> None:
        brain = _brain()
        self.assertEqual(brain._sleep_rest_bias_action(_resting_obs()), "STAY")
        # Recovered, awake, daytime, still sheltered: baseline still holds STAY.
        obs = _blank_obs()
        _sleep(obs, sleep_phase_level=0.0, rest_streak_norm=0.5, shelter_role_level=2.0 / 3.0)
        _threat(obs)
        self.assertEqual(brain._sleep_rest_bias_action(obs), "STAY")
        self.assertEqual(brain._runtime_rest_contract_last if hasattr(brain, "_runtime_rest_contract_last") else {}, {})

    def test_recovered_daylight_after_actual_rest_releases_stay(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        # Actual rest is observed (RESTING inside shelter) but recovery incomplete: hold.
        self.assertEqual(brain._sleep_rest_bias_action(_resting_obs(fatigue=0.2, sleep_debt=0.1)), "STAY")
        self.assertEqual(brain._runtime_rest_contract_last["reason"], "incomplete_recovery")
        # Recovered, awake, daytime: release.
        obs = _blank_obs()
        _sleep(obs, sleep_phase_level=0.0, rest_streak_norm=0.5, shelter_role_level=2.0 / 3.0, fatigue=0.0, sleep_debt=0.0)
        _threat(obs)
        self.assertIsNone(brain._sleep_rest_bias_action(obs))
        self.assertEqual(
            brain._runtime_rest_contract_last,
            {"stay_candidate": True, "released": True, "reason": "recovered_daylight"},
        )

    def test_no_previous_rest_keeps_stay(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        obs = _blank_obs()
        # Sheltered at night with sleep debt, but never reached RESTING.
        _sleep(obs, sleep_phase_level=1.0 / 3.0, night=1.0, sleep_debt=0.0, fatigue=0.0)
        _threat(obs)
        self.assertEqual(brain._sleep_rest_bias_action(obs), "STAY")
        self.assertEqual(brain._runtime_rest_contract_last["reason"], "no_previous_rest")

    def test_settling_does_not_count_as_actual_rest(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        obs = _blank_obs()
        _sleep(obs, sleep_phase_level=1.0 / 3.0, rest_streak_norm=0.5, shelter_role_level=2.0 / 3.0)
        _threat(obs)
        self.assertEqual(brain._sleep_rest_bias_action(obs), "STAY")
        self.assertEqual(brain._runtime_rest_contract_last["reason"], "no_previous_rest")

    def test_nighttime_keeps_stay_after_recovery(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        brain._sleep_rest_bias_action(_resting_obs())  # latch actual rest
        obs = _blank_obs()
        _sleep(obs, sleep_phase_level=0.0, night=1.0)
        _threat(obs)
        self.assertEqual(brain._sleep_rest_bias_action(obs), "STAY")
        self.assertEqual(brain._runtime_rest_contract_last["reason"], "nighttime")

    def test_acute_threat_keeps_stay_after_recovery(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        brain._sleep_rest_bias_action(_resting_obs())
        obs = _blank_obs()
        _sleep(obs, sleep_phase_level=0.0, rest_streak_norm=0.5, shelter_role_level=2.0 / 3.0)
        _threat(obs, predator_trace_strength=0.7, predator_trace_dx=1.0)
        self.assertEqual(brain._sleep_rest_bias_action(obs), "STAY")
        self.assertEqual(brain._runtime_rest_contract_last["reason"], "acute_threat")
        # Smell alone is not acute.
        _threat(obs, predator_smell_strength=0.9, predator_smell_dx=1.0)
        self.assertIsNone(brain._sleep_rest_bias_action(obs))

    def test_hunger_pressure_disables_stay_in_both_modes(self) -> None:
        baseline = _brain()
        self.assertIsNone(baseline._sleep_rest_bias_action(_resting_obs(hunger=0.9)))
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        self.assertIsNone(brain._sleep_rest_bias_action(_resting_obs(hunger=0.9)))
        self.assertEqual(brain._runtime_rest_contract_last["reason"], "hunger_pressure")
        self.assertFalse(brain._runtime_rest_contract_last["stay_candidate"])

    def test_hunger_pressure_reason_requires_shelter(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        obs = _blank_obs()
        _sleep(obs, on_shelter=0.0, hunger=0.9)
        _threat(obs)
        self.assertIsNone(brain._sleep_rest_bias_action(obs))
        self.assertNotEqual(brain._runtime_rest_contract_last["reason"], "hunger_pressure")

    def test_latch_resets_with_hidden_state(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        brain._sleep_rest_bias_action(_resting_obs())
        self.assertTrue(brain._runtime_rest_contract_state["rested"])
        brain.reset_hidden_states()
        self.assertFalse(brain._runtime_rest_contract_state["rested"])


class ThreatSafetyMaskTest(unittest.TestCase):
    def _obs(self, *, blocked: tuple[str, ...] = (), **threat: float) -> dict:
        obs = _blank_obs()
        _sleep(obs, on_shelter=0.0)
        _threat(obs, **threat)
        obs["meta"] = {
            "shelter_role": "outside",
            "shelter_role_level": 0.0,
            "local_affordances": {action: {"blocked": action in blocked} for action in MOVE_ACTIONS},
        }
        return obs

    def test_no_threat_masks_only_blocked_moves(self) -> None:
        brain = _brain()
        masked, info = brain._threat_safety_mask(self._obs(blocked=("MOVE_UP",)))
        self.assertEqual(masked, ["MOVE_UP"])
        self.assertEqual(info["invalid_actions"], ["MOVE_UP"])
        self.assertEqual(info["unsafe_actions"], [])
        self.assertFalse(info["emergency"])

    def test_multiple_safe_actions_under_acute_threat(self) -> None:
        brain = _brain()
        masked, info = brain._threat_safety_mask(
            self._obs(predator_trace_strength=0.8, predator_trace_dx=1.0, predator_trace_dy=0.0)
        )
        self.assertEqual(masked, ["MOVE_RIGHT"])
        self.assertIn("MOVE_LEFT", [a for a in ACTIONS if a not in masked])
        self.assertIn("STAY", [a for a in ACTIONS if a not in masked])
        self.assertGreater(info["acute_predator_signal"], 0.0)

    def test_emergency_outside_leaves_one_safe_action(self) -> None:
        brain = _brain()
        masked, info = brain._threat_safety_mask(
            self._obs(
                blocked=("MOVE_UP", "MOVE_DOWN"),
                recent_contact=1.0,
                predator_trace_strength=0.9,
                predator_trace_dx=1.0,
            )
        )
        allowed = [action for action in ACTIONS if action not in masked]
        self.assertEqual(allowed, ["MOVE_LEFT"])
        self.assertTrue(info["emergency"])

    def test_no_safe_action_is_reported(self) -> None:
        brain = _brain()
        masked, _ = brain._threat_safety_mask(
            self._obs(
                blocked=("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT"),
                recent_pain=1.0,
                predator_trace_strength=0.9,
                predator_trace_dx=1.0,
            )
        )
        self.assertEqual([action for action in ACTIONS if action not in masked], [])

    def test_contact_without_sighting_masks_no_direction(self) -> None:
        brain = _brain()
        # Acute (recent contact) but no trace, memory or confident sighting: the
        # stale sighting vector must not be used, so no move is marked unsafe.
        masked, info = brain._threat_safety_mask(
            self._obs(recent_contact=1.0, predator_dx=1.0, predator_dy=0.0, predator_visible=0.0)
        )
        self.assertEqual(info["unsafe_actions"], [action for action in ACTIONS if action not in MOVE_ACTIONS])
        self.assertNotIn("MOVE_RIGHT", masked)

    def test_smell_only_is_not_acute(self) -> None:
        brain = _brain()
        masked, info = brain._threat_safety_mask(self._obs(predator_smell_strength=0.9, predator_smell_dx=1.0))
        self.assertEqual(masked, [])
        self.assertEqual(info["acute_predator_signal"], 0.0)

    def test_mask_uses_only_observation_inputs(self) -> None:
        brain = _brain()
        observation = self._obs(predator_trace_strength=0.8, predator_trace_dx=-1.0)

        class Guard(dict):
            def __getattr__(self, name):  # pragma: no cover - defensive
                raise AssertionError(f"mask touched non-observation attribute {name}")

        # No world object is attached to the brain; the mask must work from the observation alone.
        self.assertFalse(hasattr(brain, "world"))
        masked, _ = brain._threat_safety_mask(Guard(observation))
        self.assertEqual(masked, ["MOVE_LEFT"])


class HelperProvenanceTest(unittest.TestCase):
    def test_mask_keeps_saturated_safe_action_selectable_after_helper_bonus(self) -> None:
        for bias_enabled in (False, True):
            with self.subTest(bias_enabled=bias_enabled):
                brain = _brain(enable_food_direction_bias=bias_enabled)
                brain.set_runtime_helper_mode("threat_safety_mask")
                brain.true_monolithic_policy.W2_policy[:] = 0.0
                brain.true_monolithic_policy.b2_policy[:] = 0.0
                brain.true_monolithic_policy.b2_policy[ACTIONS.index("MOVE_LEFT")] = -20.0
                obs = self._outside_threat_obs()
                for action in ("MOVE_UP", "MOVE_DOWN"):
                    obs["meta"]["local_affordances"][action] = {"blocked": True}
                # Food points toward a masked action, exercising the second
                # probability calculation when bias helpers are enabled.
                obs["hunger"] = _vector_for(
                    _module_interface("hunger_center"),
                    food_visible=1.0,
                    food_certainty=1.0,
                    food_dx=1.0,
                )
                step, selection = self._act(brain, obs)
                provenance = selection["runtime_helper_provenance"]
                self.assertTrue(provenance["mask_forced_choice"])
                self.assertEqual(ACTIONS[step.action_idx], "MOVE_LEFT")
                self.assertEqual(step.policy[ACTIONS.index("MOVE_LEFT")], 1.0)
                for action in provenance["mask_actions"]:
                    self.assertEqual(step.policy[ACTIONS.index(action)], 0.0)
                if bias_enabled:
                    self.assertEqual(provenance["helper_source"], "food_direction_bias")

    def test_matching_food_and_escape_directions_use_mode_specific_bonus(self) -> None:
        for mode, expected_bonus in (("bias", 6.0), ("threat_safety_mask", 3.0)):
            with self.subTest(mode=mode):
                brain = _brain()
                brain.set_runtime_helper_mode(mode)
                obs = self._outside_threat_obs()
                obs["hunger"] = _vector_for(
                    _module_interface("hunger_center"),
                    food_visible=1.0,
                    food_certainty=1.0,
                    food_dx=-1.0,
                )
                self.assertEqual(brain._food_direction_bias_action(obs), "MOVE_LEFT")
                self.assertEqual(brain._threat_escape_bias_action(obs), "MOVE_LEFT")
                step, selection = self._act(brain, obs)
                action_idx = ACTIONS.index("MOVE_LEFT")
                self.assertAlmostEqual(
                    step.total_logits[action_idx] - step.module_results[0].logits[action_idx],
                    expected_bonus,
                )
                if mode == "threat_safety_mask":
                    provenance = selection["runtime_helper_provenance"]
                    self.assertEqual(provenance["helper_source"], "food_direction_bias")
                    self.assertNotIn(ACTIONS[step.action_idx], provenance["mask_actions"])

    def _act(self, brain: SpiderBrain, obs: dict):
        bus = MessageBus()
        bus.set_tick(0)
        step = brain.act(obs, bus=bus, sample=False)
        selection = bus.topic_messages("action.selection")[0].payload
        return step, selection

    def _outside_threat_obs(self) -> dict:
        obs = _blank_obs()
        _sleep(obs, on_shelter=0.0)
        _threat(obs, predator_trace_strength=0.9, predator_trace_dx=1.0, recent_contact=1.0)
        obs["meta"] = {
            "shelter_role": "outside",
            "shelter_role_level": 0.0,
            "local_affordances": {action: {"blocked": False} for action in MOVE_ACTIONS},
        }
        return obs

    def test_baseline_trace_payload_has_no_provenance(self) -> None:
        brain = _brain()
        _, selection = self._act(brain, self._outside_threat_obs())
        self.assertNotIn("runtime_helper_provenance", selection)

    def test_mask_mode_reports_mask_provenance_and_never_selects_masked_action(self) -> None:
        brain = _brain()
        brain.set_runtime_helper_mode("threat_safety_mask")
        step, selection = self._act(brain, self._outside_threat_obs())
        provenance = selection["runtime_helper_provenance"]
        self.assertEqual(provenance["helper_mode"], "threat_safety_mask")
        self.assertIn("MOVE_RIGHT", provenance["mask_actions"])
        self.assertIn("STAY", provenance["mask_actions"])
        self.assertNotIn(ACTIONS[step.action_idx], provenance["mask_actions"])
        self.assertEqual(provenance["helper_source"], "threat_safety_mask")
        self.assertIsInstance(provenance["argmax_changed"], bool)
        self.assertFalse(provenance["mask_empty_fallback"])
        self.assertEqual(
            step.total_logits[ACTIONS.index("MOVE_RIGHT")],
            -1e9,
        )

    def test_mask_mode_reports_merged_safety_mask_on_step(self) -> None:
        brain = _brain()
        brain.set_runtime_helper_mode("threat_safety_mask")
        step, selection = self._act(brain, self._outside_threat_obs())
        provenance = selection["runtime_helper_provenance"]
        self.assertTrue(step.safety_mask_applied)
        self.assertEqual(list(step.safety_masked_actions), provenance["mask_actions"])
        self.assertTrue(selection["safety_mask_applied"])
        self.assertEqual(selection["safety_masked_actions"], provenance["mask_actions"])

    def test_baseline_step_reports_no_safety_mask(self) -> None:
        brain = _brain()
        step, _ = self._act(brain, self._outside_threat_obs())
        self.assertFalse(step.safety_mask_applied)
        self.assertEqual(step.safety_masked_actions, ())

    def test_mask_mode_applies_without_food_direction_bias(self) -> None:
        brain = _brain(enable_food_direction_bias=False)
        brain.set_runtime_helper_mode("threat_safety_mask")
        step, selection = self._act(brain, self._outside_threat_obs())
        provenance = selection["runtime_helper_provenance"]
        self.assertEqual(provenance["helper_mode"], "threat_safety_mask")
        self.assertIn("MOVE_RIGHT", provenance["mask_actions"])
        self.assertNotIn(ACTIONS[step.action_idx], provenance["mask_actions"])
        self.assertEqual(provenance["helper_source"], "threat_safety_mask")
        self.assertTrue(step.safety_mask_applied)

    def test_bias_mode_without_food_direction_bias_emits_no_provenance(self) -> None:
        brain = _brain(enable_food_direction_bias=False)
        _, selection = self._act(brain, self._outside_threat_obs())
        self.assertNotIn("runtime_helper_provenance", selection)

    def test_rest_contract_mode_without_food_direction_bias_emits_provenance(self) -> None:
        # A non-default rest-contract mode must stay auditable even when the
        # bias helpers are disabled: the block runs, no helper is applied, and
        # the provenance says so instead of being silently absent.
        brain = _brain(enable_food_direction_bias=False)
        brain.set_runtime_rest_contract_mode("explicit_completion")
        step, selection = self._act(brain, self._outside_threat_obs())
        provenance = selection["runtime_helper_provenance"]
        self.assertEqual(provenance["rest_contract_mode"], "explicit_completion")
        self.assertEqual(provenance["helper_mode"], "bias")
        self.assertFalse(provenance["helper_applied"])
        self.assertEqual(provenance["helper_source"], "none")
        self.assertFalse(provenance["argmax_changed"])
        self.assertEqual(provenance["raw_argmax_action"], ACTIONS[step.action_idx])
        self.assertFalse(step.safety_mask_applied)

    def test_rest_contract_holds_stay_without_food_direction_bias(self) -> None:
        brain = _brain(enable_food_direction_bias=False)
        brain.set_runtime_rest_contract_mode("explicit_completion")
        obs = _resting_obs(fatigue=0.3)
        obs["meta"] = {"shelter_role": "inside", "shelter_role_level": 2.0 / 3.0, "local_affordances": {}}
        step, selection = self._act(brain, obs)
        provenance = selection["runtime_helper_provenance"]
        self.assertEqual(ACTIONS[step.action_idx], "STAY")
        self.assertTrue(provenance["helper_applied"])
        self.assertEqual(provenance["helper_source"], "sleep_rest_bias")
        self.assertEqual(provenance["rest_contract_mode"], "explicit_completion")
        self.assertEqual(provenance["rest_contract"]["reason"], "incomplete_recovery")
        self.assertFalse(provenance["rest_contract"]["released"])

    def test_mask_empty_falls_back_to_unmasked_choice(self) -> None:
        brain = _brain()
        brain.set_runtime_helper_mode("threat_safety_mask")
        obs = self._outside_threat_obs()
        for action in ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT"):
            obs["meta"]["local_affordances"][action] = {"blocked": True}
        step, selection = self._act(brain, obs)
        provenance = selection["runtime_helper_provenance"]
        self.assertTrue(provenance["mask_empty_fallback"])
        self.assertEqual(provenance["mask_actions"], [])
        self.assertTrue(np.all(np.isfinite(step.total_logits)))

    def test_rest_contract_mode_reports_rest_provenance(self) -> None:
        brain = _brain()
        brain.set_runtime_rest_contract_mode("explicit_completion")
        obs = _blank_obs()
        _sleep(obs, sleep_phase_level=2.0 / 3.0, rest_streak_norm=0.5, shelter_role_level=2.0 / 3.0, fatigue=0.3)
        _threat(obs)
        obs["meta"] = {"shelter_role": "inside", "shelter_role_level": 2.0 / 3.0, "local_affordances": {}}
        step, selection = self._act(brain, obs)
        provenance = selection["runtime_helper_provenance"]
        self.assertEqual(provenance["rest_contract_mode"], "explicit_completion")
        self.assertEqual(provenance["helper_source"], "sleep_rest_bias")
        self.assertEqual(provenance["rest_contract"]["reason"], "incomplete_recovery")
        self.assertEqual(ACTIONS[step.action_idx], "STAY")


if __name__ == "__main__":
    unittest.main()
