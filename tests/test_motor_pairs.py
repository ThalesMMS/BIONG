import copy
import unittest

import numpy as np

from spider_cortex_sim.ablations import resolve_ablation_configs
from spider_cortex_sim.motor_pairs import MotorPairProbe, _rollout, preference_gradient, transitions
from spider_cortex_sim.simulation import SpiderSimulation
from spider_cortex_sim.world import ACTIONS


def make_sim():
    return SpiderSimulation(
        seed=7, max_steps=30, reward_profile="ecological",
        brain_config=resolve_ablation_configs(["true_monolithic_policy"])[0],
    )


class MotorPairTests(unittest.TestCase):
    def test_transition_requires_real_sleep_and_an_outside_meal(self):
        awake = {"sleep_phase": "AWAKE", "shelter_role": "outside"}
        asleep = {"sleep_phase": "RESTING", "shelter_role": "inside"}
        self.assertEqual(transitions(asleep, awake, True), ["awakening", "post_meal"])
        self.assertEqual(transitions(asleep, asleep, True), [])
        for previous in (dict(asleep, sleep_phase="SETTLING"), dict(asleep, shelter_role="outside")):
            self.assertEqual(transitions(previous, awake, False), [])

    def test_logistic_gradient_drops_ties_and_increases_preferred_margin(self):
        logits = np.zeros(len(ACTIONS))
        gradient, count = preference_gradient(logits, {0: (1,), 1: (1,)})
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(gradient, 0)
        gradient, count = preference_gradient(logits, {0: (1,), 1: (1,), 2: (2,)})
        self.assertEqual(count, 2)
        np.testing.assert_allclose(gradient[:3], [0.25, 0.25, -0.5])

    def test_branch_replay_is_independent_of_order_and_live_rng(self):
        sim = make_sim()
        sim.world.reset(seed=8)
        state = sim.world.state_dict()
        rng = copy.deepcopy(sim.brain.rng.bit_generator.state)
        stay = ACTIONS.index("STAY")
        first = _rollout(sim, stay, 0, 6, False)
        _rollout(sim, 0, 0, 6, False)
        self.assertEqual(first, _rollout(sim, stay, 0, 6, False))
        self.assertEqual(first[1], 6)
        self.assertEqual(sim.world.state_dict(), state)
        self.assertEqual(sim.brain.rng.bit_generator.state, rng)
        self.assertEqual(sim.bus.history(), [])
        control = make_sim()
        control.world.reset(seed=8)
        for action in (0, 1, stay, 2):
            self.assertEqual(sim.world.step(action)[1:], control.world.step(action)[1:])

    def test_first_awakening_updates_existing_policy_only_in_paired_arm(self):
        plain, baseline, paired = make_sim(), make_sim(), make_sim()
        baseline.motor_pair_probe = MotorPairProbe(train_pairs=False)
        probe = paired.motor_pair_probe = MotorPairProbe(train_pairs=True)
        for sim in (plain, baseline, paired):
            sim.run_episode(0, training=True, sample=True, scenario_name="night_rest")
        self.assertEqual(baseline.motor_pair_probe.rollout_steps, 0)
        self.assertEqual(probe.available["awakening"], 1)
        self.assertEqual(probe.updates, 1)
        self.assertGreater(probe.pairs, 0)
        self.assertEqual(probe.actions[0], baseline.motor_pair_probe.actions[0])
        for key, value in plain.brain.true_monolithic_policy.state_dict().items():
            np.testing.assert_array_equal(value, baseline.brain.true_monolithic_policy.state_dict()[key])
        self.assertFalse(np.array_equal(plain.brain.true_monolithic_policy.W2_policy,
                                        paired.brain.true_monolithic_policy.W2_policy))

    def test_no_probe_updates_or_weight_changes_in_evaluation(self):
        sim = make_sim()
        probe = sim.motor_pair_probe = MotorPairProbe(train_pairs=True)
        before = sim.brain.true_monolithic_policy.state_dict()
        _, trace = sim.run_episode(0, training=False, sample=False, capture_trace=True,
                                   scenario_name="continuous_survival_canonical")
        self.assertTrue(trace)
        self.assertEqual(probe.episodes, 0)
        self.assertEqual(probe.rollout_steps, 0)
        for key, value in sim.brain.true_monolithic_policy.state_dict().items():
            np.testing.assert_array_equal(value, before[key])
