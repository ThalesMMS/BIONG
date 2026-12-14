import unittest

import numpy as np

from spider_cortex_sim.experiments.generalization import a0, frozen_trace
from spider_cortex_sim.experiments.sleep_replay import Replay, excursion


class ReplayTests(unittest.TestCase):
    def test_causal_paired_schedule_and_episode_boundaries(self):
        for arm, phase in [("awake", "AWAKE"), ("sleep", "DEEP_SLEEP")]:
            replay = Replay(21, arm)
            for tick in range(20):
                self.assertIsNone(replay.observe(tick, phase, tick))
            self.assertIsNone(replay.observe(20, "SETTLING", 20))
            prior = replay.observe(21, phase, 21)
            self.assertIn(prior, range(4, 20))
            self.assertIsNone(replay.observe(22, phase, 22))
            if arm == "awake":
                chosen = prior
            else:
                self.assertEqual(chosen, prior)
            self.assertEqual(len(replay.memory), 16)
            self.assertFalse(Replay(21, arm).memory)

    def test_no_replay_without_opportunity(self):
        replay = Replay(21, "sleep")
        for tick in range(50):
            self.assertIsNone(replay.observe(tick, "RESTING", tick))

    def test_frozen_evaluation(self):
        brain = a0()
        weights = brain.true_monolithic_policy.state_dict()
        trace = frozen_trace(brain, 601, "reference", 10)
        self.assertIsNone(excursion(trace))
        for name, value in brain.true_monolithic_policy.state_dict().items():
            np.testing.assert_array_equal(value, weights[name])
