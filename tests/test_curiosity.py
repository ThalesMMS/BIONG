import unittest

import numpy as np

from spider_cortex_sim.experiments.curiosity import CAP, Predictor, senses
from spider_cortex_sim.experiments.generalization import inputs, make_world


class CuriosityTest(unittest.TestCase):
    def test_bounded_novelty_and_repetition(self):
        p = Predictor()
        a, b = np.zeros(4), np.ones(4)
        self.assertEqual(p.observe(a, "MOVE_UP", b), CAP)
        self.assertEqual(p.observe(b, "MOVE_DOWN", a), 0)
        self.assertEqual(p.observe(a, "MOVE_UP", b), 0)
        self.assertEqual(p.observe(b, "ORIENT_UP", -b), 0)
        self.assertEqual(p.observe(b, "STAY", a), 0)

    def test_only_local_cues_survive_noise(self):
        o = inputs(make_world(7, "reference").observe(), 0)
        expected = senses(o)
        o["meta"] = {"food_positions": [(0, 0)]}
        o["sensory"][8:] = np.nan
        np.testing.assert_array_equal(senses(o), expected)
        o["sensory"][:] = np.inf
        self.assertTrue(np.isfinite(senses(o)).all())

    def test_predictor_alone_leaves_learner_identical(self):
        from spider_cortex_sim.experiments.curiosity import train
        plain, original = train("baseline", 20)
        shadow, diagnostic = train("predictor", 20)
        self.assertEqual(diagnostic["ecological"], original["ecological"])
        self.assertEqual(diagnostic["intrinsic"], 0)
        for k, v in plain.true_monolithic_policy.state_dict().items():
            np.testing.assert_array_equal(v, shadow.true_monolithic_policy.state_dict()[k])
