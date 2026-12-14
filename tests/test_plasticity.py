import tempfile
import unittest
from pathlib import Path

import numpy as np

from spider_cortex_sim.experiments.malecns import episode, policy
from spider_cortex_sim.experiments.plasticity import PlasticPolicy, SUBSET, matched_episode, policies, rewire


class PlasticityTests(unittest.TestCase):
    def test_degree_and_weight_matched_synthetic_graph(self):
        graph = policy().graph
        control = rewire(graph)
        self.assertFalse(np.array_equal(control.weights, graph.weights))
        np.testing.assert_array_equal(control.weights, rewire(graph).weights)
        for axis in (0, 1):
            np.testing.assert_array_equal((control.weights != 0).sum(axis), (graph.weights != 0).sum(axis))
        np.testing.assert_array_equal(np.sort(control.weights), np.sort(graph.weights))
        np.testing.assert_array_equal(control.body_ids, graph.body_ids)

    def test_isolated_learning_and_roundtrip(self):
        graph = policy().graph
        old = graph.weights.copy()
        learner = PlasticPolicy(graph, True)
        episode(learner, 7, training=True, horizon=20)
        changed = learner.graph.weights != old
        self.assertTrue(changed.any())
        self.assertEqual(len(learner.original), SUBSET)
        changed[learner.edges] = False
        self.assertFalse(changed.any())
        self.assertTrue(np.isfinite(learner.graph.weights).all())
        self.assertTrue((abs(learner.graph.weights-old) <= old*0.25 + 1e-12).all())
        np.testing.assert_array_equal(graph.weights, old)
        with tempfile.TemporaryDirectory() as tmp:
            path = learner.save(Path(tmp))
            restored = PlasticPolicy(graph, True)
            restored.load(path)
            np.testing.assert_array_equal(restored.graph.weights, learner.graph.weights)
            np.testing.assert_array_equal(restored.readout_weights, learner.readout_weights)
            with self.assertRaises(ValueError):
                PlasticPolicy(graph, False).load(path)
            episode(restored, 502, horizon=8)
            np.testing.assert_array_equal(restored.graph.weights, learner.graph.weights)
            np.testing.assert_array_equal(restored.readout_weights, learner.readout_weights)
            policy().load(policy().save(Path(tmp) / "ordinary"))

    def test_equal_update_counts(self):
        arms = policies()
        n = matched_episode(arms, 0, True, 60)
        self.assertEqual({p.learning_updates for p in arms.values()}, {n})
