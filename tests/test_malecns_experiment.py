import tempfile
import unittest
from pathlib import Path

from spider_cortex_sim.experiments.malecns import TEST, VALIDATION, policy, run_arm


class ReproductionTests(unittest.TestCase):
    def test_smoke_replays_bundled_graph_and_checks_frozen_weights(self):
        self.assertFalse(set(TEST) & set(VALIDATION))
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for _ in range(2):
                p = policy()
                self.assertEqual(p.graph.n_neurons, 80)
                result = run_arm(p, Path(tmp), True, True)
                self.assertEqual(result["training_updates"], 24)
                result.pop("seconds")
                runs.append(result)
            self.assertEqual(*runs)
