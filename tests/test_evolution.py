import unittest

import numpy as np

from spider_cortex_sim.experiments.evolution import BOUND, MUTATION, POPULATION, fitness, mutate, search, trial
from spider_cortex_sim.experiments.generalization import HELD_OUT, a0


class EvolutionTests(unittest.TestCase):
    def test_mutation_does_not_change_parents_or_exceed_bounds(self):
        rng = np.random.default_rng(3)
        parent = np.linspace(-BOUND, BOUND, 9)
        before = parent.copy()
        for _ in range(30):
            child = mutate(parent, rng)
            self.assertTrue(np.all(abs(child) <= BOUND))
            self.assertTrue(np.all(abs(child-parent) <= MUTATION))
        np.testing.assert_array_equal(parent, before)

    def test_reproducible_generations_and_isolated_selection(self):
        def replay():
            return search("evolution", 81, generations=2, budget=5)[1]
        record = replay()
        self.assertEqual(record, replay())
        self.assertNotIn(record["world_seed"], HELD_OUT)
        self.assertEqual(record["selection_steps"], 2*POPULATION*5)
        first, second = record["generations"]
        best = max(first["members"], key=lambda m: m["score"])
        self.assertEqual(second["members"][0]["genome"], best["genome"])
        self.assertEqual(second["members"][0]["parent"], best["id"])
        with self.assertRaises(ValueError):
            trial(a0(), HELD_OUT[0], False, 1)

    def test_inactivity_has_no_positive_score(self):
        stats = dict(cycle=False, safe_fed_returns=0, meals=0, longest=90, steps=90,
                     contacts=0, deaths=0, inactive=1.)
        self.assertEqual(fitness(stats), 0)
        self.assertGreater(fitness(dict(stats, meals=1, safe_fed_returns=1)), 0)
