import unittest

from spider_cortex_sim.experiments.generalization import (
    CASES, GEOMETRIES, action_map, make_world, paired, transform,
)
from spider_cortex_sim.scenarios import SCENARIO_NAMES, get_scenario
from spider_cortex_sim.world import ACTIONS, SpiderWorld


class GeneralizationTest(unittest.TestCase):
    def test_inverse_positions_actions_and_headings(self):
        for case in GEOMETRIES:
            inverse = "ccw" if case == "rotate" else case
            for pos in [(0, 0), (4, 11), (5, 7)]:
                self.assertEqual(transform(inverse, transform(case, pos)), pos)
            for action in ACTIONS:
                self.assertEqual(action_map(inverse)[action_map(case)[action]], action)
            w = make_world(7, case)
            self.assertEqual((w.state.heading_dx, w.state.heading_dy), transform(case, (1, 0), 0))

    def test_valid_connected_and_deterministic(self):
        for case in CASES:
            w = make_world(7, case)
            self.assertEqual(w.state_dict(), make_world(7, case).state_dict())
            self.assertNotIn("diagnostic_" + case, SCENARIO_NAMES)
            cells = [w.spider_pos(), w.lizard_pos(), *w._scenario_food_spawn_cells]
            self.assertEqual(len(set(cells)), len(cells))
            self.assertTrue(set(cells) <= w.map_template.traversable_cells)
            reached = {w.spider_pos()}
            for _ in range(len(w.shelter_cells)):
                reached |= {cell for cell in w.shelter_cells if any(
                    abs(cell[0]-x) + abs(cell[1]-y) == 1 for x, y in reached)}
            self.assertEqual(reached, w.shelter_cells)

    def test_reference_unchanged_and_fixed_direction_detected(self):
        w = SpiderWorld(seed=7, day_length=18, night_length=12, reward_profile="ecological")
        w.reset(seed=1004)
        get_scenario("continuous_survival_canonical").setup(w)
        self.assertEqual(make_world(7, "reference").state_dict(), w.state_dict())
        rows = paired(None, 7)
        self.assertEqual(rows["mirror_x"]["aligned_agreement"], 0)
        self.assertEqual(rows["mirror_y"]["aligned_agreement"], 1)
        self.assertTrue(all(r["continuous_scenario"].startswith("diagnostic_") for r in rows.values()))
