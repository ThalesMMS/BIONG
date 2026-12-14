from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spider_cortex_sim.malecns.live import LiveSceneSession
from spider_cortex_sim.malecns.scene3d_html import render_scene3d_html


class ComparisonTests(unittest.TestCase):
    def test_replay_and_branch_do_not_mutate_original_or_session(self):
        session = LiveSceneSession(max_steps=12)
        before = session.snapshot()
        run = session.comparison.run
        original = run({})
        self.assertEqual(original["left"], original["right"])
        self.assertIsNone(original["divergence"])
        changed = run({"tick": 2, "action": "MOVE_RIGHT"})
        self.assertEqual(changed["divergence"], 2)
        self.assertEqual(changed["left"], original["left"])
        self.assertEqual(changed["right"][:2], original["right"][:2])
        self.assertEqual(changed["right"][2]["preference"], original["left"][2]["preference"])
        self.assertEqual(changed["right"][2]["action"], "MOVE_RIGHT")
        self.assertFalse(changed["right"][3]["active"])
        self.assertEqual(original, run({}))
        self.assertEqual(before, session.snapshot())
        self.assertNotIn('href="/compare"', render_scene3d_html({"frames": []}))

    def test_neurons_reactivate_after_exact_interval(self):
        run = LiveSceneSession(max_steps=12).comparison.run
        original = run({})
        activities = original["left"][2]["activity"]
        index = max(range(len(activities)), key=lambda i: abs(activities[i]))
        body = original["metadata"]["body_ids"][index]
        result = run({"tick": 2, "duration": 2, "bodies": [body]})
        self.assertEqual(result["left"], original["left"])
        self.assertEqual([f["tick"] for f in result["right"] if f["active"]], [2, 3])
        self.assertEqual([f["activity"][index] for f in result["right"][2:4]], [0, 0])
        self.assertTrue(any(f["activity"][index] for f in result["right"][4:]))
        self.assertEqual(original, run({}))

    def test_read_only_checkpoints_and_invalid_interventions(self):
        with TemporaryDirectory() as tmp:
            session = LiveSceneSession(max_steps=10)
            first = session.policy.save(Path(tmp) / "a")
            session.control({"action": "step", "count": 4})
            second = session.policy.save(Path(tmp) / "b")
            snapshot = [f.read_bytes() for f in (first, second)]
            compare = LiveSceneSession(max_steps=10, checkpoint=first, compare_checkpoint=second).comparison
            a, b = compare.run({})["metadata"]["policies"]
            self.assertNotEqual(a["readout_sha256"], b["readout_sha256"])
            for invalid in (dict(tick=-1), dict(tick=9, duration=2), dict(bodies=[-1]), dict(action="EAT")):
                with self.assertRaises(ValueError):
                    compare.run(invalid)
            self.assertEqual(snapshot, [f.read_bytes() for f in (first, second)])
