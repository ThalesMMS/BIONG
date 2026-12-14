from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from spider_cortex_sim.malecns.live import LiveSceneSession, create_live_server
from spider_cortex_sim.malecns.cli import build_connectome_simulation
from spider_cortex_sim.malecns.observations import decode_channels


class MaleCNSLiveSessionTest(unittest.TestCase):
    def test_pause_step_play_and_freeze_use_real_world_and_brain(self) -> None:
        session = LiveSceneSession(max_steps=20)
        self.assertEqual(session.control({"action": "tick"})["runtime"]["step"], 0)
        payload = session.control({"action": "step"})
        self.assertEqual(session.sim.world.tick, 1)
        self.assertEqual(payload["runtime"]["step"], 1)
        self.assertEqual(payload["learning"]["updates"], 1)
        self.assertGreater(payload["learning"]["readout_delta_norm"], 0)
        session.control({"action": "play"})
        self.assertEqual(session.control({"action": "tick"})["runtime"]["step"], 2)
        session.control({"action": "pause"})
        self.assertEqual(session.control({"action": "tick"})["runtime"]["step"], 2)
        session.control({"action": "settings", "settings": {"training": False}})
        weights = session.policy.readout_weights.copy()
        payload = session.control({"action": "step", "count": 3})
        np.testing.assert_array_equal(weights, session.policy.readout_weights)
        self.assertEqual(payload["learning"]["updates"], 2)
        self.assertFalse(payload["learning"]["training"])
        self.assertEqual(payload["runtime"]["step"], 5)

    def test_reset_preserves_learning_and_clears_temporal_activity(self) -> None:
        session = LiveSceneSession(max_steps=10)
        session.control({"action": "step", "count": 3})
        weights = session.policy.readout_weights.copy()
        payload = session.control({"action": "reset"})
        np.testing.assert_array_equal(weights, session.policy.readout_weights)
        np.testing.assert_array_equal(0, session.policy.graph.activity)
        self.assertEqual(payload["learning"]["updates"], 3)
        self.assertEqual(payload["runtime"]["step"], 0)
        self.assertEqual(payload["runtime"]["total_steps"], 3)
        self.assertEqual(session.policy.frame_history, [])

    def test_horizon_finishes_episode_and_continuation_keeps_weights(self) -> None:
        session = LiveSceneSession(max_steps=3)
        payload = session.control({"action": "step", "count": 3})
        self.assertTrue(payload["runtime"]["done"])
        self.assertEqual(payload["runtime"]["terminal_reason"], "horizon")
        self.assertTrue(payload["runtime"]["truncated"])
        self.assertFalse(payload["runtime"]["terminated"])
        self.assertEqual(payload["learning"]["last_update"]["next_value"], 0)
        self.assertGreater(payload["learning"]["last_update"]["alive_bonus"], 0)
        self.assertTrue(payload["episode_history"][-1]["survived"])
        payload = session.control({"action": "step"})
        self.assertEqual(payload["runtime"]["episode"], 1)
        self.assertEqual(payload["runtime"]["step"], 1)
        self.assertEqual(payload["learning"]["updates"], 4)

    def test_death_is_distinct_from_horizon_and_has_no_survival_bonus(self) -> None:
        session = LiveSceneSession(max_steps=3)
        session.sim.world.state.health = 0.0
        session.sim.world.food_positions = []
        session.observation = session.sim.world.observe()
        payload = session.control({"action": "step"})
        self.assertTrue(payload["runtime"]["terminated"])
        self.assertFalse(payload["runtime"]["truncated"])
        self.assertFalse(payload["episode_history"][-1]["survived"])
        self.assertEqual(payload["learning"]["last_update"]["alive_bonus"], 0)
        self.assertEqual(payload["learning"]["training_reward"], payload["frame"]["reward"])
        self.assertLess(payload["frame"]["reward_components"]["death_penalty"], 0)

    def test_live_terminal_rewards_match_offline_even_when_sensed_health_is_wrong(self) -> None:
        for seed, steps, reason in ((7, 3, "horizon"), (301, 600, "death")):
            with self.subTest(reason=reason):
                session = LiveSceneSession(seed=seed, max_steps=steps)
                while not session.done:
                    payload = session.control({"action": "step"})
                observed_health = decode_channels(session._vectors(session.observation, session.current_step))["health"]
                self.assertEqual(payload["runtime"]["terminal_reason"], reason)
                if reason == "death":
                    self.assertEqual(payload["state"]["health"], 0.0)
                    self.assertGreater(observed_health, 0.0)
                offline = build_connectome_simulation(ticks=steps, seed=seed)
                offline.run_episode(0, training=True, sample=False)
                expected = offline.brain._experimental_connectome_policy.last_diagnostics["learning"]
                actual = payload["learning"]["last_update"]
                for key in ("terminated", "alive_bonus", "reward", "training_reward", "next_value", "td_target"):
                    self.assertEqual(actual[key], expected[key], key)

    def test_snapshot_sensor_values_and_rewards_match_actual_transition(self) -> None:
        session = LiveSceneSession(max_steps=8)
        session.sim.world.lizard.x, session.sim.world.lizard.y = session.sim.world.spider_pos()
        session.observation = session.sim.world.observe()
        payload = session.control({"action": "step"})
        self.assertGreater(payload["state"]["predator_smell_strength"], 0)
        self.assertEqual(payload["frame"]["predator_smell"], payload["state"]["predator_smell_strength"])
        self.assertEqual(payload["frame"]["state"], payload["state"])
        self.assertEqual(payload["frames"], [payload["frame"]])
        self.assertEqual(payload["frame"]["decision_tick"], payload["state"]["tick"] - 1)
        self.assertAlmostEqual(sum(payload["frame"]["reward_components"].values()), payload["frame"]["reward"])
        self.assertAlmostEqual(sum(payload["metrics"]["reward_component_totals"].values()), payload["frame"]["episode_reward"])
        self.assertEqual(payload["learning"]["last_reward"], payload["frame"]["reward"])
        self.assertEqual(payload["history"][-1]["sleep_debt"], payload["state"]["sleep_debt"])
        self.assertEqual(payload["connectome"]["n_edges"], int(np.count_nonzero(session.policy.graph.weights)))
        self.assertEqual(session.snapshot(), payload)

    def test_episode_reports_mixed_training_and_evaluation(self) -> None:
        session = LiveSceneSession(max_steps=3)
        session.control({"action": "step"})
        session.control({"action": "settings", "settings": {"training": False}})
        payload = session.control({"action": "step", "count": 2})
        episode = payload["episode_history"][-1]
        self.assertEqual(episode["mode"], "mixed")
        self.assertFalse(episode["training"])
        self.assertEqual(episode["training_steps"], 1)
        self.assertEqual(episode["evaluation_steps"], 2)

    def test_bounded_training_and_dashboard_telemetry(self) -> None:
        session = LiveSceneSession(max_steps=8)
        payload = session.control({"action": "train", "episodes": 2})
        self.assertEqual(len(payload["episode_history"]), 2)
        self.assertEqual(payload["learning"]["updates"], 16)
        self.assertEqual(len(payload["history"]), 16)
        self.assertEqual(payload["frame"]["tick"], session.sim.world.tick)
        self.assertEqual(payload["state"]["health"], session.sim.world.state.health)
        self.assertEqual(payload["decision"]["policy"], session.last_decision.policy.tolist())
        self.assertEqual(payload["frame"]["reward_components"], session.last_info["reward_components"])
        self.assertIn("food_memory", payload["state"])
        self.assertIn("memory_vectors", payload["observation"]["meta"])
        self.assertIn("predator_state_occupancy", payload["metrics"])
        self.assertIn("night_role_distribution", payload["metrics"])
        self.assertIn("adjacency_status", payload["connectome"])
        self.assertEqual(payload["overlays"]["vision"], json.loads(json.dumps(session.sim.world.visibility_overlay())))
        self.assertEqual(len(payload["overlays"]["food_smell"]), session.sim.world.height)
        self.assertEqual(payload["frame"]["predator_smell"], payload["state"]["predator_smell_strength"])
        self.assertFalse(payload["ecological_pass_claimed"])
        json.dumps(payload, allow_nan=False)
        with self.assertRaises(ValueError):
            session.control({"action": "train", "episodes": 21})

    def test_batch_training_respects_sampling_choice_and_matches_explicit_steps(self) -> None:
        for sample in (False, True):
            with self.subTest(sample=sample):
                batch = LiveSceneSession(seed=23, max_steps=5)
                manual = LiveSceneSession(seed=23, max_steps=5)
                batch.control({"action": "settings", "settings": {"sample": sample, "training": False}})
                manual.control({"action": "settings", "settings": {"sample": sample}})
                result = batch.control({"action": "train", "episodes": 1})
                manual.control({"action": "reset"})
                manual.control({"action": "step", "count": 5})
                self.assertTrue(result["settings"]["training"])
                self.assertEqual(result["settings"]["sample"], sample)
                self.assertEqual(result["learning"]["updates"], 5)
                np.testing.assert_array_equal(batch.policy.readout_weights, manual.policy.readout_weights)
                self.assertEqual([frame["action"] for frame in batch.policy.frame_history],
                                 [frame["action"] for frame in manual.policy.frame_history])

    def test_settings_validate_before_mutation_and_reset_world(self) -> None:
        session = LiveSceneSession(max_steps=10)
        original = dict(session.settings)
        for updates in ({"learning_rate": float("nan")}, {"training": "false"}, {"max_steps": 1.5},
                        {"food_count": 30}, {"unknown": 1}, {"day_length": 0}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                session.control({"action": "settings", "settings": updates})
            self.assertEqual(session.settings, original)
        session.control({"action": "step"})
        payload = session.control({"action": "settings", "settings": {
            "food_count": 6, "day_length": 10, "night_length": 5, "learning_rate": 0.02,
        }})
        self.assertEqual(session.sim.world.cycle_length, 15)
        self.assertEqual(len(session.sim.world.food_positions), 6)
        self.assertEqual(session.policy.learning_rate, 0.02)
        self.assertEqual(payload["runtime"]["step"], 0)
        self.assertEqual(payload["learning"]["updates"], 1)

    def test_save_load_restores_weights_and_survives_new_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = LiveSceneSession(max_steps=10, checkpoint_root=root)
            session.control({"action": "step", "count": 2})
            weights = session.policy.readout_weights.copy()
            payload = session.control({"action": "save"})
            saved = Path(payload["runtime"]["checkpoint_path"])
            self.assertTrue((saved / "malecns_readout.npz").is_file())
            session.control({"action": "step", "count": 2})
            self.assertFalse(np.array_equal(weights, session.policy.readout_weights))
            payload = session.control({"action": "load"})
            np.testing.assert_array_equal(weights, session.policy.readout_weights)
            self.assertEqual(payload["learning"]["updates"], 2)
            restored = LiveSceneSession(max_steps=10, checkpoint_root=root)
            restored.control({"action": "load"})
            np.testing.assert_array_equal(weights, restored.policy.readout_weights)

    def test_explicit_checkpoint_loads_standalone_readout_at_startup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trained.npz"
            original = LiveSceneSession(max_steps=10)
            original.control({"action": "step", "count": 2})
            original.policy.learning_rate = 0.025
            original.policy.save(path)
            restored = LiveSceneSession(max_steps=10, checkpoint=path)
            self.assertEqual(restored.snapshot()["learning"]["updates"], 2)
            self.assertEqual(restored.settings["learning_rate"], 0.025)
            self.assertEqual(restored.checkpoint_path, path)
            np.testing.assert_array_equal(original.policy.readout_weights, restored.policy.readout_weights)
            restored.control({"action": "step"})
            restored.control({"action": "load"})
            np.testing.assert_array_equal(original.policy.readout_weights, restored.policy.readout_weights)


class MaleCNSLiveHTTPTest(unittest.TestCase):
    def setUp(self) -> None:
        self.session = LiveSceneSession(max_steps=10)
        self.server = create_live_server(self.session, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, method: str, path: str, body: str | None = None, **headers: str):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        content = response.read().decode()
        connection.close()
        return response.status, content

    def test_local_html_api_and_real_step(self) -> None:
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(self.session.token, html)
        status, body = self.request("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["runtime"]["step"], 0)
        status, body = self.request("POST", "/api/control", '{"action":"step"}', **{
            "X-Session-Token": self.session.token,
            "Origin": f"http://127.0.0.1:{self.server.server_port}",
        })
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["learning"]["updates"], 1)

    def test_rejects_untrusted_origins_hosts_tokens_and_unbounded_commands(self) -> None:
        for headers in ({}, {"X-Session-Token": "wrong"},
                        {"X-Session-Token": self.session.token, "Origin": "https://example.org"},
                        {"X-Session-Token": self.session.token, "Host": "example.org"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("POST", "/api/control", '{"action":"step"}', **headers)[0], 403)
        self.assertEqual(self.session.total_steps, 0)
        for body in ('{"action":"step","count":101}', '{"action":"step","count":-1}',
                     '{"action":"missing"}', '[]', 'not json'):
            with self.subTest(body=body):
                self.assertEqual(self.request("POST", "/api/control", body, **{
                    "X-Session-Token": self.session.token,
                })[0], 400)
        self.assertEqual(self.request("GET", "/../../pyproject.toml")[0], 404)
        self.assertEqual(self.request("GET", "/api/state", **{"Host": "example.org"})[0], 403)
