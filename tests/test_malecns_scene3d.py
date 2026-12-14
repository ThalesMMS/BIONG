from __future__ import annotations

import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from spider_cortex_sim.malecns.scene3d import (
    collect_scene_payload,
    main as scene3d_main,
    snapshot_static_map,
    write_scene3d,
)
from spider_cortex_sim.malecns.scene3d_html import render_scene3d_html
from spider_cortex_sim.malecns.cli import build_connectome_simulation
from spider_cortex_sim.world import SpiderWorld


class MaleCNSScene3DTest(unittest.TestCase):
    def test_embedded_source_cannot_close_script(self) -> None:
        payload = {"source": '</script><script>alert("source")</script>', "frames": []}
        html = render_scene3d_html(payload)
        match = re.search(r"<script>const DATA = (.*?);</script>", html)
        self.assertIsNotNone(match)
        self.assertEqual(json.loads(match.group(1)), payload)
        self.assertNotIn(payload["source"], html)
        self.assertNotIn("__FLOOR_TEXTURE__", html)

    def test_static_map_covers_central_burrow(self) -> None:
        world = SpiderWorld(width=12, height=12, seed=7, map_template="central_burrow")
        payload = snapshot_static_map(world)
        kinds = {cell["kind"] for cell in payload["cells"]}
        self.assertEqual(payload["width"], 12)
        self.assertEqual(payload["map_template"], "central_burrow")
        self.assertTrue({"open", "shelter_entrance", "shelter_interior", "shelter_deep"} <= kinds)

    def test_write_scene_creates_interactive_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "scene3d.html"
            path = write_scene3d(ticks=6, seed=7, output=output)
            self.assertEqual(path, output)
            html = path.read_text(encoding="utf-8")
            self.assertGreater(path.stat().st_size, 2000)
            self.assertIn("three.min.js", html)
            self.assertIn("OrbitControls", html)
            self.assertIn("malecns_connectome_policy", html)
            self.assertIn("shelter", html)
            sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(sidecar["frames"]), 6)
            self.assertEqual(sidecar["policy"], "malecns_connectome_policy")
            self.assertFalse(sidecar["ecological_pass_claimed"])
            first = sidecar["frames"][0]
            self.assertIn("spider", first)
            self.assertIn("food", first)
            self.assertIn("predators", first)
            self.assertIn("health", first)

    def test_cli_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "cli-scene.html"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = scene3d_main(["--ticks", "4", "--seed", "7", "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertTrue(output.is_file())
            self.assertIn("wrote", buffer.getvalue())

    def test_payload_uses_episode_trace(self) -> None:
        sim = build_connectome_simulation(ticks=5, seed=7)
        _stats, trace = sim.run_episode(0, training=False, sample=False, capture_trace=True)
        payload = collect_scene_payload(sim, trace)
        self.assertEqual(len(payload["frames"]), len(trace))
        self.assertEqual(payload["map"]["width"], 12)
        self.assertIn("food_positions", trace[0]["state"])
        self.assertEqual(
            payload["frames"][0]["spider"]["x"],
            trace[0]["state"]["x"],
        )

    def test_replay_settings_reflect_the_recorded_world_and_loaded_policy(self) -> None:
        sim = build_connectome_simulation(ticks=2, seed=23)
        sim.world.day_length = 9
        sim.world.night_length = 7
        sim.world.cycle_length = 16
        sim.world.food_count = 6
        policy = sim.brain._experimental_connectome_policy
        policy.learning_rate = 0.012
        policy.exploration = 1.2
        _, trace = sim.run_episode(0, training=False, sample=False, capture_trace=True)
        payload = json.loads(json.dumps(collect_scene_payload(sim, trace)))
        self.assertEqual(payload["settings"], {
            "training": False, "sample": False, "learning_rate": 0.012, "exploration": 1.2,
            "max_steps": 2, "food_count": 6, "day_length": 9, "night_length": 7, "seed": 23,
        })

    def test_replay_preserves_diagnostics_rewards_and_sensor_timing(self) -> None:
        sim = build_connectome_simulation(ticks=5, seed=7)
        _stats, trace = sim.run_episode(
            0, training=False, sample=False, capture_trace=True, debug_trace=True,
        )
        payload = json.loads(json.dumps(collect_scene_payload(sim, trace)))
        total = 0.0
        for frame, item in zip(payload["frames"], trace):
            total += item["reward"]
            selection = next(message["payload"] for message in item["messages"]
                             if message["topic"] == "action.selection")
            self.assertEqual(frame["state"], json.loads(json.dumps(item["state"])))
            self.assertEqual(frame["reward"], item["reward"])
            self.assertEqual(frame["episode_reward"], total)
            self.assertEqual(frame["reward_components"], item["reward_components"])
            self.assertEqual(frame["decision"]["policy"], selection["policy"])
            self.assertEqual(frame["diagnostics"], json.loads(json.dumps(selection["malecns"])))
            self.assertEqual(frame["observation"]["meta"], item["next_observation"]["meta"])
            self.assertEqual(frame["observation"]["tick"], item["state"]["tick"])
            self.assertEqual(frame["decision_tick"], item["tick"])
            self.assertEqual(frame["world_tick"], item["state"]["tick"])
            self.assertEqual(frame["events"], json.loads(json.dumps(item["event_log"])))
        graph = sim.brain._experimental_connectome_policy.graph
        self.assertEqual(payload["connectome"]["source"], graph.source)
        self.assertEqual(payload["connectome"]["n_neurons"], graph.n_neurons)
        self.assertEqual(payload["connectome"]["n_edges"], int((graph.weights != 0).sum()))

    def test_replay_uses_available_pre_action_metadata_without_inventing_next_state(self) -> None:
        sim = build_connectome_simulation(ticks=2, seed=7)
        _stats, trace = sim.run_episode(0, training=False, sample=False, capture_trace=True)
        payload = collect_scene_payload(sim, trace)
        for frame, item in zip(payload["frames"], trace):
            observation = next(message["payload"] for message in item["messages"]
                               if message["topic"] == "observation")
            self.assertEqual(frame["observation"]["meta"], observation["meta"])
            self.assertEqual(frame["observation"]["tick"], item["tick"])

    def test_render_html_embeds_payload(self) -> None:
        html = render_scene3d_html(
            {
                "policy": "malecns_connectome_policy",
                "map": {"width": 2, "height": 2, "cells": []},
                "frames": [{"tick": 0, "action": "STAY", "spider": {"x": 0, "y": 0}}],
            }
        )
        self.assertIn("Ecologia 3D", html)
        self.assertIn("OrbitControls", html)
