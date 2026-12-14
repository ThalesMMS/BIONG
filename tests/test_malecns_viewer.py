from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from spider_cortex_sim.malecns.graph import graph_from_payload, load_graph
from spider_cortex_sim.malecns.layout import (
    LAYOUT_FALLBACK_STATUS,
    compute_layout,
    schematic_cns_layout,
)
from spider_cortex_sim.malecns.policy import MaleCNSConnectomePolicy
from spider_cortex_sim.malecns.view import main as view_main, write_viewer
from spider_cortex_sim.malecns.view_html import render_viewer_html


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "malecns" / "retained_subgraph.json"


class MaleCNSLayoutTest(unittest.TestCase):
    def test_fixture_uses_documented_schematic_fallback(self) -> None:
        graph = load_graph(FIXTURE)
        layout = compute_layout(graph)
        self.assertEqual(layout.status, LAYOUT_FALLBACK_STATUS)
        self.assertIn("schematic", layout.notes.lower())
        self.assertEqual(layout.xyz.shape, (graph.n_neurons, 3))
        self.assertGreater(float(layout.xyz[:, 0].max() - layout.xyz[:, 0].min()), 0.2)
        again = schematic_cns_layout(graph)
        self.assertTrue((layout.xyz == again).all())

    def test_official_soma_coordinates_are_used_when_present(self) -> None:
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for i, neuron in enumerate(payload["neurons"]):
            neuron["x"] = float(i)
            neuron["y"] = 10.0
            neuron["z"] = -2.0
        graph = graph_from_payload(payload)
        layout = compute_layout(graph)
        self.assertEqual(layout.status, "official_soma")
        self.assertEqual(layout.official_count, graph.n_neurons)
        self.assertIn("soma", layout.axis_labels[0].lower())
        from spider_cortex_sim.malecns.graph import payload_from_graph
        roundtrip = graph_from_payload(payload_from_graph(graph))
        self.assertEqual(roundtrip.xyz.shape, (graph.n_neurons, 3))
        self.assertTrue(np.isfinite(roundtrip.xyz).all())


class MaleCNSViewerTest(unittest.TestCase):
    def test_write_viewer_creates_interactive_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "viewer.html"
            with patch("spider_cortex_sim.malecns.graph.default_graph_paths", return_value=(FIXTURE,)):
                path = write_viewer(ticks=3, seed=7, output=output)
            self.assertEqual(path, output)
            html = path.read_text(encoding="utf-8")
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 2000)
            self.assertIn("plotly-2.35.2.min.js", html)
            self.assertIn("engineered_hypothesis", html)
            self.assertIn(LAYOUT_FALLBACK_STATUS, html)
            self.assertIn("DNg60", html)
            self.assertIn("Play", html)
            self.assertIn("activity over ticks", html)
            sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(sidecar["frames"]), 3)
            self.assertEqual(sidecar["mapping_status"], "engineered_hypothesis")
            self.assertEqual(len(sidecar["neurons"]), 17)
            self.assertTrue(sidecar["mapping_table"])
            self.assertEqual(len(sidecar["layout_axis_labels"]), 3)
            self.assertIn("brain", sidecar["layout_axis_labels"][0].lower())
            self.assertGreaterEqual(float(sidecar["activity_cmax"]), 0.35)

    def test_cli_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "cli.html"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = view_main(["--ticks", "2", "--seed", "7", "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertTrue(output.is_file())
            self.assertIn("wrote", buffer.getvalue())

    def test_render_html_embeds_payload(self) -> None:
        html = render_viewer_html(
            {
                "layout_status": LAYOUT_FALLBACK_STATUS,
                "layout_notes": "schematic",
                "mapping_status": "engineered_hypothesis",
                "neurons": [],
                "edges": [],
                "frames": [{"tick": 0, "activity": [], "stim": [], "channels": {}, "action": "STAY"}],
            }
        )
        self.assertIn("chosen action", html.lower())
        self.assertIn(LAYOUT_FALLBACK_STATUS, html)


class MaleCNSPolicyHistoryDoesNotChangeActions(unittest.TestCase):
    def test_frame_history_is_additive(self) -> None:
        from spider_cortex_sim.interfaces import MODULE_INTERFACE_BY_NAME
        import numpy as np

        observation: dict[str, np.ndarray] = {}
        for interface in MODULE_INTERFACE_BY_NAME.values():
            values = {signal.name: 0.0 for signal in interface.inputs}
            if interface.observation_key == "sensory":
                values["hunger"] = 0.8
            observation[interface.observation_key] = interface.vector_from_mapping(values)
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        first = policy.act(observation)
        self.assertEqual(len(policy.frame_history), 1)
        self.assertEqual(policy.frame_history[0]["action"], policy.last_diagnostics["selected_action"])
        second = policy.act(observation)
        self.assertEqual(len(policy.frame_history), 2)
        self.assertIn(first.policy_mode, {"experimental_connectome"})
        self.assertEqual(second.policy_mode, first.policy_mode)
