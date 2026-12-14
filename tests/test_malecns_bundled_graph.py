from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from spider_cortex_sim.malecns.graph import (
    BUNDLED_RELATIVE,
    CACHED_RELATIVE,
    FIXTURE_RELATIVE,
    _repo_root,
    load_graph,
    resolve_graph_path,
)
from spider_cortex_sim.malecns.mapping import validate_mapping_body_ids


BUNDLED = _repo_root() / BUNDLED_RELATIVE
FIXTURE = _repo_root() / FIXTURE_RELATIVE


class MaleCNSBundledGraphTest(unittest.TestCase):
    def test_public_release_selection_keeps_raw_counts_provenance_and_coordinates(self) -> None:
        payload = json.loads(BUNDLED.read_text())
        self.assertEqual(payload["adjacency_status"], "official_public_synapses")
        self.assertEqual(payload["license"], "CC-BY-4.0")
        self.assertIn("10.1101/2025.10.09.680999", payload["citation"])
        self.assertEqual(len(payload["neurons"]), 80)
        self.assertEqual(len(payload["edges"]), 1891)
        self.assertEqual(sum(row["raw_weight"] for row in payload["edges"]), 51044)
        self.assertEqual(validate_mapping_body_ids(row["bodyId"] for row in payload["neurons"]), [])
        for source in payload["source_files"]:
            self.assertEqual(len(source["sha256"]), 64)
            self.assertGreater(source["bytes"], 0)
        self.assertTrue(all(source["published_md5_verified"] for source in payload["source_files"][:2]))
        graph = load_graph(BUNDLED)
        self.assertEqual(graph.xyz.shape, (80, 3))
        self.assertTrue(np.isfinite(graph.xyz).all())
        self.assertEqual(int(np.count_nonzero(graph.weights)), 1891)
        self.assertEqual(hashlib.sha256(BUNDLED.read_bytes()).hexdigest(),
                         "9c0dbef528c24f27fcd2b4dc07a34a9d57c87635d866a00aa10a2edd5e7873e1")

    def test_checkout_without_cache_uses_public_graph_and_respects_cache_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundled = root / BUNDLED_RELATIVE
            bundled.parent.mkdir(parents=True)
            shutil.copyfile(BUNDLED, bundled)
            with patch("spider_cortex_sim.malecns.graph._repo_root", return_value=root):
                self.assertEqual(resolve_graph_path(), bundled)
                self.assertEqual(load_graph().adjacency_status, "official_public_synapses")
                cached = root / CACHED_RELATIVE
                cached.parent.mkdir(parents=True)
                shutil.copyfile(FIXTURE, cached)
                self.assertEqual(resolve_graph_path(), cached)
                self.assertEqual(load_graph().adjacency_status, "engineered_fixture_edges")

    def test_explicit_fixture_remains_available(self) -> None:
        self.assertEqual(resolve_graph_path(FIXTURE), FIXTURE)
        self.assertEqual(load_graph(FIXTURE).adjacency_status, "engineered_fixture_edges")
        self.assertEqual(load_graph(FIXTURE).n_neurons, 17)
