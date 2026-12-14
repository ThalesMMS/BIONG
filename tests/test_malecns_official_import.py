from __future__ import annotations

import hashlib
import base64
from email.message import Message
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from spider_cortex_sim.malecns.fetch import write_cached_artifact
from spider_cortex_sim.malecns.graph import graph_from_payload
from spider_cortex_sim.malecns.mapping import mapped_body_ids
from spider_cortex_sim.malecns.official_import import _download_verified, retained_payload, select_retained_ids


class MaleCNSOfficialImportTest(unittest.TestCase):
    def test_cached_download_verifies_md5_across_repeated_gcs_headers(self) -> None:
        data = b"published release"
        headers = Message()
        headers["Content-Length"] = str(len(data))
        headers["x-goog-hash"] = "crc32c=other"
        headers["x-goog-hash"] = "md5=" + base64.b64encode(hashlib.md5(data).digest()).decode()
        response = MagicMock()
        response.__enter__.return_value.headers = headers
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "release.feather"
            path.write_bytes(data)
            with patch("urllib.request.urlopen", return_value=response) as opened:
                result, provenance = _download_verified("https://example.test/release.feather", Path(directory))
            self.assertEqual(result, path)
            self.assertTrue(provenance["published_md5_verified"])
            self.assertEqual(provenance["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(opened.call_count, 1)

    def test_checksum_failure_preserves_existing_download(self) -> None:
        headers = Message()
        headers["Content-Length"] = "3"
        headers["x-goog-hash"] = "md5=" + base64.b64encode(hashlib.md5(b"new").digest()).decode()
        response = MagicMock()
        response.__enter__.return_value.headers = headers
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "release.feather"
            path.write_bytes(b"old")
            with patch("urllib.request.urlopen", side_effect=[response, io.BytesIO(b"bad")]):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    _download_verified("https://example.test/release.feather", Path(directory))
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_relay_requires_directed_path_to_readout_and_official_annotation(self) -> None:
        known = set(mapped_body_ids()) | {20001, 20002, 20003}
        edges = [
            {"body_pre": 10068, "body_post": 20001, "weight": 20},
            {"body_pre": 20001, "body_post": 10045, "weight": 10},
            {"body_pre": 10068, "body_post": 20002, "weight": 25},
            {"body_pre": 20002, "body_post": 10045, "weight": 5},
            {"body_pre": 10068, "body_post": 20003, "weight": 100},
            {"body_pre": 10068, "body_post": 99999, "weight": 100},
            {"body_pre": 99999, "body_post": 10045, "weight": 100},
        ]
        selected = select_retained_ids(edges, known, max_intermediates=1)
        self.assertEqual(set(selected), set(mapped_body_ids()) | {20001})
        self.assertEqual(select_retained_ids(reversed(edges), known, max_intermediates=1), selected)

    def test_counts_coordinates_and_provenance_survive_import(self) -> None:
        annotations = [{"bodyId": body, "type": "published", "somaLocation": [1, 2, 3]}
                       for body in (10068, 10045, 20001)]
        edges = [{"body_pre": 10068, "body_post": 10045, "weight": 4},
                 {"body_pre": 20001, "body_post": 10045, "weight": 6},
                 {"body_pre": 99999, "body_post": 10045, "weight": 100}]
        sources = [{"url": "https://example.test/published", "sha256": hashlib.sha256(b"source").hexdigest()}]
        payload = retained_payload(annotations, edges, retained_ids=[10068, 10045, 20001],
                                   functions={10068: "feeding/hunger"}, source_files=sources,
                                   min_weight=1, max_intermediates=1)
        self.assertEqual(payload["adjacency_status"], "official_public_synapses")
        self.assertEqual(payload["source_files"], sources)
        self.assertEqual([edge["raw_weight"] for edge in payload["edges"]], [4, 6])
        self.assertEqual([edge["weight"] for edge in payload["edges"]], [0.4, 0.6])
        graph = graph_from_payload(payload)
        self.assertEqual(graph.n_neurons, 3)
        self.assertEqual(graph.xyz[0].tolist(), [1, 2, 3])
        self.assertEqual(float(graph.weights.sum()), 1.0)

    def test_no_synapses_or_missing_mapping_does_not_pass(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing mapped"):
            select_retained_ids([], {10001}, max_intermediates=1)
        with self.assertRaisesRegex(ValueError, "no synapses"):
            retained_payload([{"bodyId": 10001}], [], retained_ids=[10001], functions={},
                             source_files=[], min_weight=1, max_intermediates=0)

    def test_invalid_cache_write_preserves_previous_graph(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retained_subgraph.json"
            original = json.dumps({"existing": "complete cache"})
            path.write_text(original)
            with self.assertRaises(ValueError):
                write_cached_artifact({"neurons": []}, path)
            self.assertEqual(path.read_text(), original)


if __name__ == "__main__":
    unittest.main()


class MaleCNSFetchCacheTest(unittest.TestCase):
    def _payload(self, edges: list[dict[str, object]]) -> dict[str, object]:
        fixture = Path(__file__).resolve().parent / "fixtures" / "malecns" / "retained_subgraph.json"
        payload = json.loads(fixture.read_text(encoding="utf-8"))
        payload["edges"] = edges
        payload["adjacency_status"] = "neuprint_failed:URLError" if not edges else "neuprint_connects_to"
        return payload

    def test_failed_adjacency_fetch_keeps_a_connected_cache(self) -> None:
        from spider_cortex_sim.malecns import fetch

        fixture = Path(__file__).resolve().parent / "fixtures" / "malecns" / "retained_subgraph.json"
        connected = self._payload(json.loads(fixture.read_text(encoding="utf-8"))["edges"])
        self.assertTrue(connected["edges"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retained_subgraph.json"
            write_cached_artifact(connected, path)
            before = path.read_bytes()
            with patch.object(fetch, "build_retained_payload", return_value=self._payload([])), \
                    patch("sys.stderr", io.StringIO()) as stderr:
                self.assertEqual(fetch.main(["--output", str(path)]), 1)
            self.assertEqual(path.read_bytes(), before)
            self.assertIn("--replace-connected", stderr.getvalue())

            with patch.object(fetch, "build_retained_payload", return_value=self._payload([])), \
                    patch("sys.stdout", io.StringIO()):
                self.assertEqual(fetch.main(["--output", str(path), "--replace-connected"]), 0)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["edges"], [])
