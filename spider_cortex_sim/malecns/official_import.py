"""Import a small, auditable graph from the public MaleCNS Feather release.

The retained edges are published synapse counts. Their normalization and the
selection of relay neurons are modeling choices, not recovered physiology.
PyArrow is optional and is needed only while importing the bulk release.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable
import urllib.request

from .constants import MALECNS_CITATION, MALECNS_DATASET, MALECNS_DN_FUNCTION_CSV
from .mapping import READOUT_MAPPINGS, SENSORY_MAPPINGS, mapped_body_ids, mapping_table_records


PUBLIC_BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
WEIGHTS_FILE = "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
ANNOTATIONS_FILE = "body-annotations-male-cns-v1.0-minconf-0.5.feather"


def _file_hashes(path: Path) -> dict[str, str]:
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha256.update(chunk)
            md5.update(chunk)
    return {"sha256": sha256.hexdigest(), "md5_base64": base64.b64encode(md5.digest()).decode()}


def _download_verified(url: str, directory: Path) -> tuple[Path, dict[str, object]]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / url.rsplit("/", 1)[1]
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
        length = int(response.headers.get("Content-Length", 0))
        published_hashes = ",".join(response.headers.get_all("x-goog-hash", []))
        expected_md5 = next((part.strip()[4:] for part in published_hashes.split(",")
                             if part.strip().startswith("md5=")), None)
        etag = response.headers.get("ETag")
    hashes = _file_hashes(path) if path.is_file() else {}
    valid = bool(hashes) and (not length or path.stat().st_size == length)
    if expected_md5 is not None:
        valid = valid and hashes.get("md5_base64") == expected_md5
    if not valid:
        fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                with urllib.request.urlopen(url, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
            temporary_path = Path(temporary)
            hashes = _file_hashes(temporary_path)
            if length and temporary_path.stat().st_size != length:
                raise ValueError(f"Incomplete MaleCNS download: {path.name}")
            if expected_md5 is not None and hashes["md5_base64"] != expected_md5:
                raise ValueError(f"MaleCNS download checksum mismatch: {path.name}")
            temporary_path.replace(path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return path, {"url": url, "bytes": path.stat().st_size, "etag": etag, **hashes,
                  "published_md5_verified": expected_md5 is not None}


def _arrow():
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.feather as feather
        import pyarrow.ipc as ipc
    except ImportError as exc:
        raise RuntimeError("Public MaleCNS import requires PyArrow: python -m pip install pyarrow") from exc
    return pa, pc, feather, ipc


def _edges_touching(path: Path, body_ids: Iterable[int], *, both: bool, min_weight: int) -> list[dict[str, int]]:
    pa, pc, _feather, ipc = _arrow()
    retained = pa.array(sorted(body_ids), type=pa.int64())
    edges: list[dict[str, int]] = []
    # The release has >100 million rows. Read record batches, never a full dataframe.
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        for index in range(reader.num_record_batches):
            batch = reader.get_batch(index)
            pre = pc.is_in(batch.column("body_pre"), value_set=retained)
            post = pc.is_in(batch.column("body_post"), value_set=retained)
            keep = pc.and_(pre, post) if both else pc.or_(pre, post)
            keep = pc.and_(keep, pc.greater_equal(batch.column("weight"), min_weight))
            edges.extend(batch.filter(keep).to_pylist())
    return edges


def select_retained_ids(
    touching_edges: Iterable[dict[str, int]], known_ids: set[int], *, max_intermediates: int,
) -> list[int]:
    """Retain mapped cells plus strongest real sensory→relay→readout paths."""
    mapped = set(mapped_body_ids())
    missing = mapped - known_ids
    if missing:
        raise ValueError(f"Official annotations missing mapped MaleCNS body IDs: {sorted(missing)}")
    sensory = {body for row in SENSORY_MAPPINGS for body in row.body_ids}
    readouts = {body for row in READOUT_MAPPINGS for body in row.body_ids}
    incoming: dict[int, int] = {}
    outgoing: dict[int, int] = {}
    for edge in touching_edges:
        pre, post, weight = edge["body_pre"], edge["body_post"], edge["weight"]
        if pre in sensory and post not in mapped and post in known_ids:
            incoming[post] = incoming.get(post, 0) + weight
        if post in readouts and pre not in mapped and pre in known_ids:
            outgoing[pre] = outgoing.get(pre, 0) + weight
    ranked = sorted(incoming.keys() & outgoing.keys(), key=lambda body: (-min(incoming[body], outgoing[body]), body))
    return sorted(mapped | set(ranked[:max_intermediates]))


def retained_payload(
    annotations: Iterable[dict[str, Any]], edges: Iterable[dict[str, int]],
    *, retained_ids: list[int], functions: dict[int, str], source_files: list[dict[str, object]],
    min_weight: int, max_intermediates: int,
) -> dict[str, object]:
    retained = set(retained_ids)
    neurons: list[dict[str, object]] = []
    for row in annotations:
        body = int(row["bodyId"])
        if body not in retained:
            continue
        neuron: dict[str, object] = {
            "bodyId": body, "type": str(row.get("type") or ""),
            "function": functions.get(body, ""), "instance": row.get("instance"),
            "superclass": row.get("superclass"), "somaSide": row.get("somaSide"),
        }
        position = row.get("somaLocation")
        if position is not None and len(position) == 3:
            neuron.update(zip(("x", "y", "z"), (float(value) for value in position)))
        neurons.append(neuron)
    neurons.sort(key=lambda row: row["bodyId"])
    if {int(row["bodyId"]) for row in neurons} != retained:
        raise ValueError("Retained MaleCNS graph contains unannotated neurons.")
    counts: dict[tuple[int, int], int] = {}
    for edge in edges:
        pre, post, weight = int(edge["body_pre"]), int(edge["body_post"]), int(edge["weight"])
        if pre in retained and post in retained and weight >= min_weight:
            counts[pre, post] = counts.get((pre, post), 0) + weight
    if not counts:
        raise ValueError("Official MaleCNS selection has no synapses; existing cache was not replaced.")
    incoming: dict[int, int] = {}
    for (_pre, post), weight in counts.items():
        incoming[post] = incoming.get(post, 0) + weight
    normalized = [{"pre": pre, "post": post, "weight": count / incoming[post], "raw_weight": count}
                  for (pre, post), count in sorted(counts.items())]
    return {
        "dataset": MALECNS_DATASET, "adjacency_status": "official_public_synapses",
        "source": f"Official MaleCNS v1.0 public synapse counts: {PUBLIC_BASE + WEIGHTS_FILE}; "
                  "modeled weights normalized by each retained target's incoming synapse total; "
                  "neurotransmitter signs are not inferred.",
        "citation": MALECNS_CITATION, "license": "CC-BY-4.0",
        "mapping_status": "engineered_hypothesis", "mapping_table": mapping_table_records(),
        "source_files": source_files,
        "selection": {"mapped_body_ids": list(mapped_body_ids()), "max_intermediates": max_intermediates,
                      "min_synapse_count": min_weight,
                      "method": "mapped cells plus strongest sensory-to-relay-to-readout paths; rank by min of summed incoming/outgoing counts, bodyId tie break"},
        "weight_transform": "weight = raw_weight / sum(raw_weight for retained edges into post)",
        "neurons": neurons, "edges": normalized,
    }


def build_public_retained_payload(
    raw_dir: Path, *, min_weight: int = 1, max_intermediates: int = 64,
) -> dict[str, object]:
    if min_weight < 1 or not 0 <= max_intermediates <= 256:
        raise ValueError("min_weight must be positive and max_intermediates between 0 and 256.")
    _pa, _pc, feather, _ipc = _arrow()
    weights_path, weights_source = _download_verified(PUBLIC_BASE + WEIGHTS_FILE, raw_dir)
    annotations_path, annotations_source = _download_verified(PUBLIC_BASE + ANNOTATIONS_FILE, raw_dir)
    functions_path, functions_source = _download_verified(MALECNS_DN_FUNCTION_CSV, raw_dir)
    annotations = feather.read_table(annotations_path, columns=[
        "bodyId", "type", "instance", "superclass", "somaSide", "somaLocation",
    ]).to_pylist()
    with functions_path.open(encoding="utf-8", newline="") as stream:
        functions = {int(row["bodyId"]): str(row.get("function") or "") for row in csv.DictReader(stream)}
    touching = _edges_touching(weights_path, mapped_body_ids(), both=False, min_weight=min_weight)
    retained_ids = select_retained_ids(touching, {int(row["bodyId"]) for row in annotations},
                                       max_intermediates=max_intermediates)
    edges = _edges_touching(weights_path, retained_ids, both=True, min_weight=min_weight)
    return retained_payload(annotations, edges, retained_ids=retained_ids, functions=functions,
                            source_files=[weights_source, annotations_source, functions_source],
                            min_weight=min_weight, max_intermediates=max_intermediates)
