"""Download a usable MaleCNS retained subgraph for the experimental policy.

Official sources (do not invent replacements):
- Portal: https://male-cns.janelia.org/
- Downloads / GCS: https://male-cns.janelia.org/download/  (gs://flyem-male-cns/v1.0/...)
- neuPrint dataset ``male-cns:v1.0``
- DN/AN function table: flyconnectome/2025malecns supplemental CSV
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .constants import (
    MALECNS_CITATION,
    MALECNS_DATASET,
    MALECNS_DN_FUNCTION_CSV,
    MALECNS_NEUPRINT,
)
from .graph import CACHED_RELATIVE, _repo_root, graph_from_payload
from .mapping import mapped_body_ids, mapped_types, mapping_table_records


def _http_get(url: str, *, headers: dict[str, str] | None = None, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_official_dn_table() -> list[dict[str, str]]:
    raw = _http_get(MALECNS_DN_FUNCTION_CSV).decode("utf-8")
    return list(csv.DictReader(io.StringIO(raw)))


def neurons_for_mapping(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    wanted_ids = set(mapped_body_ids())
    wanted_types = set(mapped_types())
    neurons: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in rows:
        try:
            body_id = int(row["bodyId"])
        except (KeyError, TypeError, ValueError):
            continue
        typ = str(row.get("type") or "")
        if body_id not in wanted_ids and typ not in wanted_types:
            continue
        if body_id in seen:
            continue
        seen.add(body_id)
        neurons.append(
            {
                "bodyId": body_id,
                "type": typ,
                "function": str(row.get("function") or ""),
                "reference": str(row.get("reference") or ""),
                "cluster": str(row.get("cluster") or ""),
            }
        )
    return neurons


def fetch_neuprint_adjacencies(
    body_ids: list[int],
    *,
    token: str,
    min_weight: int = 1,
) -> list[dict[str, Any]]:
    """Query neuPrint ``male-cns:v1.0`` for synapses among the retained bodies."""
    if not body_ids:
        return []
    id_list = ",".join(str(int(body_id)) for body_id in body_ids)
    cypher = (
        "WITH [" + id_list + "] AS ids "
        "MATCH (a:Neuron)-[c:ConnectsTo]->(b:Neuron) "
        "WHERE a.bodyId IN ids AND b.bodyId IN ids AND c.weight >= "
        + str(int(min_weight))
        + " RETURN a.bodyId AS pre, b.bodyId AS post, c.weight AS weight"
    )
    payload = json.dumps({"cypher": cypher, "dataset": MALECNS_DATASET}).encode("utf-8")
    request = urllib.request.Request(
        f"{MALECNS_NEUPRINT.rstrip('/')}/api/custom/custom",
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    data = body.get("data") or body.get("result", {}).get("data") or []
    columns = body.get("columns") or ["pre", "post", "weight"]
    edges: list[dict[str, Any]] = []
    for row in data:
        if isinstance(row, dict):
            pre, post, weight = row.get("pre"), row.get("post"), row.get("weight")
        else:
            record = dict(zip(columns, row))
            pre, post, weight = record.get("pre"), record.get("post"), record.get("weight")
        if pre is None or post is None:
            continue
        edges.append({"pre": int(pre), "post": int(post), "weight": float(weight or 0.0)})
    return edges


def _parse_neuprint_point(value: object) -> tuple[float, float, float] | None:
    if isinstance(value, dict):
        try:
            return (float(value["x"]), float(value["y"]), float(value["z"]))
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return (float(value[0]), float(value[1]), float(value[2]))
        except (TypeError, ValueError):
            return None
    return None


def fetch_neuprint_soma_locations(
    body_ids: list[int],
    *,
    token: str,
) -> dict[int, tuple[float, float, float]]:
    """Query neuPrint ``male-cns:v1.0`` for soma / location coordinates."""
    if not body_ids:
        return {}
    id_list = ",".join(str(int(body_id)) for body_id in body_ids)
    cypher = (
        "WITH [" + id_list + "] AS ids "
        "MATCH (n:Neuron) WHERE n.bodyId IN ids "
        "RETURN n.bodyId AS bodyId, n.somaLocation AS somaLocation, "
        "n.location AS location, n.somaX AS somaX, n.somaY AS somaY, n.somaZ AS somaZ"
    )
    payload = json.dumps({"cypher": cypher, "dataset": MALECNS_DATASET}).encode("utf-8")
    request = urllib.request.Request(
        f"{MALECNS_NEUPRINT.rstrip('/')}/api/custom/custom",
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    data = body.get("data") or body.get("result", {}).get("data") or []
    columns = body.get("columns") or ["bodyId", "somaLocation", "location", "somaX", "somaY", "somaZ"]
    found: dict[int, tuple[float, float, float]] = {}
    for row in data:
        record = row if isinstance(row, dict) else dict(zip(columns, row))
        try:
            body_id = int(record.get("bodyId"))
        except (TypeError, ValueError):
            continue
        point = _parse_neuprint_point(record.get("somaLocation"))
        if point is None:
            point = _parse_neuprint_point(record.get("location"))
        if point is None:
            try:
                point = (
                    float(record["somaX"]),
                    float(record["somaY"]),
                    float(record["somaZ"]),
                )
            except (KeyError, TypeError, ValueError):
                point = None
        if point is not None:
            found[body_id] = point
    return found


def build_retained_payload(
    *,
    token: str | None,
    min_weight: int = 1,
) -> dict[str, Any]:
    rows = fetch_official_dn_table()
    neurons = neurons_for_mapping(rows)
    body_ids = [int(row["bodyId"]) for row in neurons]
    edges: list[dict[str, Any]] = []
    adjacency_status = "neurons_only_no_synapses"
    source = (
        f"Official DN/AN table {MALECNS_DN_FUNCTION_CSV}; "
        f"dataset {MALECNS_DATASET}."
    )
    if token:
        try:
            edges = fetch_neuprint_adjacencies(body_ids, token=token, min_weight=min_weight)
            adjacency_status = "neuprint_connects_to"
            source += f" Synapses from neuPrint {MALECNS_NEUPRINT} dataset {MALECNS_DATASET}."
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            adjacency_status = f"neuprint_failed:{exc.__class__.__name__}"
            source += f" neuPrint adjacency fetch failed ({exc}); neuron list kept."
        try:
            locations = fetch_neuprint_soma_locations(body_ids, token=token)
            for neuron in neurons:
                point = locations.get(int(neuron["bodyId"]))
                if point is None:
                    continue
                neuron["x"], neuron["y"], neuron["z"] = point
            source += f" Soma coordinates attached for {len(locations)} neurons."
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            source += " Soma coordinates were not attached."
    payload = {
        "dataset": MALECNS_DATASET,
        "adjacency_status": adjacency_status,
        "source": source,
        "citation": MALECNS_CITATION,
        "mapping_status": "engineered_hypothesis",
        "mapping_table": mapping_table_records(),
        "neurons": neurons,
        "edges": edges,
    }
    # Validate payload can be loaded as a graph even with zero edges.
    graph_from_payload(payload)
    return payload


def write_cached_artifact(payload: dict[str, Any], destination: Path | None = None) -> Path:
    path = destination or (_repo_root() / CACHED_RELATIVE)
    path.parent.mkdir(parents=True, exist_ok=True)
    graph_from_payload(payload)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(serialized)
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def _cached_edge_count(path: Path) -> int:
    """Number of edges in an existing cached artifact (0 if absent or unreadable)."""
    try:
        edges = json.loads(path.read_text(encoding="utf-8")).get("edges")
    except (OSError, ValueError, AttributeError):
        return 0
    return len(edges) if isinstance(edges, list) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch a retained MaleCNS subgraph for the experimental connectome policy."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination JSON (default: artifacts/malecns/retained_subgraph.json).",
    )
    parser.add_argument(
        "--min-weight",
        type=int,
        default=1,
        help="Minimum published synapse count for retained edges.",
    )
    parser.add_argument(
        "--replace-connected",
        action="store_true",
        help="Overwrite a cached artifact that has synapses with a result that has none.",
    )
    parser.add_argument("--public", action="store_true", help="Import real synapses from the public 1.1 GB release; requires pyarrow, no token.")
    parser.add_argument("--raw-dir", type=Path, default=_repo_root() / "artifacts/malecns/raw",
                        help="Directory for reusable public-release downloads.")
    parser.add_argument("--intermediates", type=int, default=64,
                        help="Maximum retained relay neurons for --public (0–256).")
    args = parser.parse_args(argv)
    token = os.environ.get("NEUPRINT_TOKEN") or None
    if args.public:
        from .official_import import build_public_retained_payload

        payload = build_public_retained_payload(args.raw_dir, min_weight=int(args.min_weight),
                                                max_intermediates=int(args.intermediates))
    else:
        payload = build_retained_payload(token=token, min_weight=int(args.min_weight))
    destination = args.output or (_repo_root() / CACHED_RELATIVE)
    existing_edges = _cached_edge_count(destination)
    if not payload["edges"] and existing_edges and not args.replace_connected:
        print(
            f"kept {destination}: it has {existing_edges} edges and this fetch returned none "
            f"(adjacency_status={payload['adjacency_status']}). Pass --replace-connected to overwrite.",
            file=sys.stderr,
        )
        return 1
    path = write_cached_artifact(payload, destination)
    print(f"wrote {path}")
    print(f"neurons={len(payload['neurons'])} edges={len(payload['edges'])}")
    print(f"adjacency_status={payload['adjacency_status']}")
    if token is None and not args.public:
        print(
            "NEUPRINT_TOKEN unset: neuron list is official, synapse weights were not fetched. "
            "The shipped fixture still supplies engineered edges for offline tests."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
