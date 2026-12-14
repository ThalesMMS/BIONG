"""Load a retained MaleCNS subgraph and run one modeled dynamics step."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .constants import DEFAULT_DYNAMICS_STEPS, DEFAULT_LEAK, MALECNS_DATASET
from .mapping import mapped_body_ids

FIXTURE_RELATIVE = Path("tests") / "fixtures" / "malecns" / "retained_subgraph.json"
CACHED_RELATIVE = Path("artifacts") / "malecns" / "retained_subgraph.json"
BUNDLED_RELATIVE = Path("spider_cortex_sim") / "malecns" / "data" / "retained_subgraph.json"


@dataclass
class MaleCNSGraph:
    """Directed retained adjacency plus neuron annotations."""

    body_ids: np.ndarray
    types: tuple[str, ...]
    official_functions: tuple[str, ...]
    weights: np.ndarray
    dataset: str
    adjacency_status: str
    source: str
    activity: np.ndarray
    xyz: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = int(self.body_ids.shape[0])
        if self.weights.shape != (n, n):
            raise ValueError(
                f"Weight matrix must be {(n, n)}, got {tuple(self.weights.shape)}."
            )
        if self.activity.shape != (n,):
            self.activity = np.zeros(n, dtype=float)
        if self.xyz is not None and self.xyz.shape != (n, 3):
            raise ValueError(
                f"xyz must be {(n, 3)}, got {tuple(self.xyz.shape)}."
            )

    @property
    def n_neurons(self) -> int:
        return int(self.body_ids.shape[0])

    @property
    def index_by_body(self) -> dict[int, int]:
        return {int(body_id): i for i, body_id in enumerate(self.body_ids.tolist())}

    def reset(self) -> None:
        self.activity = np.zeros(self.n_neurons, dtype=float)

    def step(
        self,
        stim: np.ndarray,
        *,
        leak: float = DEFAULT_LEAK,
        n_steps: int = DEFAULT_DYNAMICS_STEPS,
    ) -> np.ndarray:
        """Modeled leaky-integrator hops: inject once, then propagate ``Wx``.

        Two hops let a 1-edge fixture path reach a readout in the same BIONG tick.
        This is modeled dynamics, not a recovered fly time constant.
        """
        stim = np.asarray(stim, dtype=float)
        leak = float(np.clip(leak, 0.0, 1.0))
        hops = max(1, int(n_steps))
        for hop in range(hops):
            drive = self.weights @ self.activity
            if hop == 0:
                drive = drive + stim
            self.activity = (1.0 - leak) * self.activity + leak * np.tanh(drive)
        return self.activity

    def neuron_diagnostics(self, stim: np.ndarray, *, top_k: int = 4) -> dict[str, object]:
        order = np.argsort(-np.abs(self.activity))
        stim_order = np.argsort(-np.abs(stim))
        def _rows(indices: np.ndarray) -> list[dict[str, object]]:
            rows = []
            for idx in indices[:top_k]:
                i = int(idx)
                rows.append(
                    {
                        "body_id": int(self.body_ids[i]),
                        "type": self.types[i],
                        "official_function": self.official_functions[i],
                        "activity": round(float(self.activity[i]), 6),
                        "stim": round(float(stim[i]), 6),
                    }
                )
            return rows
        return {
            "n_neurons": self.n_neurons,
            "dataset": self.dataset,
            "adjacency_status": self.adjacency_status,
            "top_active": _rows(order),
            "top_stimulated": _rows(stim_order),
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_graph_paths() -> tuple[Path, ...]:
    root = _repo_root()
    return (root / CACHED_RELATIVE, root / BUNDLED_RELATIVE, root / FIXTURE_RELATIVE)


def resolve_graph_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"MaleCNS graph not found: {path}")
        return path
    for path in default_graph_paths():
        if path.is_file():
            return path
    raise FileNotFoundError(
        "No MaleCNS retained graph found. Run "
        "`python -m spider_cortex_sim.malecns.fetch` or keep the bundled graph."
    )


def load_graph(path: str | Path | None = None) -> MaleCNSGraph:
    payload = json.loads(resolve_graph_path(path).read_text(encoding="utf-8"))
    return graph_from_payload(payload)


def _xyz_from_neuron(row: Mapping[str, Any]) -> tuple[float, float, float] | None:
    if all(key in row for key in ("x", "y", "z")):
        try:
            return (float(row["x"]), float(row["y"]), float(row["z"]))
        except (TypeError, ValueError):
            return None
    soma = row.get("somaLocation") or row.get("location")
    if isinstance(soma, Mapping):
        try:
            return (float(soma["x"]), float(soma["y"]), float(soma["z"]))
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(soma, (list, tuple)) and len(soma) >= 3:
        try:
            return (float(soma[0]), float(soma[1]), float(soma[2]))
        except (TypeError, ValueError):
            return None
    return None


def graph_from_payload(payload: Mapping[str, Any]) -> MaleCNSGraph:
    neurons = list(payload.get("neurons") or [])
    if not neurons:
        raise ValueError("MaleCNS graph payload has no neurons.")
    body_ids = np.asarray([int(row["bodyId"]) for row in neurons], dtype=int)
    types = tuple(str(row.get("type") or "") for row in neurons)
    functions = tuple(str(row.get("function") or "") for row in neurons)
    index = {int(body_id): i for i, body_id in enumerate(body_ids.tolist())}
    n = body_ids.shape[0]
    weights = np.zeros((n, n), dtype=float)
    for edge in payload.get("edges") or []:
        pre = index.get(int(edge["pre"]))
        post = index.get(int(edge["post"]))
        if pre is None or post is None:
            continue
        weights[post, pre] += float(edge.get("weight", 1.0))
    coords = [_xyz_from_neuron(row) for row in neurons]
    xyz = None
    if any(item is not None for item in coords):
        xyz = np.full((n, 3), np.nan, dtype=float)
        for i, item in enumerate(coords):
            if item is not None:
                xyz[i] = item
    return MaleCNSGraph(
        body_ids=body_ids,
        types=types,
        official_functions=functions,
        weights=weights,
        dataset=str(payload.get("dataset") or MALECNS_DATASET),
        adjacency_status=str(payload.get("adjacency_status") or "unknown"),
        source=str(payload.get("source") or ""),
        activity=np.zeros(n, dtype=float),
        xyz=xyz,
    )


def payload_from_graph(graph: MaleCNSGraph) -> dict[str, object]:
    edges: list[dict[str, object]] = []
    for post, pre in zip(*np.nonzero(graph.weights)):
        edges.append(
            {
                "pre": int(graph.body_ids[int(pre)]),
                "post": int(graph.body_ids[int(post)]),
                "weight": float(graph.weights[int(post), int(pre)]),
            }
        )
    neurons: list[dict[str, object]] = []
    for i, (body_id, typ, fn) in enumerate(
        zip(graph.body_ids.tolist(), graph.types, graph.official_functions)
    ):
        row: dict[str, object] = {
            "bodyId": int(body_id),
            "type": typ,
            "function": fn,
        }
        if graph.xyz is not None and np.isfinite(graph.xyz[i]).all():
            row["x"] = float(graph.xyz[i, 0])
            row["y"] = float(graph.xyz[i, 1])
            row["z"] = float(graph.xyz[i, 2])
        neurons.append(row)
    return {
        "dataset": graph.dataset,
        "adjacency_status": graph.adjacency_status,
        "source": graph.source,
        "mapped_body_ids": list(mapped_body_ids()),
        "neurons": neurons,
        "edges": edges,
    }
