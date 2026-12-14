"""3D coordinates for the retained MaleCNS subgraph.

Prefer official soma / neuPrint xyz when present on the graph. Otherwise use
a documented schematic layout along a brain→neck→VNC axis. That fallback is
not reconstructed fly anatomy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import MaleCNSGraph
from .mapping import READOUT_MAPPINGS, SENSORY_MAPPINGS

LAYOUT_FALLBACK_STATUS = "schematic_cns_axis"
LAYOUT_FALLBACK_NOTES = (
    "Official soma coordinates were not available on this retained subgraph. "
    "Neurons are placed on a schematic anterior→posterior axis inspired by "
    "MaleCNS organization (sensory/neuromodulatory injectors toward the brain "
    "side, descending/motor-ish readouts toward the VNC side, neck connective "
    "in the middle). Y groups official published functions; Z is a stable "
    "bodyId laterality stand-in. This is a visualization layout, not a "
    "recovered morphological reconstruction."
)

_FUNCTION_AXIS: tuple[tuple[str, float], ...] = (
    ("ocellar", -0.85),
    ("puff-responsive", -0.65),
    ("rest", -0.45),
    ("neuromodulatory", -0.25),
    ("feeding/hunger", -0.05),
    ("halting", 0.10),
    ("walking", 0.30),
    ("backwards", 0.45),
    ("turning", 0.60),
    ("steering", 0.75),
    ("defensive", 0.88),
    ("escape", 1.00),
)


AXIS_SCHEMATIC = ("brain → VNC", "published function", "laterality stand-in")
AXIS_OFFICIAL = ("soma X (scaled)", "soma Y (scaled)", "soma Z (scaled)")
AXIS_MIXED = ("mixed X (soma / schematic)", "mixed Y", "mixed Z")


@dataclass(frozen=True)
class MaleCNSLayout:
    xyz: np.ndarray
    roles: tuple[str, ...]
    labels: tuple[str, ...]
    status: str
    notes: str
    official_count: int
    axis_labels: tuple[str, str, str]


def _sensory_ids() -> set[int]:
    return {int(body_id) for row in SENSORY_MAPPINGS for body_id in row.body_ids}


def _readout_ids() -> set[int]:
    return {int(body_id) for row in READOUT_MAPPINGS for body_id in row.body_ids}


def _channel_labels(body_id: int) -> tuple[str, ...]:
    return tuple(row.channel for row in SENSORY_MAPPINGS if body_id in row.body_ids)


def _action_labels(body_id: int) -> tuple[str, ...]:
    return tuple(row.action for row in READOUT_MAPPINGS if body_id in row.body_ids)


def neuron_role(body_id: int) -> str:
    sensory = body_id in _sensory_ids()
    readout = body_id in _readout_ids()
    if sensory and readout:
        return "both"
    if sensory:
        return "sensory"
    if readout:
        return "readout"
    return "intermediate"


def _function_y(official_function: str) -> float:
    text = official_function.lower()
    for key, value in _FUNCTION_AXIS:
        if key in text:
            return float(value)
    return 0.0


def _stable_unit(body_id: int, salt: int) -> float:
    value = (int(body_id) * 1103515245 + salt) & 0x7FFFFFFF
    return (value % 10000) / 10000.0


def schematic_cns_layout(graph: MaleCNSGraph) -> np.ndarray:
    """Place neurons on a schematic brain→neck→VNC axis."""
    xyz = np.zeros((graph.n_neurons, 3), dtype=float)
    for i, body_id in enumerate(graph.body_ids.tolist()):
        bid = int(body_id)
        role = neuron_role(bid)
        theta = _stable_unit(bid, 3) * 2.0 * np.pi
        y_fn = _function_y(graph.official_functions[i])
        jitter = _stable_unit(bid, 5) - 0.5
        if role == "sensory":
            # Anterior brain-side cluster.
            x = 0.08 + 0.10 * jitter
            y = 0.55 * y_fn + 0.18 * np.cos(theta)
            z = 0.32 * np.sin(theta)
        elif role == "readout":
            # Posterior VNC-side motor column.
            x = 0.90 + 0.08 * jitter
            y = 0.55 * y_fn + 0.10 * np.cos(theta)
            z = 0.22 * np.sin(theta)
        else:
            # Neck connective / dual-role neurons.
            x = 0.48 + 0.10 * jitter
            y = 0.38 * y_fn + 0.06 * np.cos(theta)
            z = 0.14 * np.sin(theta)
        xyz[i] = (x, y, z)
    return xyz


def compute_layout(graph: MaleCNSGraph) -> MaleCNSLayout:
    official = graph.xyz
    official_count = 0
    if official is not None:
        official_count = int(np.sum(np.isfinite(official).all(axis=1)))
    roles = tuple(neuron_role(int(body_id)) for body_id in graph.body_ids.tolist())
    labels = tuple(
        ", ".join((*_channel_labels(int(body_id)), *_action_labels(int(body_id)))) or "unmapped"
        for body_id in graph.body_ids.tolist()
    )
    if official is not None and official_count == graph.n_neurons:
        centered = official.astype(float) - np.nanmean(official, axis=0)
        scale = float(np.nanmax(np.linalg.norm(centered, axis=1))) or 1.0
        return MaleCNSLayout(
            xyz=centered / scale,
            roles=roles,
            labels=labels,
            status="official_soma",
            notes=(
                "Neuron positions are official soma / neuPrint coordinates from "
                "male-cns:v1.0, centered and scaled for display."
            ),
            official_count=official_count,
            axis_labels=AXIS_OFFICIAL,
        )
    if official is not None and official_count:
        fallback = schematic_cns_layout(graph)
        mixed = fallback.copy()
        finite = np.isfinite(official).all(axis=1)
        centered = official.astype(float) - np.nanmean(official[finite], axis=0)
        scale = float(np.nanmax(np.linalg.norm(centered[finite], axis=1))) or 1.0
        mixed[finite] = centered[finite] / scale
        return MaleCNSLayout(
            xyz=mixed,
            roles=roles,
            labels=labels,
            status="mixed_official_and_schematic",
            notes=(
                f"{official_count}/{graph.n_neurons} neurons use official soma "
                "coordinates; the rest use the schematic CNS-axis fallback."
            ),
            official_count=official_count,
            axis_labels=AXIS_MIXED,
        )
    return MaleCNSLayout(
        xyz=schematic_cns_layout(graph),
        roles=roles,
        labels=labels,
        status=LAYOUT_FALLBACK_STATUS,
        notes=LAYOUT_FALLBACK_NOTES,
        official_count=0,
        axis_labels=AXIS_SCHEMATIC,
    )
