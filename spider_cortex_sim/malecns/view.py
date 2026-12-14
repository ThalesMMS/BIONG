"""CLI for the experimental MaleCNS 3D activity viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import webbrowser

import numpy as np

from .cli import build_connectome_simulation
from .graph import _repo_root
from .layout import compute_layout
from .mapping import mapping_table_records
from .view_html import render_viewer_html

DEFAULT_VIEWER_RELATIVE = Path("artifacts") / "malecns" / "viewer.html"


def collect_viewer_payload(sim) -> dict[str, object]:
    policy = getattr(sim.brain, "_experimental_connectome_policy", None)
    if policy is None:
        raise RuntimeError("malecns_connectome_policy was not attached to the brain.")
    graph = policy.graph
    layout = compute_layout(graph)
    index = graph.index_by_body
    edges = []
    for post, pre in zip(*np.nonzero(graph.weights)):
        edges.append(
            {
                "i": int(pre),
                "j": int(post),
                "pre": int(graph.body_ids[int(pre)]),
                "post": int(graph.body_ids[int(post)]),
                "weight": float(graph.weights[int(post), int(pre)]),
            }
        )
    neurons = []
    for i, body_id in enumerate(graph.body_ids.tolist()):
        neurons.append(
            {
                "body_id": int(body_id),
                "type": graph.types[i],
                "function": graph.official_functions[i],
                "role": layout.roles[i],
                "label": layout.labels[i],
                "x": float(layout.xyz[i, 0]),
                "y": float(layout.xyz[i, 1]),
                "z": float(layout.xyz[i, 2]),
            }
        )
    frames = list(getattr(policy, "frame_history", []) or [])
    if not frames:
        frames = [
            {
                "tick": 0,
                "activity": [0.0] * graph.n_neurons,
                "stim": [0.0] * graph.n_neurons,
                "channels": {},
                "action": "STAY",
                "winning_readout": {},
                "readout_scores": {},
            }
        ]
    return {
        "dataset": graph.dataset,
        "adjacency_status": graph.adjacency_status,
        "layout_status": layout.status,
        "layout_notes": layout.notes,
        "layout_axis_labels": list(layout.axis_labels),
        "official_position_count": layout.official_count,
        "mapping_status": "engineered_hypothesis",
        "mapping_table": mapping_table_records(),
        "neurons": neurons,
        "edges": edges,
        "frames": frames,
        "activity_cmax": max(
            0.35,
            max((max(frame.get("activity") or [0.0]) for frame in frames), default=0.0),
        ),
        "index_by_body": {str(key): value for key, value in index.items()},
    }


def write_viewer(
    *,
    ticks: int,
    seed: int,
    output: Path | None = None,
    reward_profile: str = "ecological",
) -> Path:
    sim = build_connectome_simulation(
        ticks=ticks,
        seed=seed,
        width=12,
        height=12,
        reward_profile=reward_profile,
    )
    sim.run_episode(0, training=False, sample=False, capture_trace=True)
    payload = collect_viewer_payload(sim)
    path = output or (_repo_root() / DEFAULT_VIEWER_RELATIVE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_viewer_html(payload), encoding="utf-8")
    sidecar = path.with_suffix(".json")
    sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Write an interactive 3D MaleCNS activity HUD for the experimental "
            "connectome policy. Not an official A0 acceptance run."
        )
    )
    parser.add_argument("--ticks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="HTML path (default: artifacts/malecns/viewer.html).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the HTML in a local browser after writing.",
    )
    parser.add_argument("--reward-profile", default="ecological")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    path = write_viewer(
        ticks=int(args.ticks),
        seed=int(args.seed),
        output=args.output,
        reward_profile=str(args.reward_profile),
    )
    print(f"wrote {path}")
    print("Experimental MaleCNS viewer only. No ecological PASS is claimed.")
    if args.open:
        webbrowser.open(path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
