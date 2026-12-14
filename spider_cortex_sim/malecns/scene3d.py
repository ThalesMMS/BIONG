"""CLI for the experimental MaleCNS-driven 3D ecology scene."""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path
from typing import Any, Mapping

from .cli import build_connectome_simulation
from .graph import _repo_root
from .scene3d_html import render_scene3d_html
from ..maps import BLOCKED, CLUTTER, NARROW
from ..world import ACTIONS

DEFAULT_SCENE_RELATIVE = Path("artifacts") / "malecns" / "scene3d.html"


def snapshot_static_map(world: Any) -> dict[str, object]:
    cells: list[dict[str, object]] = []
    for y in range(int(world.height)):
        for x in range(int(world.width)):
            pos = (x, y)
            if pos in world.blocked_cells:
                kind = "blocked"
            elif pos in world.shelter_deep_cells:
                kind = "shelter_deep"
            elif pos in world.shelter_interior_cells:
                kind = "shelter_interior"
            elif pos in world.shelter_entrance_cells:
                kind = "shelter_entrance"
            else:
                terrain = world.terrain_at(pos)
                if terrain == BLOCKED:
                    kind = "blocked"
                elif terrain == CLUTTER:
                    kind = "clutter"
                elif terrain == NARROW:
                    kind = "narrow"
                else:
                    kind = "open"
            cells.append({"x": x, "y": y, "kind": kind})
    return {
        "width": int(world.width),
        "height": int(world.height),
        "map_template": str(world.map_template_name),
        "cells": cells,
    }


def _action_name(item: Mapping[str, Any]) -> str:
    action = item.get("executed_action") or item.get("action") or "STAY"
    if isinstance(action, int):
        if 0 <= action < len(ACTIONS):
            return str(ACTIONS[action])
    return str(action)


def _neural_strip(policy: Any, tick: int) -> dict[str, object]:
    history = list(getattr(policy, "frame_history", []) or [])
    if tick < 0 or tick >= len(history):
        return {}
    frame = history[tick]
    activity = list(frame.get("activity") or [])
    graph = getattr(policy, "graph", None)
    ranked: list[dict[str, object]] = []
    if graph is not None and activity:
        order = sorted(range(len(activity)), key=lambda i: abs(float(activity[i])), reverse=True)
        for idx in order[:4]:
            ranked.append(
                {
                    "type": graph.types[idx],
                    "body_id": int(graph.body_ids[idx]),
                    "activity": float(activity[idx]),
                }
            )
    return {
        "action": frame.get("action"),
        "winning_readout": frame.get("winning_readout") or {},
        "channels": frame.get("channels") or {},
        "top_active": ranked,
    }


def collect_scene_payload(sim: Any, trace: list[Mapping[str, Any]]) -> dict[str, object]:
    policy = getattr(sim.brain, "_experimental_connectome_policy", None)
    frames: list[dict[str, object]] = []
    episode_reward = 0.0
    previous_episode = None
    for item in trace:
        state = dict(item.get("state") or {})
        tick = int(item.get("tick") or 0)
        episode = item.get("episode", 0)
        if episode != previous_episode:
            episode_reward = 0.0
        previous_episode = episode
        reward = float(item.get("reward") or 0.0)
        episode_reward += reward
        messages = list(item.get("messages") or [])
        selection = next((row.get("payload") or {} for row in reversed(messages)
                          if row.get("topic") == "action.selection"), {})
        diagnostics = dict(selection.get("malecns") or {})
        learning = next((row.get("payload") or {} for row in reversed(messages)
                         if row.get("topic") == "td_update"), diagnostics.get("learning") or {})
        next_observation = item.get("next_observation") or {}
        observation = next_observation or item.get("observation") or {}
        observation_meta = observation.get("meta") or next((
            (row.get("payload") or {}).get("meta") or {} for row in messages
            if row.get("topic") == "observation"
        ), {})
        predators = []
        for predator in state.get("predators") or []:
            predators.append(
                {
                    "x": int(predator.get("x", 0)),
                    "y": int(predator.get("y", 0)),
                    "mode": str(predator.get("mode") or "PATROL"),
                }
            )
        if not predators:
            predators.append(
                {
                    "x": int(state.get("lizard_x") or 0),
                    "y": int(state.get("lizard_y") or 0),
                    "mode": str(state.get("lizard_mode") or "PATROL"),
                }
            )
        frames.append(
            {
                "tick": tick,
                "decision_tick": tick,
                "world_tick": state.get("tick"),
                "episode": episode,
                "action": _action_name(item),
                "spider": {
                    "x": int(state.get("x") or 0),
                    "y": int(state.get("y") or 0),
                    "heading_dx": int(state.get("heading_dx") or 0),
                    "heading_dy": int(state.get("heading_dy") or 0),
                },
                "predators": predators,
                "food": [list(pos) for pos in (state.get("food_positions") or [])],
                "night": bool(state.get("is_night")),
                "hunger": float(state.get("hunger") or 0.0),
                "fatigue": float(state.get("fatigue") or 0.0),
                "health": float(state.get("health") or 0.0),
                "sleep_debt": float(state.get("sleep_debt") or 0.0),
                "shelter_role": str(state.get("shelter_role") or "outside"),
                "predator_smell": float(state.get("predator_smell_strength") or 0.0),
                "ate": bool(item.get("ate")),
                "predator_contact": bool(item.get("predator_contact")),
                "neural": _neural_strip(policy, tick) if policy is not None else {},
                "state": state,
                "reward": reward,
                "episode_reward": episode_reward,
                "reward_components": dict(item.get("reward_components") or {}),
                "decision": {
                    "actions": list(ACTIONS),
                    "policy": selection.get("policy") or [],
                    "logits": selection.get("direct_policy_logits") or [],
                    "selected_action": selection.get("selected_action"),
                    "executed_action": _action_name(item),
                    "selected_option": selection.get("selected_option"),
                },
                "diagnostics": diagnostics,
                "learning": learning,
                "observation": {"meta": observation_meta,
                                "tick": state.get("tick") if next_observation else tick},
                "events": list(item.get("event_log") or []),
                "messages": messages,
                "done": bool(item.get("done")),
            }
        )
    graph = getattr(policy, "graph", None)
    return {
        "policy": "malecns_connectome_policy",
        "experimental": True,
        "ecological_pass_claimed": False,
        "map": snapshot_static_map(sim.world),
        "frames": frames,
        "seed": int(getattr(sim, "seed", 0)),
        "settings": {
            "training": False, "sample": False,
            "learning_rate": float(policy.learning_rate) if policy is not None else None,
            "exploration": float(policy.exploration) if policy is not None else None,
            "max_steps": int(sim.max_steps), "food_count": int(sim.world.food_count),
            "day_length": int(sim.world.day_length), "night_length": int(sim.world.night_length),
            "seed": int(sim.seed),
        },
        "connectome": {
            "dataset": graph.dataset, "source": graph.source,
            "adjacency_status": graph.adjacency_status,
            "n_neurons": graph.n_neurons, "n_edges": int((graph.weights != 0).sum()),
        } if graph is not None else {},
    }


def write_scene3d(
    *,
    ticks: int,
    seed: int,
    output: Path | None = None,
    reward_profile: str = "ecological",
    width: int = 12,
    height: int = 12,
    checkpoint: Path | None = None,
) -> Path:
    sim = build_connectome_simulation(
        ticks=ticks,
        seed=seed,
        width=width,
        height=height,
        reward_profile=reward_profile,
    )
    if checkpoint is not None:
        sim.brain._experimental_connectome_policy.load(checkpoint)
    _stats, trace = sim.run_episode(0, training=False, sample=False, capture_trace=True, debug_trace=True)
    payload = collect_scene_payload(sim, trace)
    path = output or (_repo_root() / DEFAULT_SCENE_RELATIVE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_scene3d_html(payload), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Write an interactive 3D ecology scene driven by "
            "malecns_connectome_policy. Not an official A0 acceptance run."
        )
    )
    parser.add_argument("--ticks", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--height", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="HTML path (default: artifacts/malecns/scene3d.html).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the HTML in a local browser after writing.",
    )
    parser.add_argument("--reward-profile", default="ecological")
    parser.add_argument("--serve", action="store_true", help="Run the local interactive learning session.")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port for --serve.")
    parser.add_argument("--episode-steps", type=int, default=600, help="Maximum steps per live episode.")
    parser.add_argument("--checkpoint", type=Path, help="Load a compatible MaleCNS .npz or checkpoint directory.")
    parser.add_argument("--compare-checkpoint", type=Path, help="Second frozen MaleCNS readout for /compare in live mode.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.serve:
        from .live import serve_scene3d

        serve_scene3d(
            seed=int(args.seed), width=int(args.width), height=int(args.height),
            reward_profile=str(args.reward_profile), max_steps=int(args.episode_steps),
            port=int(args.port), open_browser=bool(args.open),
            checkpoint=args.checkpoint, compare_checkpoint=args.compare_checkpoint,
        )
        return 0
    path = write_scene3d(
        ticks=int(args.ticks),
        seed=int(args.seed),
        output=args.output,
        reward_profile=str(args.reward_profile),
        width=int(args.width),
        height=int(args.height),
        checkpoint=args.checkpoint,
    )
    print(f"wrote {path}")
    print("Experimental MaleCNS ecology scene only. No ecological PASS is claimed.")
    if args.open:
        webbrowser.open(path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
