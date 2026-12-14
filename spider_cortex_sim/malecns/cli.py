"""Smoke-demo a few ticks of the experimental MaleCNS connectome policy."""

from __future__ import annotations

import argparse
import json

from ..ablations import resolve_ablation_configs
from ..simulation import SpiderSimulation
from ..world import ACTIONS
from .constants import MALECNS_CONNECTOME_POLICY_NAME
from .mapping import mapping_table_records


def build_connectome_simulation(
    *,
    ticks: int,
    seed: int,
    width: int = 12,
    height: int = 12,
    reward_profile: str = "ecological",
) -> SpiderSimulation:
    config = resolve_ablation_configs([MALECNS_CONNECTOME_POLICY_NAME])[0]
    return SpiderSimulation(
        width=width,
        height=height,
        food_count=4,
        day_length=18,
        night_length=12,
        max_steps=int(ticks),
        seed=int(seed),
        reward_profile=reward_profile,
        map_template="central_burrow",
        brain_config=config,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Experimental MaleCNS connectome smoke demo. "
            "Not an official A0 / continuous_survival_canonical acceptance run."
        )
    )
    parser.add_argument("--ticks", type=int, default=8, help="Episode length in ticks.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--height", type=int, default=12)
    parser.add_argument(
        "--reward-profile",
        default="ecological",
        help="World reward profile (demo only; no ecological PASS is claimed).",
    )
    parser.add_argument(
        "--print-mapping",
        action="store_true",
        help="Print the auditable engineered mapping table and exit.",
    )
    return parser


def run_smoke(
    *,
    ticks: int,
    seed: int,
    width: int,
    height: int,
    reward_profile: str,
) -> dict[str, object]:
    sim = build_connectome_simulation(
        ticks=ticks,
        seed=seed,
        width=width,
        height=height,
        reward_profile=reward_profile,
    )
    stats, trace = sim.run_episode(
        0,
        training=False,
        sample=False,
        capture_trace=True,
        debug_trace=False,
    )
    policy = getattr(sim.brain, "_experimental_connectome_policy", None)
    diagnostics = []
    for item in trace:
        action = item.get("executed_action") or item.get("action")
        if isinstance(action, int):
            action = ACTIONS[action] if 0 <= action < len(ACTIONS) else str(action)
        neuron_action = None
        for message in item.get("messages") or []:
            payload = message.get("payload") or {}
            malecns = payload.get("malecns")
            if malecns:
                neuron_action = malecns.get("winning_readout")
                break
        diagnostics.append(
            {
                "tick": item.get("tick"),
                "action": action,
                "winning_readout": neuron_action,
            }
        )
    last = getattr(policy, "last_diagnostics", {}) if policy is not None else {}
    return {
        "policy": MALECNS_CONNECTOME_POLICY_NAME,
        "experimental": True,
        "ecological_pass_claimed": False,
        "ticks": int(ticks),
        "seed": int(seed),
        "actions": [row["action"] for row in diagnostics],
        "tick_diagnostics": diagnostics,
        "last_neuron_to_action": last,
        "episode_stats": {
            "food_eaten": getattr(stats, "food_eaten", None),
            "steps": getattr(stats, "steps", None),
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_mapping:
        print(json.dumps(mapping_table_records(), indent=2))
        return 0
    report = run_smoke(
        ticks=int(args.ticks),
        seed=int(args.seed),
        width=int(args.width),
        height=int(args.height),
        reward_profile=str(args.reward_profile),
    )
    print(json.dumps(report, indent=2, default=str))
    print(
        "Experimental MaleCNS smoke only. "
        "Wiring map ≠ uploaded mind; spider body ≠ fly body; no ecological PASS."
    )
    return 0
