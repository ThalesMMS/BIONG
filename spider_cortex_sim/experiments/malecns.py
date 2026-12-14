"""Reproduce the post-termination MaleCNS comparison using the bundled graph."""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from ..export import save_summary
from ..malecns.graph import BUNDLED_RELATIVE, load_graph
from ..malecns.policy import MaleCNSConnectomePolicy
from ..world import SpiderWorld
from .generalization import inputs

ROOT = Path(__file__).resolve().parents[2]
VALIDATION = range(401, 406)
TEST = range(501, 511)
CANDIDATES = (25, 75, 150, 300)
SETTINGS = dict(learning_rate=0.05, exploration=0.7, survival_reward=0.5, seed=7)


def policy():
    return MaleCNSConnectomePolicy(load_graph(ROOT / BUNDLED_RELATIVE), **SETTINGS)


def episode(p, seed, index=0, *, training=False, sample=False, horizon=600):
    w = SpiderWorld(seed=seed, day_length=18, night_length=12, reward_profile="ecological")
    obs = w.reset(seed=seed + 997 * (index + 1))
    p.reset()
    previous = None
    repeated = rest = excursions = 0
    fed = False
    vectors = inputs(obs, 0)
    for tick in range(horizon):
        decision = p.act(vectors, training=training, sample=sample)
        obs, reward, died, info = w.step(decision.action_idx)
        terminal = died or tick + 1 == horizon
        if not terminal or training:
            vectors = inputs(obs, tick + 1)
        if training:
            result = p.learn(decision, reward, vectors, terminal, terminated=died)
            if terminal and (result["next_value"] or (died and result["alive_bonus"])):
                raise RuntimeError("Invalid terminal learning target")
        action = info["executed_action"]
        repeated += int(action.startswith("ORIENT_") and previous == action)
        previous = action
        rest += int(info["slept"])
        if w.on_shelter():
            excursions += int(fed)
            fed = False
        elif info["ate"]:
            fed = True
        if terminal:
            break
    return dict(seed=seed, ticks=tick+1, meals=w.state.food_eaten, rest=rest,
                repeated_turns=repeated, contacts=w.state.predator_contacts,
                fed_returns=excursions, survived=not died)


def evaluate(p, seeds, horizon):
    before = (p.readout_weights.copy(), p.graph.weights.copy(), p.learning_updates)
    rows = [episode(p, seed, horizon=horizon) for seed in seeds]
    if (not np.array_equal(before[0], p.readout_weights) or not np.array_equal(before[1], p.graph.weights)
            or before[2] != p.learning_updates):
        raise RuntimeError("Frozen evaluation mutated policy")
    return {"mean_ticks": mean(row["ticks"] for row in rows), "meals": sum(row["meals"] for row in rows),
            "survivors": sum(row["survived"] for row in rows), "rows": rows}


def run_arm(p, directory, sample, smoke):
    start = perf_counter()
    candidates = (2,) if smoke else CANDIDATES
    horizon = 12 if smoke else 600
    validation = evaluate(p, VALIDATION, horizon)
    initial = evaluate(p, TEST, horizon)
    records = []
    for index in range(candidates[-1]):
        episode(p, 7, index, training=True, sample=sample, horizon=horizon)
        number = index + 1
        if number in candidates:
            path = p.save(directory / str(number))
            score = evaluate(p, VALIDATION, horizon)
            records.append({"episode": number, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "ticks": score["mean_ticks"], "meals": score["meals"],
                            "qualifies": score["mean_ticks"] > validation["mean_ticks"]
                            and score["meals"] > validation["meals"]})
    updates = p.learning_updates
    passed = [r for r in records if r["qualifies"]]
    chosen = max(passed, key=lambda r: (r["ticks"], r["meals"])) if passed else records[-1]
    p.load(directory / str(chosen["episode"]))
    test = evaluate(p, TEST, horizon)
    return {"untrained": initial, "validation_baseline": {k: v for k, v in validation.items() if k != "rows"},
            "checkpoints": records, "selected": chosen["episode"], "final_fallback": not passed,
            "training_updates": updates, "evaluation": test, "seconds": round(perf_counter()-start, 3)}


def metadata(smoke):
    return {
        "revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                   text=True).stdout.strip() or "unversioned",
        "python": platform.python_version(), "dependencies": {k: version(k) for k in ("numpy", "pygame-ce", "defusedxml")},
        "policy": SETTINGS, "smoke": smoke, "horizon": 12 if smoke else 600,
        "validation": list(VALIDATION), "test": list(TEST), "graph": policy()._graph_fingerprint(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = ROOT / "artifacts/malecns/post-termination-evaluation" / ("smoke" if args.smoke else "rerun")
    report = metadata(args.smoke)
    for name in ("sampled", "greedy"):
        arm = run_arm(policy(), root / name, name == "sampled", args.smoke)
        report[name] = arm
        print(name, arm["training_updates"], arm["evaluation"]["mean_ticks"], arm["evaluation"]["meals"], flush=True)
    save_summary(report, root / "report.json")


if __name__ == "__main__":
    main()
