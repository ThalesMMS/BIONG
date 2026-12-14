"""A bounded, training-only sensory novelty pilot (#314)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..continuous_survival import _is_shelter_role
from ..export import save_summary
from ..interfaces import MODULE_INTERFACE_BY_NAME
from ..world import ACTIONS, SpiderWorld
from .generalization import CASES, HELD_OUT, a0, frozen_trace, inputs, outcomes

CAP = 0.05
BUDGET = 480


def senses(obs):
    sensory = MODULE_INTERFACE_BY_NAME["sensory_cortex"].bind_values(obs["sensory"])
    sleep = MODULE_INTERFACE_BY_NAME["sleep_center"].bind_values(obs["sleep"])
    cues = [sensory["food_smell_" + key] for key in ("strength", "dx", "dy")]
    return np.clip(np.nan_to_num([*cues, sleep["on_shelter"]]), -1, 1)


class Predictor:
    def __init__(self):
        self.weights = np.zeros((len(ACTIONS), 4, 5))
        self.seen = set()

    def observe(self, before, action, after):
        # Quantization prevents tiny cue fluctuations from renewing the bonus.
        self.seen.add(tuple(np.rint(before * 4)))
        key = tuple(np.rint(after * 4))
        novel = key not in self.seen
        self.seen.add(key)
        x = np.append(before, 1.)
        weights = self.weights[ACTIONS.index(action)]
        error = after - weights @ x
        weights += 0.1 * np.outer(error, x) / (x @ x)
        if not novel or not action.startswith("MOVE_"):
            return 0.
        return min(CAP, CAP * float(np.mean(error ** 2)))


def train(arm, budget=BUDGET):
    brain = a0()
    predictor = None if arm == "baseline" else Predictor()
    steps = episodes = 0
    ecological = intrinsic = 0.
    while steps < budget:
        seed = 100 + episodes
        world = SpiderWorld(seed=seed, day_length=18, night_length=12, reward_profile="ecological")
        obs = inputs(world.reset(seed=seed + 997), 0)
        brain.reset_hidden_states()
        episodes += 1
        if predictor:
            predictor.seen.clear()
        for tick in range(60):
            decision = brain.act(obs, sample=True, training=True)
            following, reward, died, info = world.step(decision.action_idx)
            steps += 1
            terminal = died or steps == budget or tick == 59
            nxt = inputs(following, tick+1)
            bonus = 0.
            if predictor:
                signal = predictor.observe(senses(obs), info["executed_action"], senses(nxt))
                if arm == "curiosity":
                    bonus = signal
            brain.learn(decision, reward + bonus, nxt, terminal)
            ecological += reward
            intrinsic += bonus
            obs = nxt
            if terminal:
                break
    return brain, dict(steps=steps, episodes=episodes, ecological=ecological, intrinsic=intrinsic,
                       predictor_parameters=predictor.weights.size if predictor else 0)


def behavior(trace):
    actions = [r["executed_action"] for r in trace]
    positions = [r["position"] for r in trace]
    safe = True
    fed = False
    safe_returns = 0
    for row in trace:
        safe &= not row["predator_contact"]
        if _is_shelter_role(row["state"]["shelter_role"]):
            safe_returns += int(fed and safe)
            safe, fed = True, False
        else:
            fed |= bool(row["ate"])
    return dict(**outcomes(trace), cells=len(set(positions)), safe_fed_returns=safe_returns,
                first_meal=next((r["tick"] for r in trace if r["ate"]), None),
                repeated=sum(a == b for a, b in zip(actions, actions[1:])),
                repeated_turns=sum(a == b and a.startswith("ORIENT_") for a, b in zip(actions, actions[1:])),
                oscillations=sum(a == c and a != b for a, b, c in zip(positions, positions[1:], positions[2:])))


def run():
    result = {}
    for arm in ("baseline", "predictor", "curiosity"):
        brain, budget = train(arm)
        rows = {str(seed): {case: behavior(frozen_trace(brain, seed, case)) for case in CASES}
                for seed in HELD_OUT}
        result[arm] = dict(training=budget, evaluation=rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    save_summary(run(), parser.parse_args().output)
