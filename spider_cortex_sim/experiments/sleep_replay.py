"""A matched, streaming A0 replay pilot with a fixed behavior policy (#313)."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path
from random import Random

from ..continuous_survival import _ASLEEP_PHASES, _is_shelter_role, post_rest_cycle_evidence
from ..export import save_summary
from ..scenarios import get_scenario
from ..world import ACTIONS, SpiderWorld
from .generalization import HELD_OUT, a0, frozen_trace, inputs, outcomes

# Calibration worlds where the frozen actor reached both phases after 20 steps.
PAIRED = (21, 24)


class Replay:
    def __init__(self, seed, arm):
        self.memory = deque(maxlen=16)
        self.phase = "DEEP_SLEEP" if arm == "sleep" else "AWAKE"
        self.arm = arm
        self.seed = seed
        self.pending = None
        self.source_tick = self.update_tick = None

    def observe(self, tick, phase, transition):
        # Commit to the same earlier experience before either update window opens.
        if tick == 20 and self.seed in PAIRED:
            self.source_tick, self.pending = Random(self.seed).choice(self.memory)
        self.memory.append((tick, transition))
        if self.pending is not None and phase == self.phase:
            self.update_tick = tick
            selected, self.pending = self.pending, None
            return transition if self.arm == "online" else selected
        return None


def update(brain, experience):
    observation, action, reward, following, terminal = experience
    # A0 is feed-forward. Rebuild its activation cache at the current weights.
    decision = brain.act(observation, training=True, sample=False)
    decision.action_idx = action
    brain.learn(decision, reward, following, terminal)


def train():
    actor = a0()
    learners = {name: a0() for name in ("online", "awake", "sleep")}
    log = []
    episodes = [(27, "visual_hunter_open_field"), (27, "olfactory_ambush")]
    episodes.extend((seed, None) for seed in range(21, 27))
    for seed, scenario in episodes:
        world = SpiderWorld(seed=seed, day_length=18, night_length=12, reward_profile="ecological")
        raw = world.reset(seed=seed+997)
        limit = 65
        if scenario:
            spec = get_scenario(scenario)
            spec.setup(world)
            limit = spec.max_steps
            raw = world.observe()
        obs = inputs(raw, 0)
        actor.reset_hidden_states()
        plans = {name: Replay(seed, name) for name in learners}
        for brain in learners.values():
            brain.reset_hidden_states()
        events = Counter()
        for tick in range(limit):
            phase = world.state.sleep_phase
            inside = world.on_shelter()
            action = actor.act_inference(obs, sample=False).action_idx
            raw, reward, died, info = world.step(action)
            nxt = inputs(raw, tick+1)
            terminal = died or tick + 1 == limit
            experience = (obs, ACTIONS.index(info["executed_action"]), reward, nxt, terminal)
            events["deep_steps"] += int(phase == "DEEP_SLEEP")
            events["escapes"] += int(info["predator_escape"])
            events["harm"] += int(info["predator_contact"] or info["pain"] > 0)
            events["returns"] += int(not inside and world.on_shelter())
            events["outside_moves_without_meal"] += int(
                not world.on_shelter() and info["executed_action"].startswith("MOVE_") and not info["ate"])
            for name, learner in learners.items():
                update(learner, experience)
                extra = plans[name].observe(tick, phase, experience)
                if extra is not None:
                    update(learner, extra)
            obs = nxt
            if terminal:
                break
        log.append(dict(seed=seed, scenario=scenario, steps=tick+1, events=dict(events), source=plans["awake"].source_tick,
                        extra_updates={k: plan.update_tick for k, plan in plans.items()}))
    return learners, log


def excursion(trace):
    """First excursion after actual awakening, including unsafe or incomplete returns."""
    wake = post_rest_cycle_evidence(trace)["post_rest_completion_tick"]
    if wake is None:
        return None
    outside = False
    contacts = meals = 0
    for row in trace[wake:]:
        sheltered = _is_shelter_role(row["state"]["shelter_role"])
        outside |= not sheltered
        if outside:
            contacts += int(row["predator_contact"])
            meals += int(row["ate"])
            if sheltered:
                return dict(meals=meals, contacts=contacts, safe_return=contacts == 0)
    return dict(meals=meals, contacts=contacts, safe_return=False) if outside else None


def run():
    learners, log = train()
    steps = sum(r["steps"] for r in log)
    extra = {k: sum(r["extra_updates"][k] is not None for r in log) for k in learners}
    rows = []
    for seed in HELD_OUT:
        for name, learner in learners.items():
            trace = frozen_trace(learner, seed, "reference")
            metrics = outcomes(trace)
            metrics["asleep"] = sum(r["state"]["sleep_phase"] in _ASLEEP_PHASES for r in trace)
            if name == "online":
                reference = metrics
            rows.append(dict(seed=seed, arm=name, metrics=metrics, next_excursion=excursion(trace),
                             delta={k: v-reference[k] for k, v in metrics.items() if k != "missing"}))
    return dict(training=log, shared_steps=steps, optimizer_updates={k: steps+v for k, v in extra.items()},
                matched=len(set(extra.values())) == 1, held_out=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    save_summary(run(), parser.parse_args().output)
