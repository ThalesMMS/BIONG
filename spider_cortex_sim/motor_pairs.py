"""Training-only paired movement experiment for the feed-forward A0 policy (#308)."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from itertools import combinations

import numpy as np

from .bus import MessageBus
from .continuous_survival import _ASLEEP_PHASES, _is_shelter_role
from .observation_adapters import adapt_observation_contracts, observation_vectors_from_adapters
from .world import ACTIONS

HORIZON = 12
EVENTS = ("awakening", "post_meal")


def transitions(before: dict, after: dict, ate: bool) -> list[str]:
    events = []
    if (_is_shelter_role(before["shelter_role"]) and before["sleep_phase"] in _ASLEEP_PHASES
            and after["sleep_phase"] not in _ASLEEP_PHASES):
        events.append("awakening")
    if ate and not _is_shelter_role(after["shelter_role"]):
        events.append("post_meal")
    return events


def _rollout(sim, action: int, step: int, horizon: int, fed: bool) -> tuple[tuple, int]:
    # Only immutable configuration is shared. Its mapping proxies cannot be pickled.
    configs = (sim.world.noise_profile, sim.brain.config)
    world, brain = deepcopy((sim.world, sim.brain), {id(c): c for c in configs})
    bus = MessageBus()
    contacts = 0
    returned = False
    total = 0.0
    for offset in range(horizon):
        observation, reward, done, info = world.step(action)
        contacts += int(info["predator_contact"])
        total += reward
        fed |= bool(info["ate"]) and not world.on_shelter()
        returned |= fed and world.on_shelter()
        if done or offset + 1 == horizon:
            break
        tick = step + offset + 1
        bus.set_tick(tick)
        brain.set_direct_policy_event_clock(tick)
        adapters = adapt_observation_contracts(observation, tick=tick)
        inputs = observation_vectors_from_adapters(adapters)
        action = brain.act_inference(inputs, bus, sample=False).action_idx
    return (not done, -contacts, returned, fed, round(total, 6)), offset + 1


def preference_gradient(logits: np.ndarray, outcomes: dict[int, tuple]) -> tuple[np.ndarray, int]:
    """Mean gradient of softplus(loser logit - winner logit) over strict preferences."""
    gradient = np.zeros_like(logits)
    count = 0
    for a, b in combinations(outcomes, 2):
        if outcomes[a] == outcomes[b]:
            continue
        winner, loser = (a, b) if outcomes[a] > outcomes[b] else (b, a)
        weight = 1.0 / (1.0 + np.exp(logits[winner] - logits[loser]))
        gradient[winner] -= weight
        gradient[loser] += weight
        count += 1
    return gradient / max(count, 1), count


class MotorPairProbe:
    """Observe both arms, forking only the first actionable event of each kind per episode."""

    def __init__(self, *, train_pairs: bool):
        self.train_pairs = train_pairs
        self.episodes = self.steps = self.rollout_steps = self.pairs = self.updates = 0
        self.events = Counter()
        self.available = Counter()
        self.actions = []

    def begin_episode(self, brain):
        if brain.config.name != "true_monolithic_policy":
            raise ValueError("Motor pairs require the baseline true_monolithic_policy")
        self.episodes += 1
        self.seen = set()
        self.pending = []

    def observe(self, before, after, info):
        if self.actions and self.actions[-1].get("executed") is None:
            self.actions[-1]["executed"] = info["executed_action"]
        self.steps += 1
        self.pending = transitions(before, after, info["ate"])
        self.events.update(self.pending)

    def gradient(self, sim, decision, meta, step, remaining):
        new = [event for event in self.pending if event not in self.seen]
        if not new:
            return None
        self.available.update(new)
        self.seen.update(new)
        logits = decision.total_logits_without_reflex
        raw = int(np.argmax(logits))
        self.actions.append({
            "episode": self.episodes, "tick": step, "events": new,
            "raw": ACTIONS[raw], "sampled": ACTIONS[decision.action_idx],
        })
        if not self.train_pairs:
            return None

        # Include the preferred turn if it competes with legal moves and STAY.
        local = meta["local_affordances"]
        outcomes = {}
        for index, name in enumerate(ACTIONS):
            if name.startswith("ORIENT_"):
                if index != raw:
                    continue
            elif local[name]["blocked"]:
                continue
            score, steps = _rollout(sim, index, step, min(HORIZON, remaining), "post_meal" in self.pending)
            self.rollout_steps += steps
            outcomes[index] = score
        gradient, count = preference_gradient(logits, outcomes)
        self.pairs += count
        if not count:
            return None
        self.updates += 1
        return gradient
