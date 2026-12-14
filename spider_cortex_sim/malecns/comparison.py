"""Frozen, repeatable MaleCNS branches for the loopback viewer."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from ..export import jsonify
from ..observation_adapters import adapt_observation_contracts, observation_vectors_from_adapters
from ..world import ACTIONS, SpiderWorld
from .graph import MaleCNSGraph
from .scene3d import snapshot_static_map


class _ComparisonGraph(MaleCNSGraph):
    """Clamp selected cells throughout every propagation hop of an intervention."""

    muted = ()

    def step(self, stim, **kwargs):
        if not self.muted:
            return super().step(stim, **kwargs)
        indices = list(self.muted)
        original = self.weights[indices].copy()
        stim = stim.copy()
        self.activity[indices] = 0.
        stim[indices] = 0.
        self.weights[indices] = 0.
        try:
            return super().step(stim, **kwargs)
        finally:
            self.weights[indices] = original


def _identity(policy, checkpoint):
    return {
        "checkpoint": str(checkpoint) if checkpoint else None,
        "readout_sha256": sha256(policy.readout_weights.tobytes()).hexdigest(),
        "graph_fingerprint": policy._graph_fingerprint(),
    }


class Comparison:
    def __init__(self, session, checkpoint: Path | None, alternative: Path | None):
        w = session.sim.world
        self.settings = dict(seed=session.sim.seed, width=w.width, height=w.height, day_length=w.day_length,
                             night_length=w.night_length, reward_profile=w.reward_profile, food_count=w.food_count)
        self.limit = session.sim.max_steps
        self.left = deepcopy(session.policy)
        self.right = deepcopy(self.left)
        if alternative:
            self.right.load(alternative)
        self.identities = [_identity(self.left, checkpoint), _identity(self.right, alternative or checkpoint)]

    def _record(self, original, branch):
        p = deepcopy(original)
        p.graph = _ComparisonGraph(**vars(p.graph))
        p.reset()
        w = SpiderWorld(**self.settings)
        obs = w.reset(seed=w.seed+997)
        frames = []
        muted = [p.graph.index_by_body[body] for body in branch["bodies"]]
        for tick in range(self.limit):
            active = branch["tick"] <= tick < branch["tick"] + branch["duration"]
            p.graph.muted = muted if active else ()
            vectors = observation_vectors_from_adapters(adapt_observation_contracts(obs, tick=tick))
            choice = p.act(vectors, training=False, sample=False)
            intended = ACTIONS[choice.action_idx]
            executed = branch["action"] if active and branch["action"] else intended
            obs, reward, died, info = w.step(ACTIONS.index(executed))
            s = w.state
            frames.append({
                "tick": tick, "active": active, "preference": intended, "helper": None,
                "action": info["executed_action"], "reward": reward, "events": [e["name"] for e in info["event_log"]],
                "spider": dict(x=s.x, y=s.y, heading_dx=s.heading_dx, heading_dy=s.heading_dy),
                "predators": [dict(x=l.x, y=l.y, mode=l.mode) for l in w.predators],
                "night": w.is_night(), "food": list(w.food_positions),
                "health": s.health, "hunger": s.hunger, "fatigue": s.fatigue, "sleep": s.sleep_phase,
                "meals": s.food_eaten, "contacts": s.predator_contacts, "ate": info["ate"],
                "activity": p.frame_history[-1]["activity"], "death": died,
            })
            if died:
                break
        return frames, snapshot_static_map(w)

    def run(self, command):
        tick = command.get("tick", 0)
        action = command.get("action")
        bodies = command.get("bodies", [])
        duration = command.get("duration", 1)
        if type(tick) is not int or not 0 <= tick < self.limit:
            raise ValueError("Passo inválido")
        if not isinstance(bodies, list) or any(type(b) is not int or b not in self.right.graph.index_by_body for b in bodies):
            raise ValueError("Neurônio desconhecido")
        if action is not None and (action not in ACTIONS or bodies):
            raise ValueError("Escolha uma ação ou neurônios")
        if type(duration) is not int or not 1 <= duration <= self.limit - tick:
            raise ValueError("Duração inválida")
        unchanged = dict(tick=0, duration=0, bodies=[], action=None)
        branch = dict(tick=tick, duration=1 if action else duration, bodies=bodies, action=action) if action or bodies else unchanged
        left, layout = self._record(self.left, unchanged)
        right, _ = self._record(self.right, branch)
        if tick >= len(right):
            raise ValueError("A execução B já terminou nesse passo")
        first = next((a["tick"] for a, b in zip(left, right) if a["action"] != b["action"]), None)
        return jsonify({
            "map": layout, "left": left, "right": right, "divergence": first,
            "metadata": {"world": self.settings, "reset_seed": self.settings["seed"]+997, "limit": self.limit,
                         "policies": self.identities, "intervention": branch, "actions": list(ACTIONS),
                         "body_ids": self.left.graph.body_ids.tolist(), "learning": False, "sampling": False},
        })
