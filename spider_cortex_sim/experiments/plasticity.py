"""Paired MaleCNS plasticity pilot. All graph modifications live in private copies."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from ..export import save_summary
from ..malecns.policy import MaleCNSConnectomePolicy
from ..world import SpiderWorld
from .generalization import inputs
from .malecns import CANDIDATES, ROOT, SETTINGS, TEST, VALIDATION, evaluate, metadata, policy

SUBSET = 64
REWIRE_SEED = 315


def rewire(graph, seed=REWIRE_SEED):
    """Swap sources of directed edges. Each weight stays with its target."""
    weights = graph.weights.copy()
    edges = np.argwhere(weights != 0)
    rng = np.random.default_rng(seed)
    for i, j in rng.integers(len(edges), size=(10*len(edges), 2)):
        a, x = edges[i]
        b, y = edges[j]
        if a == y or b == x or weights[a, y] or weights[b, x]:
            continue
        weights[a, y], weights[b, x] = weights[a, x], weights[b, y]
        weights[a, x] = weights[b, y] = 0
        edges[i, 1], edges[j, 1] = y, x
    return replace(graph, weights=weights, activity=np.zeros_like(graph.activity),
                   dataset=f"synthetic-degree-control-{seed}", source="synthetic", adjacency_status="synthetic")


class PlasticPolicy(MaleCNSConnectomePolicy):
    """Reward-modulated coactivity on a deterministic subset of existing edges."""

    def __init__(self, graph, modulated):
        super().__init__(replace(graph, weights=graph.weights.copy(), activity=np.zeros_like(graph.activity)), **SETTINGS)
        self.mode = "modulated" if modulated else "plastic"
        self.base_id = super()._graph_fingerprint()
        post, pre = np.nonzero(graph.weights)
        selected = np.argsort(-graph.weights[post, pre], kind="stable")[:SUBSET]
        self.edges = post[selected], pre[selected]
        self.original = graph.weights[self.edges].copy()

    def _graph_fingerprint(self):
        return self.base_id + ":" + self.mode + ":v1"

    def act(self, *args, **kwargs):
        self.previous = self.graph.activity[self.edges[1]].copy()
        return super().act(*args, **kwargs)

    def learn(self, *args, **kwargs):
        stats = super().learn(*args, **kwargs)
        if stats["updated"]:
            gain = 1.
            if self.mode == "modulated":
                c = self.last_diagnostics["channels"]
                threat = max(c["visual_predator_threat"], c["olfactory_predator_threat"])
                gain = np.clip(1 + 0.5 * (c["hunger"] + threat - c["fatigue"]), 0.5, 2.)
            delta = 0.01 * gain * self.last_td_error * self.previous * self.graph.activity[self.edges[0]]
            self.graph.weights[self.edges] = np.clip(
                self.graph.weights[self.edges] + delta, 0.75*self.original, 1.25*self.original)
        return stats

    def save(self, path):
        path = super().save(path)
        # The sidecar binds learned deltas to these exact readout bytes.
        np.savez(path.with_suffix(".edges.npz"), edges=self.edges,
                 delta=self.graph.weights[self.edges]-self.original, digest=sha256(path.read_bytes()).hexdigest())
        return path

    def load(self, path):
        path = self._checkpoint_path(path)
        with np.load(path.with_suffix(".edges.npz"), allow_pickle=False) as saved:
            delta = saved["delta"]
            if (str(saved["digest"]) != sha256(path.read_bytes()).hexdigest()
                    or not np.array_equal(saved["edges"], self.edges) or delta.shape != self.original.shape
                    or not np.isfinite(delta).all() or np.any(abs(delta) > self.original*0.25 + 1e-12)):
                raise ValueError("Invalid plasticity checkpoint")
        super().load(path)
        self.graph.weights[self.edges] = self.original + delta
        return path


def policies():
    graph = policy().graph
    arms = {}
    for source, g in (("retained", graph), ("synthetic", rewire(graph))):
        arms[source+"_readout"] = MaleCNSConnectomePolicy(g, **SETTINGS)
        for modulated in (False, True):
            p = PlasticPolicy(g, modulated)
            arms[source+"_"+p.mode] = p
    return arms


def matched_episode(arms, index, sample, horizon):
    """End all training rollouts at the first death, truncating the other arms."""
    worlds, obs = {}, {}
    for key, p in arms.items():
        w = worlds[key] = SpiderWorld(seed=7, day_length=18, night_length=12, reward_profile="ecological")
        obs[key] = inputs(w.reset(seed=7+997*(index+1)), 0)
        p.reset()
    for tick in range(horizon):
        transitions = {}
        for key, p in arms.items():
            decision = p.act(obs[key], training=True, sample=sample)
            raw, reward, died, _ = worlds[key].step(decision.action_idx)
            obs[key] = inputs(raw, tick+1)
            transitions[key] = decision, reward, died
        terminal = tick+1 == horizon or any(t[2] for t in transitions.values())
        for key, (decision, reward, died) in transitions.items():
            arms[key].learn(decision, reward, obs[key], terminal, terminated=died)
        if terminal:
            return tick + 1


def run(sample, smoke, root):
    start = perf_counter()
    report = metadata(smoke)
    arms = policies()
    horizon = report["horizon"]
    checkpoints = (2,) if smoke else CANDIDATES
    initial = {k: evaluate(p, VALIDATION, horizon) for k, p in arms.items()}
    candidates = {k: [] for k in arms}
    steps = 0
    for index in range(checkpoints[-1]):
        steps += matched_episode(arms, index, sample, horizon)
        if index+1 in checkpoints:
            print("episode", index+1, "steps", steps, flush=True)
            for k, p in arms.items():
                path = p.save(root / k / str(index+1))
                score = evaluate(p, VALIDATION, horizon)
                qualifies = all(score[m] > initial[k][m] for m in ("mean_ticks", "meals"))
                candidates[k].append(dict(episode=index+1, qualifies=qualifies, ticks=score["mean_ticks"],
                                          meals=score["meals"], sha256=sha256(path.read_bytes()).hexdigest()))
    results = {}
    for k, p in arms.items():
        passed = [r for r in candidates[k] if r["qualifies"]]
        best = max(passed, key=lambda r: (r["ticks"], r["meals"])) if passed else candidates[k][-1]
        p.load(root / k / str(best["episode"]))
        record = dict(candidates=candidates[k], selected=best["episode"], final_fallback=not passed,
                      graph_id=p._graph_fingerprint(), readout_parameters=p.readout_weights.size,
                      evaluation=evaluate(p, TEST, horizon))
        if isinstance(p, PlasticPolicy):
            record["edges_post_pre"] = np.column_stack(p.edges).tolist()
            record["delta_norm"] = float(np.linalg.norm(p.graph.weights[p.edges] - p.original))
        results[k] = record
    return dict(**report, sample=sample, rewire_seed=REWIRE_SEED, steps_per_arm=steps,
                arms=results, seconds=round(perf_counter()-start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    directory = ROOT / "artifacts/malecns/plasticity" / ("sampled" if args.sample else "greedy")
    if args.smoke:
        directory /= "smoke"
    save_summary(run(args.sample, args.smoke, directory), directory / "report.json")
