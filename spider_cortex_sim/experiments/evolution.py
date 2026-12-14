"""Budget-matched evolution, random search and lifetime learning on A0 (#317)."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ..export import save_summary
from ..world import ACTIONS
from .curiosity import behavior
from .generalization import CASES, HELD_OUT, a0, frozen_trace, inputs, make_world

POPULATION = 4
GENERATIONS = 3
STEPS = 90
SEEDS = (81, 82, 83)
METHODS = ("evolution", "random", "lifetime")
BOUND = 6.
MUTATION = 2.


def mutate(parent, rng):
    return np.clip(parent + rng.uniform(-MUTATION, MUTATION, len(parent)), -BOUND, BOUND)


def fitness(row):
    return (12*row["cycle"] + 4*row["safe_fed_returns"] + min(3, row["meals"])
            + row["longest"]/row["steps"] - 2*row["contacts"] - 3*row["deaths"] - row["inactive"])


def trial(brain, seed, learning, budget):
    if seed in HELD_OUT:
        raise ValueError("Held-out seed cannot be used for selection")
    steps = inactive = longest = meals = contacts = returns = deaths = 0
    cycle = False
    while steps < budget:
        world = make_world(seed, "reference")
        brain.reset_hidden_states()
        obs = inputs(world.observe(), 0)
        trace = []
        while steps < budget:
            tick = len(trace)
            brain.set_direct_policy_event_clock(tick)
            decision = brain.act(obs, sample=learning, training=learning)
            before = world.spider_pos()
            raw, reward, died, info = world.step(decision.action_idx)
            steps += 1
            nxt = inputs(raw, tick+1)
            if learning:
                brain.learn(decision, reward, nxt, died or steps == budget)
            obs = nxt
            inactive += int(before == world.spider_pos())
            trace.append(dict(tick=tick, position=world.spider_pos(), ate=info["ate"],
                              predator_contact=info["predator_contact"], executed_action=info["executed_action"],
                              state=dict(sleep_phase=world.state.sleep_phase,
                                         shelter_role=world.shelter_role_at(world.spider_pos()))))
            if died:
                deaths += 1
                break
        stats = behavior(trace)
        longest = max(longest, len(trace))
        meals += stats["meals"]
        contacts += stats["contacts"]
        returns += stats["safe_fed_returns"]
        cycle |= stats["cycle"]
    row = dict(steps=steps, inactive=inactive/steps, longest=longest, meals=meals, contacts=contacts,
               safe_fed_returns=returns, deaths=deaths, cycle=cycle)
    return dict(**row, score=fitness(row))


def search(method, seed, *, generations=GENERATIONS, budget=STEPS):
    rng = np.random.default_rng(seed)
    world_seed = seed + 220
    if method not in METHODS or world_seed in HELD_OUT:
        raise ValueError("Invalid method or selection seed")
    lifetime = method == "lifetime"
    log = []
    parents = []
    best = None
    winner = None
    for generation in range(generations):
        members = []
        for i in range(POPULATION):
            index = generation*POPULATION + i
            parent = None
            if lifetime:
                genome = np.zeros(len(ACTIONS))
            elif generation == 0 or method == "random":
                genome = rng.uniform(-BOUND, BOUND, len(ACTIONS))
            else:
                parent = parents[0 if i == 0 else (i-1) % 2]
                source = np.array(parent["genome"])
                genome = source.copy() if i == 0 else mutate(source, rng)
            brain_seed = seed*100 + index
            brain = a0(brain_seed)
            brain.true_monolithic_policy.b2_policy += genome
            result = trial(brain, world_seed, lifetime, budget)
            member = dict(id=index, brain_seed=brain_seed, parent=parent["id"] if parent else None,
                          genome=genome.tolist(), mutation=(genome-source).tolist() if parent else None, **result)
            members.append(member)
            if best is None or member["score"] > best["score"]:
                best, winner = member, brain
        parents = sorted(members, key=lambda r: -r["score"])[:2]
        spread = np.std([m["genome"] for m in members], axis=0).mean()
        log.append(dict(generation=generation, mean_bias_sd=float(spread), members=members))
    return winner, dict(method=method, seed=seed, world_seed=world_seed, winner=best["id"], generations=log,
                        selection_steps=sum(m["steps"] for g in log for m in g["members"]))


def run():
    start = perf_counter()
    trials = []
    for seed in SEEDS:
        for method in METHODS:
            winner, record = search(method, seed)
            rows = []
            for held in HELD_OUT:
                for case in CASES:
                    trace = frozen_trace(winner, held, case)
                    stats = behavior(trace)
                    rows.append(dict(seed=held, case=case, ticks=len(trace), meals=stats["meals"],
                                     fed_returns=stats["safe_fed_returns"], contacts=stats["contacts"],
                                     cycle=stats["cycle"], missing=stats["missing"],
                                     non_move_actions=sum(not r["executed_action"].startswith("MOVE_") for r in trace)))
            record["evaluation"] = rows
            record["evaluation_steps"] = sum(r["ticks"] for r in rows)
            trials.append(record)
            print(seed, method, record["evaluation_steps"], flush=True)
    return dict(actions=list(ACTIONS), trials=trials, seconds=round(perf_counter()-start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    save_summary(run(), parser.parse_args().output)
