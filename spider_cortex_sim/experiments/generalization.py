"""Frozen A0 comparisons on the 12x12 central burrow, outside the scenario catalog."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from ..ablations import resolve_ablation_configs
from ..bus import MessageBus
from ..export import save_summary
from ..memory import empty_memory_slot
from ..observation_adapters import adapt_observation_contracts, observation_vectors_from_adapters
from ..offline_analysis.control import control_report
from ..perception import empty_percept_trace
from ..predator import OLFACTORY_HUNTER_PROFILE
from ..scenarios import get_scenario
from ..simulation import SpiderSimulation
from ..world import ACTIONS, SCAN_TICK_FIELDS, SpiderWorld

GEOMETRIES = ("mirror_x", "mirror_y", "rotate")
CASES = ("reference", *GEOMETRIES, "entrance", "food", "photoperiod", "predator_switch")
CHECKPOINT = (Path(__file__).resolve().parents[2] / "artifacts/learning_discovery/2026-05-07/checkpoints"
              / "cycle05_large_ecological_late_finetuning/true_monolithic_policy_runtime_contract_probe/seed_7/best")
HELD_OUT = (601, 602, 603)


def transform(case, pos, edge=11):
    x, y = pos
    return {"mirror_x": (edge-x, y), "mirror_y": (x, edge-y),
            "rotate": (edge-y, x), "ccw": (y, edge-x)}.get(case, pos)


def action_map(case):
    directions = {k: v.removeprefix("last_scan_tick_").upper() for k, v in SCAN_TICK_FIELDS.items()
                  if 0 in k}
    return {"STAY": "STAY", **{
        prefix + name: prefix + directions[transform(case, delta, 0)]
        for delta, name in directions.items() for prefix in ("MOVE_", "ORIENT_")
    }}


def _install(w, template):
    w.map_template = template
    w.shelter_entrance_cells = set(template.shelter_entrance)
    w.shelter_interior_cells = set(template.shelter_interior)
    w.shelter_deep_cells = set(template.shelter_deep)
    w.shelter_cells = template.shelter_cells
    w.blocked_cells = set(template.blocked_cells)


def _transform_world(w, case):
    def move(p):
        return transform(case, p)

    template = w.map_template
    fields = ("shelter_entrance", "shelter_interior", "shelter_deep", "blocked_cells",
              "food_spawn_cells", "lizard_spawn_cells")
    _install(w, replace(template, spider_start=move(template.spider_start),
                        terrain={move(p): t for p, t in template.terrain.items()},
                        **{k: tuple(map(move, getattr(template, k))) for k in fields}))
    w.food_positions = list(map(move, w.food_positions))
    w._scenario_food_spawn_cells = tuple(map(move, w._scenario_food_spawn_cells))
    w.lizard.x, w.lizard.y = move(w.lizard_pos())
    s = w.state
    s.x, s.y = move(w.spider_pos())
    for slot in (s.food_memory, s.predator_memory, s.shelter_memory, s.escape_memory,
                 s.food_trace, s.predator_trace, s.shelter_trace):
        if slot.target is not None:
            slot.target = move(slot.target)
    for item in (s, s.food_trace, s.shelter_trace, s.predator_trace):
        item.heading_dx, item.heading_dy = transform(case, (item.heading_dx, item.heading_dy), 0)
    ticks = {transform(case, d, 0): getattr(s, field) for d, field in SCAN_TICK_FIELDS.items()}
    for d, tick in ticks.items():
        setattr(s, SCAN_TICK_FIELDS[d], tick)


def make_world(seed, case):
    if case not in CASES:
        raise ValueError(case)
    day = 12 if case == "photoperiod" else 18
    w = SpiderWorld(seed=seed, day_length=day, night_length=30-day, reward_profile="ecological")
    w.reset(seed=seed + 997)
    get_scenario("continuous_survival_canonical").setup(w)
    if case in GEOMETRIES:
        _transform_world(w, case)
    elif case == "entrance":
        # Exchange two boundary roles and move the adjacent wall to open a side approach.
        t = w.map_template
        def exchange(cells, old, new):
            return tuple(new if p == old else p for p in cells)
        _install(w, replace(t, shelter_entrance=exchange(t.shelter_entrance, (5, 5), (5, 6)),
                            shelter_interior=exchange(t.shelter_interior, (5, 6), (5, 5)),
                            blocked_cells=exchange(t.blocked_cells, (4, 6), (5, 4)),
                            food_spawn_cells=exchange(t.food_spawn_cells, (5, 4), (4, 6)),
                            lizard_spawn_cells=exchange(t.lizard_spawn_cells, (5, 4), (4, 6))))
    elif case == "food":
        w.food_positions = [w._scenario_food_spawn_cells[1]]
        w.state.food_memory = empty_memory_slot()
        w.state.food_trace = empty_percept_trace()
        w.refresh_memory(initial=True)
    return w


def a0(seed=7):
    config = resolve_ablation_configs(["true_monolithic_policy"], capacity_profile="large")[0]
    brain = SpiderSimulation(seed=seed, brain_config=config, reward_profile="ecological").brain
    brain.load(CHECKPOINT)
    return brain


def inputs(observation, tick):
    return observation_vectors_from_adapters(adapt_observation_contracts(observation, tick=tick))


def frozen_trace(brain, seed, case, horizon=300):
    """A fresh world per case. None selects the fixed eastward diagnostic control."""
    world = make_world(seed, case)
    if brain is not None:
        brain.reset_hidden_states()
    bus = MessageBus()
    observation = world.observe()
    trace = []
    for tick in range(horizon):
        if case == "predator_switch" and tick == horizon // 2:
            world.lizard.profile = OLFACTORY_HUNTER_PROFILE
        bus.set_tick(tick)
        if brain is None:
            action = ACTIONS.index("MOVE_RIGHT")
        else:
            brain.set_direct_policy_event_clock(tick)
            action = brain.act_inference(inputs(observation, tick), bus, sample=False).action_idx
        observation, _, done, info = world.step(action)
        s = world.state
        trace.append({
            "tick": tick, "executed_action": info["executed_action"], "ate": info["ate"],
            "predator_contact": info["predator_contact"], "position": world.spider_pos(),
            "state": {"sleep_phase": s.sleep_phase, "shelter_role": world.shelter_role_at(world.spider_pos())},
            "messages": [{"topic": m.topic, "payload": m.payload} for m in bus.topic_messages("action.selection")],
        })
        if done:
            break
    return trace


def outcomes(trace):
    from ..continuous_survival import _shelter_transition_counts, post_rest_cycle_evidence
    cycle = post_rest_cycle_evidence(trace)
    return {
        "ticks": len(trace), "meals": sum(int(t["ate"]) for t in trace),
        "contacts": sum(int(t["predator_contact"]) for t in trace),
        "returns": _shelter_transition_counts(trace)[2],
        "cycle": cycle["post_rest_cycle_verified"],
        "missing": cycle["post_rest_missing_transition"],
    }


def paired(brain, seed):
    rows = {}
    for case in CASES:
        trace = frozen_trace(brain, seed, case)
        metrics = outcomes(trace)
        if case == "reference":
            reference = trace
            baseline = metrics
        inverse = action_map("ccw" if case == "rotate" else case)
        same = sum(inverse[t["executed_action"]] == r["executed_action"] for t, r in zip(trace, reference))
        common = min(len(trace), len(reference))
        rows[case] = {
            "continuous_scenario": "diagnostic_" + case, "metrics": metrics,
            "paired_delta": {k: v-baseline[k] for k, v in metrics.items() if k != "missing"},
            "common_ticks": common, "aligned_agreement": same / common,
            "switch_reached": len(trace) > 150 if case == "predator_switch" else None,
            "choices": control_report(trace)["episode"]["choices"] if brain else None,
        }
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    brain = a0()
    brain.set_runtime_helper_audit("full")
    save_summary({str(seed): {"A0": paired(brain, seed), "east": paired(None, seed)}
                  for seed in HELD_OUT}, parser.parse_args().output)
