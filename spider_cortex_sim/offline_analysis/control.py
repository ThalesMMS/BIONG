"""Summarize one A0 episode, separating helper choices from sampling and motor execution."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from ..continuous_survival import post_rest_cycle_evidence
from .ingestion import load_trace


def _window(trace):
    choices = Counter()
    helpers = defaultdict(Counter)
    raw, selected, executed = Counter(), Counter(), Counter()
    motor_changes = 0
    for row in trace:
        actual = row.get("executed_action")
        if actual:
            executed[actual] += 1
        selection = next((m["payload"] for m in row.get("messages", [])
                          if m.get("topic") == "action.selection"), {})
        source = selection.get("runtime_helper_provenance")
        if (not source or not source.get("raw_argmax_action") or not source.get("selected_action")
                or "helper_applied" not in source or not source.get("helper_source")):
            continue
        preference = source["raw_argmax_action"]
        choice = source["selected_action"]
        raw[preference] += 1
        selected[choice] += 1
        if source.get("sample"):
            category = "sampled"
        elif source.get("mask_forced_choice"):
            category = "forced"
        elif preference != choice:
            category = "changed"
        elif source.get("bias_action"):
            category = "agreement" if source["bias_action"] == choice else "resisted"
        elif source["helper_applied"]:
            # Historical helper traces lack the recommended action.
            category = "assisted_unchanged"
        else:
            category = "unassisted"
        choices[category] += 1
        helper = source["helper_source"]
        if helper != "none":
            helpers[helper][category] += 1
        if source.get("mask_actions") and helper != "threat_safety_mask":
            helpers["threat_safety_mask"][category] += 1
        intended = source.get("intended_action", selection.get("executed_action"))
        if intended and actual and intended != actual:
            motor_changes += 1
    observed = sum(choices.values())
    return {
        "ticks": len(trace), "observed": observed, "unavailable": len(trace) - observed,
        "choices": dict(choices), "helpers": {k: dict(v) for k, v in helpers.items()},
        "raw": dict(raw), "selected": dict(selected), "executed": dict(executed),
        "distinct_executed_moves": sum(name.startswith("MOVE_") for name in executed),
        "motor_changes": motor_changes,
    }


def control_report(trace):
    """Include the awakening tick through the verified return, or until the episode ends."""
    cycle = post_rest_cycle_evidence(trace)
    start = cycle["post_rest_completion_tick"]
    end = cycle["post_rest_return_tick"]
    window = None
    if start is not None:
        window = _window([row for i, row in enumerate(trace)
                          if row.get("tick", i) >= start and (end is None or row.get("tick", i) <= end)])
    return {"episode": _window(trace), "post_rest": window, "cycle": cycle}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="One episode in JSONL format")
    print(json.dumps(control_report(load_trace(parser.parse_args().trace)), indent=2))
