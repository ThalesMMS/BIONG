"""Decode BIONG observation vectors into MaleCNS stimulation channels."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..interfaces import ACTION_CONTEXT_INTERFACE, MODULE_INTERFACE_BY_NAME


def _bind_interface(interface, observation: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Bind one observation vector to its signal names.

    A missing vector binds to an empty dict, so ``.get(name, fallback)`` reaches
    the fallback source. Non-finite values become 0 (NaN) or +/-1 (inf) before
    they can reach graph activity.
    """
    vector = observation.get(interface.observation_key)
    if vector is None:
        return {}
    values = np.nan_to_num(
        np.asarray(vector, dtype=float), nan=0.0, posinf=1.0, neginf=-1.0
    ).reshape(-1)
    if values.size < interface.input_dim:
        padded = np.zeros(interface.input_dim, dtype=float)
        padded[: values.size] = values
        values = padded
    return interface.bind_values(values[: interface.input_dim])


def _bind(interface_name: str, observation: Mapping[str, np.ndarray]) -> dict[str, float]:
    return _bind_interface(MODULE_INTERFACE_BY_NAME[interface_name], observation)


def _bind_action_context(observation: Mapping[str, np.ndarray]) -> dict[str, float]:
    return _bind_interface(ACTION_CONTEXT_INTERFACE, observation)


def decode_channels(observation: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Pull the auditable ecology channels used by the MaleCNS mapping table."""
    sensory = _bind("sensory_cortex", observation)
    hunger = _bind("hunger_center", observation)
    sleep = _bind("sleep_center", observation)
    alert = _bind("alert_center", observation)
    perception = _bind("perception_center", observation)
    action = _bind_action_context(observation)

    food_dx = float(sensory.get("food_smell_dx", 0.0))
    food_dy = float(sensory.get("food_smell_dy", 0.0))
    channels = {
        "health": float(sensory.get("health", 0.0)),
        "hunger": float(sensory.get("hunger", hunger.get("hunger", 0.0))),
        "fatigue": float(sensory.get("fatigue", sleep.get("fatigue", 0.0))),
        "sleep_debt": float(sleep.get("sleep_debt", 0.0)),
        "food_smell_strength": float(sensory.get("food_smell_strength", 0.0)),
        "food_smell_dx_pos": max(0.0, food_dx),
        "food_smell_dx_neg": max(0.0, -food_dx),
        "food_smell_dy_pos": max(0.0, food_dy),
        "food_smell_dy_neg": max(0.0, -food_dy),
        "predator_smell_strength": float(sensory.get("predator_smell_strength", 0.0)),
        "visual_predator_threat": float(alert.get("visual_predator_threat", 0.0)),
        "olfactory_predator_threat": float(alert.get("olfactory_predator_threat", 0.0)),
        "light": float(sensory.get("light", 0.0)),
        "night": float(sleep.get("night", 0.0)),
        "recent_pain": float(sensory.get("recent_pain", 0.0)),
        "recent_contact": float(sensory.get("recent_contact", 0.0)),
        "on_shelter": float(sleep.get("on_shelter", action.get("on_shelter", 0.0))),
        "on_food": float(hunger.get("on_food", action.get("on_food", 0.0))),
    }
    # These are sensed directions, never the simulator's privileged positions.
    rest_pressure = max(channels["fatigue"], channels["sleep_debt"], 0.6 * channels["night"])
    shelter_certainty = float(perception.get("shelter_certainty", 0.0))
    threat = max(channels["visual_predator_threat"], channels["olfactory_predator_threat"])
    predator_certainty = float(alert.get("predator_certainty", 0.0))
    # Engineered sensory gains prevent small world-normalized bearings from being
    # overwhelmed by binary shelter contact. These are not recovered fly dynamics.
    hunger_drive = 0.25 + 0.75 * channels["hunger"]
    food_drive = hunger_drive * (1.0 - 0.9 * threat) * (1.0 - 0.5 * rest_pressure)
    shelter_drive = max(rest_pressure, threat) * (1.0 - 0.6 * channels["hunger"] * (1.0 - threat))
    channels["rest_drive"] = 0.1 + 0.9 * shelter_drive
    food_norm = max(abs(food_dx), abs(food_dy), 1e-8)
    channels["food_smell_dx_pos"] = max(0.0, food_dx / food_norm) * food_drive
    channels["food_smell_dx_neg"] = max(0.0, -food_dx / food_norm) * food_drive
    channels["food_smell_dy_pos"] = max(0.0, food_dy / food_norm) * food_drive
    channels["food_smell_dy_neg"] = max(0.0, -food_dy / food_norm) * food_drive
    shelter_directions = {}
    predator_directions = {}
    for axis in ("dx", "dy"):
        shelter_directions[axis] = (
            float(perception.get(f"shelter_{axis}", 0.0)) * shelter_certainty
            + float(sleep.get(f"shelter_memory_{axis}", 0.0)) * (1.0 - shelter_certainty)
        )
        predator_directions[axis] = (
            float(alert.get(f"predator_{axis}", 0.0)) * predator_certainty
            + float(sensory.get(f"predator_smell_{axis}", 0.0)) * (1.0 - predator_certainty)
        )
    shelter_norm = max(*(abs(value) for value in shelter_directions.values()), 1e-8)
    predator_norm = max(*(abs(value) for value in predator_directions.values()), 1e-8)
    for axis in ("dx", "dy"):
        shelter_direction = shelter_directions[axis] / shelter_norm * shelter_drive
        predator_direction = predator_directions[axis] / predator_norm * threat
        channels[f"shelter_{axis}_pos"] = max(0.0, shelter_direction)
        channels[f"shelter_{axis}_neg"] = max(0.0, -shelter_direction)
        channels[f"escape_{axis}_pos"] = max(0.0, -predator_direction)
        channels[f"escape_{axis}_neg"] = max(0.0, predator_direction)
    return channels
