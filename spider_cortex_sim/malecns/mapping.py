"""Auditable BIONG ↔ MaleCNS mapping.

Neuron ``type`` and ``body_id`` values come from official MaleCNS sources
(Berg et al. 2025 supplemental ``dnan_cluster_function_20260509.csv`` and
the Janelia ``male-cns:v1.0`` type catalog). The *assignment* of a BIONG
observation channel or primitive action to those neurons is an engineered
hypothesis. It is not recovered fly physiology and does not claim that a
spider body can inherit Drosophila motor programs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

from .constants import MALECNS_CITATION, MALECNS_DATASET, MALECNS_DN_FUNCTION_CSV


MAPPING_STATUS = "engineered_hypothesis"
OFFICIAL_TYPE_SOURCE = MALECNS_DN_FUNCTION_CSV


@dataclass(frozen=True)
class SensoryMapping:
    """One BIONG observation channel → MaleCNS neuron(s)."""

    channel: str
    body_ids: tuple[int, ...]
    types: tuple[str, ...]
    official_function: str
    polarity: float
    notes: str


@dataclass(frozen=True)
class ReadoutMapping:
    """One MaleCNS descending/motor-ish type → BIONG primitive action."""

    action: str
    body_ids: tuple[int, ...]
    types: tuple[str, ...]
    official_function: str
    notes: str


# Official bodyIds / types from Berg et al. 2025 DN/AN function table.
# Channel assignment is engineered (see MAPPING_STATUS).
SENSORY_MAPPINGS: tuple[SensoryMapping, ...] = (
    SensoryMapping(
        channel="hunger",
        body_ids=(10068,),
        types=("DNp30",),
        official_function="feeding/hunger",
        polarity=1.0,
        notes="Official DN function is feeding/hunger (Soderberg 2012). Used as a hunger injector, not as a proven feeding circuit.",
    ),
    SensoryMapping(
        channel="fatigue",
        body_ids=(11796,),
        types=("AN10B005",),
        official_function="rest (leg proprioceptive)",
        polarity=1.0,
        notes="Closest published rest-labeled AN. Fatigue→rest mapping is engineered; this is not a sleep-homeostat identity.",
    ),
    SensoryMapping(
        channel="sleep_debt",
        body_ids=(11796,),
        types=("AN10B005",),
        official_function="rest (leg proprioceptive)",
        polarity=1.0,
        notes="Same rest-labeled AN as fatigue. Engineered stand-in for sleep pressure.",
    ),
    SensoryMapping(
        channel="food_smell_strength",
        body_ids=(11369,),
        types=("DNc01",),
        official_function="neuromodulatory",
        polarity=1.0,
        notes="DNc01 is a published neuromodulatory DN (Martelli et al. 2017). Food-smell assignment is engineered; not an olfactory PN identity.",
    ),
    SensoryMapping(
        channel="food_smell_dx_pos",
        body_ids=(10442,),
        types=("DNa01",),
        official_function="turning during forwards walking",
        polarity=1.0,
        notes="Positive food-smell dx stimulates a published turning DN. Direction split is engineered.",
    ),
    SensoryMapping(
        channel="food_smell_dx_neg",
        body_ids=(10360,),
        types=("DNa02",),
        official_function="turning during forwards walking",
        polarity=1.0,
        notes="Negative food-smell dx stimulates the contralateral published turning DN. Direction split is engineered.",
    ),
    SensoryMapping(
        channel="food_smell_dy_pos",
        body_ids=(10763,),
        types=("MDN",),
        official_function="backwards walking",
        polarity=1.0,
        notes="Positive world dy points down. Axis assignment to the backwards-walking DN is engineered.",
    ),
    SensoryMapping(
        channel="food_smell_dy_neg",
        body_ids=(10045,),
        types=("DNg100",),
        official_function="walking",
        polarity=1.0,
        notes="Negative world dy points up. Axis assignment to the walking DN is engineered.",
    ),
    SensoryMapping(
        channel="predator_smell_strength",
        body_ids=(10783,),
        types=("DNp09",),
        official_function="defensive responses, forwards turning, halting",
        polarity=1.0,
        notes="Official defensive DN (Zacarias 2018). Predator-smell assignment is engineered.",
    ),
    SensoryMapping(
        channel="visual_predator_threat",
        body_ids=(10001,),
        types=("DNp01",),
        official_function="escape takeoff, electrical",
        polarity=1.0,
        notes="Giant-fiber / escape DN (Lima 2005). Used as a threat injector, not as a proven looming detector in this body.",
    ),
    SensoryMapping(
        channel="olfactory_predator_threat",
        body_ids=(10001, 10783),
        types=("DNp01", "DNp09"),
        official_function="escape / defensive",
        polarity=1.0,
        notes="Threat channels share published escape/defensive DNs. Combined drive is engineered.",
    ),
    SensoryMapping(
        channel="light",
        body_ids=(11872,),
        types=("DNp22",),
        official_function="ocellar",
        polarity=1.0,
        notes="Official ocellar DN. Light-level assignment is a coarse engineered proxy for photoreceptor drive.",
    ),
    SensoryMapping(
        channel="night",
        body_ids=(11796,),
        types=("AN10B005",),
        official_function="rest (leg proprioceptive)",
        polarity=1.0,
        notes="Night→rest AN is engineered circadian pressure, not a clock neuron identity.",
    ),
    SensoryMapping(
        channel="recent_pain",
        body_ids=(14502,),
        types=("ANXXX098",),
        official_function="puff-responsive (leg tactile)",
        polarity=1.0,
        notes="Published tactile/puff-responsive AN (Chen 2023). Pain assignment is engineered.",
    ),
    SensoryMapping(
        channel="recent_contact",
        body_ids=(14502,),
        types=("ANXXX098",),
        official_function="puff-responsive (leg tactile)",
        polarity=1.0,
        notes="Same tactile AN as pain. Contact assignment is engineered.",
    ),
    SensoryMapping(
        channel="on_shelter",
        body_ids=(11374,),
        types=("DNg60",),
        official_function="halting",
        polarity=1.0,
        notes="On-shelter stimulates a published halt DN (Sapkal 2024), with gain from rest/threat pressure and hunger. Engineered local affordance.",
    ),
    SensoryMapping(
        channel="on_food",
        body_ids=(10068, 11374),
        types=("DNp30", "DNg60"),
        official_function="feeding/hunger; halting",
        polarity=0.5,
        notes="Food contact stimulates feeding/hunger and halting for the simulator's consume-in-place action. Engineered affordance, not a taste identity.",
    ),
    SensoryMapping(
        channel="shelter_dx_pos", body_ids=(10442,), types=("DNa01",),
        official_function="turning during forwards walking", polarity=1.0,
        notes="Observed shelter direction under rest pressure. Right-axis steering assignment is engineered.",
    ),
    SensoryMapping(
        channel="shelter_dx_neg", body_ids=(10360,), types=("DNa02",),
        official_function="turning during forwards walking", polarity=1.0,
        notes="Observed shelter direction under rest pressure. Left-axis steering assignment is engineered.",
    ),
    SensoryMapping(
        channel="shelter_dy_pos", body_ids=(10763,), types=("MDN",),
        official_function="backwards walking", polarity=1.0,
        notes="Observed shelter direction under rest pressure. Down-axis steering assignment is engineered.",
    ),
    SensoryMapping(
        channel="shelter_dy_neg", body_ids=(10045,), types=("DNg100",),
        official_function="walking", polarity=1.0,
        notes="Observed shelter direction under rest pressure. Up-axis steering assignment is engineered.",
    ),
    SensoryMapping(
        channel="escape_dx_pos", body_ids=(10442,), types=("DNa01",),
        official_function="turning during forwards walking", polarity=1.5,
        notes="Threat-weighted direction away from sensed predator. Right-axis escape assignment is engineered.",
    ),
    SensoryMapping(
        channel="escape_dx_neg", body_ids=(10360,), types=("DNa02",),
        official_function="turning during forwards walking", polarity=1.5,
        notes="Threat-weighted direction away from sensed predator. Left-axis escape assignment is engineered.",
    ),
    SensoryMapping(
        channel="escape_dy_pos", body_ids=(10763,), types=("MDN",),
        official_function="backwards walking", polarity=1.5,
        notes="Threat-weighted direction away from sensed predator. Down-axis escape assignment is engineered.",
    ),
    SensoryMapping(
        channel="escape_dy_neg", body_ids=(10045,), types=("DNg100",),
        official_function="walking", polarity=1.5,
        notes="Threat-weighted direction away from sensed predator. Up-axis escape assignment is engineered.",
    ),
)

READOUT_MAPPINGS: tuple[ReadoutMapping, ...] = (
    ReadoutMapping(
        action="MOVE_UP",
        body_ids=(10045,),
        types=("DNg100",),
        official_function="walking",
        notes="Published walking DN (Sapkal 2024). Forward/up is an engineered body-axis assignment.",
    ),
    ReadoutMapping(
        action="MOVE_DOWN",
        body_ids=(10763,),
        types=("MDN",),
        official_function="backwards walking",
        notes="Published MDN backwards-walking type (Bidaye 2014). Down/retreat is engineered.",
    ),
    ReadoutMapping(
        action="MOVE_LEFT",
        body_ids=(10360,),
        types=("DNa02",),
        official_function="turning during forwards walking",
        notes="Published turning DN (Yang 2024, Rayshubskiy 2025). Left is engineered laterality.",
    ),
    ReadoutMapping(
        action="MOVE_RIGHT",
        body_ids=(10442,),
        types=("DNa01",),
        official_function="turning during forwards walking",
        notes="Published turning DN (Rayshubskiy 2025). Right is engineered laterality.",
    ),
    ReadoutMapping(
        action="STAY",
        body_ids=(11374,),
        types=("DNg60",),
        official_function="halting",
        notes="Published halt DN (Sapkal 2024). Mapped to STAY, including rest-in-place.",
    ),
    ReadoutMapping(
        action="ORIENT_UP",
        body_ids=(10805,),
        types=("DNb02",),
        official_function="steering",
        notes="Published steering DN (Braun 2024?). Active-sensing turn assignment is engineered.",
    ),
    ReadoutMapping(
        action="ORIENT_DOWN",
        body_ids=(10975,),
        types=("DNa03",),
        official_function="steering",
        notes="Published steering DN (Feng 2024). Active-sensing turn assignment is engineered.",
    ),
    ReadoutMapping(
        action="ORIENT_LEFT",
        body_ids=(10888,),
        types=("DNb06",),
        official_function="steering",
        notes="Published steering DN (Yang 2024). Active-sensing turn assignment is engineered.",
    ),
    ReadoutMapping(
        action="ORIENT_RIGHT",
        body_ids=(11314,),
        types=("DNae003",),
        official_function="steering",
        notes="Published steering DN (Feng 2024). Active-sensing turn assignment is engineered.",
    ),
)


def mapped_body_ids() -> tuple[int, ...]:
    ids: list[int] = []
    for row in SENSORY_MAPPINGS:
        ids.extend(row.body_ids)
    for row in READOUT_MAPPINGS:
        ids.extend(row.body_ids)
    return tuple(dict.fromkeys(ids))


def mapped_types() -> tuple[str, ...]:
    types: list[str] = []
    for row in SENSORY_MAPPINGS:
        types.extend(row.types)
    for row in READOUT_MAPPINGS:
        types.extend(row.types)
    return tuple(dict.fromkeys(types))


def mapping_table_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in SENSORY_MAPPINGS:
        payload = asdict(row)
        payload["kind"] = "sensory"
        payload["status"] = MAPPING_STATUS
        payload["dataset"] = MALECNS_DATASET
        payload["official_type_source"] = OFFICIAL_TYPE_SOURCE
        payload["citation"] = MALECNS_CITATION
        records.append(payload)
    for row in READOUT_MAPPINGS:
        payload = asdict(row)
        payload["kind"] = "readout"
        payload["status"] = MAPPING_STATUS
        payload["dataset"] = MALECNS_DATASET
        payload["official_type_source"] = OFFICIAL_TYPE_SOURCE
        payload["citation"] = MALECNS_CITATION
        records.append(payload)
    return records


def mapping_by_channel() -> dict[str, SensoryMapping]:
    return {row.channel: row for row in SENSORY_MAPPINGS}


def mapping_by_action() -> dict[str, ReadoutMapping]:
    return {row.action: row for row in READOUT_MAPPINGS}


def validate_mapping_body_ids(known_ids: Iterable[int]) -> list[str]:
    """Return missing mapped body IDs (empty if the graph covers the table)."""
    known = {int(body_id) for body_id in known_ids}
    missing: list[str] = []
    for row in (*SENSORY_MAPPINGS, *READOUT_MAPPINGS):
        absent = [body_id for body_id in row.body_ids if body_id not in known]
        if absent:
            label = getattr(row, "channel", None) or getattr(row, "action", "?")
            missing.append(f"{label}: {absent}")
    return missing


def stimulation_from_channels(
    channels: Mapping[str, float],
    index_by_body: Mapping[int, int],
    n_neurons: int,
    *,
    stim_scale: float,
) -> "object":
    """Build a dense stimulation vector from decoded BIONG channels."""
    import numpy as np

    stim = np.zeros(n_neurons, dtype=float)
    for row in SENSORY_MAPPINGS:
        value = float(channels.get(row.channel, 0.0)) * float(row.polarity) * float(stim_scale)
        if row.channel == "on_shelter":
            value *= float(channels.get("rest_drive", 1.0))
        if value == 0.0:
            continue
        for body_id in row.body_ids:
            idx = index_by_body.get(int(body_id))
            if idx is not None:
                stim[idx] += value
    return stim
