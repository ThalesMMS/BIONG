from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from spider_cortex_sim.ablations import (
    canonical_ablation_variant_names,
    resolve_ablation_configs,
)
from spider_cortex_sim.agent import SpiderBrain
from spider_cortex_sim.interfaces import ACTION_CONTEXT_INTERFACE, MODULE_INTERFACE_BY_NAME
from spider_cortex_sim.malecns.constants import MALECNS_CONNECTOME_POLICY_NAME
from spider_cortex_sim.malecns.fetch import neurons_for_mapping
from spider_cortex_sim.malecns.graph import load_graph
from spider_cortex_sim.malecns.mapping import (
    READOUT_MAPPINGS,
    SENSORY_MAPPINGS,
    mapped_body_ids,
    mapping_table_records,
    stimulation_from_channels,
    validate_mapping_body_ids,
)
from spider_cortex_sim.malecns.observations import decode_channels
from spider_cortex_sim.malecns.cli import main as malecns_cli_main
from spider_cortex_sim.malecns.policy import MaleCNSConnectomePolicy
from spider_cortex_sim.simulation import SpiderSimulation
from spider_cortex_sim.world import ACTIONS


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "malecns" / "retained_subgraph.json"


def _observation(**sensory: float) -> dict[str, np.ndarray]:
    observation: dict[str, np.ndarray] = {}
    for name, interface in MODULE_INTERFACE_BY_NAME.items():
        values = {signal.name: 0.0 for signal in interface.inputs}
        if interface.observation_key == "sensory":
            values.update({key: float(val) for key, val in sensory.items()})
        observation[interface.observation_key] = interface.vector_from_mapping(values)
    return observation


class MaleCNSMappingTest(unittest.TestCase):
    def test_table_uses_official_types_and_engineered_status(self) -> None:
        records = mapping_table_records()
        self.assertTrue(records)
        self.assertTrue(all(row["status"] == "engineered_hypothesis" for row in records))
        self.assertIn("DNp01", {typ for row in SENSORY_MAPPINGS for typ in row.types})
        self.assertIn("DNg100", {typ for row in READOUT_MAPPINGS for typ in row.types})
        self.assertEqual(tuple(row.action for row in READOUT_MAPPINGS), ACTIONS)

    def test_fixture_covers_mapped_body_ids(self) -> None:
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(payload["adjacency_status"], "engineered_fixture_edges")
        known = [int(row["bodyId"]) for row in payload["neurons"]]
        self.assertEqual(validate_mapping_body_ids(known), [])


class MaleCNSGraphAndPolicyTest(unittest.TestCase):
    def test_hunger_stimulates_walking_readout(self) -> None:
        graph = load_graph(FIXTURE)
        hungry = stimulation_from_channels(
            {"hunger": 1.0},
            graph.index_by_body,
            graph.n_neurons,
            stim_scale=1.5,
        )
        quiet = stimulation_from_channels(
            {},
            graph.index_by_body,
            graph.n_neurons,
            stim_scale=1.5,
        )
        walk_idx = graph.index_by_body[10045]
        hungry_activity = graph.step(hungry).copy()
        graph.reset()
        quiet_activity = graph.step(quiet)
        self.assertGreater(float(hungry_activity[walk_idx]), float(quiet_activity[walk_idx]))

    def test_policy_emits_valid_action_and_diagnostics(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        step = policy.act(_observation(hunger=0.9, food_smell_strength=0.8, food_smell_dx=0.7))
        self.assertIn(ACTIONS[step.action_idx], ACTIONS)
        self.assertEqual(step.policy_mode, "experimental_connectome")
        self.assertEqual(policy.last_diagnostics["winning_readout"]["action"], ACTIONS[step.action_idx])
        self.assertIn("body_ids", policy.last_diagnostics["winning_readout"])

    def test_decode_splits_food_direction(self) -> None:
        channels = decode_channels(_observation(food_smell_dx=-0.5, food_smell_dy=0.25))
        self.assertGreater(channels["food_smell_dx_neg"], 0.0)
        self.assertEqual(channels["food_smell_dx_pos"], 0.0)
        self.assertGreater(channels["food_smell_dy_pos"], 0.0)


    def test_decode_falls_back_when_the_primary_vector_is_missing(self) -> None:
        observation = _observation()
        del observation["sensory"]
        del observation["sleep"]
        observation["hunger"] = MODULE_INTERFACE_BY_NAME["hunger_center"].vector_from_mapping(
            {signal.name: 0.0 for signal in MODULE_INTERFACE_BY_NAME["hunger_center"].inputs} | {"hunger": 0.8}
        )
        observation["action_context"] = ACTION_CONTEXT_INTERFACE.vector_from_mapping(
            {signal.name: 0.0 for signal in ACTION_CONTEXT_INTERFACE.inputs} | {"on_shelter": 1.0}
        )
        channels = decode_channels(observation)
        self.assertAlmostEqual(channels["hunger"], 0.8)
        self.assertAlmostEqual(channels["on_shelter"], 1.0)

    def test_non_finite_observations_keep_activity_and_choice_finite(self) -> None:
        observation = _observation(hunger=0.9, food_smell_strength=0.8)
        observation["sensory"] = observation["sensory"].copy()
        observation["sensory"][:3] = [np.nan, np.inf, -np.inf]
        channels = decode_channels(observation)
        self.assertTrue(all(np.isfinite(value) for value in channels.values()))
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        step = policy.act(observation, sample=False)
        self.assertTrue(np.all(np.isfinite(policy.graph.activity)))
        self.assertIn(ACTIONS[step.action_idx], ACTIONS)


class MaleCNSIntegrationTest(unittest.TestCase):
    def test_variant_resolves_without_changing_canonical_defaults(self) -> None:
        canonical = list(canonical_ablation_variant_names())
        self.assertNotIn(MALECNS_CONNECTOME_POLICY_NAME, canonical)
        self.assertIn("true_monolithic_policy", canonical)
        configs = resolve_ablation_configs([MALECNS_CONNECTOME_POLICY_NAME])
        self.assertEqual(configs[0].name, MALECNS_CONNECTOME_POLICY_NAME)
        self.assertFalse(configs[0].enable_food_direction_bias)

    def test_spiderbrain_act_uses_connectome_not_dummy_mlp(self) -> None:
        config = resolve_ablation_configs([MALECNS_CONNECTOME_POLICY_NAME])[0]
        brain = SpiderBrain(seed=7, config=config)
        self.assertIsNotNone(brain._experimental_connectome_policy)
        observation = _observation(hunger=1.0, fatigue=0.0)
        step = brain.act_inference(observation, sample=False)
        self.assertEqual(step.policy_mode, "experimental_connectome")
        self.assertEqual(
            brain._experimental_connectome_policy.last_diagnostics["policy"],
            MALECNS_CONNECTOME_POLICY_NAME,
        )

    def test_simulation_smoke_ticks(self) -> None:
        config = resolve_ablation_configs([MALECNS_CONNECTOME_POLICY_NAME])[0]
        sim = SpiderSimulation(
            width=12,
            height=12,
            food_count=4,
            day_length=18,
            night_length=12,
            max_steps=4,
            seed=7,
            reward_profile="ecological",
            map_template="central_burrow",
            brain_config=config,
        )
        stats, trace = sim.run_episode(0, training=False, sample=False, capture_trace=True)
        self.assertEqual(stats.steps, 4)
        self.assertEqual(len(trace), 4)
        actions = {item["executed_action"] or item["action"] for item in trace}
        self.assertTrue(actions.issubset(set(ACTIONS)))
        senders = {
            message["sender"]
            for item in trace
            for message in item["messages"]
        }
        self.assertIn(MALECNS_CONNECTOME_POLICY_NAME, senders)


class MaleCNSCliTest(unittest.TestCase):
    def test_print_mapping_exits_zero(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(malecns_cli_main(["--print-mapping"]), 0)
        self.assertIn("engineered_hypothesis", buffer.getvalue())


class MaleCNSFetchHelperTest(unittest.TestCase):
    def test_neurons_for_mapping_keeps_official_rows_only(self) -> None:
        rows = [
            {"bodyId": "10001", "type": "DNp01", "function": "escape takeoff, electrical"},
            {"bodyId": "999999", "type": "not_a_mapped_type", "function": ""},
            {"bodyId": "10045", "type": "DNg100", "function": "walking"},
        ]
        neurons = neurons_for_mapping(rows)
        self.assertEqual([row["bodyId"] for row in neurons], [10001, 10045])
        self.assertTrue(set(mapped_body_ids()).issuperset({10001, 10045}))
