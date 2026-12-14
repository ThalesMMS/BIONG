from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from spider_cortex_sim.ablations import resolve_ablation_configs
from spider_cortex_sim.agent import SpiderBrain
from spider_cortex_sim.interfaces import ACTION_TO_INDEX, MODULE_INTERFACE_BY_NAME
from spider_cortex_sim.malecns.observations import decode_channels
from spider_cortex_sim.malecns.policy import MaleCNSConnectomePolicy
from spider_cortex_sim.simulation import SpiderSimulation
from tests.test_malecns_connectome_policy import FIXTURE, _observation


class MaleCNSLearningTest(unittest.TestCase):
    def test_small_food_bearings_keep_directional_drive_and_threat_reduces_it(self) -> None:
        near = _observation(hunger=0.8, food_smell_dx=0.05, food_smell_dy=0.1)
        far = _observation(hunger=0.8, food_smell_dx=0.5, food_smell_dy=1.0)
        near_channels, far_channels = decode_channels(near), decode_channels(far)
        for key in ("food_smell_dx_pos", "food_smell_dy_pos"):
            self.assertEqual(near_channels[key], far_channels[key])
        alert = MODULE_INTERFACE_BY_NAME["alert_center"]
        values = {name: 0.0 for name in alert.signal_names}
        values["visual_predator_threat"] = 1.0
        near[alert.observation_key] = alert.vector_from_mapping(values)
        self.assertLess(decode_channels(near)["food_smell_dy_pos"], near_channels["food_smell_dy_pos"])

    def test_hunger_reduces_halting_drive_without_hiding_shelter_contact(self) -> None:
        sleep = MODULE_INTERFACE_BY_NAME["sleep_center"]
        drives = []
        for hunger, fatigue in ((1.0, 0.1), (0.1, 0.9)):
            observation = _observation(hunger=hunger, fatigue=fatigue)
            values = {name: 0.0 for name in sleep.signal_names}
            values["on_shelter"] = 1.0
            observation[sleep.observation_key] = sleep.vector_from_mapping(values)
            channels = decode_channels(observation)
            self.assertEqual(channels["on_shelter"], 1.0)
            drives.append(channels["rest_drive"])
        self.assertLess(drives[0], drives[1])

    def test_readout_learns_a_different_action_for_combined_neural_signals(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE, seed=7, learning_rate=0.1)
        contexts = [
            _observation(hunger=1.0), _observation(fatigue=1.0),
            _observation(hunger=1.0, fatigue=1.0),
        ]
        targets = [ACTION_TO_INDEX["MOVE_UP"], ACTION_TO_INDEX["MOVE_UP"], ACTION_TO_INDEX["MOVE_RIGHT"]]
        for tick in range(3000):
            index = tick % len(contexts)
            policy.reset()
            decision = policy.act(contexts[index], training=True, sample=True)
            reward = 2.0 if decision.action_idx == targets[index] else -1.0
            policy.learn(decision, reward, contexts[index], True)
        for observation, target in zip(contexts, targets):
            policy.reset()
            self.assertEqual(policy.act(observation, training=False).action_idx, target)

    def test_alive_bonus_is_separate_from_ecological_reward_and_absent_at_death(self) -> None:
        observation = _observation(hunger=0.8)
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE, survival_reward=0.5)
        decision = policy.act(observation, training=True)
        result = policy.learn(decision, -0.2, observation, False)
        self.assertAlmostEqual(result["reward"], -0.2)
        self.assertAlmostEqual(result["training_reward"], 0.3)
        self.assertAlmostEqual(result["cumulative_reward"], -0.2)
        self.assertEqual(result["alive_bonus"], 0.5)
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE, survival_reward=0.5)
        decision = policy.act(observation, training=True)
        result = policy.learn(decision, -5.0, observation, True)
        self.assertEqual(result["alive_bonus"], 0.0)
        self.assertEqual(result["training_reward"], -5.0)
        self.assertLess(result["td_error"], 0.0)

    def test_surviving_a_training_horizon_keeps_bonus_without_value_bootstrap(self) -> None:
        observation = _observation(hunger=0.8, health=1.0)
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE, survival_reward=0.5)
        decision = policy.act(observation, training=True)
        result = policy.learn(decision, -0.2, observation, True, terminated=False)
        self.assertEqual(result["alive_bonus"], 0.5)
        self.assertEqual(result["next_value"], 0.0)
        self.assertAlmostEqual(result["td_target"], 0.3)

    def test_old_linear_readout_checkpoint_keeps_identical_actions(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        count = policy.graph.n_neurons
        policy.readout_weights[:, :count] = np.random.default_rng(2).normal(size=(9, count))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = policy.save(directory)
            with np.load(checkpoint, allow_pickle=False) as saved:
                metadata = saved["metadata"].copy()
                weights = saved["readout_weights"][:, :count].copy()
                values = saved["value_weights"][:count].copy()
            np.savez(checkpoint, metadata=metadata, readout_weights=weights, value_weights=values)
            restored = MaleCNSConnectomePolicy.load_default(FIXTURE)
            restored.load(checkpoint)
        observation = _observation(hunger=0.9, fatigue=0.4)
        expected = policy.act(observation, training=False)
        actual = restored.act(observation, training=False)
        np.testing.assert_array_equal(expected.policy, actual.policy)

    def test_reward_changes_a_decision_through_neuronal_readout(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE, seed=7)
        observation = _observation(hunger=0.8, food_smell_strength=0.7)
        original = policy.act(observation, training=False).action_idx
        target = ACTION_TO_INDEX["MOVE_RIGHT"]
        self.assertNotEqual(original, target)
        graph_weights = policy.graph.weights.copy()
        for _ in range(300):
            policy.reset()
            decision = policy.act(observation, training=True, sample=True)
            reward = 2.0 if decision.action_idx == target else -1.0
            policy.learn(decision, reward, observation, True)
        policy.reset()
        learned = policy.act(observation, training=False)
        self.assertEqual(learned.action_idx, target)
        self.assertEqual(policy.learning_updates, 300)
        np.testing.assert_array_equal(policy.graph.weights, graph_weights)
        self.assertGreater(np.linalg.norm(policy.readout_weights), 0.0)

    def test_inference_and_repeated_feedback_cannot_update_weights(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        observation = _observation(hunger=0.9)
        decision = policy.act(observation, training=True)
        self.assertTrue(policy.learn(decision, 1.0, observation, False)["updated"])
        weights = policy.readout_weights.copy()
        self.assertFalse(policy.learn(decision, 1.0, observation, False)["updated"])
        decision = policy.act(observation, sample=True, training=False)
        self.assertFalse(policy.learn(decision, 8.0, observation, False)["updated"])
        np.testing.assert_array_equal(weights, policy.readout_weights)
        self.assertEqual(policy.learning_updates, 1)

    def test_td_prediction_does_not_advance_live_graph_or_history(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        observation = _observation(hunger=0.9)
        decision = policy.act(observation, training=True)
        activity = policy.graph.activity.copy()
        policy.learn(decision, 0.2, _observation(fatigue=0.8), False)
        np.testing.assert_array_equal(activity, policy.graph.activity)
        self.assertEqual(len(policy.frame_history), 1)

    def test_retained_edges_change_the_learned_readout(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        observation = _observation(hunger=1.0)
        decision = policy.act(observation, training=True)
        policy.learn(decision, 2.0, observation, True)
        policy.reset()
        connected = policy.act(observation, training=False)
        connected_learned = policy.last_diagnostics["learned_action_logits"]
        policy.graph.weights.fill(0.0)
        policy.reset()
        disconnected = policy.act(observation, training=False)
        self.assertFalse(np.allclose(connected.policy, disconnected.policy))
        self.assertFalse(np.allclose(connected_learned, policy.last_diagnostics["learned_action_logits"]))

    def test_reset_preserves_learning_but_removes_neural_carryover(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        observation = _observation(hunger=0.9)
        decision = policy.act(observation, training=True)
        policy.learn(decision, 1.0, observation, False)
        weights = policy.readout_weights.copy()
        policy.reset()
        np.testing.assert_array_equal(policy.graph.activity, np.zeros(policy.graph.n_neurons))
        np.testing.assert_array_equal(policy.readout_weights, weights)
        self.assertEqual(policy.learning_updates, 1)
        self.assertFalse(policy.frame_history)

    def test_checkpoint_restores_decisions_and_sampling_sequence(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE, seed=7)
        observation = _observation(hunger=0.9)
        for _ in range(12):
            decision = policy.act(observation, training=True, sample=True)
            policy.learn(decision, 0.8, observation, False)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = policy.save(Path(directory) / "learned.npz")
            restored = MaleCNSConnectomePolicy.load_default(FIXTURE, seed=99)
            restored.load(checkpoint)
        policy.reset()
        for _ in range(8):
            expected = policy.act(observation, sample=True, training=False)
            actual = restored.act(observation, sample=True, training=False)
            np.testing.assert_array_equal(expected.policy, actual.policy)
            self.assertEqual(expected.action_idx, actual.action_idx)
        self.assertEqual(restored.learning_updates, 12)

    def test_checkpoint_rejects_different_graph_without_changing_weights(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = policy.save(directory)
            policy.graph.weights.fill(0.0)
            policy.readout_weights.fill(0.5)
            before = policy.readout_weights.copy()
            with self.assertRaisesRegex(ValueError, "different retained graph"):
                policy.load(checkpoint)
            np.testing.assert_array_equal(before, policy.readout_weights)

    def test_food_vertical_direction_matches_world_coordinates(self) -> None:
        policy = MaleCNSConnectomePolicy.load_default(FIXTURE)
        down = policy.act(_observation(food_smell_dy=1.0), training=False)
        self.assertEqual(down.action_idx, ACTION_TO_INDEX["MOVE_DOWN"])
        policy.reset()
        up = policy.act(_observation(food_smell_dy=-1.0), training=False)
        self.assertEqual(up.action_idx, ACTION_TO_INDEX["MOVE_UP"])

    def test_simulation_training_and_brain_checkpoint_use_connectome(self) -> None:
        config = resolve_ablation_configs(["malecns_connectome_policy"])[0]
        sim = SpiderSimulation(width=12, height=12, food_count=4, max_steps=8,
                               seed=7, brain_config=config)
        stats, _ = sim.run_episode(0, training=True, sample=True)
        policy = sim.brain._experimental_connectome_policy
        self.assertEqual(policy.learning_updates, stats.steps)
        self.assertGreater(np.linalg.norm(policy.readout_weights), 0.0)
        with tempfile.TemporaryDirectory() as directory:
            sim.brain.save(directory)
            restored = SpiderBrain(seed=99, config=config)
            loaded = restored.load(directory)
            self.assertIn(policy.name, loaded)
            np.testing.assert_array_equal(restored._experimental_connectome_policy.readout_weights,
                                          policy.readout_weights)
            metadata_path = Path(directory) / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata.pop("malecns_readout")
            metadata_path.write_text(json.dumps(metadata))
            legacy = SpiderBrain(seed=7, config=config)
            legacy.load(directory)
            self.assertEqual(legacy._experimental_connectome_policy.learning_updates, 0)

    def test_simulation_horizon_terminates_td_target_but_rewards_alive_spider(self) -> None:
        config = resolve_ablation_configs(["malecns_connectome_policy"])[0]
        sim = SpiderSimulation(seed=7, brain_config=config, max_steps=1)
        stats, _ = sim.run_episode(0, training=True, sample=False)
        self.assertGreater(stats.final_health, 0.0)
        learning = sim.brain._experimental_connectome_policy.last_diagnostics["learning"]
        self.assertEqual(learning["next_value"], 0.0)
        self.assertEqual(learning["alive_bonus"], 0.5)

    def test_real_death_never_gets_alive_bonus_from_noisy_positive_health(self) -> None:
        config = resolve_ablation_configs(["malecns_connectome_policy"])[0]
        sim = SpiderSimulation(seed=301, brain_config=config, max_steps=600,
                               reward_profile="ecological")
        policy = sim.brain._experimental_connectome_policy
        original_learn = policy.learn
        death_updates = []

        def record(decision, reward, next_observation, done, *, terminated=None):
            result = original_learn(decision, reward, next_observation, done, terminated=terminated)
            if terminated:
                death_updates.append((decode_channels(next_observation)["health"], result))
            return result

        policy.learn = record
        stats, _ = sim.run_episode(0, training=True, sample=False)
        self.assertEqual(stats.final_health, 0.0)
        self.assertEqual(len(death_updates), 1)
        observed_health, result = death_updates[0]
        self.assertGreater(observed_health, 0.0)
        self.assertTrue(result["terminated"])
        self.assertEqual(result["alive_bonus"], 0.0)
        self.assertEqual(result["training_reward"], result["reward"])
