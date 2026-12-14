"""Reward-trained action readouts of retained MaleCNS activity."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ..brain.types import BrainStep
from ..world import ACTIONS
from .observations import decode_channels
from .mapping import mapped_body_ids, stimulation_from_channels


class MaleCNSLearningMixin:
    """Temporal-difference plasticity changes readouts, leaving retained edges intact."""

    def _init_learning(
        self, *, seed: int, learning_rate: float,
        exploration: float, survival_reward: float,
    ) -> None:
        self.learning_rate = float(learning_rate)
        self.exploration = float(exploration)
        self.survival_reward = float(survival_reward)
        self.gamma = 0.95
        self.rng = np.random.default_rng(seed)
        mapped = set(mapped_body_ids())
        self._mapped_indices = np.asarray([
            index for index, body in enumerate(self.graph.body_ids) if int(body) in mapped
        ], dtype=int)
        self._coactivity_indices = np.triu_indices(len(self._mapped_indices))
        feature_count = self.graph.n_neurons + len(self._coactivity_indices[0])
        self.readout_weights = np.zeros((len(ACTIONS), feature_count))
        # Keep this array for compatibility with the first actor-critic checkpoints.
        self.value_weights = np.zeros(feature_count)
        self.learning_updates = 0
        self.cumulative_reward = 0.0
        self.last_reward = 0.0
        self.last_training_reward = 0.0
        self.last_terminated = False
        self.last_td_error = 0.0
        self._training_enabled = False
        self._reset_learning_episode()

    def _reset_learning_episode(self) -> None:
        self._training_decision = None
        self._readout_trace = np.zeros_like(self.readout_weights)

    @property
    def learning_diagnostics(self) -> dict[str, object]:
        return {
            "algorithm": "graph_activity_q_learning",
            "training": self._training_enabled,
            "updates": self.learning_updates,
            "cumulative_reward": self.cumulative_reward,
            "mean_reward": self.cumulative_reward / max(1, self.learning_updates),
            "last_reward": self.last_reward,
            "training_reward": self.last_training_reward,
            "alive_bonus": self.last_training_reward - self.last_reward,
            "terminated": self.last_terminated,
            "survival_reward": self.survival_reward,
            "td_error": self.last_td_error,
            "readout_delta_norm": float(np.linalg.norm(self.readout_weights)),
            "learning_rate": self.learning_rate,
            "exploration": self.exploration,
            "trainable_parameters": int(self.readout_weights.size),
            "readout_features": "neural_activity_and_mapped_coactivity",
        }

    def _readout_features(self, activity: np.ndarray) -> np.ndarray:
        mapped_activity = activity[self._mapped_indices]
        left, right = self._coactivity_indices
        # Coactivity distinguishes hunger plus direction from threat plus direction.
        return np.concatenate((activity, 2.0 * mapped_activity[left] * mapped_activity[right]))

    def _next_activity(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        stim = stimulation_from_channels(
            decode_channels(observation), self.graph.index_by_body,
            self.graph.n_neurons, stim_scale=self.stim_scale,
        )
        current = self.graph.activity.copy()
        try:
            return self.graph.step(stim, leak=self.leak).copy()
        finally:
            self.graph.activity = current

    def learn(
        self, decision: BrainStep, reward: float,
        next_observation: dict[str, np.ndarray], done: bool,
        *, terminated: bool | None = None,
    ) -> dict[str, object]:
        if self._training_decision is not decision:
            return {**self.learning_diagnostics, "updated": False}
        self._training_decision = None
        features = decision.action_center_input
        next_value = 0.0
        if not done:
            next_activity = self._next_activity(next_observation)
            next_logits, _ = self._readout_logits(next_activity)
            next_logits += self.readout_weights @ self._readout_features(next_activity)
            next_value = float(np.max(next_logits))
        terminated = bool(done) if terminated is None else bool(terminated)
        alive_bonus = 0.0 if terminated else self.survival_reward
        training_reward = float(reward) + alive_bonus
        td_target = training_reward + self.gamma * next_value
        action_value = float(decision.total_logits[decision.action_idx])
        td_error = float(np.clip(td_target - action_value, -4.0, 4.0))
        # Watkins traces do not credit earlier greedy actions through exploration.
        if decision.action_idx != int(np.argmax(decision.total_logits)):
            self._readout_trace.fill(0.0)
        self._readout_trace *= self.gamma * 0.8
        self._readout_trace[decision.action_idx] += features
        normalization = max(0.1, float(features @ features))
        self.readout_weights += self.learning_rate * td_error * self._readout_trace / normalization
        gradient_norm = float(np.linalg.norm(self._readout_trace))
        self.learning_updates += 1
        self.cumulative_reward += float(reward)
        self.last_reward = float(reward)
        self.last_training_reward = training_reward
        self.last_terminated = terminated
        self.last_td_error = td_error
        if done:
            self._reset_learning_episode()
        diagnostics = {
            **self.learning_diagnostics, "updated": True,
            "reward": float(reward), "td_target": td_target,
            "alive_bonus": alive_bonus,
            "value": action_value, "next_value": next_value,
            "entropy": -float(np.sum(decision.policy * np.log(decision.policy + 1e-8))),
            "credit_strategy": "malecns_graph_readout",
            "module_gradient_norms": {self.name: gradient_norm},
        }
        self.last_diagnostics["learning"] = diagnostics
        return diagnostics

    def _graph_fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.graph.dataset.encode())
        digest.update(self.graph.body_ids.astype("<i8").tobytes())
        digest.update(self.graph.weights.astype("<f8").tobytes())
        return digest.hexdigest()

    @staticmethod
    def _checkpoint_path(path: str | Path) -> Path:
        path = Path(path)
        return path if path.suffix == ".npz" else path / "malecns_readout.npz"

    def save(self, path: str | Path) -> Path:
        path = self._checkpoint_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "version": 1, "graph_fingerprint": self._graph_fingerprint(),
            "algorithm": "graph_activity_q_learning",
            "actions": list(ACTIONS), "learning_rate": self.learning_rate,
            "exploration": self.exploration, "gamma": self.gamma,
            "survival_reward": self.survival_reward,
            "updates": self.learning_updates, "cumulative_reward": self.cumulative_reward,
            "last_reward": self.last_reward, "td_error": self.last_td_error,
            "training_reward": self.last_training_reward,
            "terminated": self.last_terminated,
            "leak": self.leak, "stim_scale": self.stim_scale,
            "readout_scale": self.readout_scale, "rng": self.rng.bit_generator.state,
            "readout_features": "neural_activity_and_mapped_coactivity",
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, metadata=json.dumps(metadata),
                         readout_weights=self.readout_weights, value_weights=self.value_weights)
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return path

    def load(self, path: str | Path) -> Path:
        path = self._checkpoint_path(path)
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            weights = saved["readout_weights"].copy()
            values = saved["value_weights"].copy()
        if metadata.get("version") != 1 or metadata.get("actions") != list(ACTIONS):
            raise ValueError("Incompatible MaleCNS readout checkpoint format.")
        if metadata.get("graph_fingerprint") != self._graph_fingerprint():
            raise ValueError("MaleCNS checkpoint belongs to a different retained graph.")
        if (weights.shape == (len(ACTIONS), self.graph.n_neurons)
                and values.shape == (self.graph.n_neurons,)):
            extra = self.value_weights.size - self.graph.n_neurons
            weights = np.pad(weights, ((0, 0), (0, extra)))
            values = np.pad(values, (0, extra))
        if (weights.shape != self.readout_weights.shape or values.shape != self.value_weights.shape
                or not np.isfinite(weights).all() or not np.isfinite(values).all()):
            raise ValueError("Invalid MaleCNS readout weights.")
        rng = np.random.default_rng()
        rng.bit_generator.state = metadata["rng"]
        scalars = {name: float(metadata[name]) for name in (
            "learning_rate", "exploration", "gamma", "leak", "stim_scale", "readout_scale",
        )}
        scalars["survival_reward"] = float(metadata.get("survival_reward", 0.0))
        if not all(np.isfinite(value) for value in scalars.values()):
            raise ValueError("Invalid MaleCNS checkpoint parameters.")
        updates = int(metadata["updates"])
        statistics = {
            "cumulative_reward": float(metadata["cumulative_reward"]),
            "last_reward": float(metadata["last_reward"]),
            "last_training_reward": float(metadata.get("training_reward", metadata["last_reward"])),
            "last_td_error": float(metadata["td_error"]),
        }
        if updates < 0 or not all(np.isfinite(value) for value in statistics.values()):
            raise ValueError("Invalid MaleCNS checkpoint learning counters.")
        self.readout_weights = weights
        self.value_weights = values
        self.rng = rng
        for name, value in scalars.items():
            setattr(self, name, value)
        self.learning_updates = updates
        for name, value in statistics.items():
            setattr(self, name, value)
        self.last_terminated = bool(metadata.get("terminated", False))
        self.reset()
        self._training_enabled = False
        return path
