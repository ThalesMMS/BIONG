"""Experimental MaleCNS connectome policy implementing the SpiderBrain act interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..brain.types import BrainStep
from ..interfaces import ACTION_TO_INDEX
from ..nn import softmax
from ..world import ACTIONS
from .constants import (
    DEFAULT_LEAK,
    DEFAULT_READOUT_SCALE,
    DEFAULT_STIM_SCALE,
    MALECNS_CONNECTOME_POLICY_NAME,
)
from .graph import MaleCNSGraph, load_graph
from .mapping import READOUT_MAPPINGS, mapping_table_records, stimulation_from_channels
from .observations import decode_channels
from .learning import MaleCNSLearningMixin


class MaleCNSConnectomePolicy(MaleCNSLearningMixin):
    """Ecology channels → stimulate neurons → one retained-graph step → action.

    Mappings are engineered hypotheses. Selecting this policy does not replace
    official A0 / ``continuous_survival_canonical`` acceptance.
    """

    name = MALECNS_CONNECTOME_POLICY_NAME

    def __init__(
        self,
        graph: MaleCNSGraph,
        *,
        leak: float = DEFAULT_LEAK,
        stim_scale: float = DEFAULT_STIM_SCALE,
        readout_scale: float = DEFAULT_READOUT_SCALE,
        learning_rate: float = 0.05,
        exploration: float = 1.0,
        survival_reward: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.graph = graph
        self.leak = float(leak)
        self.stim_scale = float(stim_scale)
        self.readout_scale = float(readout_scale)
        self.last_diagnostics: dict[str, Any] = {}
        self.frame_history: list[dict[str, Any]] = []
        self._init_learning(seed=seed, learning_rate=learning_rate,
                            exploration=exploration, survival_reward=survival_reward)

    @classmethod
    def load_default(
        cls,
        path: str | Path | None = None,
        **kwargs: Any,
    ) -> "MaleCNSConnectomePolicy":
        return cls(load_graph(path), **kwargs)

    def reset(self) -> None:
        self.graph.reset()
        self.last_diagnostics = {}
        self.frame_history = []
        self._reset_learning_episode()
        self._training_enabled = False

    def act(
        self,
        brain_observation: dict[str, np.ndarray],
        bus=None,
        *,
        sample: bool = False,
        policy_mode: str = "normal",
        training: bool | None = None,
    ) -> BrainStep:
        del policy_mode
        training_mode = bool(sample if training is None else training)
        if not training_mode:
            self._reset_learning_episode()
        self._training_enabled = training_mode
        channels = decode_channels(brain_observation)
        stim = stimulation_from_channels(
            channels,
            self.graph.index_by_body,
            self.graph.n_neurons,
            stim_scale=self.stim_scale,
        )
        activity = self.graph.step(stim, leak=self.leak)
        features = self._readout_features(activity)
        logits, readout_scores = self._readout_logits(activity)
        learned_logits = self.readout_weights @ features
        base_readout_scores = readout_scores.copy()
        logits += learned_logits
        readout_scores = {
            action: float(logits[idx]) / self.readout_scale if self.readout_scale else float(logits[idx])
            for idx, action in enumerate(ACTIONS)
        }
        policy = softmax(logits / max(0.1, float(self.exploration)))
        if sample:
            action_idx = int(self.rng.choice(len(ACTIONS), p=policy))
        else:
            action_idx = int(np.argmax(logits))
        action = ACTIONS[action_idx]
        winning = self._winning_readout(readout_scores, action)
        self.last_diagnostics = {
            "policy": self.name,
            "channels": {key: round(float(value), 6) for key, value in channels.items()},
            "selected_action": action,
            "readout_scores": {key: round(float(value), 6) for key, value in readout_scores.items()},
            "base_readout_scores": base_readout_scores,
            "learned_action_logits": learned_logits.round(6).tolist(),
            "winning_readout": winning,
            "graph": self.graph.neuron_diagnostics(stim),
            "mapping_status": "engineered_hypothesis",
            "learning": {**self.learning_diagnostics, "training": training_mode},
        }
        self.frame_history.append(
            {
                "tick": len(self.frame_history),
                "activity": [round(float(value), 6) for value in activity.tolist()],
                "stim": [round(float(value), 6) for value in np.asarray(stim, dtype=float).tolist()],
                "channels": self.last_diagnostics["channels"],
                "action": action,
                "winning_readout": winning,
                "readout_scores": self.last_diagnostics["readout_scores"],
            }
        )
        if bus is not None:
            payload = {
                "active": True,
                "action_logits": logits.round(6).tolist(),
                "action_probs": policy.round(6).tolist(),
                "selected_action": action,
                "selected_option": "malecns_connectome",
                "phase_prediction": "EXPERIMENTAL_MALECNS",
                "malecns": self.last_diagnostics,
            }
            bus.publish(
                sender=self.name,
                topic="action.proposal",
                payload=payload,
            )
            bus.publish(
                sender=self.name,
                topic="action.selection",
                payload={
                    "policy_mode": "experimental_connectome",
                    "direct_policy_logits": logits.round(6).tolist(),
                    "policy": policy.round(6).tolist(),
                    "selected_action": action,
                    "executed_action": action,
                    "selected_option": "malecns_connectome",
                    "malecns": self.last_diagnostics,
                },
            )
        decision = BrainStep(
            module_results=[],
            action_center_logits=logits.copy(),
            action_center_policy=policy.copy(),
            motor_correction_logits=np.zeros(len(ACTIONS), dtype=float),
            observation=brain_observation,
            total_logits_without_reflex=logits.copy(),
            total_logits=logits.copy(),
            policy=policy.copy(),
            value=float(np.max(logits)),
            action_intent_idx=action_idx,
            motor_action_idx=action_idx,
            action_idx=action_idx,
            action_center_input=features,
            motor_input=np.zeros(0, dtype=float),
            policy_mode="experimental_connectome",
            phase_prediction="EXPERIMENTAL_MALECNS",
            phase_prediction_confidence=0.0,
            selected_option="malecns_connectome",
            option_age=0,
            option_termination_reason=str(winning.get("type") or "malecns_readout"),
        )
        self._training_decision = decision if training_mode else None
        return decision

    def _readout_logits(self, activity: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        logits = np.full(len(ACTIONS), -2.0, dtype=float)
        scores: dict[str, float] = {}
        index = self.graph.index_by_body
        for row in READOUT_MAPPINGS:
            idxs = [index[body_id] for body_id in row.body_ids if body_id in index]
            if not idxs:
                score = 0.0
            else:
                score = float(np.mean(activity[idxs]))
            scores[row.action] = score
            logits[int(ACTION_TO_INDEX[row.action])] = self.readout_scale * score
        return logits, scores

    def _winning_readout(self, scores: dict[str, float], action: str) -> dict[str, object]:
        row = next((item for item in READOUT_MAPPINGS if item.action == action), None)
        if row is None:
            return {"action": action}
        return {
            "action": action,
            "body_ids": list(row.body_ids),
            "type": row.types[0] if row.types else "",
            "official_function": row.official_function,
            "score": round(float(scores.get(action, 0.0)), 6),
            "notes": row.notes,
        }

    def mapping_table(self) -> list[dict[str, object]]:
        return mapping_table_records()
