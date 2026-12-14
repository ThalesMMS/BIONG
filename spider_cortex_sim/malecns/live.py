"""Local interactive runtime for the MaleCNS ecology scene."""

from __future__ import annotations

import json
import math
import secrets
import threading
import webbrowser
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..bus import MessageBus
from ..export import jsonify
from ..metrics import EpisodeMetricAccumulator
from ..observation_adapters import adapt_observation_contracts, observation_vectors_from_adapters
from ..predator import PREDATOR_STATES
from ..world import ACTIONS, REWARD_COMPONENT_NAMES
from .cli import build_connectome_simulation
from .comparison import Comparison
from .graph import _repo_root
from .scene3d import _neural_strip, collect_scene_payload
from .scene3d_html import render_scene3d_html


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be an integer between {low} and {high}.")
    result = int(value)
    if result != value or not low <= result <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")
    return result


class LiveSceneSession:
    """Step the real world and brain; keep learned weights across episodes."""

    def __init__(
        self,
        *,
        seed: int = 7,
        width: int = 12,
        height: int = 12,
        max_steps: int = 600,
        reward_profile: str = "ecological",
        checkpoint_root: Path | None = None,
        checkpoint: Path | None = None,
        compare_checkpoint: Path | None = None,
    ) -> None:
        max_steps = _integer(max_steps, "max_steps", 1, 5000)
        self.sim = build_connectome_simulation(
            ticks=max_steps, seed=seed, width=width, height=height, reward_profile=reward_profile,
        )
        self.policy = self.sim.brain._experimental_connectome_policy
        if checkpoint is not None:
            self.policy.load(checkpoint)
        self.comparison = Comparison(self, checkpoint, compare_checkpoint)
        self.settings: dict[str, Any] = {
            "training": True,
            "sample": False,
            "learning_rate": self.policy.learning_rate,
            "exploration": self.policy.exploration,
            "max_steps": max_steps,
            "food_count": self.sim.world.food_count,
            "day_length": self.sim.world.day_length,
            "night_length": self.sim.world.night_length,
            "seed": int(seed),
        }
        self.running = False
        self.episode = 0
        self.total_steps = 0
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.checkpoint_root = checkpoint_root or (_repo_root() / "artifacts/malecns/live/checkpoints")
        saved = sorted(self.checkpoint_root.glob("*/malecns_readout.npz"))
        self.checkpoint_path: Path | None = Path(checkpoint) if checkpoint is not None else (
            saved[-1].parent if saved else None
        )
        self.episode_history: deque[dict[str, Any]] = deque(maxlen=100)
        self.history: deque[dict[str, Any]] = deque(maxlen=160)
        self._start_episode()

    def _start_episode(self) -> None:
        self.observation = self.sim.world.reset(seed=self.sim.seed + 997 * (self.episode + 1))
        self.sim.brain.reset_hidden_states()
        self.sim.bus = MessageBus()
        self.metrics = EpisodeMetricAccumulator(REWARD_COMPONENT_NAMES, PREDATOR_STATES)
        self.current_step = 0
        self.episode_reward = 0.0
        self.training_steps = 0
        self.evaluation_steps = 0
        self.done = False
        self.terminal_reason = None
        self.last_decision = None
        self.last_info: dict[str, Any] = {}
        self.last_learning: dict[str, Any] = {}
        self.last_reward = 0.0

    @staticmethod
    def _vectors(observation: dict[str, Any], tick: int) -> dict[str, Any]:
        return observation_vectors_from_adapters(adapt_observation_contracts(observation, tick=tick))

    def _step(self) -> None:
        if self.done:
            self.episode += 1
            self._start_episode()
        sim = self.sim
        tick = self.current_step
        # A live session has no unbounded bus history; the dashboard receives this tick.
        sim.bus = MessageBus()
        sim.bus.set_tick(tick)
        sim.brain.set_direct_policy_event_clock(tick)
        sim.bus.publish("environment", "observation", {"state": sim.world.state_dict(), "meta": self.observation["meta"]})
        vectors = self._vectors(self.observation, tick)
        if self.settings["training"]:
            decision = sim.brain.act_train(vectors, sim.bus, sample=self.settings["sample"])
        else:
            decision = sim.brain.act_inference(vectors, sim.bus, sample=self.settings["sample"])
        before_mode = sim.world.lizard.mode
        next_observation, reward, died, info = sim.world.step(decision.action_idx)
        terminal = bool(died or tick + 1 >= self.settings["max_steps"])
        sim._attach_motor_execution_info(decision, info)
        self.metrics.record_decision(decision)
        self.last_learning = {}
        if self.settings["training"]:
            self.last_learning = sim.brain.learn(
                decision, reward, self._vectors(next_observation, tick + 1), terminal,
                terminated=bool(died),
            )
            self.metrics.record_learning(self.last_learning)
            sim.bus.publish("learning", "td_update", dict(self.last_learning))
            self.training_steps += 1
        else:
            self.evaluation_steps += 1
        sim.bus.publish("environment", "transition", {
            "selected_action": ACTIONS[decision.action_idx],
            "executed_action": info.get("executed_action", ACTIONS[decision.action_idx]),
            "reward": float(reward), "reward_components": info["reward_components"], "done": terminal,
        })
        self.metrics.record_transition(
            step=tick, observation_meta=self.observation["meta"], next_meta=next_observation["meta"],
            info=info, state=sim.world.state, predator_state_before=before_mode, predator_state=sim.world.lizard.mode,
        )
        self.observation = next_observation
        self.last_decision = decision
        self.last_info = dict(info)
        self.last_reward = float(reward)
        self.episode_reward += float(reward)
        self.current_step += 1
        self.total_steps += 1
        self.done = terminal
        self.terminal_reason = ("death" if died else "horizon") if terminal else None
        self.history.append({
            "tick": self.current_step, "total_steps": self.total_steps, "episode": self.episode,
            "reward": self.last_reward, "health": sim.world.state.health, "hunger": sim.world.state.hunger,
            "fatigue": sim.world.state.fatigue, "food_eaten": sim.world.state.food_eaten,
            "sleep_debt": sim.world.state.sleep_debt,
        })
        if len(self.policy.frame_history) > 160:
            del self.policy.frame_history[:-160]
        if terminal:
            self.episode_history.append({
                "episode": self.episode, "seed": sim.world.episode_seed, "steps": self.current_step,
                "reward": self.episode_reward, "food_eaten": sim.world.state.food_eaten,
                "predator_contacts": sim.world.state.predator_contacts,
                "sleep_events": sim.world.state.sleep_events,
                "survived": not bool(died), "terminal_reason": self.terminal_reason,
                "training": self.training_steps > 0 and self.evaluation_steps == 0,
                "mode": "mixed" if self.training_steps and self.evaluation_steps else (
                    "training" if self.training_steps else "evaluation"
                ),
                "training_steps": self.training_steps, "evaluation_steps": self.evaluation_steps,
            })

    def configure(self, updates: Any) -> None:
        if not isinstance(updates, dict):
            raise ValueError("settings must be an object.")
        unknown = set(updates) - set(self.settings)
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}.")
        candidate = {**self.settings, **updates}
        for key in ("training", "sample"):
            if not isinstance(candidate[key], bool):
                raise ValueError(f"{key} must be a boolean.")
        bounds = {"max_steps": (1, 5000), "food_count": (1, 20), "day_length": (1, 1000),
                  "night_length": (1, 1000), "seed": (0, 2147483647)}
        for key, (low, high) in bounds.items():
            candidate[key] = _integer(candidate[key], key, low, high)
        for key, low, high in (("learning_rate", 0.00001, 0.2), ("exploration", 0.1, 2.0)):
            value = candidate[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{key} must be between {low} and {high}.")
            candidate[key] = float(value)
        reset_world = any(candidate[key] != self.settings[key] for key in bounds)
        self.settings = candidate
        self.policy.learning_rate = candidate["learning_rate"]
        self.policy.exploration = candidate["exploration"]
        self.sim.max_steps = candidate["max_steps"]
        self.sim.seed = candidate["seed"]
        for key in ("food_count", "day_length", "night_length"):
            setattr(self.sim.world, key, candidate[key])
        self.sim.world.cycle_length = candidate["day_length"] + candidate["night_length"]
        if reset_world:
            self.running = False
            self.episode += 1
            self._start_episode()

    def control(self, command: Any) -> dict[str, Any]:
        if not isinstance(command, dict):
            raise ValueError("Command must be a JSON object.")
        with self.lock:
            action = command.get("action")
            if action in {"tick", "step"}:
                count = _integer(command.get("count", 1), "count", 1, 100)
                if action == "step":
                    self.running = False
                if action == "step" or self.running:
                    for _ in range(count):
                        self._step()
            elif action in {"play", "pause"}:
                self.running = action == "play"
            elif action == "reset":
                self.running = False
                self.episode += 1
                self._start_episode()
            elif action == "settings":
                self.configure(command.get("settings", {}))
            elif action == "train":
                episodes = _integer(command.get("episodes", 1), "episodes", 1, 20)
                if episodes * self.settings["max_steps"] > 10000:
                    raise ValueError("Training batch must contain at most 10000 steps.")
                self.running = False
                self.settings["training"] = True
                for _ in range(episodes):
                    self.episode += 1
                    self._start_episode()
                    while not self.done:
                        self._step()
            elif action == "save":
                name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                path = self.checkpoint_root / name
                self.sim.brain.save(path)
                self.checkpoint_path = path
            elif action == "load":
                if self.checkpoint_path is None:
                    raise ValueError("Save a checkpoint before loading it.")
                self.policy.load(self.checkpoint_path)
                self.settings["learning_rate"] = self.policy.learning_rate
                self.settings["exploration"] = self.policy.exploration
                self.running = False
                self.episode += 1
                self._start_episode()
            else:
                raise ValueError(f"Unknown action: {action!r}.")
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            state = self.sim.world.state_dict()
            sensors = self.sim.brain._bound_observation(
                "threat_center", self._vectors(self.observation, self.current_step),
            )
            state["predator_smell_strength"] = float(sensors["predator_smell_strength"])
            neural = _neural_strip(self.policy, len(self.policy.frame_history) - 1)
            action = self.last_info.get("executed_action", state.get("last_action", "STAY"))
            item = {**self.last_info, "tick": self.current_step, "state": state, "action": action}
            payload = collect_scene_payload(self.sim, [item])
            frame = payload["frames"][0]
            frame["tick"] = self.current_step
            frame["neural"] = neural
            frame["reward"] = self.last_reward
            frame["episode_reward"] = self.episode_reward
            frame["reward_components"] = self.last_info.get("reward_components", {})
            frame["state"] = state
            frame["done"] = self.done
            frame["decision_tick"] = self.current_step - 1 if self.last_decision is not None else None
            decision = self.last_decision
            decision_view = {
                "actions": list(ACTIONS),
                "policy": decision.policy.tolist() if decision is not None else [],
                "logits": decision.total_logits.tolist() if decision is not None else [],
                "selected_action": ACTIONS[decision.action_idx] if decision is not None else None,
                "executed_action": action,
                "selected_option": getattr(decision, "selected_option", None),
            }
            learning = {**self.policy.learning_diagnostics, "training": self.settings["training"],
                        "last_update": self.last_learning}
            payload.update({
                "frame": frame, "state": state, "observation": {"meta": self.observation["meta"]},
                "decision": decision_view, "learning": learning, "metrics": self.metrics.snapshot(),
                "history": list(self.history), "episode_history": list(self.episode_history),
                "events": self.last_info.get("event_log", []), "messages": self.sim.bus.serialize_current_tick(),
                "diagnostics": self.policy.last_diagnostics,
                "overlays": {"vision": self.sim.world.visibility_overlay(),
                             "food_smell": self.sim.world.smell_field("food"),
                             "predator_smell": self.sim.world.smell_field("predator")},
                "connectome": {"dataset": self.policy.graph.dataset, "source": self.policy.graph.source,
                               "adjacency_status": self.policy.graph.adjacency_status,
                               "n_neurons": self.policy.graph.n_neurons,
                               "n_edges": int((self.policy.graph.weights != 0).sum())},
                "settings": dict(self.settings),
                "runtime": {"live": True, "running": self.running, "episode": self.episode,
                            "step": self.current_step, "total_steps": self.total_steps,
                            "done": self.done, "terminal_reason": self.terminal_reason,
                            "terminated": self.terminal_reason == "death",
                            "truncated": self.terminal_reason == "horizon",
                            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
                            "token": self.token},
            })
            return jsonify(payload)


def create_live_server(session: LiveSceneSession, *, port: int = 8765) -> ThreadingHTTPServer:
    """Serve only the scene and its token-protected API on IPv4 loopback."""
    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(30)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _respond(self, status: int, payload: Any, *, html: bool = False) -> None:
            body = payload.encode("utf-8") if html else json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _same_host(self) -> bool:
            host = self.headers.get("Host", "")
            port = self.server.server_port
            return host in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self) -> None:
            if not self._same_host():
                self._respond(403, {"error": "Only the local session host is accepted."})
            elif self.path in {"/", "/scene3d.html"}:
                self._respond(200, render_scene3d_html(session.snapshot()), html=True)
            elif self.path == "/compare":
                from .scene3d_html import render_comparison_html
                self._respond(200, render_comparison_html(session.token), html=True)
            elif self.path == "/api/state":
                self._respond(200, session.snapshot())
            else:
                self._respond(404, {"error": "Not found."})

        def do_POST(self) -> None:
            origin = self.headers.get("Origin")
            allowed_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            token = self.headers.get("X-Session-Token", "")
            if not self._same_host() or (origin is not None and origin not in allowed_origins) or not secrets.compare_digest(token, session.token):
                self._respond(403, {"error": "A same-origin session token is required."})
                return
            if self.path not in {"/api/control", "/api/compare"}:
                self._respond(404, {"error": "Not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Command body must contain 1 to 16384 bytes.")
                command = json.loads(self.rfile.read(length))
                if not isinstance(command, dict):
                    raise ValueError("Expected a command object")
                if self.path == "/api/compare":
                    self._respond(200, session.comparison.run(command))
                else:
                    self._respond(200, session.control(command))
            except (ValueError, TypeError, OSError) as exc:
                self._respond(400, {"error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def serve_scene3d(*, port: int = 8765, open_browser: bool = False, **kwargs: Any) -> None:
    session = LiveSceneSession(**kwargs)
    server = create_live_server(session, port=port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"MaleCNS live ecology scene: {url}", flush=True)
    print("Local world and brain. Checkpoints remain in artifacts/malecns/live/checkpoints.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
