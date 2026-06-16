from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..intersection import Intersection
from ..simulation import SimulationEngine
from .agent import (
    SharedDQNAgent, GREEN_DURATIONS,
    QUEUE_NORM_CAP, STATE_DIM, MAX_RAMP_DIST_M, STALL_NORM_S, PHASE_NORM_S,
)

# ── Training hyper-parameters ─────────────────────────────────────────────────
EPISODE_DURATION_S   = 1800   # 30 min of simulated time per episode
TRAIN_EVERY          = 10     # gradient step every N decisions (across all intersections)
EPSILON_START        = 1.0
EPSILON_MIN          = 0.05
EPSILON_DECAY        = 0.95   # multiplied after each episode

# ── Reward shaping ────────────────────────────────────────────────────────────
STALL_THRESHOLD_S = 180.0  # penalty starts after this many seconds of waiting


class RLTrainer:
    """
    Wires three SharedDQNAgents to a SimulationEngine via per-intersection callbacks.

    Decision points
    ---------------
    At the start of every green phase, Intersection.step() fires on_green_start.
    The trainer's callback:
      1. Extracts the local state (queue depths + downstream neighbor queues).
      2. Asks the agent to pick a green duration (ε-greedy).
      3. Calls intersection.traffic_light.set_phase_duration() to apply it.
      4. Stores the transition from the *previous* decision at this intersection
         (state_k, action_k, reward_k, state_{k+1}) in the replay buffer.
      5. Triggers a gradient update every TRAIN_EVERY decisions.

    Three networks
    --------------
    agent_standard — shared weights for intersections with ≤4 unique road
        connections (the vast majority: standard 4-way grid and T-junctions).
    agent_complex  — shared weights for intersections with 5+ unique road
        connections (Wacker Drive confluences, 5-way junctions, etc.).
    agent_boundary — shared weights for the ~30 perimeter intersections that
        have exit edges leaving the simulation bbox.  These see both inbound
        injection traffic and outbound exiting cars, making their state
        distribution different enough to warrant a separate network.

    Reward
    ------
    reward = −(total_queued_at_this_intersection) / (2 × QUEUE_NORM_CAP)

    This is a dense, local signal: every green-phase decision gets feedback
    proportional to how congested the intersection is at the moment the next
    decision is made.  The reward ∈ [−1, 0].
    """

    def __init__(
        self,
        agent_standard: SharedDQNAgent,
        agent_complex: SharedDQNAgent,
        agent_boundary: SharedDQNAgent,
        intersections: Dict[int, Intersection],
    ):
        self.agent_standard = agent_standard
        self.agent_complex = agent_complex
        self.agent_boundary = agent_boundary
        self._intersections = intersections
        self.epsilon = EPSILON_START
        self._pending: Dict[int, Tuple[np.ndarray, int]] = {}
        self._decisions = 0

    def _agent_for(self, inter: Intersection) -> SharedDQNAgent:
        if inter.is_boundary:
            return self.agent_boundary
        return self.agent_complex if inter.complexity_class == "complex" else self.agent_standard

    # ── State extraction ─────────────────────────────────────────────────────

    @staticmethod
    def _dir_queue_count(inter: Intersection, direction: str) -> int:
        if direction.endswith("_left"):
            base = direction[: -len("_left")]
            return sum(
                count for key, count in inter.queues_left.items()
                if inter.edge_directions.get(key) == base
                and key in inter.left_turn_edges
            )
        return sum(
            count for key, count in inter.queues.items()
            if inter.edge_directions.get(key) == direction
        )

    @classmethod
    def _dir_queue_norm(cls, inter: Intersection, direction: str) -> float:
        return min(1.0, cls._dir_queue_count(inter, direction) / QUEUE_NORM_CAP)

    def _local_features(self, inter: Intersection) -> List[float]:
        active_dir = inter.traffic_light.active_direction
        return [
            # Through-traffic queues / stall / phase-active (ns then ew)
            self._dir_queue_norm(inter, "ns"),
            min(1.0, inter.stall_time.get("ns", 0.0) / STALL_NORM_S),
            1.0 if active_dir == "ns" else 0.0,
            self._dir_queue_norm(inter, "ew"),
            min(1.0, inter.stall_time.get("ew", 0.0) / STALL_NORM_S),
            1.0 if active_dir == "ew" else 0.0,
            # Protected left-turn queues / stall / phase-active (ns_left then ew_left)
            self._dir_queue_norm(inter, "ns_left"),
            min(1.0, inter.stall_time.get("ns_left", 0.0) / STALL_NORM_S),
            1.0 if active_dir == "ns_left" else 0.0,
            self._dir_queue_norm(inter, "ew_left"),
            min(1.0, inter.stall_time.get("ew_left", 0.0) / STALL_NORM_S),
            1.0 if active_dir == "ew_left" else 0.0,
            # Ramp proximity + one-way corridor indicators
            min(1.0, inter.distance_to_ramp_m / MAX_RAMP_DIST_M),
            inter.ramp_sin,
            inter.ramp_cos,
            inter.ns_oneway,   # 0=bidi, +1=northbound only, -1=southbound only
            inter.ew_oneway,   # 0=bidi, +1=eastbound only,  -1=westbound only
        ]

    def _neighbor_features(self, inter: Intersection) -> List[float]:
        # Fixed order N → S → E → W so the network can align these with
        # ns_oneway / ew_oneway: e.g. ns_oneway=+1 means only the N slot matters.
        feats: List[float] = []
        for slot in ("N", "S", "E", "W"):
            entry = inter.cardinal_neighbors.get(slot)
            if entry is None or entry[0] not in self._intersections:
                feats.extend([0.0, 0.0, 0.0])
                continue
            nbr_id, out_key = entry
            nbr = self._intersections[nbr_id]
            tl  = nbr.traffic_light
            arrival_dir = nbr.edge_directions.get(out_key)
            green_aligned = (
                1.0 if arrival_dir is not None
                and tl.active_direction == arrival_dir
                else 0.0
            )
            feats.append(green_aligned)
            feats.append(min(1.0, tl.phase_elapsed_s   / PHASE_NORM_S))
            feats.append(min(1.0, tl.phase_remaining_s / PHASE_NORM_S))
        return feats

    def _get_state(self, inter: Intersection) -> np.ndarray:
        return np.array(
            self._local_features(inter) + self._neighbor_features(inter),
            dtype=np.float32,
        )

    def _compute_reward(self, inter: Intersection) -> float:
        """
        Base reward: negative normalised total queue (in [-1, 0]).
        Stall penalty: for each direction stalled > 3 min, add
        STALL_PENALTY_WEIGHT × stalled_cars / QUEUE_NORM_CAP extra cost.
        """
        ns      = self._dir_queue_count(inter, "ns")
        ns_left = self._dir_queue_count(inter, "ns_left")
        ew      = self._dir_queue_count(inter, "ew")
        ew_left = self._dir_queue_count(inter, "ew_left")
        base = -((ns + ns_left + ew + ew_left) / (QUEUE_NORM_CAP * 2))

        stall_penalty = 0.0
        for direction in inter._direction_set:
            stall_t = inter.stall_time.get(direction, 0.0)
            if stall_t >= STALL_THRESHOLD_S:
                stalled = self._dir_queue_count(inter, direction)
                stall_penalty += stalled / QUEUE_NORM_CAP * (stall_t - STALL_THRESHOLD_S)

        return base - stall_penalty

    # ── Callback factory ─────────────────────────────────────────────────────

    def _make_callback(self, node_id: int, inter: Intersection):
        """
        Returns a closure that acts as the on_green_start hook for one intersection.

        The agent (standard or complex) is resolved once at callback creation time
        so the closure doesn't re-derive it on every green-phase event.
        """
        agent = self._agent_for(inter)

        def callback(inter: Intersection, current_time: float, direction: str) -> None:
            state  = self._get_state(inter)
            action = agent.act(state, self.epsilon)
            inter.traffic_light.set_phase_duration(GREEN_DURATIONS[action])

            # Complete the transition started at the previous decision here
            if node_id in self._pending:
                prev_state, prev_action = self._pending[node_id]
                reward = self._compute_reward(inter)
                agent.buffer.push(prev_state, prev_action, reward, state)
                self._decisions += 1
                if self._decisions % TRAIN_EVERY == 0:
                    self.agent_standard.update()
                    self.agent_complex.update()   # no-op if buffer too small
                    self.agent_boundary.update()  # no-op if buffer too small

            self._pending[node_id] = (state, action)

        return callback

    # ── Episode runner ────────────────────────────────────────────────────────

    def run_episode(self, engine: SimulationEngine) -> dict:
        """
        Attach callbacks to every intersection and run one episode.
        Returns the engine's final stats dict.
        """
        self._pending = {}

        for inter in engine.intersections.values():
            inter.on_green_start = self._make_callback(inter.node_id, inter)

        engine.run(EPISODE_DURATION_S, report_every_s=float("inf"))

        # Flush terminal transitions (no next decision in this episode)
        for node_id, (state, action) in self._pending.items():
            inter = engine.intersections[node_id]
            reward = self._compute_reward(inter)
            self._agent_for(inter).buffer.push(state, action, reward, state, done=True)

        return engine.stats()

    # ── Training loop ─────────────────────────────────────────────────────────

    def train(self, engine: SimulationEngine, n_episodes: int = 100) -> None:
        """
        Run n_episodes of training.  After each episode:
          - epsilon is decayed
          - progress is printed (cars passed, final queue depth, loss)
        """
        print(f"Training {n_episodes} episodes × {EPISODE_DURATION_S}s sim-time")
        dur_range = f"[{GREEN_DURATIONS[0]}..{GREEN_DURATIONS[-1]}] ({len(GREEN_DURATIONS)} choices)"
        cap_s = self.agent_standard.buffer._buf.maxlen
        cap_c = self.agent_complex.buffer._buf.maxlen
        cap_b = self.agent_boundary.buffer._buf.maxlen
        print(
            f"State dim: {STATE_DIM}  |  Durations: {dur_range}  |  "
            f"Buffer cap: {cap_s} (standard) / {cap_c} (complex) / {cap_b} (boundary)"
        )
        print("-" * 80)

        for ep in range(1, n_episodes + 1):
            engine.reset(seed=ep)
            stats = self.run_episode(engine)

            # One more update pass at episode end
            loss_s = self.agent_standard.update()
            loss_c = self.agent_complex.update()
            loss_b = self.agent_boundary.update()

            self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

            def _fmt(x):
                return f"{x:.4f}" if x is not None else "—"

            print(
                f"Ep {ep:3d}/{n_episodes} | "
                f"passed={stats['cars_passed']:6d} | "
                f"queued={stats['cars_queued']:4d} | "
                f"ε={self.epsilon:.3f} | "
                f"buf={len(self.agent_standard.buffer):5d}/"
                f"{len(self.agent_complex.buffer):3d}/"
                f"{len(self.agent_boundary.buffer):3d} | "
                f"loss={_fmt(loss_s)}/{_fmt(loss_c)}/{_fmt(loss_b)}"
            )
