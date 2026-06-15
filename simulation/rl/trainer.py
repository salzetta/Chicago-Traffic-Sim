from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..intersection import Intersection
from ..simulation import SimulationEngine
from .agent import (
    SharedDQNAgent, GREEN_DURATIONS, MAX_NEIGHBORS,
    QUEUE_NORM_CAP, STATE_DIM, MAX_RAMP_DIST_M, STALL_NORM_S,
)

# ── Training hyper-parameters ─────────────────────────────────────────────────
EPISODE_DURATION_S   = 1800   # 30 min of simulated time per episode
TRAIN_EVERY          = 10     # gradient step every N decisions (across all intersections)
EPSILON_START        = 1.0
EPSILON_MIN          = 0.05
EPSILON_DECAY        = 0.95   # multiplied after each episode

# ── Reward shaping ────────────────────────────────────────────────────────────
STALL_THRESHOLD_S    = 180.0  # cars must wait at least this long before penalty kicks in
STALL_PENALTY_WEIGHT = 2.0    # extra normalised cost per stalled car (vs 1.0 for queued)


class RLTrainer:
    """
    Wires a SharedDQNAgent to a SimulationEngine via per-intersection callbacks.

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

    Reward
    ------
    reward = −(total_queued_at_this_intersection) / (2 × QUEUE_NORM_CAP)

    This is a dense, local signal: every green-phase decision gets feedback
    proportional to how congested the intersection is at the moment the next
    decision is made.  The reward ∈ [−1, 0].
    """

    def __init__(self, agent: SharedDQNAgent, intersections: Dict[int, Intersection]):
        self.agent = agent
        self._intersections = intersections
        self._neighbors: Dict[int, List[int]] = self._build_neighbors()
        self.epsilon = EPSILON_START
        self._pending: Dict[int, Tuple[np.ndarray, int]] = {}
        self._decisions = 0

    # ── Neighbor map ─────────────────────────────────────────────────────────

    def _build_neighbors(
        self,
    ) -> Dict[int, List[Tuple[int, Tuple[int, int, int]]]]:
        """
        For each intersection, collect up to MAX_NEIGHBORS downstream neighbors
        together with the outgoing edge key that connects to each one.
        Storing the edge key lets us later check whether that specific edge's
        direction is green at the neighbor without assuming ns/ew labels.
        """
        nbr_map: Dict[int, List[Tuple[int, Tuple[int, int, int]]]] = {}
        for node_id, inter in self._intersections.items():
            seen: Dict[int, Tuple[int, int, int]] = {}  # neighbor_id → first edge key
            for out_keys in inter.routing.values():
                for out_key in out_keys:
                    _, v, _ = out_key
                    if v in self._intersections and v != node_id and v not in seen:
                        seen[v] = out_key
            nbr_map[node_id] = sorted(seen.items())[:MAX_NEIGHBORS]
        return nbr_map

    # ── State extraction ─────────────────────────────────────────────────────

    @staticmethod
    def _dir_queue_count(inter: Intersection, direction: str) -> int:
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
            self._dir_queue_norm(inter, "ns"),
            min(1.0, inter.stall_time.get("ns", 0.0) / STALL_NORM_S),
            1.0 if active_dir == "ns" else 0.0,
            self._dir_queue_norm(inter, "ew"),
            min(1.0, inter.stall_time.get("ew", 0.0) / STALL_NORM_S),
            1.0 if active_dir == "ew" else 0.0,
            min(1.0, inter.distance_to_ramp_m / MAX_RAMP_DIST_M),
            inter.ramp_sin,
            inter.ramp_cos,
        ]

    def _neighbor_features(self, inter: Intersection) -> List[float]:
        feats: List[float] = []
        for nbr_id, out_key in self._neighbors.get(inter.node_id, []):
            nbr = self._intersections[nbr_id]
            # What direction does our outgoing edge arrive from at the neighbor?
            arrival_dir = nbr.edge_directions.get(out_key)
            green_aligned = (
                1.0 if arrival_dir is not None
                and nbr.traffic_light.active_direction == arrival_dir
                else 0.0
            )
            feats.append(green_aligned)
        feats += [0.0] * (MAX_NEIGHBORS - len(feats))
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
        ns = self._dir_queue_count(inter, "ns")
        ew = self._dir_queue_count(inter, "ew")
        base = -((ns + ew) / (QUEUE_NORM_CAP * 2))

        stall_penalty = 0.0
        for direction in inter._direction_set:
            if inter.stall_time.get(direction, 0.0) >= STALL_THRESHOLD_S:
                stalled = self._dir_queue_count(inter, direction)
                stall_penalty += stalled / QUEUE_NORM_CAP * STALL_PENALTY_WEIGHT

        return base - stall_penalty

    # ── Callback factory ─────────────────────────────────────────────────────

    def _make_callback(self, node_id: int):
        """
        Returns a closure that acts as the on_green_start hook for one intersection.

        The closure fires every time that intersection's light turns green.
        It closes over node_id and self so it can read/write self._pending and
        call self.agent without any extra plumbing.
        """
        def callback(inter: Intersection, current_time: float, direction: str) -> None:
            state  = self._get_state(inter)
            action = self.agent.act(state, self.epsilon)
            inter.traffic_light.set_phase_duration(GREEN_DURATIONS[action])

            # Complete the transition started at the previous decision here
            if node_id in self._pending:
                prev_state, prev_action = self._pending[node_id]
                reward = self._compute_reward(inter)
                self.agent.buffer.push(prev_state, prev_action, reward, state)
                self._decisions += 1
                if self._decisions % TRAIN_EVERY == 0:
                    self.agent.update()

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
            inter.on_green_start = self._make_callback(inter.node_id)

        engine.run(EPISODE_DURATION_S, report_every_s=float("inf"))

        # Flush terminal transitions (no next decision in this episode)
        for node_id, (state, action) in self._pending.items():
            reward = self._compute_reward(engine.intersections[node_id])
            self.agent.buffer.push(state, action, reward, state, done=True)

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
        print(f"State dim: {STATE_DIM}  |  Durations: {dur_range}  |  "
              f"Buffer cap: {self.agent.buffer._buf.maxlen}")
        print("-" * 70)

        for ep in range(1, n_episodes + 1):
            engine.reset(seed=ep)
            stats = self.run_episode(engine)

            # One more update pass at episode end
            loss = self.agent.update()

            self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

            print(
                f"Ep {ep:3d}/{n_episodes} | "
                f"passed={stats['cars_passed']:6d} | "
                f"queued={stats['cars_queued']:4d} | "
                f"ε={self.epsilon:.3f} | "
                f"buf={len(self.agent.buffer):5d} | "
                f"loss={loss:.4f}" if loss is not None else
                f"Ep {ep:3d}/{n_episodes} | "
                f"passed={stats['cars_passed']:6d} | "
                f"queued={stats['cars_queued']:4d} | "
                f"ε={self.epsilon:.3f} | "
                f"buf={len(self.agent.buffer):5d} | "
                f"loss=—"
            )
