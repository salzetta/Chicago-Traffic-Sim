from __future__ import annotations
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .config import *


def _active_dirs(active_dir: Optional[str]) -> set:
    """Split a composite phase name like 'ns+ew' into {'ns', 'ew'}."""
    if not active_dir:
        return set()
    return set(active_dir.split("+"))


# ---------------------------------------------------------------------------
# Integer allocation helper
# ---------------------------------------------------------------------------

def _weighted_split(n: int, weights: list) -> list:
    """
    Distribute n (integer) items among buckets proportionally to weights.
    Uses the largest-remainder method so the output always sums to exactly n.
    """
    k = len(weights)
    if k == 0:
        return []
    total_w = sum(weights)
    if total_w <= 0:
        base = [n // k] * k
        for i in range(n % k):
            base[i] += 1
        return base
    fracs = [n * w / total_w for w in weights]
    floors = [int(f) for f in fracs]
    order = sorted(range(k), key=lambda i: fracs[i] - floors[i], reverse=True)
    for i in order[: n - sum(floors)]:
        floors[i] += 1
    return floors


# ---------------------------------------------------------------------------
# Throughput helpers
# ---------------------------------------------------------------------------

def _distance_in_time(t: float) -> float:
    """
    Distance traveled from rest under constant acceleration up to speed limit.
    Closed form of integrating the piecewise velocity profile:
      v(t) = ACCELERATION * t         for t < TIME_TO_SPEED
      v(t) = DEFAULT_SPEED_LIMIT_MPS  for t >= TIME_TO_SPEED
    """
    if t <= 0:
        return 0.0
    if t <= TIME_TO_SPEED:
        return 0.5 * ACCELERATION * t * t
    return DISTANCE_TO_SPEED + DEFAULT_SPEED_LIMIT_MPS * (t - TIME_TO_SPEED)


def _can_car_make_it(k: int, green_seconds: float) -> bool:
    """
    Car k (0-indexed) starts moving at t = k * STARTUP_HEADWAY_S and sits
    k * CAR_SLOT_M behind the stop line.  It makes it through if it starts
    during green AND travels far enough before the end of yellow.
    """
    t_start = k * STARTUP_HEADWAY_S
    if t_start >= green_seconds:
        return False
    t_available = green_seconds - t_start + DEFAULT_YELLOW_S
    return _distance_in_time(t_available) >= k * CAR_SLOT_M


def cars_through_green(queue_size: int, green_seconds: float) -> int:
    """
    Returns the number of queued cars (stopped, starting from rest) that
    clear the stop line this green phase.  We can assume green_seconds >= 5.

    _can_car_make_it is monotone non-increasing in k, so binary search finds
    the last valid k in O(log queue_size).
    """
    if queue_size <= 0 or green_seconds <= 0:
        return 0
    if not _can_car_make_it(0, green_seconds):
        return 0

    lo, hi = 0, queue_size - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _can_car_make_it(mid, green_seconds):
            lo = mid
        else:
            hi = mid - 1

    return lo + 1  # 0-indexed position → count


def cars_through_green_flowing(n_cars: int, green_seconds: float, headway_s: float) -> int:
    """
    Cars arrive at the stop line already at cruising speed with no queue ahead
    (green-wave / platoon arrival).  They pass through at the headway determined
    by the upstream road segment:
      - city streets: FLOWING_HEADWAY_SLOTS × CAR_SLOT_M / speed  (~0.91 s at 25 mph)
      - highway / LSD: fixed HIGHWAY_FLOWING_HEADWAY_S (1.5 s)
    No acceleration needed; throughput is roughly 2× the stopped-queue rate.
    """
    if n_cars <= 0 or green_seconds <= 0 or headway_s <= 0:
        return 0
    return min(n_cars, int(green_seconds / headway_s) + 1)


# ---------------------------------------------------------------------------
# TrafficLight
# ---------------------------------------------------------------------------

class TrafficLight:
    """
    N-phase signal built from the set of directions that actually have
    incoming edges at this intersection.

    Cycle: <dir0>_green → <dir0>_yellow → <dir1>_green → <dir1>_yellow → …

    Using direction strings (e.g. "ns", "ew") rather than hard-coded phases
    means 3-way intersections naturally get one phase per present direction
    instead of wasting green time on a direction with no approaches.
    """

    def __init__(
        self,
        active_directions: List[str],
        green_s: float = DEFAULT_GREEN_S,
        yellow_s: float = DEFAULT_YELLOW_S,
        offset_s: float = 0.0,
    ):
        if not active_directions:
            active_directions = ["ns", "ew"]

        self._PHASES: List[str] = []
        self._durations: Dict[str, float] = {}
        for d in active_directions:
            self._PHASES.append(f"{d}_green")
            self._PHASES.append(f"{d}_yellow")
            self._durations[f"{d}_green"] = green_s
            self._durations[f"{d}_yellow"] = yellow_s

        self._phase_idx = 0
        self._elapsed = 0.0

        cycle = sum(self._durations.values())
        t = offset_s % cycle
        while t >= self._durations[self._PHASES[self._phase_idx]]:
            t -= self._durations[self._PHASES[self._phase_idx]]
            self._phase_idx = (self._phase_idx + 1) % len(self._PHASES)
        self._elapsed = t

        # Snapshot for episode resets
        self._init_phase_idx = self._phase_idx
        self._init_elapsed = self._elapsed

    @property
    def phase(self) -> str:
        return self._PHASES[self._phase_idx]

    @property
    def active_direction(self) -> Optional[str]:
        """Direction name (e.g. 'ns', 'ew') if currently green, else None."""
        if self.phase.endswith("_green"):
            return self.phase[: -len("_green")]
        return None

    @property
    def current_phase_duration(self) -> float:
        return self._durations[self.phase]

    def green_remaining(self) -> float:
        if self.active_direction is None:
            return 0.0
        return self._durations[self.phase] - self._elapsed

    @property
    def phase_elapsed_s(self) -> float:
        """Seconds elapsed in the current phase (green or yellow)."""
        return self._elapsed

    @property
    def phase_remaining_s(self) -> float:
        """Seconds remaining in the current phase (green or yellow)."""
        return max(0.0, self._durations[self.phase] - self._elapsed)

    def set_phase_duration(self, duration_s: float) -> None:
        """Override the duration of the currently active phase (call at phase start)."""
        self._durations[self.phase] = max(duration_s, 5.0)

    def reset(self) -> None:
        """Restore light to its initial phase/elapsed for episode resets."""
        self._phase_idx = self._init_phase_idx
        self._elapsed = self._init_elapsed

    def step(self, dt: float) -> Optional[str]:
        """Advance by dt seconds. Returns the new phase name if it just changed."""
        self._elapsed += dt
        if self._elapsed >= self._durations[self.phase]:
            self._elapsed -= self._durations[self.phase]
            self._phase_idx = (self._phase_idx + 1) % len(self._PHASES)
            return self.phase
        return None


# ---------------------------------------------------------------------------
# Intersection
# ---------------------------------------------------------------------------

class Intersection:
    """
    A signalized intersection that supports 2-way, 3-way, and 4-way geometries.

    Two paths for cars arriving from an upstream segment:

    Green-wave arrival  — light is green for this approach AND the queue is
        empty.  The platoon arrives at full cruising speed and flows through
        without stopping.  Throughput uses cars_through_green_flowing().

    Queue catch-up — light is red, or cars are already waiting.  The arriving
        platoon decelerates to the back of the queue and stops.  Cars wait for
        the next green and accelerate from rest.  Throughput uses
        cars_through_green() (acceleration model, binary search).

    Signal phasing adapts to the intersection's actual geometry via
    reconfigure_signal(), called once after all edges are wired.
    """

    def __init__(
        self,
        node_id: int,
        lat: float,
        lon: float,
        green_s: float = DEFAULT_GREEN_S,
        yellow_s: float = DEFAULT_YELLOW_S,
        offset_s: float = 0.0,
    ):
        self.node_id = node_id
        self.lat = lat
        self.lon = lon

        # Saved so reconfigure_signal() can rebuild the light after edges are wired
        self._green_s = green_s
        self._yellow_s = yellow_s
        self._offset_s = offset_s

        # Placeholder 2-phase light; replaced by reconfigure_signal()
        self.traffic_light = TrafficLight(["ns", "ew"], green_s, yellow_s, offset_s)

        # incoming edge key → "ns" or "ew" (or whatever bearing class)
        self.edge_directions: Dict[Tuple[int, int, int], str] = {}

        # incoming edge key → count of waiting cars
        self.queues: Dict[Tuple[int, int, int], int] = defaultdict(int)

        # outgoing edge key → RoadSegment (wired by build_sim_graph)
        self.outgoing_segments: Dict[Tuple[int, int, int], "RoadSegment"] = {}

        # incoming edge key → valid outgoing edge keys (no U-turns)
        self.routing: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}

        self._green_dispatched = False
        self.total_cars_passed = 0

        # Optional RL hook: called at the start of each green phase so an agent
        # can call intersection.traffic_light.set_phase_duration() before dispatch.
        # Signature: (intersection: Intersection, current_time: float, direction: str) -> None
        self.on_green_start = None

        # Set of direction strings present at this intersection (e.g. {"ns", "ew"}).
        # Populated by reconfigure_signal() once all edges are wired.
        self._direction_set: set = set()

        # Per-direction stall timers: seconds since this direction last had green
        # while cars were waiting.  Reset to 0.0 when the direction goes green or
        # the queue drains.  Used to build the stagnation penalty in the RL reward.
        self.stall_time: Dict[str, float] = {}

        # Distance and bearing to the nearest highway on/off-ramp node.
        # Computed once by build_sim_graph() via _assign_ramp_distances().
        # Bearing is stored as (sin, cos) to avoid angle-wrap discontinuities.
        self.distance_to_ramp_m: float = float("inf")
        self.ramp_sin: float = 0.0   # sin(bearing toward nearest ramp)
        self.ramp_cos: float = 0.0   # cos(bearing toward nearest ramp)

        # One-way corridor indicator per signal direction.
        # 0.0 = bidirectional (or direction absent),
        # +1.0 = one-way in the positive sense (northbound / eastbound),
        # -1.0 = one-way in the negative sense (southbound / westbound).
        # Computed once by build_sim_graph() via _assign_oneway_features().
        self.ns_oneway: float = 0.0
        self.ew_oneway: float = 0.0

        # Nearest downstream neighbor in each cardinal direction, stored as
        # (neighbor_node_id, outgoing_edge_key).  None if no neighbor that way.
        # Computed once by build_sim_graph() via _assign_cardinal_neighbors().
        # Fixed ordering N/S/E/W aligns neighbor phase features with the
        # ns_oneway / ew_oneway flags so the network can correlate them.
        self.cardinal_neighbors: Dict[str, Optional[Tuple[int, Tuple[int, int, int]]]] = {
            "N": None, "S": None, "E": None, "W": None,
        }

        # "standard" for 4-or-fewer unique road connections; "complex" for 5+;
        # "boundary" for inside nodes on the simulation perimeter (exit edges).
        # Set by build_sim_graph() via _classify_complexity() / _mark_boundary_nodes().
        self.complexity_class: str = "standard"

        # Left-turn lane data.  Set by build_sim_graph() before reconfigure_signal().
        # left_turn_edges  : set of incoming edge keys that have a dedicated left-turn lane.
        # left_turn_fraction: edge_key → fraction of arriving cars that join the left queue.
        # queues_left      : separate per-edge queue for left-turning cars.
        # routing_left     : edge_key → list of perpendicular outgoing edge keys.
        self.left_turn_edges: set = set()
        self.left_turn_fraction: Dict[Tuple[int, int, int], float] = {}
        self.queues_left: Dict[Tuple[int, int, int], int] = defaultdict(int)
        self.routing_left: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}

        # Boundary / sink attributes — set by build_sim_graph().
        # is_boundary       : True for nodes on the simulation perimeter.
        # parking_sink_prob : fraction of arriving cars that park (absorbed, not routed).
        # inject_rate       : Poisson rate (cars/second) of incoming boundary traffic.
        # routing_weights   : bearing-based weights aligned with routing[key] lists.
        # entry_edge_keys   : incoming edge keys from outside nodes (enqueue injection here).
        self.is_boundary: bool = False
        self.parking_sink_prob: float = 0.0
        self.inject_rate: float = 0.0
        self.routing_weights: Dict[Tuple[int, int, int], List[float]] = {}
        # Incoming edge keys whose source is an outside (boundary) node.
        # Poisson arrivals are enqueued here each step so the boundary signal
        # controls when injected cars flow into the simulation interior.
        self.entry_edge_keys: List[Tuple[int, int, int]] = []

        # Optional manual signal override: list of phase groups, where each
        # group is a list of direction names that should be simultaneously
        # green.  E.g. [["ns", "ew"], ["ne"]] creates two phases: the first
        # has ns AND ew green together, the second has only ne green.
        # Set by simulation/manual_edits.py; used by reconfigure_signal().
        self._signal_override: Optional[List[List[str]]] = None

    def reconfigure_signal(self) -> None:
        """
        Replace the placeholder light with phases that match the actual geometry.

        If a manual signal override is set (_signal_override), use those phase
        groups directly.  Each group is a list of simultaneously-green directions
        joined with '+' to form a composite phase name ("ns+ew").

        Otherwise auto-detect phases from edge bearings.  For each direction
        present, if any incoming edge in that direction has a dedicated left-turn
        lane a protected left-turn phase is prepended (standard US lead-left):
            ns_left → ns → ew_left → ew  (phases without left turns are omitted)
        """
        if self._signal_override:
            # Build composite phase names; keep _direction_set as base dirs for
            # stall-timer per-direction queue tracking.
            phases = ["+".join(g) for g in self._signal_override if g]
            self._direction_set = {d for g in self._signal_override for d in g}
            if phases:
                self.traffic_light = TrafficLight(
                    phases, self._green_s, self._yellow_s, self._offset_s
                )
            return

        dirs = sorted(set(self.edge_directions.values()))
        phases: List[str] = []
        for d in dirs:
            # Protected left turn phase if any approach in this direction has a lane
            if any(
                k in self.left_turn_edges
                for k, ed in self.edge_directions.items()
                if ed == d
            ):
                phases.append(f"{d}_left")
            phases.append(d)
        self._direction_set = set(phases)
        if phases:
            self.traffic_light = TrafficLight(
                phases, self._green_s, self._yellow_s, self._offset_s
            )

    @property
    def total_queued(self) -> int:
        return sum(self.queues.values()) + sum(self.queues_left.values())

    def enqueue(self, edge_key: Tuple[int, int, int], n_cars: int) -> None:
        """Direct queue write — used for seeding initial traffic only."""
        self.queues[edge_key] += n_cars

    # ------------------------------------------------------------------
    # Arrival handling (called by SimulationEngine when a batch lands)
    # ------------------------------------------------------------------

    def handle_arrival(
        self,
        edge_key: Tuple[int, int, int],
        n_arrived: int,
        current_time: float,
        headway_s: float,
    ) -> None:
        """
        Route an arriving platoon.

        If the intersection is near a parking garage, a fraction of arriving
        cars pull in (parking_sink_prob).  The remainder follows the normal
        green-wave / queue-catch-up path, with left-turners split off first.
        """
        # ---- Parking sink: absorb some cars before any routing -----------
        if self.parking_sink_prob > 0.0 and n_arrived > 0:
            n_park = int(n_arrived * self.parking_sink_prob + 0.5)  # round-half-up
            if n_park > 0:
                self.total_cars_passed += n_park
                n_arrived -= n_park
                if n_arrived <= 0:
                    return

        # ---- Split left-turners off first --------------------------------
        fraction_left = self.left_turn_fraction.get(edge_key, 0.0)
        n_left = round(n_arrived * fraction_left) if fraction_left > 0.0 else 0
        n_through = n_arrived - n_left

        if n_left > 0:
            self.queues_left[edge_key] += n_left

        if n_through <= 0:
            return

        # ---- Through traffic: green-wave or queue catch-up ---------------
        existing_queue = self.queues.get(edge_key, 0)
        edge_dir = self.edge_directions.get(edge_key)
        # Support composite simultaneous phases like "ns+ew"
        green_for_edge = (
            edge_dir is not None
            and edge_dir in _active_dirs(self.traffic_light.active_direction)
        )

        if green_for_edge and existing_queue == 0:
            green_rem = self.traffic_light.green_remaining()
            n_flow = cars_through_green_flowing(n_through, green_rem, headway_s)
            n_stop = n_through - n_flow
            if n_flow > 0:
                sent = self._dispatch(edge_key, n_flow, current_time)
                self.total_cars_passed += sent
                n_stop += n_flow - sent
            if n_stop > 0:
                self.queues[edge_key] += n_stop
        else:
            self.queues[edge_key] += n_through

    # ------------------------------------------------------------------
    # Scheduled green-phase dispatch (called by step())
    # ------------------------------------------------------------------

    def step(self, dt: float, current_time: float) -> None:
        new_phase = self.traffic_light.step(dt)

        # Re-arm dispatch flag on every yellow entry so the next green fires
        if new_phase is not None and new_phase.endswith("_yellow"):
            self._green_dispatched = False

        active_dir = self.traffic_light.active_direction

        # Stall timers run every step regardless of signal phase
        self._update_stall_timers(dt, active_dir)

        if active_dir is None or self._green_dispatched:
            return

        # First step of this green window (including simulation start mid-green)
        self._green_dispatched = True

        # RL hook: agent may call set_phase_duration() to override green length
        if self.on_green_start is not None:
            self.on_green_start(self, current_time, active_dir)

        green_s = self.traffic_light.green_remaining()
        self._dispatch_green(active_dir, green_s, current_time)

    def _update_stall_timers(self, dt: float, active_dir: Optional[str]) -> None:
        """
        Increment per-direction stall timers each simulation step.
        Left-turn directions ("ns_left", "ew_left") check queues_left; through
        directions ("ns", "ew") check the regular queues.
        Composite simultaneous phases ("ns+ew") are treated as active for each
        constituent base direction.
        """
        cur_dirs = _active_dirs(active_dir)
        for direction in self._direction_set:
            if direction.endswith("_left"):
                base_dir = direction[: -len("_left")]
                is_active = active_dir is not None and active_dir == f"{base_dir}_left"
            else:
                is_active = direction in cur_dirs
            if is_active:
                self.stall_time[direction] = 0.0
            else:
                if direction.endswith("_left"):
                    base_dir = direction[: -len("_left")]
                    dir_q = sum(
                        q for k, q in self.queues_left.items()
                        if self.edge_directions.get(k) == base_dir
                        and k in self.left_turn_edges
                    )
                else:
                    dir_q = sum(
                        q for k, q in self.queues.items()
                        if self.edge_directions.get(k) == direction
                    )
                if dir_q > 0:
                    self.stall_time[direction] = self.stall_time.get(direction, 0.0) + dt
                else:
                    self.stall_time[direction] = 0.0

    def _dispatch_green(
        self, active_dir: str, green_s: float, current_time: float
    ) -> None:
        """
        Drain queued cars using the acceleration-from-rest model.

        For a normal direction ("ns", "ew") drain the through queue.
        For a left-turn direction ("ns_left", "ew_left") drain queues_left on
        edges that have a left-turn lane, routing them to perpendicular streets.
        """
        if active_dir.endswith("_left"):
            base_dir = active_dir[: -len("_left")]
            for in_key, direction in self.edge_directions.items():
                if direction != base_dir or in_key not in self.left_turn_edges:
                    continue
                queue = self.queues_left.get(in_key, 0)
                if queue == 0:
                    continue
                n = cars_through_green(queue, green_s)
                if n > 0:
                    sent = self._dispatch_left(in_key, n, current_time)
                    self.queues_left[in_key] -= sent
                    self.total_cars_passed += sent
        else:
            # Support composite simultaneous phases like "ns+ew"
            active_dirs_set = _active_dirs(active_dir)
            for in_key, direction in self.edge_directions.items():
                if direction not in active_dirs_set:
                    continue
                queue = self.queues.get(in_key, 0)
                if queue == 0:
                    continue
                n = cars_through_green(queue, green_s)
                if n > 0:
                    sent = self._dispatch(in_key, n, current_time)
                    self.queues[in_key] -= sent
                    self.total_cars_passed += sent

    def _dispatch(
        self,
        in_edge_key: Tuple[int, int, int],
        n_cars: int,
        current_time: float,
    ) -> int:
        """
        Shared routing step for both green-wave and queued dispatch.
        Distributes n_cars across outgoing segments weighted by bearing similarity
        (straight-ahead bias via routing_weights), equal split if no weights stored.
        Returns the number actually sent (may be less than n_cars if outgoing
        segments are at capacity — caller keeps the remainder in the queue).
        Cars with no valid outgoing route exit the simulation and are fully counted.
        """
        out_keys = self.routing.get(in_edge_key, [])
        if not out_keys:
            return n_cars  # dead-end or boundary — all cars leave simulation

        weights = self.routing_weights.get(in_edge_key)
        allocations = _weighted_split(
            n_cars, weights if weights else [1.0] * len(out_keys)
        )

        total_sent = 0
        for out_key, out_n in zip(out_keys, allocations):
            if out_n <= 0:
                continue
            seg = self.outgoing_segments.get(out_key)
            if seg is not None:
                total_sent += seg.dispatch(out_n, current_time)
            else:
                total_sent += out_n  # no segment object → exits simulation
        return total_sent

    def _dispatch_left(
        self,
        in_edge_key: Tuple[int, int, int],
        n_cars: int,
        current_time: float,
    ) -> int:
        """Like _dispatch but routes left-turn cars onto perpendicular outgoing segments."""
        out_keys = self.routing_left.get(in_edge_key, [])
        if not out_keys:
            return n_cars  # no perpendicular exit — cars leave simulation

        per_route = n_cars // len(out_keys)
        remainder = n_cars % len(out_keys)
        total_sent = 0
        for i, out_key in enumerate(out_keys):
            out_n = per_route + (1 if i < remainder else 0)
            if out_n <= 0:
                continue
            seg = self.outgoing_segments.get(out_key)
            if seg is not None:
                total_sent += seg.dispatch(out_n, current_time)
            else:
                total_sent += out_n
        return total_sent
