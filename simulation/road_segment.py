from __future__ import annotations
from typing import List, Tuple

from .config import (
    CAR_SLOT_M, DEFAULT_SPEED_LIMIT_MPS,
    FLOWING_HEADWAY_SLOTS, HIGHWAY_FLOWING_HEADWAY_S,
)


class RoadSegment:
    """
    A directed road segment between two intersections.

    Regular segments enforce a max_capacity (length / car_slot_size): once full,
    dispatch() refuses new cars and returns 0, creating spillback at the upstream
    intersection.

    Highway segments (motorway / trunk / LSD) have unbounded capacity and a
    fixed 1.5-second inter-car headway instead of the distance-based headway
    used on city streets.
    """

    def __init__(
        self,
        edge_key: Tuple[int, int, int],
        length_m: float,
        speed_limit_mps: float = DEFAULT_SPEED_LIMIT_MPS,
        is_highway: bool = False,
    ):
        self.edge_key = edge_key
        self.from_node: int = edge_key[0]
        self.to_node: int = edge_key[1]

        self.length_m = max(length_m, CAR_SLOT_M)
        self.speed_limit_mps = max(speed_limit_mps, 1.0)
        self.is_highway = is_highway
        self.travel_time_s: float = self.length_m / self.speed_limit_mps

        if is_highway:
            self.max_capacity: float = float("inf")
            # Fixed time gap between successive cars at highway speeds
            self.flowing_headway_s: float = HIGHWAY_FLOWING_HEADWAY_S
        else:
            # Bumper-to-bumper slots on the segment
            self.max_capacity = max(1, int(self.length_m / CAR_SLOT_M))
            # Front-to-front spacing = FLOWING_HEADWAY_SLOTS × slot width
            self.flowing_headway_s = FLOWING_HEADWAY_SLOTS * CAR_SLOT_M / self.speed_limit_mps

        self._in_transit: List[Tuple[float, int]] = []
        self.cars_in_transit: int = 0

        # Set by build_sim_graph to the downstream Intersection (when inside the sim).
        # dispatch() uses it to include the queued cars in the capacity check so that
        # queue + in_transit never exceeds max_capacity (proper spillback modelling).
        self.to_intersection = None

    @property
    def occupancy(self) -> float:
        """Fraction of capacity in use (queue + in-transit); 0.0 for highways."""
        if self.is_highway:
            return 0.0
        queued = 0
        if self.to_intersection is not None:
            queued = (self.to_intersection.queues.get(self.edge_key, 0)
                      + self.to_intersection.queues_left.get(self.edge_key, 0))
        return (self.cars_in_transit + queued) / self.max_capacity

    def dispatch(self, n_cars: int, current_time: float) -> int:
        """
        Release n_cars from the upstream intersection onto this segment.

        Available capacity = max_capacity − cars_in_transit − downstream_queue.
        Accounting for the downstream queue prevents queue + in_transit from
        exceeding max_capacity (spillback propagates upstream correctly).

        Returns the number actually dispatched; undispatched cars stay in the
        caller's queue.
        """
        if n_cars <= 0:
            return 0
        if not self.is_highway:
            queued = 0
            if self.to_intersection is not None:
                queued = (self.to_intersection.queues.get(self.edge_key, 0)
                          + self.to_intersection.queues_left.get(self.edge_key, 0))
            available = max(0, int(self.max_capacity) - self.cars_in_transit - queued)
            n_cars = min(n_cars, available)
        if n_cars <= 0:
            return 0
        self._in_transit.append((current_time + self.travel_time_s, n_cars))
        self.cars_in_transit += n_cars
        return n_cars

    def collect_arrivals(self, current_time: float) -> int:
        """Return cars that completed their journey by current_time."""
        arrived = 0
        remaining: List[Tuple[float, int]] = []
        for arrival_time, count in self._in_transit:
            if arrival_time <= current_time:
                arrived += count
            else:
                remaining.append((arrival_time, count))
        self._in_transit = remaining
        self.cars_in_transit -= arrived
        return arrived
