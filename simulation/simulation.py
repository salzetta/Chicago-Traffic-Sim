from __future__ import annotations
import math
import random
from typing import Dict, List, Optional, Tuple

from .intersection import Intersection
from .road_segment import RoadSegment


def _poisson_sample(rate: float, rng: random.Random) -> int:
    """Sample from Poisson(rate) via Knuth's algorithm. Works well for rate < ~20."""
    if rate <= 0.0:
        return 0
    L = math.exp(-rate)
    k, p = 0, 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return k - 1


class SimulationEngine:
    """
    Discrete time-step simulation engine.

    Each step:
      1. Advance each intersection's traffic light; dispatch cars onto road
         segments when a green phase begins.
      2. Collect cars that have completed their segment journey and enqueue
         them at the downstream intersection for the next cycle.

    This ordering means cars dispatched in step N arrive at the earliest
    in step N+1 (or later, depending on travel time).
    """

    def __init__(
        self,
        intersections: Dict[int, Intersection],
        road_segments: Dict[Tuple[int, int, int], RoadSegment],
        time_step_s: float = 1.0,
    ):
        self.intersections = intersections
        self.road_segments = road_segments
        self.dt = time_step_s
        self.current_time = 0.0
        self._rng = random.Random(42)

    def seed_traffic(self, avg_occupancy: float = 0.3, seed: int = 42) -> None:
        """
        Place an initial car load into intersection queues.
        Regular segments: avg_occupancy × max_capacity (with per-segment noise).
        Highway segments: fixed density of 30 cars/km (capacity is unbounded).
        """
        rng = random.Random(seed)
        for edge_key, seg in self.road_segments.items():
            if seg.is_highway:
                n = int(seg.length_m / 1000 * 30 * rng.uniform(0.5, 1.5))
            else:
                target = avg_occupancy * seg.max_capacity * rng.uniform(0.5, 1.5)
                n = max(0, min(int(target), int(seg.max_capacity)))
            if n > 0 and seg.to_node in self.intersections:
                self.intersections[seg.to_node].enqueue(edge_key, n)

    def reset(self, avg_occupancy: float = 0.3, seed: int = 0) -> None:
        """Reset all state for a new training episode."""
        for inter in self.intersections.values():
            inter.queues.clear()
            inter.queues_left.clear()
            inter.total_cars_passed = 0
            inter._green_dispatched = False
            inter.stall_time.clear()
            inter.traffic_light.reset()
        for seg in self.road_segments.values():
            seg._in_transit.clear()
            seg.cars_in_transit = 0
        self.current_time = 0.0
        self._rng = random.Random(seed)
        self.seed_traffic(avg_occupancy=avg_occupancy, seed=seed)

    def step(self) -> None:
        # 1. Advance lights; dispatch onto segments when green begins
        for intersection in self.intersections.values():
            intersection.step(self.dt, self.current_time)

        # 2. Inject Poisson arrivals at boundary nodes.
        #    Cars are enqueued into the boundary node's own queue (keyed by the
        #    incoming outside-edge) so the boundary signal meters when they enter.
        #    Capped by available road capacity so queue + in_transit ≤ max_capacity.
        for inter in self.intersections.values():
            if inter.inject_rate > 0.0 and inter.entry_edge_keys:
                n = _poisson_sample(inter.inject_rate * self.dt, self._rng)
                if n > 0:
                    n_per = max(1, n // len(inter.entry_edge_keys))
                    for ek in inter.entry_edge_keys:
                        seg = self.road_segments.get(ek)
                        if seg is not None and not seg.is_highway:
                            current_q = inter.queues.get(ek, 0)
                            available = max(0, int(seg.max_capacity) - current_q - seg.cars_in_transit)
                            add = min(n_per, available)
                        else:
                            add = n_per
                        if add > 0:
                            inter.queues[ek] += add

        # 3. Deliver arriving platoons; each intersection decides green-wave vs queue.
        #    Cars reaching outside nodes (boundary exits) silently vanish — they were
        #    already counted in total_cars_passed when dispatched from the inside node.
        for edge_key, seg in self.road_segments.items():
            arrived = seg.collect_arrivals(self.current_time)
            if arrived > 0 and seg.to_node in self.intersections:
                self.intersections[seg.to_node].handle_arrival(
                    edge_key, arrived, self.current_time, seg.flowing_headway_s
                )

        self.current_time += self.dt

    def run(self, duration_s: float, report_every_s: float = 300.0) -> None:
        steps = int(duration_s / self.dt)
        next_report = report_every_s
        for _ in range(steps):
            self.step()
            if self.current_time >= next_report:
                self._print_report()
                next_report += report_every_s

    def stats(self) -> dict:
        total_queued = sum(i.total_queued for i in self.intersections.values())
        total_passed = sum(i.total_cars_passed for i in self.intersections.values())
        total_in_transit = sum(s.cars_in_transit for s in self.road_segments.values())

        max_occ, max_occ_key = 0.0, None
        for key, seg in self.road_segments.items():
            if seg.occupancy > max_occ:
                max_occ = seg.occupancy
                max_occ_key = key

        max_queue, max_queue_node = 0, None
        for node_id, inter in self.intersections.items():
            q = inter.total_queued
            if q > max_queue:
                max_queue = q
                max_queue_node = node_id

        return {
            "sim_time_s": self.current_time,
            "n_intersections": len(self.intersections),
            "n_segments": len(self.road_segments),
            "cars_queued": total_queued,
            "cars_in_transit": total_in_transit,
            "cars_passed": total_passed,
            "most_congested_segment": max_occ_key,
            "most_congested_occupancy": max_occ,
            "busiest_queue_node": max_queue_node,
            "busiest_queue_size": max_queue,
        }

    def _print_report(self) -> None:
        s = self.stats()
        print(
            f"  t={s['sim_time_s']/60:.1f}min | "
            f"queued={s['cars_queued']} | "
            f"in_transit={s['cars_in_transit']} | "
            f"passed={s['cars_passed']}"
        )
