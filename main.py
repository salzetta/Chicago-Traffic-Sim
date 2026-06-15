"""
Chicago Traffic Simulation — Phases 1 & 2

Loads a real street graph via OSMnx, builds intersection queues with
traffic lights, and runs a discrete time-step simulation.  No individual
car positions are tracked: throughput per green phase is calculated from
the headway model (one car departs every STARTUP_HEADWAY_S seconds).

Usage:
    python main.py
"""

from simulation.graph import build_sim_graph, segment_capacity_report
from simulation.simulation import SimulationEngine
from simulation.config import CAR_SLOT_M, AVG_CAR_LENGTH_M, MIN_GAP_M


def main():
    # --- Phase 1: Build street graph ---
    G, intersections, road_segments = build_sim_graph(
        address="The Loop, Chicago, Illinois, USA",
        dist_m=800,
        green_s=30.0,
        yellow_s=4.0,
    )

    # Road segment capacity report
    report = segment_capacity_report(road_segments)
    print(f"\nCar slot size: {CAR_SLOT_M:.2f} m  "
          f"(avg car {AVG_CAR_LENGTH_M} m + {MIN_GAP_M} m gap)")
    print(f"Road segments: {report['n_segments']}")
    print(f"  Length  — min: {report['length_m']['min']:.1f} m, "
          f"max: {report['length_m']['max']:.1f} m, "
          f"avg: {report['length_m']['avg']:.1f} m")
    print(f"  Capacity — min: {report['capacity']['min']} cars, "
          f"max: {report['capacity']['max']} cars, "
          f"avg: {report['capacity']['avg']:.1f} cars")
    print(f"\n  Busiest segment {report['busiest_segment']}: "
          f"{report['busiest_length_m']:.1f} m → {report['busiest_capacity']} cars max")
    print(f"  Shortest segment {report['shortest_segment']}: "
          f"{report['shortest_length_m']:.1f} m → {report['shortest_capacity']} cars max")

    # --- Phase 2: Run simulation ---
    print("\n--- Phase 2: Simulation ---")
    engine = SimulationEngine(intersections, road_segments, time_step_s=1.0)
    engine.seed_traffic(avg_occupancy=0.3)

    initial = engine.stats()
    print(f"Initial state: {initial['cars_queued']} cars queued across "
          f"{initial['n_intersections']} intersections")

    print("\nRunning 1-hour simulation (reporting every 5 min of sim time):")
    engine.run(duration_s=3600, report_every_s=300)

    final = engine.stats()
    print(f"\nFinal state after {final['sim_time_s']/3600:.1f} sim-hours:")
    print(f"  Cars still queued:   {final['cars_queued']}")
    print(f"  Cars in transit:     {final['cars_in_transit']}")
    print(f"  Cars passed through: {final['cars_passed']}")

    if final["most_congested_segment"]:
        seg = road_segments[final["most_congested_segment"]]
        print(f"  Most congested segment: {seg.edge_key} "
              f"({seg.length_m:.0f} m, {seg.max_capacity} car capacity, "
              f"{final['most_congested_occupancy']*100:.0f}% occupied)")

    if final["busiest_queue_node"]:
        node = intersections[final["busiest_queue_node"]]
        print(f"  Largest queue: node {node.node_id} "
              f"({final['busiest_queue_size']} cars waiting)")


if __name__ == "__main__":
    main()
