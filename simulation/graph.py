from __future__ import annotations
import math
import random
from typing import Dict, Tuple

import networkx as nx
import osmnx as ox

from .config import DEFAULT_GREEN_S, DEFAULT_YELLOW_S, DEFAULT_SPEED_LIMIT_MPS, MPH_TO_MPS, HIGHWAY_FLOWING_HEADWAY_S
from .intersection import Intersection
from .road_segment import RoadSegment


_TURN_TAGS = ["turn:lanes", "turn:lanes:forward", "turn:lanes:backward"]


def _parse_left_fraction(turn_val) -> float:
    """
    Parse a turn:lanes string such as "left|through|right" and return the
    fraction of lanes that can turn left (0.0 if none).

    Shared lanes like "left;through" contribute 1/k where k is the number of
    movements in that lane, reflecting the proportion of cars that turn left.
    """
    if not turn_val:
        return 0.0
    if isinstance(turn_val, list):
        # OSMnx may merge duplicate edges into a list; take the first entry.
        turn_val = next((v for v in turn_val if v), None)
        if not turn_val:
            return 0.0
    lanes = str(turn_val).split("|")
    total = len(lanes)
    left_weight = 0.0
    for lane in lanes:
        movements = [m.strip() for m in lane.split(";") if m.strip()]
        if not movements:
            movements = ["through"]
        if "left" in movements:
            left_weight += 1.0 / len(movements)
    return left_weight / total if total else 0.0


def _assign_left_turn_lanes(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
) -> None:
    """
    Inspect each incoming edge's turn:lanes tag.  Edges with a left-turn lane
    are recorded on the downstream intersection so reconfigure_signal() can
    add a protected left-turn phase, and handle_arrival() can split arriving
    cars into separate left-turn and through queues.
    """
    n_lt = 0
    for u, v, k, data in G.edges(keys=True, data=True):
        if v not in intersections:
            continue
        tl_val = data.get("turn:lanes") or data.get("turn:lanes:forward")
        fraction = _parse_left_fraction(tl_val)
        if fraction > 0.0:
            edge_key = (u, v, k)
            intersections[v].left_turn_edges.add(edge_key)
            intersections[v].left_turn_fraction[edge_key] = fraction
            n_lt += 1
    print(f"  Left-turn lane approaches: {n_lt}")


def _bearing_to_direction(bearing: float) -> str:
    """
    Classify a compass bearing (degrees clockwise from north) as 'ns' or 'ew'.
    NS: roughly north (315-45°) or south (135-225°).
    EW: roughly east (45-135°) or west (225-315°).
    """
    b = bearing % 360
    if b < 45 or b >= 315 or (135 <= b < 225):
        return "ns"
    return "ew"


_HIGHWAY_OSM_TAGS = {"motorway", "motorway_link", "trunk", "trunk_link"}


def _is_highway(edge_data: dict) -> bool:
    """True for motorways and trunk roads (includes Lake Shore Drive / US-41)."""
    hw = edge_data.get("highway", "")
    if isinstance(hw, list):
        hw = hw[0]
    return str(hw).lower() in _HIGHWAY_OSM_TAGS


def _parse_speed_limit(edge_data: dict) -> float:
    """Extract speed limit in m/s from OSMnx edge attributes."""
    raw = edge_data.get("maxspeed")
    if raw is None:
        return DEFAULT_SPEED_LIMIT_MPS
    if isinstance(raw, list):
        raw = raw[0]
    try:
        parts = str(raw).split()
        val = float(parts[0])
        unit = parts[1].lower() if len(parts) > 1 else "mph"
        if "km" in unit or "kph" in unit:
            return val / 3.6
        return val * MPH_TO_MPS
    except (ValueError, IndexError):
        return DEFAULT_SPEED_LIMIT_MPS


def _assign_cardinal_neighbors(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
) -> None:
    """
    For each intersection, find the nearest downstream neighbor in each of
    the four cardinal directions (N, S, E, W) based on outgoing edge bearing.

    When multiple outgoing edges fall in the same quadrant, the one whose
    bearing is closest to the slot's centre (0 / 90 / 180 / 270°) wins.

    Stored as inter.cardinal_neighbors = {"N": (node_id, edge_key) | None, ...}
    """
    _SLOTS = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}

    def _bearing_diff(b1: float, b2: float) -> float:
        d = abs(b1 - b2) % 360
        return min(d, 360 - d)

    def _slot(bearing: float) -> str:
        bearing = bearing % 360
        if bearing >= 315 or bearing < 45:
            return "N"
        if bearing < 135:
            return "E"
        if bearing < 225:
            return "S"
        return "W"

    for node_id, inter in intersections.items():
        best_dev: Dict[str, float] = {s: float("inf") for s in _SLOTS}

        for u, v, k in G.out_edges(node_id, keys=True):
            if v not in intersections or v == node_id:
                continue
            bearing = float(G.edges[(u, v, k)].get("bearing", 0.0)) % 360
            s = _slot(bearing)
            dev = _bearing_diff(bearing, _SLOTS[s])
            if dev < best_dev[s]:
                best_dev[s] = dev
                inter.cardinal_neighbors[s] = (v, (u, v, k))


def _assign_oneway_features(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
) -> None:
    """
    For each intersection, set ns_oneway and ew_oneway:
        0.0  — direction absent or bidirectional street present
       +1.0  — all NS approaches are northbound one-way
       -1.0  — all NS approaches are southbound one-way
       +1.0  — all EW approaches are eastbound one-way
       -1.0  — all EW approaches are westbound one-way

    Detection: an approach direction is one-way when every incoming edge
    classified to that direction lacks a reverse edge in G.  The flow
    direction is inferred from the average bearing of those edges.
    """
    for inter in intersections.values():
        for direction, attr in (("ns", "ns_oneway"), ("ew", "ew_oneway")):
            bearings = []
            all_oneway = True

            for edge_key, edge_dir in inter.edge_directions.items():
                if edge_dir != direction:
                    continue
                u, v, _k = edge_key
                bearings.append(float(G.edges[edge_key].get("bearing", 0.0)))
                if G.has_edge(v, u):   # reverse exists → bidirectional street
                    all_oneway = False

            if not bearings or not all_oneway:
                continue   # leave attribute at 0.0

            avg = (sum(bearings) / len(bearings)) % 360
            if direction == "ns":
                # Bearing near 0°/360° → northbound; near 180° → southbound
                setattr(inter, attr, 1.0 if (avg < 90 or avg > 270) else -1.0)
            else:
                # Bearing near 90° → eastbound; near 270° → westbound
                setattr(inter, attr, 1.0 if 0 < avg < 180 else -1.0)


def _classify_complexity(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
    threshold: int = 5,
) -> None:
    """
    Mark intersections with >= threshold unique road connections as 'complex'.
    These nodes (5-way intersections, Wacker Drive confluences, etc.) get their
    own shared-weight network in the trainer rather than sharing weights with
    standard 4-way/T-junction intersections.
    """
    n_complex = 0
    for nid, inter in intersections.items():
        nbrs: set = set()
        for u, v, _k in G.in_edges(nid, keys=True):
            if u != nid:
                nbrs.add(u)
        for u, v, _k in G.out_edges(nid, keys=True):
            if v != nid:
                nbrs.add(v)
        if len(nbrs) >= threshold:
            inter.complexity_class = "complex"
            n_complex += 1
    print(f"  Complex intersections (≥{threshold} connections): {n_complex}")


def _find_ramp_nodes(G: nx.MultiDiGraph) -> set:
    """
    Return the set of OSM nodes that sit at the boundary between highway
    (motorway / trunk) edges and regular street edges.  These are the
    physical on/off-ramp junction points.
    """
    highway_nodes: set = set()
    regular_nodes: set = set()
    for u, v, _key, data in G.edges(keys=True, data=True):
        if _is_highway(data):
            highway_nodes.update([u, v])
        else:
            regular_nodes.update([u, v])
    return highway_nodes & regular_nodes


def _assign_ramp_distances(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
    ramp_nodes: set,
) -> None:
    """
    Set Intersection.distance_to_ramp_m for every intersection using the
    Euclidean (great-circle approximation) distance to the nearest ramp node.
    If no ramp nodes exist the attribute keeps its default of float('inf').
    """
    if not ramp_nodes:
        return

    ramp_coords = [
        (G.nodes[n]["y"], G.nodes[n]["x"])
        for n in ramp_nodes
        if n in G.nodes
    ]
    if not ramp_coords:
        return

    LAT_M = 111_000.0       # metres per degree latitude
    LON_M = 82_500.0        # metres per degree longitude at ~42°N (Chicago)

    for inter in intersections.values():
        best_sq = float("inf")
        best_dy = 0.0
        best_dx = 0.0
        for rlat, rlon in ramp_coords:
            dy = (rlat - inter.lat) * LAT_M   # + = north
            dx = (rlon - inter.lon) * LON_M   # + = east
            sq = dy * dy + dx * dx
            if sq < best_sq:
                best_sq, best_dy, best_dx = sq, dy, dx
        inter.distance_to_ramp_m = best_sq ** 0.5
        if best_sq > 0.0:
            angle = math.atan2(best_dx, best_dy)   # 0 = north, π/2 = east
            inter.ramp_sin = math.sin(angle)
            inter.ramp_cos = math.cos(angle)
        else:
            inter.ramp_sin = 0.0
            inter.ramp_cos = 0.0


def build_sim_graph(
    address: str = "The Loop, Chicago, Illinois, USA",
    dist_m: int = 800,
    green_s: float = DEFAULT_GREEN_S,
    yellow_s: float = DEFAULT_YELLOW_S,
    seed: int = 42,
) -> Tuple[nx.MultiDiGraph, Dict[int, Intersection], Dict[Tuple[int, int, int], RoadSegment]]:
    """
    Download a drive network centered on `address` within `dist_m` meters,
    then build Intersection and RoadSegment objects for the simulation.

    Returns
    -------
    G               : raw OSMnx MultiDiGraph
    intersections   : node_id → Intersection
    road_segments   : (u, v, key) → RoadSegment
    """
    rng = random.Random(seed)
    cycle_s = 2 * (green_s + yellow_s)

    # Ensure turn:lanes tags are fetched alongside the default edge attributes.
    for tag in _TURN_TAGS:
        if tag not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + [tag]

    print(f"Fetching street graph for '{address}' (radius={dist_m}m)...")
    G = ox.graph_from_address(address=address, dist=dist_m, network_type="drive")
    G = ox.add_edge_bearings(G)
    print(f"  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    intersections: Dict[int, Intersection] = {}
    road_segments: Dict[Tuple[int, int, int], RoadSegment] = {}

    # --- Build intersections ---
    for node_id, data in G.nodes(data=True):
        lat = data.get("y", 0.0)   # OSMnx geographic CRS: y=lat, x=lon
        lon = data.get("x", 0.0)
        offset = rng.uniform(0, cycle_s)  # random phase offset for each intersection
        intersections[node_id] = Intersection(node_id, lat, lon, green_s, yellow_s, offset)

    # --- Build road segments, assign edge directions, wire outgoing segments ---
    for u, v, key, data in G.edges(keys=True, data=True):
        edge_key = (u, v, key)
        length_m = float(data.get("length", 100.0))
        speed_mps = _parse_speed_limit(data)
        bearing = float(data.get("bearing", 0.0))
        direction = _bearing_to_direction(bearing)

        seg = RoadSegment(edge_key, length_m, speed_mps, is_highway=_is_highway(data))
        road_segments[edge_key] = seg

        # Incoming edge direction at the downstream intersection
        if v in intersections:
            intersections[v].edge_directions[edge_key] = direction

        # Wire outgoing segment from the upstream intersection
        if u in intersections:
            intersections[u].outgoing_segments[edge_key] = seg

    # --- Build routing tables (no U-turns) ---
    for node_id, intersection in intersections.items():
        for in_key in intersection.edge_directions:
            in_source = in_key[0]  # the node the car came from
            # Valid exits: outgoing edges that don't return to in_source
            out_keys = [
                (u2, v2, k2)
                for u2, v2, k2 in G.out_edges(node_id, keys=True)
                if v2 != in_source
            ]
            intersection.routing[in_key] = out_keys

    # --- Detect left-turn lanes before signal reconfiguration ---
    _assign_left_turn_lanes(G, intersections)

    # --- Left-turn routing: send cars to the perpendicular direction ---
    for node_id, intersection in intersections.items():
        for in_key, in_dir in intersection.edge_directions.items():
            if in_key not in intersection.left_turn_edges:
                continue
            in_source = in_key[0]
            cross_dir = "ew" if in_dir == "ns" else "ns"
            intersection.routing_left[in_key] = [
                (u2, v2, k2)
                for u2, v2, k2 in G.out_edges(node_id, keys=True)
                if v2 != in_source
                and _bearing_to_direction(
                    float(G.edges[(u2, v2, k2)].get("bearing", 0))
                ) == cross_dir
            ]

    # --- Reconfigure each signal to only phase through present directions ---
    # A 4-way intersection gets ["ew", "ns"]; a T-junction missing one leg
    # still gets both if both directions are represented among its approaches.
    # An intersection whose approaches are all in one direction gets 1 phase.
    n_phases = {1: 0, 2: 0}
    for intersection in intersections.values():
        intersection.reconfigure_signal()
        n = len(set(intersection.edge_directions.values()))
        n_phases[n] = n_phases.get(n, 0) + 1
    phase_summary = ", ".join(f"{n}-direction: {c}" for n, c in sorted(n_phases.items()) if c)
    print(f"  Signal phases — {phase_summary}")
    n_hw = sum(1 for s in road_segments.values() if s.is_highway)
    print(f"  Highway segments (unbounded cap, {HIGHWAY_FLOWING_HEADWAY_S}s headway): {n_hw}")

    _assign_cardinal_neighbors(G, intersections)
    _assign_oneway_features(G, intersections)
    n_oneway = sum(
        1 for i in intersections.values() if i.ns_oneway != 0.0 or i.ew_oneway != 0.0
    )
    print(f"  One-way corridor intersections: {n_oneway}")
    _classify_complexity(G, intersections)

    ramp_nodes = _find_ramp_nodes(G)
    _assign_ramp_distances(G, intersections, ramp_nodes)
    print(f"  Highway ramp nodes (on/off-ramp junctions): {len(ramp_nodes)}")

    return G, intersections, road_segments


def segment_capacity_report(road_segments: Dict[Tuple[int, int, int], RoadSegment]) -> dict:
    """Summary statistics on road segment capacities (finite-capacity segments only)."""
    all_segs = list(road_segments.values())
    segs = [s for s in all_segs if not s.is_highway]
    if not segs:
        return {}

    by_capacity = sorted(segs, key=lambda s: s.max_capacity, reverse=True)
    by_length = sorted(segs, key=lambda s: s.length_m)
    lengths = [s.length_m for s in segs]
    caps = [s.max_capacity for s in segs]

    return {
        "n_segments": len(all_segs),
        "n_highway": len(all_segs) - len(segs),
        "length_m": {"min": min(lengths), "max": max(lengths), "avg": sum(lengths) / len(lengths)},
        "capacity": {"min": min(caps), "max": max(caps), "avg": sum(caps) / len(caps)},
        "busiest_segment": by_capacity[0].edge_key,
        "busiest_capacity": by_capacity[0].max_capacity,
        "busiest_length_m": by_capacity[0].length_m,
        "shortest_segment": by_length[0].edge_key,
        "shortest_length_m": by_length[0].length_m,
        "shortest_capacity": by_length[0].max_capacity,
    }
