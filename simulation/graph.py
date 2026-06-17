from __future__ import annotations
import math
import random
from typing import Dict, Tuple

import networkx as nx
import osmnx as ox

from .config import DEFAULT_GREEN_S, DEFAULT_YELLOW_S, DEFAULT_SPEED_LIMIT_MPS, MPH_TO_MPS, HIGHWAY_FLOWING_HEADWAY_S
from .intersection import Intersection
from .road_segment import RoadSegment
from .manual_edits import apply_signal_overrides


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


_DEFAULT_INJECT_RATE = 0.3   # Poisson cars/second injected at each boundary node
_CONSOLIDATE_TOL_M   = 10.0  # merge radius for split one-way nodes (metres)

# Tunnel attribute values that indicate a surface (non-underground) road.
_SURFACE_TUNNEL_VALUES = frozenset(("", "no", "0", "false", "none", "nan"))

# Pre-consolidation OSM node IDs that need a higher merge tolerance.
# These are the two halves of the E Congress Plaza Dr / E Ida B Wells Dr
# cluster near Grant Park — 30.6 m apart, just above the default 10 m threshold.
# Tolerance 16 m merges them (16+16=32 > 30.6) without pulling in any other
# node (nearest neighbour is 75 m away).
_HIGH_TOLERANCE_OSMIDS: frozenset = frozenset({27440242, 2787305648})
_HIGH_TOLERANCE_M: float = 16.0


def _node_tolerances(G: nx.MultiDiGraph, default_m: float = _CONSOLIDATE_TOL_M) -> dict:
    """
    Per-node merge tolerance for consolidate_intersections().

    - Underground/tunnel nodes → 0 m  (never merge across elevation levels)
    - Congress/Ida B Wells cluster  → 16 m  (force-merge two halves 30.6 m apart)
    - Everything else               → default_m (10 m)
    """
    underground: set = set()
    for u, v, data in G.edges(data=True):
        # Check tunnel tag (string or list from OSMnx)
        tunnel = data.get("tunnel", "")
        if isinstance(tunnel, list):
            tunnel = tunnel[0] if tunnel else ""
        if str(tunnel).strip().lower() not in _SURFACE_TUNNEL_VALUES:
            underground.update((u, v))
            continue
        # Check layer tag (negative integer = below ground)
        layer = data.get("layer", 0)
        if isinstance(layer, list):
            layer = layer[0] if layer else 0
        try:
            if int(str(layer).strip()) < 0:
                underground.update((u, v))
        except (ValueError, TypeError):
            pass
    print(f"  Underground/tunnel nodes (tolerance=0): {len(underground)}")
    return {
        nid: (0.0 if nid in underground
              else _HIGH_TOLERANCE_M if nid in _HIGH_TOLERANCE_OSMIDS
              else default_m)
        for nid in G.nodes()
    }


def _assign_turn_weights(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
) -> None:
    """
    Populate routing_weights on every intersection with a straight-ahead bias.
    For each (in_edge → out_edge) pair:
        weight = max(0.05, (1 + cos(bearing_diff)) / 2)
    0° diff (straight) → 1.0; 90° (turn) → 0.5; 180° (U-turn) → 0.05 floor.
    """
    for nid, inter in intersections.items():
        for in_key, out_keys in inter.routing.items():
            if not out_keys:
                continue
            in_bearing = float(G.edges[in_key].get("bearing", 0.0))
            weights = []
            for out_key in out_keys:
                out_bearing = float(G.edges[out_key].get("bearing", 0.0))
                diff = (out_bearing - in_bearing + 180.0) % 360.0 - 180.0
                w = max(0.05, (1.0 + math.cos(math.radians(diff))) / 2.0)
                weights.append(w)
            inter.routing_weights[in_key] = weights


def _assign_parking_sinks(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
) -> None:
    """
    Query Overpass for structured parking garages in the area, snap each to the
    nearest intersection within 200 m, and set parking_sink_prob proportional to
    capacity so that a fraction of arriving cars are absorbed.
    """
    try:
        import requests as _req
    except ImportError:
        print("  [parking sinks] requests not available — skipping")
        return

    lats = [G.nodes[n]["y"] for n in G.nodes()]
    lons = [G.nodes[n]["x"] for n in G.nodes()]
    bbox_str = f"{min(lats)},{min(lons)},{max(lats)},{max(lons)}"
    query = f"""
[out:json][timeout:45];
(
  way["amenity"="parking"]["parking"~"multi-storey|underground"]({bbox_str});
  way["amenity"="parking"]["capacity"]({bbox_str});
  relation["amenity"="parking"]["parking"~"multi-storey|underground"]({bbox_str});
);
out center tags;
"""
    _HEADERS = {
        "User-Agent": "ChicagoTrafficSim/1.0 (research project)",
        "Accept": "application/json",
    }
    try:
        resp = _req.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            headers=_HEADERS,
            timeout=60,
        )
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
    except Exception as exc:
        print(f"  [parking sinks] Overpass query failed ({exc}) — skipping")
        return

    LAT_M = 111_000.0
    LON_M = 82_500.0
    MAX_SNAP_M = 200.0
    inter_list = list(intersections.items())
    n_snapped = 0

    for elem in elements:
        center = elem.get("center") or {}
        lat = center.get("lat") or elem.get("lat")
        lon = center.get("lon") or elem.get("lon")
        if lat is None or lon is None:
            continue
        tags = elem.get("tags", {})
        try:
            capacity = int(tags.get("capacity", 0))
        except (ValueError, TypeError):
            capacity = 0

        best_d = MAX_SNAP_M + 1.0
        best_inter = None
        for _nid, inter in inter_list:
            dy = (inter.lat - lat) * LAT_M
            dx = (inter.lon - lon) * LON_M
            d = math.sqrt(dy * dy + dx * dx)
            if d < best_d:
                best_d = d
                best_inter = inter

        if best_inter is None:
            continue
        # capacity 1500 → 10%; 3000+ → 20% max; uncapacitated garages → 8%
        prob = min(0.20, max(0.05, capacity / 15_000.0)) if capacity > 0 else 0.08
        best_inter.parking_sink_prob = max(best_inter.parking_sink_prob, prob)
        n_snapped += 1

    print(f"  Parking garage sinks: {n_snapped} garages snapped to intersections")


# Post-consolidation lat/lon of nodes that should be demoted to outside_nodes
# even though their centroid falls inside the bbox.
# Node 0 (W Jackson / S Canal Bus Lane source) and node 2 (W Adams / Canal sink)
# sit at the far western edge of the study area and have no meaningful interior
# signal role (node 0 has zero incoming edges; node 2 has zero outgoing edges).
# Moving them outside lets their neighbours (node 1 on W Jackson, node 3 on
# W Adams) become proper boundary injection nodes.
_FORCE_OUTER_COORDS: list = [
    (41.87805, -87.63959),   # node 0 — W Jackson / Canal Bus Lane source
    (41.87933, -87.63954),   # node 2 — W Adams / Canal Bus Lane sink
]
_FORCE_OUTER_MATCH_M: float = 20.0   # snap radius to find these by coordinates


def _apply_manual_overrides(
    G: nx.MultiDiGraph,
    inside_nodes: frozenset,
    outside_nodes: frozenset,
) -> tuple:
    """
    Hand-specified corrections applied after consolidation:

    1. Demote Canal Bus Lane endpoints (near W Jackson/Adams at Canal St) from
       inside_nodes to outside_nodes.  Their neighbours then qualify as boundary
       injection nodes.
    2. Remove the Canal Bus Lane edge between those two demoted nodes.
    """
    to_demote: set = set()
    for target_lat, target_lon in _FORCE_OUTER_COORDS:
        best_dist, best_nid = float("inf"), None
        for nid in inside_nodes:
            dlat = (G.nodes[nid]["y"] - target_lat) * 111_000.0
            dlon = (G.nodes[nid]["x"] - target_lon) * 82_500.0
            d = math.hypot(dlat, dlon)
            if d < best_dist:
                best_dist, best_nid = d, nid
        if best_nid is not None and best_dist <= _FORCE_OUTER_MATCH_M:
            to_demote.add(best_nid)
            print(f"  Manual override: demote node {best_nid} to outside "
                  f"(dist to target={best_dist:.1f} m)")

    new_inside  = frozenset(inside_nodes  - to_demote)
    new_outside = frozenset(outside_nodes | to_demote)

    # Remove any edge whose both endpoints were just demoted (Canal Bus Lane segment).
    removed = 0
    for u in to_demote:
        for v in to_demote:
            if u == v:
                continue
            for k in list(range(5)):
                if G.has_edge(u, v, k):
                    G.remove_edge(u, v, k)
                    removed += 1
    if removed:
        print(f"  Manual override: removed {removed} intra-demoted edge(s) "
              "(Canal Bus Lane)")

    return G, new_inside, new_outside


def _mark_boundary_nodes(
    G: nx.MultiDiGraph,
    intersections: Dict[int, Intersection],
    outside_nodes: frozenset,
) -> None:
    """
    Mark inside intersections that border the outside.  A node qualifies if it
    has either an outgoing edge to an outside node (exit) OR an incoming edge
    from an outside node (entry-only, e.g. a source node that was demoted to
    outside by _apply_manual_overrides).

    Boundary nodes:
      - Get complexity_class = "boundary" (trained by a dedicated agent).
      - Get inject_rate = _DEFAULT_INJECT_RATE (Poisson inflow each step).
      - Get entry_edge_keys = incoming edges from outside nodes; Poisson
        arrivals are enqueued here so the boundary signal meters entry traffic.
    """
    n_boundary = 0
    for nid, inter in intersections.items():
        has_exit  = any(v in outside_nodes for _, v, _ in G.out_edges(nid, keys=True))
        has_entry = any(u in outside_nodes for u, _, _ in G.in_edges(nid, keys=True))
        if not (has_exit or has_entry):
            continue
        inter.is_boundary = True
        inter.complexity_class = "boundary"
        inter.inject_rate = _DEFAULT_INJECT_RATE
        inter.entry_edge_keys = [
            (u, nid, k)
            for u, nid, k in G.in_edges(nid, keys=True)
            if u in outside_nodes
        ]
        n_boundary += 1
    print(f"  Boundary intersections (exit + inject): {n_boundary}")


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

    # Ensure turn:lanes and layer tags are fetched alongside the default edge attributes.
    for tag in _TURN_TAGS + ["layer"]:
        if tag not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + [tag]

    # Geocode the address to get the bbox centre for inside/outside classification.
    _LAT_M = 111_000.0
    _LON_M = 82_500.0
    try:
        _pt = ox.geocode(address)
        center_lat, center_lon = float(_pt[0]), float(_pt[1])
    except Exception:
        center_lat, center_lon = 41.8837, -87.6317   # Loop centroid fallback
    lat_deg = dist_m / _LAT_M
    lon_deg = dist_m / (_LON_M * math.cos(math.radians(center_lat)))
    _south = center_lat - lat_deg
    _north = center_lat + lat_deg
    _west  = center_lon - lon_deg
    _east  = center_lon + lon_deg

    def _in_bbox(lat: float, lon: float) -> bool:
        return _south <= lat <= _north and _west <= lon <= _east

    print(f"Fetching street graph for '{address}' (radius={dist_m}m)...")
    G = ox.graph_from_address(
        address=address, dist=dist_m, network_type="drive", truncate_by_edge=True
    )
    print(f"  Raw graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Consolidate split one-way nodes (divided boulevards, parallel one-ways, etc.)
    # into single intersection objects.  Per-node tolerance prevents Lower Wacker
    # Drive's underground nodes from merging with street-level intersections above them.
    print(f"  Consolidating split intersections (tolerance={_CONSOLIDATE_TOL_M:.0f} m)…")
    tol = _node_tolerances(G, default_m=_CONSOLIDATE_TOL_M)
    G_proj = ox.project_graph(G)
    G_proj = ox.consolidate_intersections(
        G_proj,
        tolerance=tol,
        rebuild_graph=True,
        dead_ends=True,        # keep boundary exit nodes (degree-1 outside nodes)
        reconnect_edges=True,
    )
    # consolidate_intersections can leave node 'geometry' out of sync with x,y,
    # causing OSMnx's strict validator to raise when project_graph tries to
    # convert back.  Bypass the validator by reprojecting node coordinates
    # directly with pyproj and updating x,y in-place.
    import pyproj as _pyproj
    _xformer = _pyproj.Transformer.from_crs(
        G_proj.graph.get("crs", "EPSG:32616"), "EPSG:4326", always_xy=True
    )
    for _, _nd in G_proj.nodes(data=True):
        _nd["x"], _nd["y"] = _xformer.transform(_nd["x"], _nd["y"])
    G_proj.graph["crs"] = "EPSG:4326"
    G = G_proj

    # OSMnx sometimes produces a catch-all cluster node (typically ID -1) for
    # nodes with invalid geometry.  These have NaN x/y coordinates and are not
    # real intersections.  Remove them before any downstream processing so they
    # don't create ghost road segments or corrupt boundary detection.
    _nan_nodes = [
        n for n, d in G.nodes(data=True)
        if math.isnan(float(d.get("x", 0.0))) or math.isnan(float(d.get("y", 0.0)))
    ]
    if _nan_nodes:
        print(f"  Removing {len(_nan_nodes)} NaN-coordinate consolidation artifact(s): {_nan_nodes}")
        G.remove_nodes_from(_nan_nodes)

    G = ox.add_edge_bearings(G)

    inside_nodes: frozenset = frozenset(
        nid for nid in G.nodes()
        if _in_bbox(G.nodes[nid]["y"], G.nodes[nid]["x"])
    )
    outside_nodes: frozenset = frozenset(G.nodes()) - inside_nodes
    print(
        f"  After consolidation: {G.number_of_nodes()} nodes "
        f"({len(inside_nodes)} inside, {len(outside_nodes)} outside bbox), "
        f"{G.number_of_edges()} edges"
    )

    G, inside_nodes, outside_nodes = _apply_manual_overrides(G, inside_nodes, outside_nodes)

    intersections: Dict[int, Intersection] = {}
    road_segments: Dict[Tuple[int, int, int], RoadSegment] = {}

    # --- Build intersections (inside nodes only) ---
    for node_id in inside_nodes:
        data = G.nodes[node_id]
        lat = data.get("y", 0.0)   # OSMnx geographic CRS: y=lat, x=lon
        lon = data.get("x", 0.0)
        offset = rng.uniform(0, cycle_s)  # random phase offset for each intersection
        intersections[node_id] = Intersection(node_id, lat, lon, green_s, yellow_s, offset)

    # --- Build road segments, assign edge directions, wire outgoing segments ---
    for u, v, key, data in G.edges(keys=True, data=True):
        edge_key = (u, v, key)
        # consolidate_intersections can create synthetic reconnected edges whose
        # length and bearing are NaN (invalid geometry).  Fall back to a rough
        # Euclidean estimate from node coordinates for length; default bearing 0.
        length_m = float(data.get("length", 100.0))
        if math.isnan(length_m) or length_m <= 0:
            u_nd, v_nd = G.nodes[u], G.nodes[v]
            dlat = (v_nd["y"] - u_nd["y"]) * 111_000.0
            dlon = (v_nd["x"] - u_nd["x"]) * 82_500.0
            length_m = max(5.0, math.hypot(dlat, dlon))
        speed_mps = _parse_speed_limit(data)
        bearing = float(data.get("bearing", 0.0))
        if math.isnan(bearing):
            bearing = 0.0
        direction = _bearing_to_direction(bearing)

        seg = RoadSegment(edge_key, length_m, speed_mps, is_highway=_is_highway(data))
        road_segments[edge_key] = seg

        # Incoming edge direction at the downstream intersection
        if v in intersections:
            intersections[v].edge_directions[edge_key] = direction
            seg.to_intersection = intersections[v]  # for capacity / spillback checks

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

    # --- Straight-ahead turn bias weights ---
    _assign_turn_weights(G, intersections)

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

    # --- Parking garage sinks (requires network access) ---
    _assign_parking_sinks(G, intersections)

    # --- Mark boundary / exit nodes and wire injection segments ---
    _mark_boundary_nodes(G, intersections, outside_nodes)

    # --- Apply manual signal overrides (from Graph Editor) ---
    apply_signal_overrides(intersections)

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
