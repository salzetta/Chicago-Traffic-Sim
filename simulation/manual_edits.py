"""
manual_edits.py — Load/save/apply user-defined graph edits.

Schema (manual_edits.json):
{
  "custom_nodes": [
    {
      "lat": float, "lon": float, "label": str,
      "connect_from": [node_id, ...],
      "connect_to": [node_id, ...]
    }
  ],
  "edge_reconnections": [
    {
      "from_node": int, "from_lat": float, "from_lon": float,
      "old_to_node": int, "old_to_lat": float, "old_to_lon": float,
      "new_to_node": int, "new_to_lat": float, "new_to_lon": float
    }
  ],
  "signal_overrides": [
    {
      "node_id": int, "lat": float, "lon": float,
      "phase_groups": [["ns", "ew"], ["ne"]]
    }
  ]
}

node_id values in signal_overrides and edge_reconnections are unstable across
graph rebuilds; lat/lon coordinates are used as the fallback matching key.
"""
from __future__ import annotations
import json
import math
import os
from typing import TYPE_CHECKING, Dict, List

if TYPE_CHECKING:
    from .intersection import Intersection

EDITS_PATH = os.path.join(os.path.dirname(__file__), "..", "manual_edits.json")

_EMPTY: Dict[str, List] = {
    "custom_nodes": [],
    "edge_reconnections": [],
    "signal_overrides": [],
}


def load_edits() -> Dict[str, List]:
    if not os.path.exists(EDITS_PATH):
        return {k: list(v) for k, v in _EMPTY.items()}
    try:
        with open(EDITS_PATH) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {k: list(v) for k, v in _EMPTY.items()}
    for k in _EMPTY:
        data.setdefault(k, [])
    return data


def save_edits(edits: Dict[str, List]) -> None:
    path = os.path.abspath(EDITS_PATH)
    with open(path, "w") as f:
        json.dump(edits, f, indent=2)


def _closest_node(intersections: Dict[int, "Intersection"], lat: float, lon: float) -> int:
    """Return the node_id whose (lat, lon) is closest to the given coordinates."""
    best_id, best_d = None, float("inf")
    for nid, inter in intersections.items():
        dlat = (inter.lat - lat) * 111_000.0
        dlon = (inter.lon - lon) * 82_500.0
        d = math.hypot(dlat, dlon)
        if d < best_d:
            best_d = d
            best_id = nid
    return best_id


def apply_signal_overrides(intersections: Dict[int, "Intersection"]) -> None:
    """
    Read manual_edits.json and apply signal phase overrides to matching
    Intersection objects.  Matching prefers exact node_id; falls back to the
    closest node within 30 m when IDs have shifted after a graph rebuild.
    After attaching the override, reconfigure_signal() is called so the
    TrafficLight is rebuilt immediately.
    """
    edits = load_edits()
    overrides = edits.get("signal_overrides", [])
    if not overrides:
        return

    applied = 0
    for ovr in overrides:
        phase_groups = ovr.get("phase_groups", [])
        if not phase_groups:
            continue

        nid = ovr.get("node_id")
        if nid in intersections:
            target = intersections[nid]
        else:
            # Fallback: coordinate proximity (within 30 m)
            lat, lon = ovr.get("lat"), ovr.get("lon")
            if lat is None or lon is None:
                continue
            best = _closest_node(intersections, lat, lon)
            if best is None:
                continue
            inter = intersections[best]
            dlat = (inter.lat - lat) * 111_000.0
            dlon = (inter.lon - lon) * 82_500.0
            if math.hypot(dlat, dlon) > 30.0:
                print(f"  [manual_edits] signal override lat={lat:.5f} lon={lon:.5f}: "
                      f"no node within 30 m — skipped")
                continue
            target = inter

        target._signal_override = phase_groups
        target.reconfigure_signal()
        applied += 1

    if applied:
        print(f"  [manual_edits] Applied signal overrides to {applied} intersections")
