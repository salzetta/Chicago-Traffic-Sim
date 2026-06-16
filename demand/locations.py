"""
demand/locations.py
===================
Phase 1: Fetch and cache residential home locations, work locations, and
third-location amenities (grocery, pharmacy, gym) for commuter demand generation.

Sources
-------
Homes  → Overpass API (OpenStreetMap, free, no key needed)
Work   → Google Places API Nearby Search  (requires GOOGLE_API_KEY)
Third  → Google Places API Nearby Search  (requires GOOGLE_API_KEY)

The cache file (demand_cache.json, next to this package) is written on first
run and reused on all subsequent runs, so API calls only happen once.

Usage
-----
    export GOOGLE_API_KEY="your_key_here"
    python3.10 -m demand.locations
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

# ---------------------------------------------------------------------------
# Paths and endpoints
# ---------------------------------------------------------------------------

CACHE_PATH   = Path(__file__).parent.parent / "demand_cache.json"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
PLACES_URL   = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"

# ---------------------------------------------------------------------------
# Chicago geography
# ---------------------------------------------------------------------------

# Bounding box for the City of Chicago
CHICAGO_BBOX = (41.644, -87.940, 42.023, -87.524)  # south, west, north, east

# Centre of The Loop — used to scale apartment commuter counts by proximity
LOOP_LAT = 41.8827
LOOP_LON = -87.6327

# ---------------------------------------------------------------------------
# Building classification
# ---------------------------------------------------------------------------

# Single-family or low-occupancy residential → 2 car-commuters
HOUSE_TYPES = {
    "house", "detached", "semidetached_house", "terrace",
    "bungalow", "cottage", "farm", "villa",
}

# Multi-unit residential → 10–200 car-commuters (scaled below)
APARTMENT_TYPES = {
    "apartments", "flat", "dormitory", "residential",
    "apartment", "tower_block", "block",
}

# ---------------------------------------------------------------------------
# Google Places configuration
# ---------------------------------------------------------------------------

# Employment destinations — several types to capture the full range of workplaces
WORK_PLACE_TYPES = [
    "office",
    "hospital",
    "school",
    "university",
    "shopping_mall",
    "department_store",
]

# Third-location amenities
THIRD_PLACE_TYPES: Dict[str, str] = {
    "grocery":  "grocery_or_supermarket",
    "pharmacy": "pharmacy",
    "gym":      "gym",
}

# ---------------------------------------------------------------------------
# Search grid helpers
# ---------------------------------------------------------------------------

def _make_grid(bbox: Tuple[float, float, float, float],
               spacing_deg: float) -> List[Tuple[float, float]]:
    """
    Regular lat/lon grid of search centres inside bbox.
    Points sit half-a-spacing inside each edge so every cell is covered.
    """
    s, w, n, e = bbox
    half = spacing_deg / 2.0
    pts: List[Tuple[float, float]] = []
    lat = s + half
    while lat < n:
        lon = w + half
        while lon < e:
            pts.append((round(lat, 5), round(lon, 5)))
            lon += spacing_deg
        lat += spacing_deg
    return pts


# 0.027° ≈ 3 km spacing; fits comfortably inside a 2 000 m search radius with
# overlap to avoid gaps at grid edges.  Produces ~195 points over Chicago.
HOME_WORK_GRID  = _make_grid(CHICAGO_BBOX, spacing_deg=0.027)
THIRD_LOC_GRID  = _make_grid(CHICAGO_BBOX, spacing_deg=0.040)   # coarser for amenities

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6_371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


_HEADERS = {
    "User-Agent": "ChicagoTrafficSim/1.0 (research project)",
    "Accept":     "application/json",
}


def _get(url: str, params: Dict, retries: int = 5) -> Dict:
    """HTTP GET with exponential backoff (used for Google Places)."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=_HEADERS, timeout=90)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"\n  Retrying in {wait}s ({exc})…")
            time.sleep(wait)
    return {}


def _post(url: str, form_data: Dict, retries: int = 5) -> Dict:
    """HTTP POST with exponential backoff (used for Overpass — large query bodies)."""
    for attempt in range(retries):
        try:
            r = requests.post(url, data=form_data, headers=_HEADERS, timeout=300)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"\n  Retrying in {wait}s ({exc})…")
            time.sleep(wait)
    return {}


# ---------------------------------------------------------------------------
# Commuter count estimation
# ---------------------------------------------------------------------------

def _commuter_count(building_type: str, tags: Dict[str, str],
                    lat: float, lon: float) -> int:
    """
    Estimate the number of car-commuters who live in a building.

    Houses (single-family, terrace, bungalow, etc.):
        Fixed at 2 — one household, not everyone drives.

    Apartments / multi-unit:
        Prefer the OSM building:levels tag when present; multiply by ~8
        car-commuting units per floor (others take transit or walk).

        When levels are unknown, fall back to an exponential decay from The
        Loop: buildings right downtown are capped at 200 because transit
        replaces many car trips there; buildings farther out settle toward 10.

    Result is always in [2, 200] for houses and [10, 200] for apartments.
    """
    if building_type in HOUSE_TYPES:
        return 2

    # ── Level-based estimate ──────────────────────────────────────────────
    raw = tags.get("building:levels") or tags.get("levels")
    if raw:
        try:
            levels = int(float(raw))
            # 8 car-commuter units per floor, hard cap at 200
            return max(10, min(200, levels * 8))
        except ValueError:
            pass

    # ── Distance-based fallback ──────────────────────────────────────────
    dist_km = _haversine_km(lat, lon, LOOP_LAT, LOOP_LON)
    # Exponential decay: 200 at the Loop, ~10 beyond ~15 km
    count = int(200 * math.exp(-dist_km / 5.0))
    return max(10, min(200, count))


# ---------------------------------------------------------------------------
# Phase 1a — Home locations (Overpass API)
# ---------------------------------------------------------------------------

def fetch_home_locations() -> List[Dict]:
    """
    Query the Overpass API for every residential building in Chicago and
    return a flat list of dicts, one per building:

        {lat, lon, type, commuters, osm_id, osm_type}

    The 'commuters' field is the estimated number of car-commuters who live
    there and is used later to weight sampling.
    """
    s, w, n, e = CHICAGO_BBOX
    all_types  = "|".join(sorted(HOUSE_TYPES | APARTMENT_TYPES))

    # Also catch any building tagged simply as "yes" that has addr:* tags
    # (common in Chicago OSM data) — those land in a second sub-query.
    query = f"""
[out:json][timeout:300];
(
  way["building"~"^({all_types})$"]({s},{w},{n},{e});
  relation["building"~"^({all_types})$"]({s},{w},{n},{e});
  way["building"="yes"]["addr:street"]({s},{w},{n},{e});
);
out center tags;
"""
    print("Querying Overpass for residential buildings in Chicago…")
    print("  (this may take 30–90 seconds for a city-wide query)")
    data     = _post(OVERPASS_URL, {"data": query})
    elements = data.get("elements", [])
    print(f"  Elements returned: {len(elements):,}")

    homes: List[Dict] = []
    skipped = 0

    for el in elements:
        # Ways have a 'center' key after 'out center'; nodes have lat/lon directly
        center = el.get("center") or {}
        lat = center.get("lat") or el.get("lat")
        lon = center.get("lon") or el.get("lon")
        if lat is None or lon is None:
            skipped += 1
            continue

        tags          = el.get("tags", {})
        building_type = tags.get("building", "residential").lower()

        # Skip explicitly non-residential buildings that slipped through
        non_res = {"commercial", "industrial", "retail", "office",
                   "school", "church", "garage", "shed", "roof"}
        if building_type in non_res:
            skipped += 1
            continue

        # Treat unknown types (e.g. "yes" with address tags) as apartments
        if building_type not in HOUSE_TYPES and building_type not in APARTMENT_TYPES:
            building_type = "apartments"

        homes.append({
            "lat":      lat,
            "lon":      lon,
            "type":     building_type,
            "commuters": _commuter_count(building_type, tags, lat, lon),
            "osm_id":   el["id"],
            "osm_type": el["type"],
        })

    total_commuters = sum(h["commuters"] for h in homes)
    print(f"  Buildings kept : {len(homes):,}  ({skipped} skipped — no coords / non-residential)")
    print(f"  Commuter slots : {total_commuters:,}")
    return homes


# ---------------------------------------------------------------------------
# Phase 1b — Work locations (Google Places)
# ---------------------------------------------------------------------------

def _places_nearby(api_key: str, centre: Tuple[float, float],
                   place_type: str, radius: int = 2_000) -> List[Dict]:
    """
    Fetch up to 60 places of one type near a centre point (3 pages × 20).
    Returns raw Places API result dicts.
    """
    results: List[Dict] = []
    params: Dict = {
        "location": f"{centre[0]},{centre[1]}",
        "radius":   radius,
        "type":     place_type,
        "key":      api_key,
    }
    for _ in range(3):
        data   = _get(PLACES_URL, params)
        status = data.get("status")
        if status == "ZERO_RESULTS":
            break
        if status != "OK":
            print(f"\n  Places API: {status}")
            break
        results.extend(data.get("results", []))
        token = data.get("next_page_token")
        if not token:
            break
        # Google requires a short pause before the page token becomes valid
        time.sleep(2)
        params = {"pagetoken": token, "key": api_key}
    return results


def _dedupe_places(raw: List[Dict]) -> List[Dict]:
    """Convert raw Places results to clean dicts, deduplicating by place_id."""
    seen: set = set()
    out:  List[Dict] = []
    for p in raw:
        pid = p.get("place_id")
        if not pid or pid in seen:
            continue
        seen.add(pid)
        loc = p.get("geometry", {}).get("location", {})
        if not loc:
            continue
        out.append({
            "lat":      loc["lat"],
            "lon":      loc["lng"],
            "name":     p.get("name", ""),
            "place_id": pid,
        })
    return out


def fetch_work_locations(api_key: str) -> List[Dict]:
    """
    Search every grid point in Chicago for each work place type and return a
    deduplicated list of {lat, lon, name, place_id} dicts.
    """
    all_raw: List[Dict] = []
    n_calls = len(HOME_WORK_GRID) * len(WORK_PLACE_TYPES)
    call    = 0
    for centre in HOME_WORK_GRID:
        for wtype in WORK_PLACE_TYPES:
            call += 1
            print(f"  Work [{call}/{n_calls}] {wtype} @ {centre}   ", end="\r")
            all_raw.extend(_places_nearby(api_key, centre, wtype))
    print()
    work = _dedupe_places(all_raw)
    print(f"  Work locations : {len(work):,}")
    return work


# ---------------------------------------------------------------------------
# Phase 1c — Third locations (Google Places)
# ---------------------------------------------------------------------------

def fetch_third_locations(api_key: str) -> Dict[str, List[Dict]]:
    """
    Search every coarser-grid point in Chicago for each amenity category.
    Returns a dict keyed by category: {'grocery': [...], 'pharmacy': [...], 'gym': [...]}
    """
    third: Dict[str, List[Dict]] = {}
    for category, place_type in THIRD_PLACE_TYPES.items():
        all_raw: List[Dict] = []
        n_calls = len(THIRD_LOC_GRID)
        for i, centre in enumerate(THIRD_LOC_GRID, 1):
            print(f"  {category} [{i}/{n_calls}]   ", end="\r")
            all_raw.extend(_places_nearby(api_key, centre, place_type, radius=3_000))
        print()
        places = _dedupe_places(all_raw)
        third[category] = places
        print(f"  {category.capitalize():10s}: {len(places):,} locations")
    return third


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------

def save_cache(homes: List[Dict], work: List[Dict],
               third: Dict[str, List[Dict]]) -> None:
    payload = {
        "meta":  {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "total_commuter_slots": sum(h["commuters"] for h in homes)},
        "homes": homes,
        "work":  work,
        "third": third,
    }
    CACHE_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    size_mb = CACHE_PATH.stat().st_size / 1_048_576
    print(f"\nCache written → {CACHE_PATH}  ({size_mb:.1f} MB)")


def load_cache() -> Optional[Dict]:
    if not CACHE_PATH.exists():
        return None
    data = json.loads(CACHE_PATH.read_text())
    meta = data.get("meta", {})
    print(f"Loaded demand cache (generated {meta.get('generated_at', 'unknown')})")
    return data


# ---------------------------------------------------------------------------
# Top-level convenience
# ---------------------------------------------------------------------------

def fetch_all(api_key: str = "") -> Dict:
    """Fetch everything and return the combined payload (also writes cache)."""
    print("=== Phase 1a: Home locations (Overpass API) ===")
    homes = fetch_home_locations()

    if api_key:
        print("\n=== Phase 1b: Work locations (Google Places) ===")
        work = fetch_work_locations(api_key)

        print("\n=== Phase 1c: Third locations (Google Places) ===")
        third = fetch_third_locations(api_key)
    else:
        print("\nNo GOOGLE_API_KEY — skipping work and third locations.")
        work  = []
        third = {k: [] for k in THIRD_PLACE_TYPES}

    save_cache(homes, work, third)
    return {"homes": homes, "work": work, "third": third}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cached = load_cache()
    if cached:
        homes = cached["homes"]
        work  = cached["work"]
        third = cached["third"]
    else:
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            print("Tip: set GOOGLE_API_KEY to also fetch work and third locations.")
        data  = fetch_all(api_key)
        homes = data["homes"]
        work  = data["work"]
        third = data["third"]

    total_slots = sum(h["commuters"] for h in homes)
    print(f"\n{'─'*50}")
    print(f"Home buildings : {len(homes):>8,}")
    print(f"Commuter slots : {total_slots:>8,}")
    print(f"Work sites     : {len(work):>8,}")
    for cat, places in third.items():
        print(f"{cat.capitalize():14s}: {len(places):>8,}")
    print(f"{'─'*50}")
    if total_slots < 100_000:
        shortfall = 100_000 - total_slots
        print(f"Warning: {shortfall:,} more commuter slots needed to reach 100k target.")
        print("Consider expanding CHICAGO_BBOX or lowering commuter minimums.")
    else:
        print(f"✓ {total_slots:,} commuter slots available — ready for Phase 2.")
