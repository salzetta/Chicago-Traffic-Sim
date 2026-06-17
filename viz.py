"""
viz.py — Chicago traffic simulation: graph inspector + live simulation.

Run with:
    streamlit run viz.py

Graph Inspector tab:
  - One-way streets show ▶ direction arrows
  - Boundary nodes (perimeter exit/entry) shown in purple
  - Complex 5+-way intersections shown in teal

Simulation tab:
  - Run / Reset buttons advance discrete time steps
  - Edges colour from grey → amber → red by queue depth + cars in transit
  - Nodes colour by current signal phase (green NS / blue EW / amber yellow)

Graph Editor tab (streamlit-folium):
  - Place Node: click map to place a new conceptual intersection
  - Reconnect Edge: change which node an edge connects to
  - Edit Signal: define simultaneous-green phase groups for complex intersections
  - Saved edits live in manual_edits.json; graph rebuilds automatically on change
"""

import hashlib
import math
import os

import folium
import pandas as pd
import pydeck as pdk
import streamlit as st
from streamlit_folium import st_folium

from simulation.graph import build_sim_graph
from simulation.manual_edits import load_edits, save_edits
from simulation.simulation import SimulationEngine

st.set_page_config(
    page_title="Chicago Traffic Simulation",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Graph loading ─────────────────────────────────────────────────────────────
# Cache key is a short hash of manual_edits.json so the graph rebuilds
# automatically whenever the Graph Editor saves new edits.

def _edits_key() -> str:
    path = os.path.join(os.path.dirname(__file__), "manual_edits.json")
    if not os.path.exists(path):
        return "none"
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


@st.cache_resource(show_spinner="Building graph from OSMnx…")
def load_graph(_key: str = "none"):
    return build_sim_graph("The Loop, Chicago, Illinois, USA", dist_m=800)


G, intersections, road_segments = load_graph(_key=_edits_key())

# ── Colour helpers ────────────────────────────────────────────────────────────

def _lerp(a: float, b: float, t: float) -> int:
    return int(a + (b - a) * t)

def _queue_color(queue: int, in_transit: int, max_cap, is_highway: bool) -> list:
    """Grey (empty) → amber (half-full) → red (full/congested)."""
    if is_highway:
        ratio = min(1.0, in_transit / 40.0)
    else:
        cap = float(max_cap) if max_cap < 1e8 else 40.0
        ratio = min(1.0, (queue + in_transit) / cap)
    # [130,130,130] → [255,140,0] → [220,50,50]
    if ratio < 0.5:
        t = ratio * 2
        return [_lerp(130, 255, t), _lerp(130, 140, t), _lerp(130, 0, t), 220]
    else:
        t = (ratio - 0.5) * 2
        return [_lerp(255, 220, t), _lerp(140, 50, t), _lerp(0, 50, t), 220]

def _phase_color(inter) -> list:
    """Purple for boundary nodes; green/blue/amber by signal phase for all others."""
    if inter.is_boundary:
        return [160, 60, 220, 230]
    if not inter._direction_set:
        return [110, 110, 110, 160]
    phase = inter.traffic_light.phase
    if phase.endswith("_yellow"):
        return [255, 215, 0, 240]
    active = inter.traffic_light.active_direction or ""
    if "ns" in active:
        return [0, 210, 80, 240]
    if "ew" in active:
        return [0, 160, 255, 240]
    return [0, 210, 80, 240]

def _static_node_color(inter) -> list:
    if inter.is_boundary:
        return [160, 60, 220, 230]
    if inter.complexity_class == "complex":
        return [0, 200, 200, 230]
    return {
        0: [220,  50,  50, 230],
        1: [255, 165,   0, 230],
        2: [ 40, 180,  60, 230],
    }.get(len(inter._direction_set), [128, 128, 128, 200])

def _folium_node_color(inter) -> str:
    """Hex colour for folium CircleMarkers — matches the pydeck palette."""
    if inter.is_boundary:
        return "#a03cdc"
    if inter.complexity_class == "complex":
        return "#00c8c8"
    n = len(inter._direction_set)
    if n == 0: return "#dc3232"
    if n == 1: return "#ffa500"
    return "#28b43c"

# ── Static DataFrames (built once) ───────────────────────────────────────────

node_rows = []
for node_id, inter in intersections.items():
    n_dirs = len(inter._direction_set)
    dirs   = ", ".join(sorted(inter._direction_set)) or "none"
    cls    = "boundary" if inter.is_boundary else inter.complexity_class
    extra  = (
        f"<br/><b>Boundary:</b> {len(inter.entry_edge_keys)} entry edges, "
        f"inject {inter.inject_rate:.1f} cars/s"
        if inter.is_boundary else ""
    )
    node_rows.append({
        "position":     [inter.lon, inter.lat],
        "color":        _static_node_color(inter),
        "node_id":      node_id,
        "lat":          inter.lat,
        "lon":          inter.lon,
        "n_directions": n_dirs,
        "class":        cls,
        "tooltip": (
            f"<b>Node {node_id}</b> [{cls}]<br/>"
            f"Signal dirs: <b>{dirs}</b><br/>"
            f"In: {len(inter.edge_directions)} &nbsp; Out: {len(inter.outgoing_segments)}<br/>"
            f"Ramp dist: {inter.distance_to_ramp_m:.0f} m"
            + extra
        ),
    })

node_df = pd.DataFrame(node_rows)

edge_rows  = []
arrow_rows = []

for (u, v, k), seg in road_segments.items():
    udata = G.nodes.get(u, {})
    vdata = G.nodes.get(v, {})
    sx, sy = udata.get("x"), udata.get("y")
    tx, ty = vdata.get("x"), vdata.get("y")
    try:
        sx, sy, tx, ty = float(sx), float(sy), float(tx), float(ty)
    except (TypeError, ValueError):
        continue
    if any(math.isnan(c) for c in (sx, sy, tx, ty)):
        continue

    is_bidi = G.has_edge(v, u)
    if seg.is_highway:
        color, road_class = [30, 120, 255, 200], "highway"
    elif is_bidi:
        color, road_class = [130, 130, 130, 140], "bidirectional"
    else:
        color, road_class = [255, 140, 0, 210], "one-way"

    cap_str = "∞" if seg.is_highway else str(int(seg.max_capacity))
    edge_rows.append({
        "source_position": [sx, sy],
        "target_position": [tx, ty],
        "color":           color,
        "road_class":      road_class,
        "tooltip": (
            f"<b>{road_class.capitalize()}</b>  {u}→{v}<br/>"
            f"Length: {seg.length_m:.0f} m &nbsp; "
            f"Speed: {seg.speed_limit_mps * 2.237:.0f} mph &nbsp; "
            f"Capacity: {cap_str}"
        ),
    })

    # Direction arrow at 70 % along one-way (non-highway) edges
    if not is_bidi and not seg.is_highway:
        bearing = float(G.edges[(u, v, k)].get("bearing", 0.0))
        arrow_rows.append({
            "position": [sx + 0.70 * (tx - sx), sy + 0.70 * (ty - sy)],
            "text":     "▶",
            "angle":    90.0 - bearing,   # pydeck TextLayer: CCW from east
        })

edge_df  = pd.DataFrame(edge_rows)
arrow_df = pd.DataFrame(arrow_rows)

# ── Map centre (shared by both tabs) ─────────────────────────────────────────

_VIEW = pdk.ViewState(
    latitude=node_df["lat"].mean(),
    longitude=node_df["lon"].mean(),
    zoom=14.5,
    pitch=0,
)

_TOOLTIP_STYLE = {
    "html": "{tooltip}",
    "style": {
        "backgroundColor": "#1e293b",
        "color": "white",
        "fontSize": "13px",
        "padding": "8px 12px",
        "borderRadius": "6px",
    },
}

# ── Session state: simulation engine ─────────────────────────────────────────

if "engine" not in st.session_state:
    eng = SimulationEngine(intersections, road_segments)
    eng.reset(avg_occupancy=0.3, seed=0)
    st.session_state.engine = eng

engine: SimulationEngine = st.session_state.engine

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Graph filters")
    show_0       = st.checkbox("🔴  0-direction  (no signal)",     value=True)
    show_1       = st.checkbox("🟠  1-direction  (single approach)", value=True)
    show_2       = st.checkbox("🟢  2-direction  (standard)",       value=True)
    show_complex = st.checkbox("🩵  Complex  (5+ connections)",     value=True)
    show_b       = st.checkbox("🟣  Boundary  (exit / entry)",      value=True)
    node_radius  = st.slider("Node radius (m)", 5, 60, 16)

    st.divider()
    show_hwy    = st.checkbox("🔵  Highway",       value=True)
    show_bidi   = st.checkbox("⬜  Bidirectional", value=True)
    show_oneway = st.checkbox("🟡  One-way",        value=True)
    show_arrows = st.checkbox("Direction arrows on one-ways", value=True)

    st.divider()
    st.header("Node search")
    search_raw = st.text_input("Node ID(s) — comma-separated", placeholder="e.g. 44, 103, 171")

    search_found: list = []
    search_missing: list = []
    if search_raw.strip():
        for tok in search_raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                nid = int(tok)
                if nid in G.nodes:
                    search_found.append(nid)
                else:
                    search_missing.append(tok)
            except ValueError:
                search_missing.append(tok)
        if search_found:
            st.success(f"Found: {', '.join(str(n) for n in search_found)}")
        if search_missing:
            st.warning(f"Not in graph: {', '.join(search_missing)}")

    st.divider()
    st.header("Simulation")
    step_size = st.slider("Step size (sim-seconds per click)", 30, 600, 60, step=30)
    inj_rate  = st.slider("Boundary injection rate (cars / s / node)", 0.0, 2.0, 0.3, step=0.1)

# ── Search marker layers (shared by both tabs) ────────────────────────────────

_marker_rows = []
for _nid in search_found:
    _d = G.nodes[_nid]
    _inter = intersections.get(_nid)
    _cls = _inter.complexity_class if _inter else "outside"
    _lat, _lon = _d.get("y", 0.0), _d.get("x", 0.0)
    _in_e  = len(list(G.in_edges(_nid)))
    _out_e = len(list(G.out_edges(_nid)))
    _marker_rows.append({
        "position": [_lon, _lat],
        "label":    str(_nid),
        "tooltip": (
            f"<b>Node {_nid}</b> [searched]<br/>"
            f"Class: {_cls}<br/>"
            f"lat={_lat:.5f}  lon={_lon:.5f}<br/>"
            f"In: {_in_e} &nbsp; Out: {_out_e}"
        ),
    })

# Always give the DataFrames explicit columns so pydeck never sees a column-less
# empty frame (which can silently break layer rendering on first load).
_marker_df = (
    pd.DataFrame(_marker_rows)
    if _marker_rows
    else pd.DataFrame(columns=["position", "label", "tooltip"])
)

def _marker_layers(dot_radius: int = 14) -> list:
    """
    Two-layer marker: a bright-red filled circle (ScatterplotLayer) topped by a
    white node-ID label (TextLayer).  ScatterplotLayer is used rather than a
    triangle TextLayer because Unicode glyph support varies across browsers and
    pydeck font stacks.
    """
    if _marker_df.empty:
        return []
    return [
        pdk.Layer(
            "ScatterplotLayer",
            data=_marker_df,
            get_position="position",
            get_fill_color=[220, 35, 35, 230],
            get_radius=dot_radius,
            radius_min_pixels=10,
            radius_max_pixels=40,
            stroked=True,
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            data=_marker_df,
            get_position="position",
            get_text="label",
            get_size=13,
            get_color=[255, 255, 255, 255],
            get_alignment_baseline="'center'",
            pickable=False,
        ),
    ]

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_graph, tab_sim, tab_editor = st.tabs(["Graph Inspector", "Simulation", "Graph Editor"])

# ══════════════════════════════════════════════════════════════════════════════
# Tab 1 — Graph Inspector
# ══════════════════════════════════════════════════════════════════════════════

with tab_graph:
    st.title("Chicago Traffic Graph Inspector")
    st.caption(
        f"800 m radius · **{len(node_df)}** intersections · **{len(edge_df)}** edges"
        " — hover for details"
    )

    # Node filtering: boundary nodes controlled separately from n_directions
    dir_keep = [n for n, show in [(0, show_0), (1, show_1), (2, show_2)] if show]
    non_bnd  = node_df["class"] != "boundary"
    non_cpx  = node_df["class"] != "complex"
    vis_nodes = node_df[
        (non_bnd & non_cpx & node_df["n_directions"].isin(dir_keep)) |
        (non_bnd & ~non_cpx & show_complex) |
        (~non_bnd & show_b)
    ]

    cls_keep  = [c for c, s in [
        ("highway", show_hwy), ("bidirectional", show_bidi), ("one-way", show_oneway)
    ] if s]
    vis_edges  = edge_df[edge_df["road_class"].isin(cls_keep)]
    vis_arrows = arrow_df if show_arrows else pd.DataFrame(columns=arrow_df.columns)

    layers_static = [
        pdk.Layer(
            "LineLayer",
            data=vis_edges,
            get_source_position="source_position",
            get_target_position="target_position",
            get_color="color",
            get_width=3,
            pickable=True,
            auto_highlight=True,
        ),
        pdk.Layer(
            "TextLayer",
            data=vis_arrows,
            get_position="position",
            get_text="text",
            get_angle="angle",
            get_size=14,
            get_color=[255, 140, 0, 230],
            get_alignment_baseline="'center'",
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=vis_nodes,
            get_position="position",
            get_fill_color="color",
            get_radius=node_radius,
            pickable=True,
            auto_highlight=True,
            stroked=True,
            get_line_color=[255, 255, 255, 180],
            line_width_min_pixels=1,
        ),
        *_marker_layers(dot_radius=node_radius + 6),
    ]

    st.pydeck_chart(
        pdk.Deck(
            layers=layers_static,
            initial_view_state=_VIEW,
            map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
            tooltip=_TOOLTIP_STYLE,
        ),
        use_container_width=True,
        height=640,
    )

    st.markdown(
        "**Nodes:** "
        "🔴 0-dir — no signal &nbsp;|&nbsp; "
        "🟠 1-dir — single approach &nbsp;|&nbsp; "
        "🟢 2-dir — standard &nbsp;|&nbsp; "
        "🩵 Complex — 5+ connections &nbsp;|&nbsp; "
        "🟣 Boundary — perimeter exit/entry  \n"
        "**Edges:** "
        "🔵 Highway &nbsp;|&nbsp; "
        "⬜ Bidirectional &nbsp;|&nbsp; "
        "🟡 One-way  ▶ = direction of travel"
    )

    # Sidebar graph stats
    with st.sidebar:
        st.divider()
        st.header("Graph stats")
        n_by = node_df["class"].value_counts()
        for cls, icon in [
            ("standard", "🟢"), ("complex", "🩵"),
            ("boundary", "🟣"),
        ]:
            st.metric(f"{icon} {cls.capitalize()}", n_by.get(cls, 0))
        st.divider()
        for rc, icon in [("highway","🔵"), ("bidirectional","⬜"), ("one-way","🟡")]:
            cnt = (edge_df["road_class"] == rc).sum()
            st.metric(f"{icon} {rc.capitalize()}", int(cnt))

    with st.expander("⚠️ Potential problem nodes", expanded=False):
        probs = []
        for nid, inter in intersections.items():
            issues = []
            n_dirs = len(inter._direction_set)
            n_in   = len(inter.edge_directions)
            n_out  = len(inter.outgoing_segments)
            if n_dirs == 0:
                issues.append("no signal phases")
            if n_in == 0:
                issues.append("no incoming edges")
            if n_out == 0:
                issues.append("no outgoing edges — traffic sink")
            if n_dirs == 1 and n_in >= 3:
                issues.append("3+ approaches collapsed to 1 direction")
            if issues:
                probs.append({
                    "Node ID":   nid,
                    "Lat":       round(inter.lat, 5),
                    "Lon":       round(inter.lon, 5),
                    "Dirs":      n_dirs,
                    "In":        n_in,
                    "Out":       n_out,
                    "Issues":    "; ".join(issues),
                })
        if probs:
            st.dataframe(pd.DataFrame(probs), use_container_width=True, hide_index=True)
        else:
            st.success("No obvious structural problems found.")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 2 — Simulation
# ══════════════════════════════════════════════════════════════════════════════

with tab_sim:
    st.title("Live Simulation")

    # Apply sidebar injection rate to all boundary intersections
    for inter in intersections.values():
        if inter.is_boundary:
            inter.inject_rate = inj_rate

    # Controls
    c1, c2, c3, _ = st.columns([1, 1, 1, 5])
    reset_clicked = c1.button("⏮ Reset", use_container_width=True)
    step_clicked  = c2.button(f"▶ +{step_size}s", use_container_width=True)
    fast_clicked  = c3.button("⏩ +5 min", use_container_width=True)

    if reset_clicked:
        engine.reset(avg_occupancy=0.3, seed=0)
    if step_clicked:
        for _ in range(step_size):
            engine.step()
    if fast_clicked:
        for _ in range(300):
            engine.step()

    stats = engine.stats()
    sim_t = engine.current_time

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sim time",   f"{sim_t / 60:.1f} min")
    m2.metric("Queued",     f"{stats['cars_queued']:,}")
    m3.metric("In transit", f"{stats['cars_in_transit']:,}")
    m4.metric("Passed",     f"{stats['cars_passed']:,}")

    # ── Simulation edge layer: queue-depth colour ─────────────────────────────
    sim_edge_rows = []
    for (u, v, k), seg in road_segments.items():
        udata = G.nodes.get(u, {})
        vdata = G.nodes.get(v, {})
        sx, sy = udata.get("x"), udata.get("y")
        tx, ty = vdata.get("x"), vdata.get("y")
        if None in (sx, sy, tx, ty):
            continue

        queue      = intersections[v].queues.get((u, v, k), 0) if v in intersections else 0
        in_transit = seg.cars_in_transit
        color      = _queue_color(queue, in_transit, seg.max_capacity, seg.is_highway)
        cap_str    = "∞" if seg.is_highway else str(int(seg.max_capacity))

        sim_edge_rows.append({
            "source_position": [sx, sy],
            "target_position": [tx, ty],
            "color":           color,
            "tooltip": (
                f"Queue: <b>{queue}</b> &nbsp; In-transit: <b>{in_transit}</b><br/>"
                f"Capacity: {cap_str} &nbsp; "
                f"Speed: {seg.speed_limit_mps * 2.237:.0f} mph"
            ),
        })

    sim_edge_df = pd.DataFrame(sim_edge_rows)

    # ── Simulation node layer: signal phase colour ────────────────────────────
    sim_node_rows = []
    for node_id, inter in intersections.items():
        phase_str = inter.traffic_light.phase if inter._direction_set else "none"
        active    = inter.traffic_light.active_direction or "—"
        elapsed   = inter.traffic_light.phase_elapsed_s
        remaining = inter.traffic_light.phase_remaining_s
        sim_node_rows.append({
            "position": [inter.lon, inter.lat],
            "color":    _phase_color(inter),
            "tooltip": (
                f"<b>Node {node_id}</b> [{inter.complexity_class}]<br/>"
                f"Phase: <b>{phase_str}</b><br/>"
                f"Active dir: <b>{active}</b><br/>"
                f"Elapsed: {elapsed:.1f} s &nbsp; Remaining: {remaining:.1f} s<br/>"
                f"Queued: {inter.total_queued}"
            ),
        })

    sim_node_df = pd.DataFrame(sim_node_rows)

    # ── Pydeck simulation map ─────────────────────────────────────────────────
    sim_layers = [
        pdk.Layer(
            "LineLayer",
            data=sim_edge_df,
            get_source_position="source_position",
            get_target_position="target_position",
            get_color="color",
            get_width=4,
            pickable=True,
            auto_highlight=True,
        ),
        pdk.Layer(
            "TextLayer",
            data=arrow_df,
            get_position="position",
            get_text="text",
            get_angle="angle",
            get_size=12,
            get_color=[200, 200, 200, 160],
            get_alignment_baseline="'center'",
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=sim_node_df,
            get_position="position",
            get_fill_color="color",
            get_radius=18,
            pickable=True,
            auto_highlight=True,
            stroked=True,
            get_line_color=[255, 255, 255, 180],
            line_width_min_pixels=1,
        ),
        *_marker_layers(dot_radius=24),
    ]

    st.pydeck_chart(
        pdk.Deck(
            layers=sim_layers,
            initial_view_state=_VIEW,
            map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
            tooltip=_TOOLTIP_STYLE,
        ),
        use_container_width=True,
        height=580,
    )

    st.markdown(
        "**Edges:** ⬜ empty → 🟡 amber → 🔴 red (queue depth + cars in transit)  \n"
        "**Nodes:** 🟣 Boundary &nbsp;|&nbsp; 🟢 NS green &nbsp;|&nbsp; "
        "🔵 EW green &nbsp;|&nbsp; 🟡 yellow phase &nbsp;|&nbsp; ◻ no signal"
    )

    with st.expander("🔴 Most congested segments", expanded=False):
        crows = []
        for (u, v, k), seg in road_segments.items():
            q = intersections[v].queues.get((u, v, k), 0) if v in intersections else 0
            t = seg.cars_in_transit
            if q + t == 0:
                continue
            crows.append({
                "Edge":        f"{u} → {v}",
                "Queue":       q,
                "In transit":  t,
                "Capacity":    "∞" if seg.is_highway else int(seg.max_capacity),
                "Length (m)":  int(seg.length_m),
                "Speed (mph)": f"{seg.speed_limit_mps * 2.237:.0f}",
            })
        if crows:
            cdf = pd.DataFrame(crows).sort_values("Queue", ascending=False).head(15)
            st.dataframe(cdf, use_container_width=True, hide_index=True)
        else:
            st.info("No congestion yet — run the simulation first.")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 3 — Graph Editor
# ══════════════════════════════════════════════════════════════════════════════

with tab_editor:
    st.title("Graph Editor")
    st.caption(
        "Changes are saved to **manual_edits.json** and take effect after the graph rebuilds. "
        "Node IDs shift between rebuilds — edits use lat/lon for stable matching."
    )

    # ── Session-state initialisation ────────────────────────────────────────
    st.session_state.setdefault("editor_mode", "Edit Signal")
    st.session_state.setdefault("editor_new_lat", None)
    st.session_state.setdefault("editor_new_lng", None)
    st.session_state.setdefault("editor_selected_node", None)
    st.session_state.setdefault("editor_recon_source", None)
    st.session_state.setdefault("editor_signal_phases", [""])

    # ── Mode selector ────────────────────────────────────────────────────────
    mode = st.radio(
        "Mode",
        ["Place Node", "Reconnect Edge", "Edit Signal"],
        horizontal=True,
        index=["Place Node", "Reconnect Edge", "Edit Signal"].index(
            st.session_state.editor_mode
        ),
    )
    st.session_state.editor_mode = mode

    # ── Two-column layout: map left, form right ──────────────────────────────
    col_map, col_form = st.columns([3, 2])

    # ── Build folium map ─────────────────────────────────────────────────────
    _lat_c = node_df["lat"].mean()
    _lon_c = node_df["lon"].mean()
    _m = folium.Map(location=[_lat_c, _lon_c], zoom_start=15, tiles="CartoDB positron")

    # Edges as thin PolyLines — drawn first so nodes appear on top
    for (u, v, _k), _seg in road_segments.items():
        _ud = G.nodes.get(u, {})
        _vd = G.nodes.get(v, {})
        _sx, _sy = _ud.get("x"), _ud.get("y")
        _tx, _ty = _vd.get("x"), _vd.get("y")
        try:
            _sx, _sy, _tx, _ty = float(_sx), float(_sy), float(_tx), float(_ty)
        except (TypeError, ValueError):
            continue
        if any(math.isnan(c) for c in (_sx, _sy, _tx, _ty)):
            continue
        _color = "#1e78c2" if _seg.is_highway else ("#ff8c00" if not G.has_edge(v, u) else "#888888")
        folium.PolyLine(
            locations=[[_sy, _sx], [_ty, _tx]],
            color=_color,
            weight=2 if _seg.is_highway else 1.5,
            opacity=0.6,
            tooltip=f"{u} → {v}  ({int(_seg.length_m)} m)",
            popup=folium.Popup(f"edge:{u}:{v}", parse_html=False),
        ).add_to(_m)

    # Nodes as CircleMarkers — popup is just the node ID for easy parsing
    for _nid, _inter in intersections.items():
        _fc = _folium_node_color(_inter)
        _has_override = _inter._signal_override is not None
        folium.CircleMarker(
            location=[_inter.lat, _inter.lon],
            radius=7,
            color="white",
            weight=1.5,
            fill=True,
            fill_color=_fc,
            fill_opacity=0.9,
            tooltip=(
                f"Node {_nid} [{_inter.complexity_class}]  "
                f"dirs={','.join(sorted(set(_inter.edge_directions.values())))}"
                + ("  ★ signal override" if _has_override else "")
            ),
            popup=folium.Popup(str(_nid), parse_html=False),
        ).add_to(_m)

    # Highlight selected node
    _sel = st.session_state.editor_selected_node
    if _sel is not None and _sel in intersections:
        _si = intersections[_sel]
        folium.CircleMarker(
            location=[_si.lat, _si.lon],
            radius=14,
            color="#ff3300",
            weight=3,
            fill=False,
            tooltip=f"Selected: Node {_sel}",
        ).add_to(_m)

    with col_map:
        _map_hint = {
            "Place Node": "Click anywhere on the map to set coordinates for a new node.",
            "Reconnect Edge": "Click a node to set it as the edge source.",
            "Edit Signal": "Click a node to select it for signal editing.",
        }[mode]
        st.caption(_map_hint)
        map_data = st_folium(_m, height=520, use_container_width=True, key="editor_map")

        # Process map interaction
        if map_data:
            _popup = map_data.get("last_object_clicked_popup") or ""
            _clicked = map_data.get("last_clicked")

            if _popup.lstrip("-").isdigit():
                # Clicked on a node marker
                _clicked_nid = int(_popup)
                if mode == "Reconnect Edge":
                    if st.session_state.editor_recon_source is None:
                        st.session_state.editor_recon_source = _clicked_nid
                    else:
                        st.session_state.editor_selected_node = _clicked_nid
                else:
                    st.session_state.editor_selected_node = _clicked_nid
                    if mode == "Edit Signal":
                        # Pre-populate phase rows from current signal
                        _inter = intersections.get(_clicked_nid)
                        if _inter:
                            if _inter._signal_override:
                                st.session_state.editor_signal_phases = [
                                    ", ".join(g) for g in _inter._signal_override
                                ]
                            else:
                                _base_dirs = sorted(set(_inter.edge_directions.values()))
                                st.session_state.editor_signal_phases = [
                                    d for d in _base_dirs
                                ]

            elif _clicked and mode == "Place Node":
                st.session_state.editor_new_lat = _clicked["lat"]
                st.session_state.editor_new_lng = _clicked["lng"]

    # ── Forms ────────────────────────────────────────────────────────────────
    with col_form:

        # ------------------------------------------------------------------ #
        # Mode 1: Place Node                                                   #
        # ------------------------------------------------------------------ #
        if mode == "Place Node":
            st.subheader("Place new intersection node")
            _lat_val = st.session_state.editor_new_lat
            _lng_val = st.session_state.editor_new_lng
            if _lat_val is None:
                st.info("Click on the map to set coordinates.")
            else:
                st.success(f"Coordinates: {_lat_val:.5f}, {_lng_val:.5f}")

            with st.form("place_node_form"):
                _label = st.text_input("Node label", placeholder="e.g. 43A")
                _lat_input = st.number_input(
                    "Latitude", value=_lat_val or _lat_c,
                    format="%.6f", step=0.0001,
                )
                _lon_input = st.number_input(
                    "Longitude", value=_lng_val or _lon_c,
                    format="%.6f", step=0.0001,
                )
                _node_ids = sorted(intersections.keys())
                _connect_from = st.multiselect(
                    "Incoming edges from nodes",
                    options=_node_ids,
                    format_func=lambda n: f"{n} ({intersections[n].complexity_class})",
                )
                _connect_to = st.multiselect(
                    "Outgoing edges to nodes",
                    options=_node_ids,
                    format_func=lambda n: f"{n} ({intersections[n].complexity_class})",
                )
                _submit = st.form_submit_button("Save node", type="primary")

            if _submit:
                if not _label.strip():
                    st.warning("Enter a label for the node.")
                else:
                    _edits = load_edits()
                    _edits["custom_nodes"].append({
                        "lat": float(_lat_input),
                        "lon": float(_lon_input),
                        "label": _label.strip(),
                        "connect_from": _connect_from,
                        "connect_to": _connect_to,
                    })
                    save_edits(_edits)
                    st.session_state.editor_new_lat = None
                    st.session_state.editor_new_lng = None
                    st.success(f"Node '{_label}' saved. Rebuild graph to apply.")
                    st.rerun()

        # ------------------------------------------------------------------ #
        # Mode 2: Reconnect Edge                                               #
        # ------------------------------------------------------------------ #
        elif mode == "Reconnect Edge":
            st.subheader("Reconnect an edge")
            st.caption(
                "Click source node on map, then click the current target node "
                "to identify the edge.  Then choose the new target below."
            )

            _src = st.session_state.editor_recon_source
            _tgt = st.session_state.editor_selected_node
            _node_ids = sorted(intersections.keys())

            _src_sel = st.selectbox(
                "Source node (from)",
                options=[None] + _node_ids,
                index=([None] + _node_ids).index(_src) if _src in _node_ids else 0,
                format_func=lambda n: "— select —" if n is None else f"{n} ({intersections[n].complexity_class})",
                key="recon_src",
            )
            if _src_sel != _src:
                st.session_state.editor_recon_source = _src_sel
                st.session_state.editor_selected_node = None
                st.rerun()

            _old_tgt_sel = st.selectbox(
                "Current target node (to)",
                options=[None] + _node_ids,
                index=([None] + _node_ids).index(_tgt) if _tgt in _node_ids else 0,
                format_func=lambda n: "— select —" if n is None else f"{n} ({intersections[n].complexity_class})",
                key="recon_old_tgt",
            )
            if _old_tgt_sel != _tgt:
                st.session_state.editor_selected_node = _old_tgt_sel
                st.rerun()

            _new_tgt_sel = st.selectbox(
                "New target node",
                options=[None] + _node_ids,
                format_func=lambda n: "— select —" if n is None else f"{n} ({intersections[n].complexity_class})",
                key="recon_new_tgt",
            )

            _save_recon = st.button("Save reconnection", type="primary", key="save_recon")
            if _save_recon:
                if None in (_src_sel, _old_tgt_sel, _new_tgt_sel):
                    st.warning("Select source, old target, and new target.")
                elif _old_tgt_sel == _new_tgt_sel:
                    st.warning("Old and new targets are the same — nothing to do.")
                else:
                    _si = intersections[_src_sel]
                    _oi = intersections[_old_tgt_sel]
                    _ni = intersections[_new_tgt_sel]
                    _edits = load_edits()
                    _edits["edge_reconnections"].append({
                        "from_node":   _src_sel,
                        "from_lat":    _si.lat, "from_lon": _si.lon,
                        "old_to_node": _old_tgt_sel,
                        "old_to_lat":  _oi.lat, "old_to_lon": _oi.lon,
                        "new_to_node": _new_tgt_sel,
                        "new_to_lat":  _ni.lat, "new_to_lon": _ni.lon,
                    })
                    save_edits(_edits)
                    st.session_state.editor_recon_source = None
                    st.session_state.editor_selected_node = None
                    st.success(
                        f"Reconnection {_src_sel}→{_old_tgt_sel} → {_src_sel}→{_new_tgt_sel} saved."
                    )
                    st.rerun()

            st.divider()
            if st.button("Clear selection", key="recon_clear"):
                st.session_state.editor_recon_source = None
                st.session_state.editor_selected_node = None
                st.rerun()

        # ------------------------------------------------------------------ #
        # Mode 3: Edit Signal                                                  #
        # ------------------------------------------------------------------ #
        else:
            st.subheader("Edit signal phase groups")
            st.caption(
                "Each row is one phase.  List directions separated by commas — "
                "directions on the same row go **green simultaneously**.  "
                "Example: `ns, ew` makes NS and EW green at the same time."
            )

            _node_ids = sorted(intersections.keys())
            _sel_idx = (
                _node_ids.index(st.session_state.editor_selected_node)
                if st.session_state.editor_selected_node in _node_ids else 0
            )
            _sig_node = st.selectbox(
                "Node to configure",
                options=_node_ids,
                index=_sel_idx,
                format_func=lambda n: (
                    f"{n}  [{intersections[n].complexity_class}]"
                    f"  dirs={','.join(sorted(set(intersections[n].edge_directions.values())))}"
                    + ("  ★" if intersections[n]._signal_override else "")
                ),
                key="sig_node_sel",
            )
            if _sig_node != st.session_state.editor_selected_node:
                st.session_state.editor_selected_node = _sig_node
                _inter_s = intersections[_sig_node]
                if _inter_s._signal_override:
                    st.session_state.editor_signal_phases = [
                        ", ".join(g) for g in _inter_s._signal_override
                    ]
                else:
                    st.session_state.editor_signal_phases = [
                        d for d in sorted(set(_inter_s.edge_directions.values()))
                    ]
                st.rerun()

            _inter_s = intersections.get(_sig_node)
            if _inter_s:
                if _inter_s._signal_override:
                    st.info(f"Active override: {_inter_s._signal_override}")
                else:
                    _auto_phases = " → ".join(_inter_s.traffic_light._PHASES)
                    st.caption(f"Auto phases: {_auto_phases}")

                st.markdown("**Define phase groups** (one per row):")
                _n_rows = len(st.session_state.editor_signal_phases)
                for _i in range(_n_rows):
                    st.session_state.editor_signal_phases[_i] = st.text_input(
                        f"Phase {_i + 1}",
                        value=st.session_state.editor_signal_phases[_i],
                        key=f"sig_phase_{_i}",
                        placeholder="e.g.  ns, ew",
                    )

                _c1, _c2 = st.columns(2)
                if _c1.button("+ Add phase", key="sig_add"):
                    st.session_state.editor_signal_phases.append("")
                    st.rerun()
                if _c2.button("- Remove last", key="sig_rem") and _n_rows > 1:
                    st.session_state.editor_signal_phases.pop()
                    st.rerun()

                st.divider()
                _sa, _sb = st.columns(2)
                if _sa.button("Save override", type="primary", key="sig_save"):
                    _groups = []
                    for _row in st.session_state.editor_signal_phases:
                        _dirs = [d.strip() for d in _row.split(",") if d.strip()]
                        if _dirs:
                            _groups.append(_dirs)
                    if not _groups:
                        st.warning("Define at least one phase group.")
                    else:
                        _edits = load_edits()
                        _edits["signal_overrides"] = [
                            s for s in _edits["signal_overrides"]
                            if s.get("node_id") != _sig_node
                        ]
                        _edits["signal_overrides"].append({
                            "node_id": _sig_node,
                            "lat": _inter_s.lat,
                            "lon": _inter_s.lon,
                            "phase_groups": _groups,
                        })
                        save_edits(_edits)
                        st.success(
                            f"Signal override saved for node {_sig_node}. "
                            "The graph will rebuild on next page load."
                        )
                        st.rerun()

                if _sb.button("Remove override", key="sig_del"):
                    _edits = load_edits()
                    _before = len(_edits["signal_overrides"])
                    _edits["signal_overrides"] = [
                        s for s in _edits["signal_overrides"]
                        if s.get("node_id") != _sig_node
                    ]
                    if len(_edits["signal_overrides"]) < _before:
                        save_edits(_edits)
                        st.success(f"Override removed for node {_sig_node}.")
                        st.rerun()
                    else:
                        st.info("No override was set for this node.")

    # ── Saved edits summary ──────────────────────────────────────────────────
    st.divider()
    with st.expander("Saved edits summary", expanded=False):
        _edits_view = load_edits()

        st.markdown(f"**Custom nodes** ({len(_edits_view['custom_nodes'])})")
        if _edits_view["custom_nodes"]:
            _cn_rows = [
                {
                    "Label": n.get("label", ""),
                    "Lat": n.get("lat"), "Lon": n.get("lon"),
                    "From": str(n.get("connect_from", [])),
                    "To": str(n.get("connect_to", [])),
                }
                for n in _edits_view["custom_nodes"]
            ]
            st.dataframe(pd.DataFrame(_cn_rows), use_container_width=True, hide_index=True)

        st.markdown(f"**Edge reconnections** ({len(_edits_view['edge_reconnections'])})")
        if _edits_view["edge_reconnections"]:
            _er_rows = [
                {
                    "From": r.get("from_node"),
                    "Old To": r.get("old_to_node"),
                    "New To": r.get("new_to_node"),
                }
                for r in _edits_view["edge_reconnections"]
            ]
            st.dataframe(pd.DataFrame(_er_rows), use_container_width=True, hide_index=True)

        st.markdown(f"**Signal overrides** ({len(_edits_view['signal_overrides'])})")
        if _edits_view["signal_overrides"]:
            _so_rows = [
                {
                    "Node": s.get("node_id"),
                    "Lat": round(s.get("lat", 0), 5),
                    "Lon": round(s.get("lon", 0), 5),
                    "Phase groups": str(s.get("phase_groups", [])),
                }
                for s in _edits_view["signal_overrides"]
            ]
            st.dataframe(pd.DataFrame(_so_rows), use_container_width=True, hide_index=True)

        if st.button("Clear ALL edits", key="clear_all_edits", type="secondary"):
            save_edits({"custom_nodes": [], "edge_reconnections": [], "signal_overrides": []})
            st.success("All edits cleared. Graph will rebuild on next load.")
            st.rerun()
