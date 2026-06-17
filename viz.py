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
"""

import pandas as pd
import pydeck as pdk
import streamlit as st

from simulation.graph import build_sim_graph
from simulation.simulation import SimulationEngine

st.set_page_config(
    page_title="Chicago Traffic Simulation",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Graph loading (cached — one download per session) ─────────────────────────

@st.cache_resource(show_spinner="Downloading street graph from OSMnx…")
def load_graph():
    return build_sim_graph("The Loop, Chicago, Illinois, USA", dist_m=800)

G, intersections, road_segments = load_graph()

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
    """Green (NS serving) / blue (EW serving) / amber (yellow phase) / grey (no signal)."""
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
    if None in (sx, sy, tx, ty):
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
    st.header("Simulation")
    step_size = st.slider("Step size (sim-seconds per click)", 30, 600, 60, step=30)
    inj_rate  = st.slider("Boundary injection rate (cars / s / node)", 0.0, 2.0, 0.3, step=0.1)

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_graph, tab_sim = st.tabs(["Graph Inspector", "Simulation"])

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
        "**Nodes:** 🟢 NS green &nbsp;|&nbsp; 🔵 EW green &nbsp;|&nbsp; "
        "🟡 yellow phase &nbsp;|&nbsp; ◻ no signal"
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
