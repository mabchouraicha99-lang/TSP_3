import random
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import folium
from streamlit_folium import st_folium

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Societe X | Produit Y Route Optimizer - Casablanca",
    page_icon="🚚",
    layout="wide",
)

CASA_BOUNDS = {
    "lat_min": 33.4800,
    "lat_max": 33.6400,
    "lng_min": -7.7200,
    "lng_max": -7.4600,
}

# Default Societe X Depot in Casablanca (Ain Sebaa / Sidi Moumen Logistics Zone)
DEFAULT_DEPOT = {"name": "Societe X Depot (Casablanca)", "lat": 33.5928, "lng": -7.5396}
OSRM_BASE_URL = "http://router.project-osrm.org"
FALLBACK_CITY_SPEED_KMH = 30.0  # Average urban speed in Casablanca if OSRM is offline


# ---------------------------------------------------------
# Formatting & Geographic Utilities
# ---------------------------------------------------------
def format_duration(minutes: float) -> str:
    """Format minutes into a readable 'Xh YYm' or 'YY min' string."""
    total_mins = int(round(minutes))
    hours, mins = divmod(total_mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m"
    return f"{mins} min"


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Fallback great-circle distance in kilometers between two GPS points."""
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lng2 - lng1)

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return float(2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def build_haversine_matrices(coords: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Build fallback (N+1) x (N+1) distance (km) and duration (min) matrices."""
    n = len(coords)
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
    dur_matrix = (dist_matrix / FALLBACK_CITY_SPEED_KMH) * 60.0
    return dist_matrix, dur_matrix


@st.cache_data(show_spinner=False)
def get_road_matrices(
    coords: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Query OSRM Table API for real driving distances (km) and durations (minutes).
    Falls back to Haversine + average urban speed if OSRM is unreachable.
    """
    coords_str = ";".join(f"{lng},{lat}" for lat, lng in coords)
    url = f"{OSRM_BASE_URL}/table/v1/driving/{coords_str}?annotations=distance,duration"

    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") == "Ok" and "distances" in data and "durations" in data:
            raw_dist = np.array(data["distances"], dtype=float) / 1000.0  # meters -> km
            raw_dur = np.array(data["durations"], dtype=float) / 60.0     # seconds -> min

            fb_dist, fb_dur = build_haversine_matrices(list(coords))
            fb_dist *= 1.3
            fb_dur *= 1.3

            dist_nan = np.isnan(raw_dist)
            dur_nan = np.isnan(raw_dur)
            raw_dist[dist_nan] = fb_dist[dist_nan]
            raw_dur[dur_nan] = fb_dur[dur_nan]
            return raw_dist, raw_dur, True
    except Exception:
        pass

    fb_dist, fb_dur = build_haversine_matrices(list(coords))
    return fb_dist, fb_dur, False


@st.cache_data(show_spinner=False)
def get_street_route_geometry(
    ordered_coords: tuple[tuple[float, float], ...],
) -> tuple[list[tuple[float, float]], bool]:
    """Query OSRM Route API to retrieve street-by-street coordinates for Leaflet."""
    coords_str = ";".join(f"{lng},{lat}" for lat, lng in ordered_coords)
    url = f"{OSRM_BASE_URL}/route/v1/driving/{coords_str}?overview=full&geometries=geojson"

    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") == "Ok" and data.get("routes"):
            geo_coords = data["routes"][0]["geometry"]["coordinates"]
            street_points = [(pt[1], pt[0]) for pt in geo_coords]
            return street_points, True
    except Exception:
        pass

    return list(ordered_coords), False


def generate_casablanca_sample(n_clients: int = 25, seed: int = 42) -> pd.DataFrame:
    """Generate realistic Casablanca client coordinates (up to 25 neighborhoods)."""
    rng = np.random.default_rng(seed)
    neighborhoods = [
        ("Maarif", 33.5831, -7.6324),
        ("Anfa", 33.5912, -7.6645),
        ("Ain Sebaa", 33.6085, -7.5332),
        ("Hay Hassani", 33.5562, -7.6781),
        ("Sidi Maarouf", 33.5358, -7.6489),
        ("Bourgogne", 33.5968, -7.6412),
        ("Mers Sultan", 33.5789, -7.6115),
        ("Sidi Bernoussi", 33.6152, -7.5018),
        ("California", 33.5491, -7.6194),
        ("Habous", 33.5724, -7.6031),
        ("Belvedere", 33.5915, -7.5892),
        ("Roches Noires", 33.5982, -7.5754),
        ("Oasis", 33.5588, -7.6311),
        ("Gauthier", 33.5889, -7.6248),
        ("Ain Diab", 33.5945, -7.6882),
        ("Sbata", 33.5534, -7.5642),
        ("Moulay Rachid", 33.5621, -7.5418),
        ("Hay Mohammadi", 33.5864, -7.5625),
        ("Oulfa", 33.5512, -7.6654),
        ("Beausejour", 33.5728, -7.6481),
        ("Val Fleuri", 33.5762, -7.6389),
        ("Bouskoura Nord", 33.5125, -7.6345),
        ("Dar Bouazza Est", 33.5290, -7.7110),
        ("Tit Mellil Ouest", 33.5680, -7.4920),
        ("Lissasfa", 33.5312, -7.6689),
    ]
    rows = []
    for i in range(n_clients):
        base_name, base_lat, base_lng = neighborhoods[i % len(neighborhoods)]
        lat = np.clip(base_lat + rng.normal(0, 0.002), CASA_BOUNDS["lat_min"], CASA_BOUNDS["lat_max"])
        lng = np.clip(base_lng + rng.normal(0, 0.002), CASA_BOUNDS["lng_min"], CASA_BOUNDS["lng_max"])
        rows.append(
            {
                "client": f"Client {i + 1} ({base_name})",
                "lat": round(float(lat), 6),
                "lng": round(float(lng), 6),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Genetic Algorithm Engine (TSP Permutation)
# ---------------------------------------------------------
def route_cost(chromosome: list[int], cost_matrix: np.ndarray, round_trip: bool = True) -> float:
    """Compute cumulative cost (distance in km or driving time in min) for a route."""
    total = cost_matrix[0, chromosome[0]]
    for i in range(len(chromosome) - 1):
        total += cost_matrix[chromosome[i], chromosome[i + 1]]
    if round_trip:
        total += cost_matrix[chromosome[-1], 0]
    return float(total)


def order_crossover(parent1: list[int], parent2: list[int]) -> list[int]:
    size = len(parent1)
    a, b = sorted(random.sample(range(size), 2))
    child = [None] * size
    child[a:b] = parent1[a:b]

    p2_filtered = [gene for gene in parent2 if gene not in child[a:b]]
    idx = 0
    for i in range(size):
        if child[i] is None:
            child[i] = p2_filtered[idx]
            idx += 1
    return child


def mutate_inversion(chromosome: list[int], mutation_rate: float) -> list[int]:
    chrom = chromosome[:]
    if random.random() < mutation_rate:
        a, b = sorted(random.sample(range(len(chrom)), 2))
        chrom[a : b + 1] = reversed(chrom[a : b + 1])
    return chrom


def tournament_selection(population: list[list[int]], fitnesses: list[float], k: int = 3) -> list[int]:
    candidates = random.sample(range(len(population)), min(k, len(population)))
    winner = min(candidates, key=lambda idx: fitnesses[idx])
    return population[winner][:]


def run_genetic_algorithm(
    dist_matrix: np.ndarray,
    dur_matrix: np.ndarray,
    optimize_by: str,
    pop_size: int,
    generations: int,
    crossover_rate: float,
    mutation_rate: float,
    elitism_pct: float,
    round_trip: bool = True,
    seed: int = 42,
):
    random.seed(seed)
    n_clients = dist_matrix.shape[0] - 1
    base_genes = list(range(1, n_clients + 1))

    primary_matrix = dist_matrix if optimize_by == "Distance (km)" else dur_matrix

    population = [random.sample(base_genes, n_clients) for _ in range(pop_size)]
    initial_random_route = population[0][:]
    initial_random_dist = route_cost(initial_random_route, dist_matrix, round_trip)
    initial_random_drive_min = route_cost(initial_random_route, dur_matrix, round_trip)

    elite_count = max(1, int(round(pop_size * (elitism_pct / 100.0))))

    best_dist_history = []
    avg_dist_history = []
    best_time_history = []
    avg_time_history = []

    best_overall_route = None
    best_overall_primary = float("inf")

    for _ in range(generations):
        primary_scores = [route_cost(ind, primary_matrix, round_trip) for ind in population]

        ranked = sorted(zip(population, primary_scores), key=lambda x: x[1])
        population = [ind for ind, _ in ranked]
        primary_scores = [s for _, s in ranked]

        if primary_scores[0] < best_overall_primary:
            best_overall_primary = primary_scores[0]
            best_overall_route = population[0][:]

        # Track both distance and driving time across generations
        gen_dists = [route_cost(ind, dist_matrix, round_trip) for ind in population]
        gen_times = [route_cost(ind, dur_matrix, round_trip) for ind in population]

        best_dist_history.append(gen_dists[0])
        avg_dist_history.append(float(np.mean(gen_dists)))
        best_time_history.append(gen_times[0])
        avg_time_history.append(float(np.mean(gen_times)))

        next_population = [ind[:] for ind in population[:elite_count]]

        while len(next_population) < pop_size:
            parent1 = tournament_selection(population, primary_scores)
            parent2 = tournament_selection(population, primary_scores)

            if random.random() < crossover_rate:
                child = order_crossover(parent1, parent2)
            else:
                child = parent1[:]

            child = mutate_inversion(child, mutation_rate)
            next_population.append(child)

        population = next_population

    best_dist = route_cost(best_overall_route, dist_matrix, round_trip)
    best_drive_min = route_cost(best_overall_route, dur_matrix, round_trip)

    return {
        "random_route": initial_random_route,
        "random_distance": initial_random_dist,
        "random_drive_min": initial_random_drive_min,
        "best_route": best_overall_route,
        "best_distance": best_dist,
        "best_drive_min": best_drive_min,
        "best_dist_history": best_dist_history,
        "avg_dist_history": avg_dist_history,
        "best_time_history": best_time_history,
        "avg_time_history": avg_time_history,
    }


# ---------------------------------------------------------
# Leaflet Map Builder (Folium)
# ---------------------------------------------------------
def create_leaflet_map(
    depot: dict,
    clients_df: pd.DataFrame,
    route: list[int] | None = None,
    route_color: str = "#10B981",
    route_label: str = "Route",
    round_trip: bool = True,
) -> tuple[folium.Map, bool]:
    """Build an interactive Leaflet map with street-snapped polylines from OSRM."""
    center_lat = float(np.mean([depot["lat"]] + clients_df["lat"].tolist()))
    center_lng = float(np.mean([depot["lng"]] + clients_df["lng"].tolist()))

    m = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=12,
        tiles="CartoDB positron",
        control_scale=True,
    )
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)

    used_street_geometry = False

    if route is not None:
        ordered_indices = [0] + route + ([0] if round_trip else [])
        ordered_coords = []
        for idx in ordered_indices:
            if idx == 0:
                ordered_coords.append((depot["lat"], depot["lng"]))
            else:
                row = clients_df.iloc[idx - 1]
                ordered_coords.append((float(row["lat"]), float(row["lng"])))

        street_path, used_street_geometry = get_street_route_geometry(tuple(ordered_coords))

        folium.PolyLine(
            locations=street_path,
            color=route_color,
            weight=5,
            opacity=0.85,
            tooltip=route_label,
        ).add_to(m)

    stop_order = (
        {client_idx: order + 1 for order, client_idx in enumerate(route)}
        if route is not None
        else {}
    )

    for i, row in clients_df.iterrows():
        client_num = i + 1
        badge_text = str(stop_order[client_num]) if route is not None else str(client_num)
        popup_title = (
            f"<b>Stop #{stop_order[client_num]}</b> — {row['client']}"
            if route is not None
            else f"<b>{row['client']}</b>"
        )

        icon_html = f"""
        <div style="
            background-color: #2563EB;
            color: white;
            border: 2px solid white;
            border-radius: 50%;
            width: 26px;
            height: 26px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 11px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.35);
        ">{badge_text}</div>
        """

        folium.Marker(
            location=[row["lat"], row["lng"]],
            popup=folium.Popup(f"{popup_title}<br>({row['lat']:.5f}, {row['lng']:.5f})", max_width=240),
            tooltip=f"{'Stop #' + badge_text + ': ' if route else ''}{row['client']}",
            icon=folium.DivIcon(html=icon_html, icon_size=(26, 26), icon_anchor=(13, 13)),
        ).add_to(m)

    depot_html = """
    <div style="
        background-color: #DC2626;
        color: white;
        border: 2px solid white;
        border-radius: 6px;
        width: 30px;
        height: 30px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 13px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.4);
    ">D</div>
    """
    folium.Marker(
        location=[depot["lat"], depot["lng"]],
        popup=folium.Popup(f"<b>{depot['name']}</b><br>({depot['lat']:.5f}, {depot['lng']:.5f})", max_width=240),
        tooltip=depot["name"],
        icon=folium.DivIcon(html=depot_html, icon_size=(30, 30), icon_anchor=(15, 15)),
    ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m, used_street_geometry


# ---------------------------------------------------------
# Sidebar: Inputs & Genetic Algorithm Settings
# ---------------------------------------------------------
st.sidebar.title("🚚 Societe X — Produit Y Settings")

st.sidebar.subheader("1. Depot & Client Data (Casablanca)")
depot_lat = st.sidebar.number_input("Depot Latitude", value=DEFAULT_DEPOT["lat"], format="%.6f")
depot_lng = st.sidebar.number_input("Depot Longitude", value=DEFAULT_DEPOT["lng"], format="%.6f")
depot = {"name": DEFAULT_DEPOT["name"], "lat": depot_lat, "lng": depot_lng}

data_mode = st.sidebar.radio(
    "Client Locations Source",
    ["Import CSV File", "Use Casablanca Demo Data"],
)

sample_template = generate_casablanca_sample(n_clients=25, seed=42)
st.sidebar.download_button(
    label="📥 Download 25-Client Casablanca CSV",
    data=sample_template.to_csv(index=False).encode("utf-8"),
    file_name="flottio_clients_casablanca_25.csv",
    mime="text/csv",
)

raw_df = None
if data_mode == "Import CSV File":
    uploaded_file = st.sidebar.file_uploader("Upload Clients CSV (`lat`, `lng`)", type=["csv"])
    if uploaded_file is not None:
        df_in = pd.read_csv(uploaded_file)
        df_in.columns = [c.strip().lower() for c in df_in.columns]

        rename_map = {}
        if "latitude" in df_in.columns and "lat" not in df_in.columns:
            rename_map["latitude"] = "lat"
        if "longitude" in df_in.columns and "lng" not in df_in.columns:
            rename_map["longitude"] = "lng"
        if "lon" in df_in.columns and "lng" not in df_in.columns:
            rename_map["lon"] = "lng"
        if "name" in df_in.columns and "client" not in df_in.columns:
            rename_map["name"] = "client"
        df_in = df_in.rename(columns=rename_map)

        if {"lat", "lng"}.issubset(df_in.columns):
            if "client" not in df_in.columns:
                df_in["client"] = [f"Client {i + 1}" for i in range(len(df_in))]
            raw_df = df_in[["client", "lat", "lng"]].dropna().reset_index(drop=True)
        else:
            st.sidebar.error("CSV must contain `lat` and `lng` columns.")
else:
    raw_df = generate_casablanca_sample(n_clients=25, seed=42)

if raw_df is not None and len(raw_df) >= 5:
    max_selectable = min(25, len(raw_df))
    num_clients = st.sidebar.slider(
        "Number of Clients (N)",
        min_value=5,
        max_value=max_selectable,
        value=min(12, max_selectable),
        step=1,
    )
    clients_df = raw_df.iloc[:num_clients].copy().reset_index(drop=True)
else:
    clients_df = None

service_time_min = st.sidebar.slider(
    "Delivery / Unloading Time per Client (min)",
    min_value=0,
    max_value=30,
    value=5,
    step=1,
    help="Added to road driving time to estimate total shift duration.",
)
round_trip = st.sidebar.checkbox("Return to Depot after Client N", value=True)
use_road_network = st.sidebar.checkbox(
    "Use Real Road Distances & Times (OSRM)",
    value=True,
)

st.sidebar.markdown("---")
st.sidebar.subheader("2. Genetic Algorithm Parameters")
optimize_by = st.sidebar.radio(
    "Optimization Objective",
    ["Distance (km)", "Driving Time (min)"],
    horizontal=True,
)
pop_size = st.sidebar.slider("Chromosomes in Population", min_value=20, max_value=500, value=120, step=10)
generations = st.sidebar.slider("Number of Generations", min_value=50, max_value=2000, value=350, step=50)
crossover_rate = st.sidebar.slider("Crossover Ratio", min_value=0.10, max_value=1.00, value=0.85, step=0.05)
mutation_rate = st.sidebar.slider("Mutation Ratio", min_value=0.01, max_value=0.50, value=0.12, step=0.01)
elitism_pct = st.sidebar.slider("Elitism Percentage (%)", min_value=0, max_value=50, value=10, step=1)
random_seed = st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, value=42)

run_btn = st.sidebar.button("🚀 Optimize Flottio Route", type="primary", use_container_width=True)

# ---------------------------------------------------------
# Main Dashboard
# ---------------------------------------------------------
st.title("Societe X — Produit Y Delivery Route Optimization")
st.caption("Casablanca Street-Level Fleet Routing & Time Estimation powered by Genetic Algorithms & Leaflet")

if clients_df is None:
    st.info("Upload a CSV file with at least **5 client coordinates** (`lat`, `lng`) in Casablanca, or switch to **Use Casablanca Demo Data** in the sidebar.")
    st.stop()

out_of_bounds = clients_df[
    (clients_df["lat"] < CASA_BOUNDS["lat_min"])
    | (clients_df["lat"] > CASA_BOUNDS["lat_max"])
    | (clients_df["lng"] < CASA_BOUNDS["lng_min"])
    | (clients_df["lng"] > CASA_BOUNDS["lng_max"])
]
if not out_of_bounds.empty:
    st.warning(
        f"⚠️ {len(out_of_bounds)} client coordinate(s) appear outside Casablanca's standard bounds."
    )

# Section 1: Imported Locations on Leaflet Map
st.subheader(f"1. Imported Locations in Casablanca ({len(clients_df)} Clients + Depot)")
col_map, col_table = st.columns([2, 1])

with col_map:
    base_leaflet_map, _ = create_leaflet_map(depot, clients_df, route=None)
    st_folium(base_leaflet_map, use_container_width=True, height=400, returned_objects=[], key="base_map")

with col_table:
    st.dataframe(clients_df, use_container_width=True, height=400)

# Section 2: Run Genetic Algorithm & Display Outputs
if run_btn or "ga_results" in st.session_state:
    if run_btn:
        all_coords = tuple(
            [(float(depot["lat"]), float(depot["lng"]))]
            + [(float(r["lat"]), float(r["lng"])) for _, r in clients_df.iterrows()]
        )

        with st.spinner("Computing Casablanca road distances & travel times, then evolving route..."):
            if use_road_network:
                dist_matrix, dur_matrix, osrm_ok = get_road_matrices(all_coords)
            else:
                dist_matrix, dur_matrix = build_haversine_matrices(list(all_coords))
                osrm_ok = False

            st.session_state["ga_results"] = run_genetic_algorithm(
                dist_matrix=dist_matrix,
                dur_matrix=dur_matrix,
                optimize_by=optimize_by,
                pop_size=pop_size,
                generations=generations,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                elitism_pct=elitism_pct,
                round_trip=round_trip,
                seed=int(random_seed),
            )
            st.session_state["ga_dist_matrix"] = dist_matrix
            st.session_state["ga_dur_matrix"] = dur_matrix
            st.session_state["ga_clients_snapshot"] = clients_df.copy()
            st.session_state["ga_depot_snapshot"] = depot.copy()
            st.session_state["ga_round_trip"] = round_trip
            st.session_state["ga_service_time"] = service_time_min
            st.session_state["ga_osrm_used"] = osrm_ok
            st.session_state["ga_optimize_by"] = optimize_by

    res = st.session_state["ga_results"]
    snap_dist_mat = st.session_state["ga_dist_matrix"]
    snap_dur_mat = st.session_state["ga_dur_matrix"]
    snap_clients = st.session_state["ga_clients_snapshot"]
    snap_depot = st.session_state["ga_depot_snapshot"]
    snap_rt = st.session_state["ga_round_trip"]
    snap_service = st.session_state["ga_service_time"]
    osrm_used = st.session_state.get("ga_osrm_used", False)
    used_objective = st.session_state.get("ga_optimize_by", "Distance (km)")

    st.markdown("---")
    st.subheader("2. Genetic Algorithm Optimization Results")

    if use_road_network and not osrm_used:
        st.warning("OSRM road server did not respond in time — fell back to Haversine distances & 30 km/h urban speed.")

    # Compute Distance & Time KPIs
    total_service_min = len(snap_clients) * snap_service
    rand_total_min = res["random_drive_min"] + total_service_min
    best_total_min = res["best_drive_min"] + total_service_min

    saved_km = res["random_distance"] - res["best_distance"]
    saved_km_pct = (saved_km / res["random_distance"]) * 100 if res["random_distance"] > 0 else 0.0

    saved_min = rand_total_min - best_total_min
    saved_min_pct = (saved_min / rand_total_min) * 100 if rand_total_min > 0 else 0.0

    metric_suffix = "road km" if osrm_used else "km"

    # Row 1: Distance Metrics
    d1, d2, d3 = st.columns(3)
    d1.metric("Initial Random Distance", f"{res['random_distance']:.2f} {metric_suffix}")
    d2.metric("Optimized Best Distance", f"{res['best_distance']:.2f} {metric_suffix}")
    d3.metric("Distance Saved", f"-{saved_km:.2f} {metric_suffix}", f"{saved_km_pct:.1f}% shorter")

    # Row 2: Time Needed Metrics
    t1, t2, t3 = st.columns(3)
    t1.metric(
        "Initial Total Time Needed",
        format_duration(rand_total_min),
        help=f"Driving: {format_duration(res['random_drive_min'])} + Stops: {format_duration(total_service_min)}",
    )
    t2.metric(
        "Optimized Total Time Needed",
        format_duration(best_total_min),
        help=f"Driving: {format_duration(res['best_drive_min'])} + Stops: {format_duration(total_service_min)}",
    )
    t3.metric(
        "Time Saved",
        f"-{format_duration(saved_min)}",
        f"{saved_min_pct:.1f}% faster ({format_duration(res['best_drive_min'])} driving + {format_duration(total_service_min)} stops)",
    )

    # Output A: Evolution Over Generations
    st.markdown("### Output A: Distance & Driving Time Evolution Over Generations")
    gen_axis = list(range(1, len(res["best_dist_history"]) + 1))

    tab_dist, tab_time = st.tabs(["📏 Distance Evolution (km)", "⏱️ Driving Time Evolution (min)"])

    with tab_dist:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Scatter(
                x=gen_axis,
                y=res["avg_dist_history"],
                mode="lines",
                name="Population Average Distance",
                line=dict(color="#94A3B8", width=2, dash="dot"),
            )
        )
        fig_dist.add_trace(
            go.Scatter(
                x=gen_axis,
                y=res["best_dist_history"],
                mode="lines",
                name="Best Chromosome Distance",
                line=dict(color="#10B981", width=3),
            )
        )
        fig_dist.update_layout(
            xaxis_title="Generation",
            yaxis_title=f"Route Distance ({metric_suffix})",
            hovermode="x unified",
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with tab_time:
        fig_time = go.Figure()
        fig_time.add_trace(
            go.Scatter(
                x=gen_axis,
                y=res["avg_time_history"],
                mode="lines",
                name="Population Average Driving Time",
                line=dict(color="#94A3B8", width=2, dash="dot"),
            )
        )
        fig_time.add_trace(
            go.Scatter(
                x=gen_axis,
                y=res["best_time_history"],
                mode="lines",
                name="Best Chromosome Driving Time",
                line=dict(color="#2563EB", width=3),
            )
        )
        fig_time.update_layout(
            xaxis_title="Generation",
            yaxis_title="Driving Time (minutes)",
            hovermode="x unified",
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_time, use_container_width=True)

    # Output B: Random Route vs. Best Route on Leaflet Street Maps
    st.markdown("### Output B: Random Route vs. Best Optimized Route (Leaflet Street View)")
    left_col, right_col = st.columns(2)

    with left_col:
        st.markdown(
            f"**Initial Random Route — {res['random_distance']:.2f} {metric_suffix} | ⏱️ {format_duration(rand_total_min)}**"
        )
        rand_map, _ = create_leaflet_map(
            snap_depot,
            snap_clients,
            route=res["random_route"],
            route_color="#F97316",
            route_label="Random Route",
            round_trip=snap_rt,
        )
        st_folium(rand_map, use_container_width=True, height=450, returned_objects=[], key="rand_map")

    with right_col:
        st.markdown(
            f"**Best GA Route — {res['best_distance']:.2f} {metric_suffix} | ⏱️ {format_duration(best_total_min)}**"
        )
        best_map, _ = create_leaflet_map(
            snap_depot,
            snap_clients,
            route=res["best_route"],
            route_color="#10B981",
            route_label="Best Optimized Route",
            round_trip=snap_rt,
        )
        st_folium(best_map, use_container_width=True, height=450, returned_objects=[], key="best_map")

    # Detailed Stop-by-Stop Itinerary with Leg & Cumulative Times
    with st.expander("📋 View Optimized Delivery Itinerary & Time Schedule", expanded=True):
        itinerary_rows = [
            {
                "Stop": 0,
                "Location": snap_depot["name"],
                "Leg Distance (km)": 0.0,
                "Driving (min)": 0.0,
                "Service (min)": 0,
                "Cumulative Time": "0 min",
                "Latitude": snap_depot["lat"],
                "Longitude": snap_depot["lng"],
            }
        ]

        prev_idx = 0
        cum_minutes = 0.0

        for order_num, client_idx in enumerate(res["best_route"], start=1):
            c_row = snap_clients.iloc[client_idx - 1]
            leg_km = float(snap_dist_mat[prev_idx, client_idx])
            leg_drive = float(snap_dur_mat[prev_idx, client_idx])
            cum_minutes += leg_drive + snap_service

            itinerary_rows.append(
                {
                    "Stop": order_num,
                    "Location": c_row["client"],
                    "Leg Distance (km)": round(leg_km, 2),
                    "Driving (min)": round(leg_drive, 1),
                    "Service (min)": snap_service,
                    "Cumulative Time": format_duration(cum_minutes),
                    "Latitude": c_row["lat"],
                    "Longitude": c_row["lng"],
                }
            )
            prev_idx = client_idx

        if snap_rt:
            return_km = float(snap_dist_mat[prev_idx, 0])
            return_drive = float(snap_dur_mat[prev_idx, 0])
            cum_minutes += return_drive
            itinerary_rows.append(
                {
                    "Stop": len(res["best_route"]) + 1,
                    "Location": f"{snap_depot['name']} (Return)",
                    "Leg Distance (km)": round(return_km, 2),
                    "Driving (min)": round(return_drive, 1),
                    "Service (min)": 0,
                    "Cumulative Time": format_duration(cum_minutes),
                    "Latitude": snap_depot["lat"],
                    "Longitude": snap_depot["lng"],
                }
            )

        st.dataframe(pd.DataFrame(itinerary_rows), use_container_width=True)