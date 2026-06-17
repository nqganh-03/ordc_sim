"""
Loads or generates the EUA dataset (Melbourne CBD edge nodes + users).

Real dataset: github.com/PhuLai/eua-dataset
  - 125 edge nodes (LTE base stations as edge servers)
  - 816 users distributed in Melbourne CBD
"""

import os
import numpy as np
import pandas as pd
import json
import requests
from pathlib import Path

# Melbourne CBD polygon (from PhuLai/eua-dataset)
MELB_CBD_POLYGON = [
    (144.9513187173424, -37.81313439053935),
    (144.9549965367283, -37.82117612446662),
    (144.9748200238013, -37.81524024624075),
    (144.9715203527905, -37.80786609093214),
    (144.9705381920906, -37.80755065732971),
    (144.9513187173424, -37.81313439053935),
]

# Paper parameters 
NUM_NODES     = 125
NUM_USERS     = 816
NUM_ZONES     = 15
NUM_CPU_TIERS = 5
CPU_FREQS     = [2.4, 2.7, 3.0, 3.3, 3.6]   # GHz, paper Table V-A
MEM_RANGE_GB  = (16, 24)                       # paper Section V-A

RAW_DIR  = Path(__file__).parent / "raw"
PROC_DIR = Path(__file__).parent / "processed"

EUA_NODE_URLS = [
    "https://raw.githubusercontent.com/PhuLai/eua-dataset/master/edge-servers/site-optus-melbCBD.csv",
    "https://raw.githubusercontent.com/swinedge/eua-dataset/master/edge-servers/site-optus-melbCBD.csv",
]
EUA_USER_URLS = [
    "https://raw.githubusercontent.com/swinedge/eua-dataset/master/users/users-melbcbd-generated.csv",
    "https://raw.githubusercontent.com/PhuLai/eua-dataset/master/users/users-melbcbd-generated.csv",
]


# Geometry helpers

def _point_in_polygon(x: float, y: float, poly: list) -> bool:
    """Ray-casting algorithm for point-in-polygon test."""
    n = len(poly)
    inside = False
    px, py = x, y
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _sample_points_in_polygon(poly: list, n: int, seed: int = 42) -> np.ndarray:
    """Sample n random points uniformly inside a polygon via rejection sampling."""
    rng  = np.random.default_rng(seed)
    lons = [p[0] for p in poly]
    lats = [p[1] for p in poly]
    lo_min, lo_max = min(lons), max(lons)
    la_min, la_max = min(lats), max(lats)

    points = []
    while len(points) < n:
        batch_lon = rng.uniform(lo_min, lo_max, n * 4)
        batch_lat = rng.uniform(la_min, la_max, n * 4)
        for lon, lat in zip(batch_lon, batch_lat):
            if _point_in_polygon(lon, lat, poly):
                points.append((lon, lat))
                if len(points) == n:
                    break
    return np.array(points)


def _haversine_km(lon1, lat1, lon2, lat2) -> float:
    """Great-circle distance in km between two lat/lon points."""
    R = 6371.0
    φ1, φ2 = np.radians(lat1), np.radians(lat2)
    dφ = np.radians(lat2 - lat1)
    dλ = np.radians(lon2 - lon1)
    a = np.sin(dφ / 2)**2 + np.cos(φ1) * np.cos(φ2) * np.sin(dλ / 2)**2
    return R * 2 * np.arcsin(np.sqrt(a))


# Fetch helpers 

def _try_fetch_csv(urls: list, dest: Path, n_rows: int = 0) -> pd.DataFrame | None:
    """
    Try fetching CSV from a list of URLs.
    n_rows > 0 → keep only the first n_rows (used for users).
    n_rows == 0 → keep all rows (caller handles subsetting, e.g. polygon filter).
    """
    for url in urls:
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                dest.write_bytes(resp.content)
                df = pd.read_csv(dest)
                if n_rows > 0:
                    df = df.head(n_rows)
                print(f"  Downloaded from {url}  ({len(df)} rows)")
                return df
        except Exception:
            continue
    return None


# Node assignment helpers 

def _assign_zones_kmeans(nodes_df: pd.DataFrame, n_zones: int, seed: int = 42) -> pd.DataFrame:
    """Partition nodes into zones using KMeans on lat/lon coordinates."""
    from sklearn.cluster import KMeans          # optional; fall back to grid if missing
    coords = nodes_df[["longitude", "latitude"]].values
    km = KMeans(n_clusters=n_zones, random_state=seed, n_init=10)
    nodes_df = nodes_df.copy()
    nodes_df["zone_id"] = km.fit_predict(coords)
    nodes_df["zone_center_lon"] = km.cluster_centers_[nodes_df["zone_id"], 0]
    nodes_df["zone_center_lat"] = km.cluster_centers_[nodes_df["zone_id"], 1]
    return nodes_df


def _assign_hardware(nodes_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Assign CPU tier and memory to each node.

    Paper: 5 CPU types {2.4,2.7,3.0,3.3,3.6} GHz, memory ~ Uniform[16,24] GB.
    Nodes are ranked so that higher tier = lower instantiation cost
    but higher retention cost (paper eq. 6).
    """
    rng  = np.random.default_rng(seed)
    n    = len(nodes_df)
    nodes_df = nodes_df.copy()

    # Assign CPU tiers round-robin (each tier gets ~25 nodes for 125 total)
    tier_ids = np.tile(np.arange(NUM_CPU_TIERS), n // NUM_CPU_TIERS + 1)[:n]
    rng.shuffle(tier_ids)

    nodes_df["cpu_tier"]   = tier_ids
    nodes_df["cpu_ghz"]    = [CPU_FREQS[t] for t in tier_ids]
    nodes_df["memory_gb"]  = rng.integers(MEM_RANGE_GB[0], MEM_RANGE_GB[1] + 1, size=n)
    return nodes_df


# Cost model parameters 

def compute_cost_params(nodes_df: pd.DataFrame, service_types: pd.DataFrame) -> pd.DataFrame:
    """
    Build a (node × service_type) cost table.

    From the paper (Section V-A):
      d_k^n  ∝ 1/cpu_freq  × container_size_uk   (instantiation cost)
      r_k^n  ∝   cpu_freq  × container_size_uk   (retention cost)

    We normalise so that d_k^n / r_k^n ratios match eq.(6):
      d_1 > d_2 > ... > d_N  (higher tier = faster = lower inst. cost)
      r_N > ... > r_1        (higher tier = more expensive to keep alive)
    """
    BASE_D = 1255.0   # ms — baseline instantiation cost at 2.4 GHz, 100 MB container
    BASE_R = 10.0     # ms/slot — baseline retention cost
    # BASE_D/BASE_R = 125.5 — reverse-engineered from Table II weights
    # [23.8%, 15.2%, 11.0%, 8.3%, 41.7%] (error < 0.001%)
    # alpha=6 constraint: 6 * 10 * (3.6/2.4)^2 = 135 ≤ 1255  ✓

    rows = []
    for _, node in nodes_df.iterrows():
        for _, svc in service_types.iterrows():
            uk   = svc["size_mb"]
            freq = node["cpu_ghz"]
            d_nk = BASE_D * (2.4 / freq) * (uk / 100.0)   # cheaper on faster nodes
            r_nk = BASE_R * (freq / 2.4) * (uk / 100.0)   # more expensive on faster nodes
            rows.append({
                "node_id":      node["node_id"],
                "service_type": svc["service_type"],
                "d_nk":         round(d_nk, 4),
                "r_nk":         round(r_nk, 6),
            })
    return pd.DataFrame(rows)


#  Main loader 

def _filter_to_melb_cbd(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter a raw EUA node DataFrame to only rows inside the Melbourne CBD polygon.

    The raw EUA site.csv covers all of Australia (95 562 rows).  The paper
    uses only the 125 base-stations that fall within the Melbourne CBD area
    (Fig. 3 of Pan et al. 2022).  Taking `head(125)` from the Australia-wide
    file picks sites in Darwin, NSW, WA, etc. — completely wrong geography.

    This function applies the same polygon filter used for the synthetic
    fallback, then samples exactly NUM_NODES rows with a fixed seed so the
    result is deterministic and geographically correct.
    """
    lon_col = next((c for c in df.columns if "lon" in c.lower()), df.columns[0])
    lat_col = next((c for c in df.columns if "lat" in c.lower()), df.columns[1])

    mask = df.apply(
        lambda row: _point_in_polygon(
            float(row[lon_col]), float(row[lat_col]), MELB_CBD_POLYGON
        ),
        axis=1,
    )
    inside = df[mask].copy()
    print(f"  [✓] Found {len(inside)} EUA nodes inside Melbourne CBD polygon")

    if len(inside) < NUM_NODES:
        print(f"  [!] Only {len(inside)} nodes in polygon — padding with synthetic")
        needed = NUM_NODES - len(inside)
        extra_coords = _sample_points_in_polygon(MELB_CBD_POLYGON, needed, seed=7)
        extra = pd.DataFrame({lon_col: extra_coords[:, 0], lat_col: extra_coords[:, 1]})
        inside = pd.concat([inside, extra], ignore_index=True)

    # Deterministic sample of exactly NUM_NODES nodes from inside the polygon
    sampled = inside.sample(n=NUM_NODES, random_state=42).reset_index(drop=True)
    return sampled


def load_eua_nodes(force_synthetic: bool = False) -> pd.DataFrame:

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cached = RAW_DIR / "site-optus-melbCBD.csv"

    df = None
    if not force_synthetic:
        # 1. Try cached local copy first
        if cached.exists():
            print(f"  [✓] Using cached {cached.name} (Melbourne CBD, 125 nodes)")
            df = pd.read_csv(cached)
        else:
            # 2. Download from GitHub — this is the exact file with 125 CBD nodes
            print("  [→] Fetching site-optus-melbCBD.csv ...")
            for url in EUA_NODE_URLS:
                try:
                    resp = requests.get(url, timeout=30)
                    if resp.status_code == 200:
                        cached.write_bytes(resp.content)
                        df = pd.read_csv(cached)
                        print(f"  Downloaded {len(df)} nodes from {url}")
                        break
                except Exception:
                    continue

    if df is None:
        print("  [~] Using synthetic Melbourne CBD nodes (real polygon, random coords)")
        coords = _sample_points_in_polygon(MELB_CBD_POLYGON, NUM_NODES, seed=42)
        df = pd.DataFrame({"longitude": coords[:, 0], "latitude": coords[:, 1]})

    # Normalise column names
    lon_col = next((c for c in df.columns if "lon" in c.lower()), df.columns[0])
    lat_col = next((c for c in df.columns if "lat" in c.lower()), df.columns[1])
    df = df.rename(columns={lon_col: "longitude", lat_col: "latitude"})
    df = df[["longitude", "latitude"]].head(NUM_NODES).reset_index(drop=True)
    df.insert(0, "node_id", range(NUM_NODES))

    # Zone assignment
    try:
        df = _assign_zones_kmeans(df, NUM_ZONES)
    except ImportError:
        print("  [!] sklearn not found — using grid-based zone assignment")
        df["zone_id"] = (df.index // (NUM_NODES // NUM_ZONES)).clip(0, NUM_ZONES - 1)
        for z in range(NUM_ZONES):
            mask = df["zone_id"] == z
            df.loc[mask, "zone_center_lon"] = df.loc[mask, "longitude"].mean()
            df.loc[mask, "zone_center_lat"] = df.loc[mask, "latitude"].mean()

    df = _assign_hardware(df)
    return df


def load_eua_users(force_synthetic: bool = False) -> pd.DataFrame:

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cached = RAW_DIR / "eua_users.csv"

    df = None
    if not force_synthetic:
        if cached.exists():
            print("  Using cached eua_users.csv")
            df = pd.read_csv(cached).head(NUM_USERS)
        else:
            print("  Fetching EUA user dataset...")
            df = _try_fetch_csv(EUA_USER_URLS, cached, n_rows=NUM_USERS)

    if df is None:
        print("  Using synthetic Melbourne CBD users ")
        coords = _sample_points_in_polygon(MELB_CBD_POLYGON, NUM_USERS, seed=99)
        df = pd.DataFrame({"longitude": coords[:, 0], "latitude": coords[:, 1]})

    lon_col = next((c for c in df.columns if "lon" in c.lower()), df.columns[0])
    lat_col = next((c for c in df.columns if "lat" in c.lower()), df.columns[1])
    df = df.rename(columns={lon_col: "longitude", lat_col: "latitude"})
    df = df[["longitude", "latitude"]].head(NUM_USERS).reset_index(drop=True)
    df.insert(0, "user_id", range(NUM_USERS))
    return df


def build_service_types(num_types: int = 50, seed: int = 42) -> pd.DataFrame:
    """
    Generate K=50 service types with random container sizes [20,250] MB.
    Paper Section V-A.
    """
    rng = np.random.default_rng(seed)
    sizes = rng.integers(20, 251, size=num_types)
    return pd.DataFrame({
        "service_type": range(num_types),
        "size_mb":      sizes,
    })


def build_network_latency(nodes_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build inter-zone latency matrix.
    Paper: l(n1,n2)=0 if same zone, proportional to geographic distance otherwise.
    We use haversine distance between zone centres as the latency proxy.
    """
    zones = nodes_df.drop_duplicates("zone_id")[
        ["zone_id", "zone_center_lon", "zone_center_lat"]
    ].reset_index(drop=True)

    rows = []
    for _, z1 in zones.iterrows():
        for _, z2 in zones.iterrows():
            if z1["zone_id"] == z2["zone_id"]:
                latency = 0.0
            else:
                latency = _haversine_km(
                    z1["zone_center_lon"], z1["zone_center_lat"],
                    z2["zone_center_lon"], z2["zone_center_lat"],
                )
            rows.append({
                "zone_from": int(z1["zone_id"]),
                "zone_to":   int(z2["zone_id"]),
                "latency_km": round(latency, 4),
            })
    return pd.DataFrame(rows)


# Save processed data 

def prepare_all(force_synthetic: bool = False) -> dict:

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    print("\nLoading edge nodes...")
    nodes = load_eua_nodes(force_synthetic)

    print("Loading users...")
    users = load_eua_users(force_synthetic)

    print("Building service types...")
    services = build_service_types()

    print("Computing cost parameters & network latency...")
    costs   = compute_cost_params(nodes, services)
    latency = build_network_latency(nodes)

    # Save
    nodes.to_csv(PROC_DIR / "nodes.csv",    index=False)
    users.to_csv(PROC_DIR / "users.csv",    index=False)
    services.to_csv(PROC_DIR / "services.csv", index=False)
    costs.to_csv(PROC_DIR / "costs.csv",    index=False)
    latency.to_csv(PROC_DIR / "latency.csv", index=False)

    # Summary JSON for quick inspection
    summary = {
        "num_nodes":    len(nodes),
        "num_zones":    int(nodes["zone_id"].nunique()),
        "num_users":    len(users),
        "num_services": len(services),
        "nodes_per_zone": nodes.groupby("zone_id").size().to_dict(),
        "cpu_tier_dist":  nodes["cpu_tier"].value_counts().sort_index().to_dict(),
        "memory_range_gb": [int(nodes["memory_gb"].min()), int(nodes["memory_gb"].max())],
    }
    with open(PROC_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nProcessed data saved to {PROC_DIR}/")
    return {"nodes": nodes, "users": users, "services": services,
            "costs": costs, "latency": latency, "summary": summary}


if __name__ == "__main__":
    result = prepare_all(force_synthetic=False)
    s = result["summary"]
    print(f"\n── Summary ──")
    print(f"  Nodes   : {s['num_nodes']} across {s['num_zones']} zones")
    print(f"  Users   : {s['num_users']}")
    print(f"  Services: {s['num_services']} types")
    print(f"  Memory  : {s['memory_range_gb'][0]}–{s['memory_range_gb'][1]} GB")
    print(f"  Nodes/zone: { {k: v for k, v in s['nodes_per_zone'].items()} }")