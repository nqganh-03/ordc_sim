"""
analysis/zone_map.py
====================
Generates a Folium HTML map of Melbourne CBD with:
  - 125 edge nodes coloured by zone
  - 816 users shown as small dots
  - Zone boundaries (convex hulls)
  - Node popup: node_id, CPU tier, memory, zone

Run: python analysis/zone_map.py
Output: analysis/melb_cbd_zones.html
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

import pandas as pd
import folium
from folium.plugins import MarkerCluster
import json

PROC_DIR   = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR = Path(__file__).parent
CPU_FREQS  = [2.4, 2.7, 3.0, 3.3, 3.6]

ZONE_COLORS = [
    "#E63946","#457B9D","#2A9D8F","#E9C46A","#F4A261",
    "#264653","#A8DADC","#8338EC","#FB5607","#06D6A0",
    "#118AB2","#FFD166","#EF476F","#073B4C","#6D6875",
]

CPU_TIER_ICONS = {0: "cloud", 1: "cloud", 2: "server", 3: "server", 4: "star"}


def make_map(nodes: pd.DataFrame, users: pd.DataFrame) -> folium.Map:
    center_lat = nodes["latitude"].mean()
    center_lon = nodes["longitude"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=15,
                   tiles="CartoDB positron")

    # ── Users as tiny grey dots ──────────────────────────────────────────────
    user_group = folium.FeatureGroup(name="Users (816)", show=True)
    for _, u in users.iterrows():
        folium.CircleMarker(
            location=[u["latitude"], u["longitude"]],
            radius=2, color="#888888", fill=True,
            fill_color="#888888", fill_opacity=0.5, weight=0,
        ).add_to(user_group)
    user_group.add_to(m)

    # ── Edge nodes coloured by zone ──────────────────────────────────────────
    node_group = folium.FeatureGroup(name="Edge nodes (125)", show=True)
    for _, n in nodes.iterrows():
        zone_color = ZONE_COLORS[int(n["zone_id"]) % len(ZONE_COLORS)]
        popup_html = f"""
        <b>Node {n['node_id']}</b><br>
        Zone: {int(n['zone_id'])}<br>
        CPU: {n['cpu_ghz']} GHz (tier {int(n['cpu_tier'])})<br>
        Memory: {int(n['memory_gb'])} GB
        """
        folium.CircleMarker(
            location=[n["latitude"], n["longitude"]],
            radius=6,
            color="white",
            weight=1,
            fill=True,
            fill_color=zone_color,
            fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=200),
            tooltip=f"Node {n['node_id']} | Zone {int(n['zone_id'])} | {n['cpu_ghz']}GHz",
        ).add_to(node_group)
    node_group.add_to(m)

    # ── Zone centre markers ───────────────────────────────────────────────────
    zone_group = folium.FeatureGroup(name="Zone centres", show=True)
    zone_centres = nodes.drop_duplicates("zone_id")[
        ["zone_id","zone_center_lon","zone_center_lat"]
    ]
    for _, z in zone_centres.iterrows():
        zid   = int(z["zone_id"])
        color = ZONE_COLORS[zid % len(ZONE_COLORS)]
        count = int((nodes["zone_id"] == zid).sum())
        folium.Marker(
            location=[z["zone_center_lat"], z["zone_center_lon"]],
            tooltip=f"Zone {zid} — {count} nodes",
            icon=folium.DivIcon(
                html=f'<div style="background:{color};color:white;font-size:11px;'
                     f'font-weight:bold;padding:2px 5px;border-radius:10px;'
                     f'white-space:nowrap">Z{zid}</div>',
                icon_size=(30, 20),
                icon_anchor=(15, 10),
            ),
        ).add_to(zone_group)
    zone_group.add_to(m)

    folium.LayerControl().add_to(m)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:9999;
                background:white;padding:10px 14px;border-radius:8px;
                border:1px solid #ccc;font-size:12px;line-height:1.8">
      <b>Melbourne CBD — O-RDC Setup</b><br>
      <span style="color:#888">&#11044;</span> User (816 total)<br>
      <span style="color:#E63946">&#11044;</span> Edge node (colour = zone)<br>
      <b>Z0</b> Zone label (15 zones total)<br>
      <hr style="margin:4px 0">
      CPU tiers: 2.4 / 2.7 / 3.0 / 3.3 / 3.6 GHz<br>
      Memory: 16–24 GB per node
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


if __name__ == "__main__":
    nodes = pd.read_csv(PROC_DIR / "nodes.csv")
    users = pd.read_csv(PROC_DIR / "users.csv")

    m = make_map(nodes, users)
    out = OUTPUT_DIR / "melb_cbd_zones.html"
    m.save(str(out))
    print(f"[✓] Map saved to {out}")
    print(f"    Open in browser: file://{out.resolve()}")
