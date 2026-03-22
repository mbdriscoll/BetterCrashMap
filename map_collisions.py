#!/usr/bin/env python3
"""
Map and table of all road collisions with casualties within region.geojson.
Data: UK Dept for Transport road casualty statistics.
"""

import base64
import io
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import folium
from shapely.geometry import shape, Point

DATA_DIR = "data"
COLLISION_CSV = f"{DATA_DIR}/dft-road-casualty-statistics-collision-1979-latest-published-year.csv"
CASUALTY_CSV  = f"{DATA_DIR}/dft-road-casualty-statistics-casualty-1979-latest-published-year.csv"
VEHICLE_CSV   = f"{DATA_DIR}/dft-road-casualty-statistics-vehicle-1979-latest-published-year.csv"
REGION_GEOJSON = "region.geojson"
OUTPUT_HTML = "index.html"

SEVERITY_LABEL = {1: "Fatal", 2: "Serious", 3: "Slight"}
SEVERITY_COLOR = {1: "#d62728", 2: "#ff7f0e", 3: "#1f77b4"}

# Casualty type → concise group label
CASUALTY_TYPE_MAP = {
    0: "Pedestrian",
    1: "Cyclist",
    2: "Motorcyclist", 3: "Motorcyclist", 4: "Motorcyclist",
    5: "Motorcyclist", 23: "Motorcyclist",
    97: "Motorcyclist", 102: "Motorcyclist", 103: "Motorcyclist",
    104: "Motorcyclist", 105: "Motorcyclist", 106: "Motorcyclist",
    8: "Car occupant", 9: "Car occupant",
    108: "Car occupant", 109: "Car occupant",
    10: "Bus/minibus occupant", 11: "Bus/minibus occupant",
    19: "Van/goods occupant", 20: "Van/goods occupant",
    21: "Van/goods occupant", 98: "Van/goods occupant", 113: "Van/goods occupant",
    16: "Horse rider", 17: "Agricultural vehicle occupant",
    18: "Tram occupant", 22: "Mobility scooter rider",
    90: "Other vehicle occupant", 99: "Other/unknown",
}

# Vehicle type → concise group label
VEHICLE_TYPE_MAP = {
    1: "Pedal cycle",
    2: "Motorcycle", 3: "Motorcycle", 4: "Motorcycle",
    5: "Motorcycle", 23: "Motorcycle",
    97: "Motorcycle", 103: "Motorcycle", 104: "Motorcycle",
    105: "Motorcycle", 106: "Motorcycle",
    8: "Car/taxi", 9: "Car/taxi", 108: "Car/taxi", 109: "Car/taxi",
    10: "Bus/minibus", 11: "Bus/minibus", 110: "Bus/minibus",
    19: "Van/goods", 20: "Van/goods", 21: "Van/goods",
    98: "Van/goods", 113: "Van/goods",
    16: "Horse", 17: "Agricultural vehicle",
    18: "Tram", 22: "Mobility scooter",
    90: "Other", 99: "Unknown", -1: "Unknown",
}

# ── Code → label lookups ──────────────────────────────────────────────────────
LIGHT_CONDITIONS = {
    1: "Daylight", 4: "Darkness – lights lit", 5: "Darkness – lights unlit",
    6: "Darkness – no lighting", 7: "Darkness – lighting unknown", -1: "Unknown",
}
WEATHER_CONDITIONS = {
    1: "Fine", 2: "Raining", 3: "Snowing", 4: "Fine + high winds",
    5: "Raining + high winds", 6: "Snowing + high winds",
    7: "Fog or mist", 8: "Other", 9: "Unknown", -1: "Unknown",
}
ROAD_SURFACE = {
    1: "Dry", 2: "Wet/damp", 3: "Snow", 4: "Frost/ice",
    5: "Flood", 6: "Oil/diesel", 7: "Mud", 9: "Unknown", -1: "Unknown",
}
SEX = {1: "Male", 2: "Female", 9: "Unknown", -1: "Unknown"}

# ── Load region polygon ────────────────────────────────────────────────────────
print("Loading region…")
with open(REGION_GEOJSON) as f:
    gj = json.load(f)
region = shape(gj["features"][0]["geometry"])

# ── Load and filter collisions ─────────────────────────────────────────────────
print("Loading collisions…")
collision_cols = [
    "collision_index", "collision_ref_no", "collision_year",
    "longitude", "latitude",
    "collision_severity", "number_of_casualties",
    "date", "time", "speed_limit",
    "light_conditions", "weather_conditions", "road_surface_conditions",
]
collisions = pd.read_csv(COLLISION_CSV, usecols=collision_cols, low_memory=False)
collisions = collisions.dropna(subset=["longitude", "latitude"])

print(f"Filtering {len(collisions):,} collisions to region…")
mask = collisions.apply(
    lambda r: region.contains(Point(r["longitude"], r["latitude"])), axis=1
)
collisions = collisions[mask].copy()
print(f"  → {len(collisions):,} collisions in region")

region_ids = set(collisions["collision_index"])

# ── Load casualties for region collisions ─────────────────────────────────────
print("Loading casualties…")
cas_cols = [
    "collision_index", "vehicle_reference", "casualty_reference",
    "casualty_severity", "casualty_type", "casualty_class",
    "sex_of_casualty", "age_of_casualty",
]
casualties = pd.read_csv(CASUALTY_CSV, usecols=cas_cols, low_memory=False)
casualties = casualties[casualties["collision_index"].isin(region_ids)].copy()
casualties["casualty_group"] = casualties["casualty_type"].map(CASUALTY_TYPE_MAP).fillna("Other")
casualties["severity_label"] = casualties["casualty_severity"].map(SEVERITY_LABEL)
casualties["sex_of_casualty"] = casualties["sex_of_casualty"].map(SEX)

# ── Load vehicles for region collisions ───────────────────────────────────────
print("Loading vehicles…")
veh_cols = ["collision_index", "vehicle_reference", "vehicle_type"]
vehicles = pd.read_csv(VEHICLE_CSV, usecols=veh_cols, low_memory=False)
vehicles = vehicles[vehicles["collision_index"].isin(region_ids)].copy()
vehicles["vehicle_group"] = vehicles["vehicle_type"].map(VEHICLE_TYPE_MAP).fillna("Other")

# ── Per-collision casualty summary ────────────────────────────────────────────
# Severity counts
sev_pivot = (
    casualties.groupby(["collision_index", "severity_label"])
    .size().unstack(fill_value=0)
)
for col in ["Fatal", "Serious", "Slight"]:
    if col not in sev_pivot.columns:
        sev_pivot[col] = 0

# Casualty type list per collision (for popup/table)
cas_list = (
    casualties.groupby("collision_index")["casualty_group"]
    .apply(lambda s: ", ".join(sorted(s)))
    .rename("casualty_types")
)

collisions = (
    collisions
    .merge(sev_pivot.reset_index(), on="collision_index", how="left")
    .merge(cas_list.reset_index(), on="collision_index", how="left")
)
for col in ["Fatal", "Serious", "Slight"]:
    collisions[col] = collisions[col].fillna(0).astype(int)
collisions["casualty_types"] = collisions["casualty_types"].fillna("")
collisions["Severity"] = collisions["collision_severity"].map(SEVERITY_LABEL)
collisions["light_conditions"]       = collisions["light_conditions"].map(LIGHT_CONDITIONS)
collisions["weather_conditions"]     = collisions["weather_conditions"].map(WEATHER_CONDITIONS)
collisions["road_surface_conditions"] = collisions["road_surface_conditions"].map(ROAD_SURFACE)
collisions = collisions.sort_values(["collision_severity", "date"])

# ── Vehicle × Casualty interactions ("X on Y") ────────────────────────────────
# Join: for each casualty, find the vehicle that caused it.
# For pedestrians (casualty_class=3) the vehicle_reference is the striking vehicle.
# For occupants (class 1/2) the vehicle_reference is their own vehicle.
# Either way, vehicle_reference links casualty to a vehicle in the same collision.
# Pedestrians (class 3): vehicle_reference IS the striking vehicle → join directly.
# Drivers/riders/passengers (class 1/2): vehicle_reference is their OWN vehicle;
# the striking vehicle is the OTHER vehicle(s) in the collision.
# For the latter, find other vehicles in the same collision excluding their own ref.

# Pedestrians (class 3): vehicle_reference IS the striking vehicle → join directly.
peds = casualties[casualties["casualty_class"] == 3].copy()
peds = peds.merge(
    vehicles[["collision_index", "vehicle_reference", "vehicle_group"]],
    on=["collision_index", "vehicle_reference"],
    how="left",
)
peds["striking_veh_ref"] = peds["vehicle_reference"]

# Drivers/riders/passengers (class 1/2): vehicle_reference is their OWN vehicle.
# Expand to one row per (casualty, other-vehicle) pair; each row names the striking vehicle.
occupants = casualties[casualties["casualty_class"] != 3].copy()
occ_x_veh = occupants.merge(
    vehicles[["collision_index", "vehicle_reference", "vehicle_group"]].rename(
        columns={"vehicle_reference": "striking_veh_ref", "vehicle_group": "vehicle_group"}
    ),
    on="collision_index",
    how="left",
)
occ_x_veh = occ_x_veh[occ_x_veh["striking_veh_ref"] != occ_x_veh["vehicle_reference"]]
# For solo crashes (no other vehicle) keep one unmatched row
solo = occupants[~occupants["collision_index"].isin(occ_x_veh["collision_index"])].copy()
solo["vehicle_group"] = "Solo/unknown"
solo["striking_veh_ref"] = None

cas_with_veh = pd.concat([peds, occ_x_veh, solo], ignore_index=True)
cas_with_veh["vehicle_group"] = cas_with_veh["vehicle_group"].fillna("Unknown")

interactions = (
    cas_with_veh
    .groupby(["vehicle_group", "casualty_group"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

# Collision table columns used in sub-tables
COLLISION_TABLE_COLS = [
    "collision_index", "date", "time", "Severity",
    "number_of_casualties", "Fatal", "Serious", "Slight",
    "casualty_types", "speed_limit",
    "light_conditions", "weather_conditions", "road_surface_conditions",
]
COLLISION_TABLE_RENAME = {
    "collision_index": "Collision ID", "date": "Date", "time": "Time",
    "number_of_casualties": "Total", "casualty_types": "Casualty types",
    "speed_limit": "Speed limit", "light_conditions": "Light",
    "weather_conditions": "Weather", "road_surface_conditions": "Road surface",
}

interaction_sections = []
for _, irow in interactions.iterrows():
    vg, cg, count = irow["vehicle_group"], irow["casualty_group"], irow["count"]
    noun = "casualty" if count == 1 else "casualties"
    mask = (cas_with_veh["vehicle_group"] == vg) & (cas_with_veh["casualty_group"] == cg)
    pairs = cas_with_veh.loc[mask, [
        "collision_index", "striking_veh_ref", "vehicle_group",
        "casualty_reference", "casualty_group", "severity_label",
        "sex_of_casualty", "age_of_casualty",
    ]].copy()

    # Join collision-level fields
    sub = (
        collisions[COLLISION_TABLE_COLS]
        .merge(pairs, on="collision_index", how="inner")
        .rename(columns={
            **COLLISION_TABLE_RENAME,
            "striking_veh_ref": "Vehicle ref",
            "vehicle_group":    "Vehicle type",
            "casualty_reference": "Casualty ref",
            "casualty_group":   "Casualty type",
            "severity_label":   "Casualty severity",
            "sex_of_casualty":  "Sex",
            "age_of_casualty":  "Age",
        })
    )
    sub_html = sub.to_html(index=False, classes="crash-table", border=0, na_rep="")
    interaction_sections.append(
        f'<details><summary><b>{count}</b> {vg} → <b>{cg}</b> {noun}</summary>'
        f'<div class="sub-table">{sub_html}</div></details>'
    )

interactions_html = "\n".join(interaction_sections)

# ── Frequency chart: Car→Pedestrian and Car→Cyclist per year and decade ───────
CHART_INTERACTIONS = {
    "Car → Pedestrian": ("Car/taxi", "Pedestrian"),
    "Car → Cyclist":    ("Car/taxi", "Cyclist"),
}

# Add year to cas_with_veh via collisions
year_map = collisions.set_index("collision_index")["collision_year"]
cwv_yr = cas_with_veh.copy()
cwv_yr["year"] = cwv_yr["collision_index"].map(year_map)

all_years = sorted(cwv_yr["year"].dropna().unique().astype(int))

def make_chart():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Car collisions with casualties in region", fontsize=13, fontweight="bold")

    colors = {"Car → Pedestrian": "#d62728", "Car → Cyclist": "#1f77b4"}

    # Per-year counts
    for label, (vg, cg) in CHART_INTERACTIONS.items():
        mask = (cwv_yr["vehicle_group"] == vg) & (cwv_yr["casualty_group"] == cg)
        yearly = cwv_yr[mask].groupby("year").size().reindex(all_years, fill_value=0)
        ax1.plot(yearly.index, yearly.values, marker="o", markersize=4,
                 label=label, color=colors[label])
    ax1.set_title("Per year")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Casualties")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_xticks([y for y in all_years if y % 5 == 0])

    # Per-decade counts
    cwv_yr["decade"] = (cwv_yr["year"] // 10 * 10).astype("Int64")
    decades = sorted(cwv_yr["decade"].dropna().unique())
    x = range(len(decades))
    width = 0.35
    for i, (label, (vg, cg)) in enumerate(CHART_INTERACTIONS.items()):
        mask = (cwv_yr["vehicle_group"] == vg) & (cwv_yr["casualty_group"] == cg)
        dec_counts = cwv_yr[mask].groupby("decade").size().reindex(decades, fill_value=0)
        ax2.bar([xi + i * width for xi in x], dec_counts.values,
                width=width, label=label, color=colors[label], alpha=0.85)
    ax2.set_title("Per decade")
    ax2.set_xlabel("Decade")
    ax2.set_ylabel("Casualties")
    ax2.set_xticks([xi + width / 2 for xi in x])
    ax2.set_xticklabels([f"{d}s" for d in decades])
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

chart_b64 = make_chart()

# ── Build map ──────────────────────────────────────────────────────────────────
print("Building map…")
centre = [region.centroid.y, region.centroid.x]
m = folium.Map(location=centre, zoom_start=15, tiles="CartoDB positron")

folium.GeoJson(
    gj,
    style_function=lambda _: {"color": "#333", "weight": 2, "fillOpacity": 0.05},
    name="Region",
).add_to(m)

for _, row in collisions.iterrows():
    color = SEVERITY_COLOR.get(row["collision_severity"], "#999")
    popup_html = (
        f"<b>{row['Severity']} collision</b><br>"
        f"<small>ID: {row['collision_index']}</small><br>"
        f"Date: {row['date']}  Time: {row['time']}<br>"
        f"Casualties: {row['number_of_casualties']} "
        f"(Fatal {row['Fatal']}, Serious {row['Serious']}, Slight {row['Slight']})<br>"
        f"Types: {row['casualty_types']}<br>"
        f"Speed limit: {row['speed_limit']} mph<br>"
        f"Light: {row['light_conditions']}  |  Weather: {row['weather_conditions']}<br>"
        f"Road surface: {row['road_surface_conditions']}"
    )
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=6 if row["collision_severity"] == 1 else 5,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.8,
        popup=folium.Popup(popup_html, max_width=320),
        tooltip=f"{row['Severity']} – {row['date']} – {row['casualty_types']}",
    ).add_to(m)

legend_html = """
<div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:white;
            padding:10px 14px;border-radius:6px;box-shadow:2px 2px 6px rgba(0,0,0,.3);
            font-family:sans-serif;font-size:13px">
  <b>Collision severity</b><br>
  <span style="color:#d62728">&#9679;</span> Fatal<br>
  <span style="color:#ff7f0e">&#9679;</span> Serious<br>
  <span style="color:#1f77b4">&#9679;</span> Slight
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))
map_html = m._repr_html_()

# ── Build collision table ──────────────────────────────────────────────────────
table_df = collisions[COLLISION_TABLE_COLS].rename(columns={
    "collision_index": "Collision ID",
    "date": "Date", "time": "Time",
    "number_of_casualties": "Total",
    "casualty_types": "Casualty types",
    "speed_limit": "Speed limit",
    "light_conditions": "Light",
    "weather_conditions": "Weather",
    "road_surface_conditions": "Road surface",
})
table_html = table_df.to_html(index=False, classes="crash-table", border=0, na_rep="")

# ── Casualty detail table ──────────────────────────────────────────────────────
cas_detail_cols = [
    "collision_index", "casualty_reference", "severity_label",
    "casualty_group", "sex_of_casualty", "age_of_casualty",
]
cas_detail = casualties[cas_detail_cols].rename(columns={
    "collision_index": "Collision ID",
    "casualty_reference": "Casualty ref",
    "severity_label": "Severity",
    "casualty_group": "Casualty type",
    "sex_of_casualty": "Sex",
    "age_of_casualty": "Age",
})
cas_detail_html = cas_detail.to_html(index=False, classes="crash-table", border=0, na_rep="")

# ── Write combined HTML ────────────────────────────────────────────────────────
year_min = int(collisions["collision_year"].min())
year_max = int(collisions["collision_year"].max())

summary = (
    f"{len(collisions)} collisions  |  "
    f"{int(collisions['Fatal'].sum())} fatal  |  "
    f"{int(collisions['Serious'].sum())} serious  |  "
    f"{int(collisions['Slight'].sum())} slight casualties"
)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Collisions with Casualties</title>
<style>
  body {{ font-family: sans-serif; margin: 0; padding: 0; background: #f5f5f5; }}
  h1   {{ margin: 16px 20px 4px; font-size: 1.4em; }}
  h2   {{ margin: 24px 20px 8px; font-size: 1.1em; }}
  p.summary {{ margin: 0 20px 4px; color: #555; }}
  p.citation {{ margin: 0 20px 12px; font-size: 0.8em; color: #888; }}
  #map-wrap {{ margin: 0 20px 20px; border-radius: 8px; overflow: hidden;
               box-shadow: 0 2px 8px rgba(0,0,0,.2); }}
  .table-wrap {{ margin: 0 20px 32px; overflow-x: auto; }}
  table.crash-table {{ border-collapse: collapse; width: 100%; font-size: 0.82em;
                       background: white; border-radius: 6px; overflow: hidden;
                       box-shadow: 0 1px 4px rgba(0,0,0,.15); }}
  table.crash-table th {{ background: #333; color: white; padding: 7px 10px;
                          text-align: left; white-space: nowrap;
                          cursor: pointer; user-select: none; }}
  table.crash-table th:hover {{ background: #555; }}
  table.crash-table th.sort-asc::after  {{ content: " ▲"; font-size: 0.75em; }}
  table.crash-table th.sort-desc::after {{ content: " ▼"; font-size: 0.75em; }}
  table.crash-table td {{ padding: 5px 10px; border-bottom: 1px solid #eee; }}
  table.crash-table tr:last-child td {{ border-bottom: none; }}
  table.crash-table tr:nth-child(even) td {{ background: #fafafa; }}
  p.xtab-note {{ margin: -4px 20px 10px; font-size:0.85em; color:#666; }}
  .interactions {{ margin: 0 20px 32px; }}
  .interactions details {{ margin-bottom: 6px; background: white; border-radius: 6px;
                           box-shadow: 0 1px 4px rgba(0,0,0,.12); overflow: hidden; }}
  .interactions summary {{ padding: 10px 14px; cursor: pointer; font-size: 0.95em;
                           list-style: none; user-select: none; }}
  .interactions summary::-webkit-details-marker {{ display: none; }}
  .interactions summary::before {{ content: "▶ "; font-size: 0.75em; color: #888; }}
  .interactions details[open] summary::before {{ content: "▼ "; }}
  .interactions summary:hover {{ background: #f5f5f5; }}
  .sub-table {{ padding: 0 14px 14px; overflow-x: auto; }}
</style>
</head>
<body>
<h1>Road Collisions with Casualties in Region</h1>
<p class="summary">{summary}</p>
<p class="citation">Data: <a href="https://www.data.gov.uk/dataset/cb7ae6f0-4be6-4935-9277-47e5ce24a11f/road-safety-data" target="_blank">UK Dept for Transport Road Safety Data</a>, {year_min}–{year_max}. Open Government Licence v3.0.</p>
<div id="map-wrap">{map_html}</div>

<h2>Car Collisions Over Time</h2>
<div style="margin:0 20px 28px">
  <img src="data:image/png;base64,{chart_b64}" style="max-width:100%;border-radius:6px;box-shadow:0 1px 6px rgba(0,0,0,.15)">
</div>

<h2>Common Collision Interactions</h2>
<p class="xtab-note">Click a row to expand the collisions for that interaction. For pedestrians the vehicle is the striking vehicle; for occupants it is their own vehicle.</p>
<div class="interactions">{interactions_html}</div>

<h2>Collision Table</h2>
<div class="table-wrap">{table_html}</div>

<h2>Individual Casualties</h2>
<div class="table-wrap">{cas_detail_html}</div>
<script>
document.querySelectorAll("table.crash-table").forEach(function(table) {{
  table.querySelectorAll("th").forEach(function(th, colIdx) {{
    th.addEventListener("click", function() {{
      var asc = !th.classList.contains("sort-asc");
      table.querySelectorAll("th").forEach(function(h) {{
        h.classList.remove("sort-asc", "sort-desc");
      }});
      th.classList.add(asc ? "sort-asc" : "sort-desc");
      var tbody = table.querySelector("tbody");
      var rows = Array.from(tbody.querySelectorAll("tr"));
      rows.sort(function(a, b) {{
        var av = a.cells[colIdx] ? a.cells[colIdx].textContent.trim() : "";
        var bv = b.cells[colIdx] ? b.cells[colIdx].textContent.trim() : "";
        var an = parseFloat(av), bn = parseFloat(bv);
        if (!isNaN(an) && !isNaN(bn)) return asc ? an - bn : bn - an;
        return asc ? av.localeCompare(bv) : bv.localeCompare(av);
      }});
      rows.forEach(function(r) {{ tbody.appendChild(r); }});
    }});
  }});
}});
</script>
</body>
</html>
"""

with open(OUTPUT_HTML, "w") as f:
    f.write(html)

print(f"Written: {OUTPUT_HTML}")
print(summary)
print("\nTop interactions:")
for _, irow in interactions.head(10).iterrows():
    print(f"  {irow['count']:3d}  {irow['vehicle_group']} → {irow['casualty_group']}")
