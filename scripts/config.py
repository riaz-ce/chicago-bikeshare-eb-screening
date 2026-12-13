"""Shared settings and helpers for the Chicago bicycle-safety data pipeline (Step 1).

Every script imports this module, so change study years, thresholds or paths here only.
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pandas as pd
import requests

# ----------------------------------------------------------------------------- paths
# Q1_WORK_ROOT redirects data and outputs to another folder (used by the dated-network rerun, script 23)
ROOT = Path(os.environ["Q1_WORK_ROOT"]) if os.environ.get("Q1_WORK_ROOT") else Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MAPS = OUTPUTS / "maps"
for _p in (RAW, INTERIM, PROCESSED, OUTPUTS, MAPS):
    _p.mkdir(parents=True, exist_ok=True)

GPKG = PROCESSED / "chicago_bike_safety.gpkg"  # the single GIS database for QGIS / ArcGIS Pro

# ----------------------------------------------------------------------------- study design
CRS_WGS84 = "EPSG:4326"
CRS = "EPSG:3435"  # NAD83 / Illinois East (ftUS): distances below are in feet
CRASH_START = "2018-01-01"  # citywide CPD electronic reporting is complete from late 2017
CRASH_END = "2025-12-31"  # last complete calendar year
DIVVY_YEARS = [2024, 2025]  # exposure years; add 2021-2023 for a longer panel
AADT_YEAR = 2023  # IDOT AADT layer used for motor-vehicle volume

# Crash-to-network snapping (feet)
INTERSECTION_RADIUS_FT = 75  # crash within this distance of a junction node -> intersection crash
SEGMENT_MAX_SNAP_FT = 200  # otherwise nearest segment, if within this distance
# Context buffers (feet)
TRANSIT_BUFFER_FT = 250
POI_BUFFER_FT = 500
AADT_MATCH_FT = 60
BIKEROUTE_MATCH_FT = 40

# Areal units for MAUP / scale-sensitivity analysis
GRID_SIZES_FT = [500, 1000, 2000, 4000]  # 4000 ft reproduces the term-paper grid
H3_RESOLUTIONS = [8, 9]  # ~0.74 km2 and ~0.11 km2 hexagons

# Routing cost multipliers for Divvy exposure assignment (lower = preferred by cyclists)
FACILITY_COST = {
    "off_street": 0.6,
    "protected": 0.65,
    "buffered": 0.8,
    "painted": 0.85,
    "greenway": 0.85,
    "shared": 0.95,
    "none": 1.0,
}
ARTERIAL_PENALTY = 1.3  # primary/secondary/trunk without a bike facility
HIGHWAY_COST = {"service": 1.6, "footway": 2.0, "pedestrian": 1.5, "track": 1.5,
                "steps": 5.0, "corridor": 2.0}  # alleys and sidewalks are rarely ridden

LOOP_CENTER = (-87.6278, 41.8819)  # State & Madison, origin of Chicago's address grid

# ----------------------------------------------------------------------------- Chicago Data Portal
SOCRATA = "https://data.cityofchicago.org/resource"
DATASETS = {
    "crashes": "85ca-t3if",
    "people": "u6pd-qa9d",
    "vehicles": "68nd-jvt3",
    "boundary": "qqq8-j68g",
    "divvy_stations": "bbyy-e7gq",
    "cta_l_stops": "8pix-ypme",  # not used: rail stops come from the CTA GTFS feed (script 02)
}
# Bike-route snapshots: (dataset id, first date the snapshot applies, label field)
BIKE_ROUTE_SNAPSHOTS = [
    ("auur-f9g5", "2000-01-01", "bikeroute"),  # deprecated Feb 2020
    ("ard8-rcb7", "2020-02-11", "displayrou"),  # deprecated Jan 2021
    ("8ec2-eaj2", "2021-01-15", "displayrou"),  # deprecated Nov 2021
    ("9saw-v2cz", "2021-11-15", "displayrou"),  # deprecated Dec 2022
    ("hvv9-38ut", "2022-12-15", "displayrou"),  # current
]
FACILITY_MAP = {
    "OFF-STREET TRAIL": "off_street",
    "ACCESS PATH": "off_street",
    "PROTECTED BIKE LANE": "protected",
    "BUFFERED BIKE LANE": "buffered",
    "BIKE LANE": "painted",
    "NEIGHBORHOOD GREENWAY": "greenway",
    "SHARED-LANE": "shared",
    "MARKED SHARED LANE": "shared",
}
FACILITY_RANK = {k: i for i, k in enumerate(
    ["none", "shared", "greenway", "painted", "buffered", "protected", "off_street"])}

AADT_URL = ("https://gis1.dot.illinois.gov/arcgis/rest/services/AdministrativeData/"
            "AADT_Historical/FeatureServer/{year}/query")
CTA_GTFS_URL = "https://www.transitchicago.com/downloads/sch_data/google_transit.zip"
DIVVY_URL = "https://divvy-tripdata.s3.amazonaws.com/{ym}-divvy-tripdata.zip"

APP_TOKEN = os.environ.get("SOCRATA_APP_TOKEN")  # optional; raises the portal's rate limit
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "academic-bike-safety-research/1.0"
if APP_TOKEN:
    SESSION.headers["X-App-Token"] = APP_TOKEN


def get(url: str, params: dict | None = None, retries: int = 5, timeout: int = 180) -> requests.Response:
    """GET with retries and exponential back-off."""
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code}")
            r.raise_for_status()
        except (requests.RequestException,) as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt * 3
            print(f"   retry {attempt + 1} after {e} (sleep {wait}s)")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def socrata_csv(dataset: str, where: str | None = None, select: str | None = None,
                page: int = 50000) -> pd.DataFrame:
    """Page through a Socrata dataset as CSV (keeps every column, including nulls)."""
    frames, offset = [], 0
    while True:
        params = {"$limit": page, "$offset": offset, "$order": ":id"}
        if where:
            params["$where"] = where
        if select:
            params["$select"] = select
        r = get(f"{SOCRATA}/{dataset}.csv", params)
        df = pd.read_csv(io.StringIO(r.text), dtype=str)
        frames.append(df)
        if len(df) < page:
            break
        offset += page
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def socrata_geojson(dataset: str, page: int = 50000):
    import geopandas as gpd

    frames, offset = [], 0
    while True:
        r = get(f"{SOCRATA}/{dataset}.geojson", {"$limit": page, "$offset": offset, "$order": ":id"})
        gdf = gpd.read_file(io.BytesIO(r.content))
        frames.append(gdf)
        if len(gdf) < page:
            break
        offset += page
    out = pd.concat(frames, ignore_index=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=CRS_WGS84)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
