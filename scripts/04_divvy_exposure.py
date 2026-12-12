"""Step 1d - Cyclist exposure: route Divvy bike-share trips onto the street network.

Method
  1. Station-based Divvy trips (both ends docked) for DIVVY_YEARS; 1-180 min; round trips
     (same start and end station) are counted as station activity but not routed.
  2. Station locations = median GPS position of trips at that station, snapped to the
     nearest network node (<= 500 ft).
  3. Trips aggregated to origin-destination node pairs by time period, then routed once per
     pair on a cyclist-preference cost (length x facility multiplier, arterial penalty; see config).
  4. Trips per segment are summed and annualised -> exposure in trips/year and bike-ft/year.

Divvy users are not all cyclists (they over-represent the Loop and North Side). Treat this as a
proxy and combine it with Strava Metro / count-station data when available.

Outputs: data/interim/divvy_edge_exposure.parquet, layer divvy_station_activity in base_layers.gpkg
"""
from __future__ import annotations

import os
import zipfile

import geopandas as gpd
import igraph as ig
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (ARTERIAL_PENALTY, HIGHWAY_COST, CRS, CRS_WGS84, DIVVY_URL, DIVVY_YEARS, FACILITY_COST,
                    INTERIM, RAW, get, log)

VARIANT = os.environ.get("EXPOSURE_VARIANT", "preferred")  # "preferred" (default) or "shortest"
PERIODS = ["am_peak", "midday", "pm_peak", "night"]  # 06-10, 10-15, 15-19, 19-06 local time
USECOLS = ["started_at", "ended_at", "start_station_id", "end_station_id",
           "start_lat", "start_lng", "end_lat", "end_lng", "rideable_type", "member_casual"]


def download(year: int) -> list:
    folder = RAW / "divvy"
    folder.mkdir(exist_ok=True)
    paths = []
    for m in range(1, 13):
        ym = f"{year}{m:02d}"
        p = folder / f"{ym}-divvy-tripdata.zip"
        if not p.exists():
            log(f"   downloading {p.name}")
            p.write_bytes(get(DIVVY_URL.format(ym=ym), timeout=600).content)
        paths.append(p)
    return paths


def read_trips(paths: list) -> pd.DataFrame:
    frames = []
    for p in tqdm(paths, desc="reading Divvy"):
        with zipfile.ZipFile(p) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
            frames.append(pd.read_csv(z.open(name), usecols=USECOLS,
                                      dtype={"start_station_id": str, "end_station_id": str}))
    return pd.concat(frames, ignore_index=True)


def period(hour: pd.Series) -> pd.Series:
    return pd.cut(hour, [-1, 5, 9, 14, 18, 23], labels=["night", "am_peak", "midday", "pm_peak", "night2"]
                  ).astype(str).replace("night2", "night")


def main() -> None:
    log(f"Divvy years {DIVVY_YEARS}")
    trips = read_trips([p for y in DIVVY_YEARS for p in download(y)])
    n_all = len(trips)
    trips["started_at"] = pd.to_datetime(trips.started_at, format="mixed")
    trips["ended_at"] = pd.to_datetime(trips.ended_at, format="mixed")
    dur = (trips.ended_at - trips.started_at).dt.total_seconds() / 60
    docked = trips.start_station_id.notna() & trips.end_station_id.notna()
    trips = trips[docked & dur.between(1, 180)].copy()
    log(f"   {n_all:,} trips; {len(trips):,} ({len(trips) / n_all:.0%}) station-based, 1-180 min")

    # Station coordinates from the trips themselves
    s = pd.concat([trips[["start_station_id", "start_lat", "start_lng"]].set_axis(["sid", "lat", "lng"], axis=1),
                   trips[["end_station_id", "end_lat", "end_lng"]].set_axis(["sid", "lat", "lng"], axis=1)])
    st = s.dropna().groupby("sid").median()
    st = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.lng, st.lat), crs=CRS_WGS84).to_crs(CRS)

    nodes = gpd.read_file(INTERIM / "network.gpkg", layer="nodes")
    edges = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)
    st = gpd.sjoin_nearest(st, nodes[["node_id", "geometry"]], max_distance=500, how="inner")
    st = st[~st.index.duplicated()]
    log(f"   {len(st):,} stations snapped to the network")

    trips["o"] = trips.start_station_id.map(st.node_id)
    trips["d"] = trips.end_station_id.map(st.node_id)
    trips = trips.dropna(subset=["o", "d"])
    trips["period"] = period(trips.started_at.dt.hour)
    n_years = len(DIVVY_YEARS)

    # Station activity layer (starts / ends / round trips per year)
    act = pd.DataFrame({
        "starts": trips.groupby("start_station_id").size(),
        "ends": trips.groupby("end_station_id").size(),
        "round_trips": trips[trips.o == trips.d].groupby("start_station_id").size(),
    }).fillna(0).div(n_years)
    act = st[["node_id", "geometry"]].join(act, how="inner").reset_index(names="station_id")
    act.to_file(INTERIM / "base_layers.gpkg", layer="divvy_station_activity", driver="GPKG")

    od = (trips[trips.o != trips.d].groupby(["o", "d", "period"]).size().unstack(fill_value=0)
          .reindex(columns=PERIODS, fill_value=0))
    log(f"   {od.values.sum():,} trips on {len(od):,} OD node pairs to route")

    # igraph network with cyclist-preference cost
    cost = edges.length_ft * edges.fac_current.map(FACILITY_COST).fillna(1.0)
    cost = cost * np.where((edges.arterial == 1) & (edges.fac_current == "none"), ARTERIAL_PENALTY, 1.0)
    cost = cost * edges.highway.map(HIGHWAY_COST).fillna(1.0)  # alleys, sidewalks, parking aisles
    if VARIANT == "shortest":  # sensitivity analysis: plain shortest paths, no cyclist preferences
        cost = edges.length_ft.copy()
    vid = {nid: i for i, nid in enumerate(nodes.node_id)}
    g = ig.Graph(n=len(vid), edges=list(zip(edges.u.map(vid), edges.v.map(vid))), directed=False)
    g.es["w"] = cost.clip(lower=1).values

    load = np.zeros((len(edges), len(PERIODS)))
    od = od.reset_index()
    od["ov"], od["dv"] = od.o.map(vid), od.d.map(vid)
    unrouted = 0
    for ov, grp in tqdm(od.groupby("ov"), desc="routing origins"):
        paths = g.get_shortest_paths(int(ov), to=grp.dv.astype(int).tolist(), weights="w", output="epath")
        counts = grp[PERIODS].values
        for path, c in zip(paths, counts):
            if path:
                load[path] += c
            else:
                unrouted += c.sum()
    if unrouted:
        log(f"   {unrouted:,} trips had no path (disconnected stations)")

    out = pd.DataFrame(load / n_years, columns=[f"divvy_{p}" for p in PERIODS])
    out.insert(0, "edge_id", edges.edge_id.values)
    out["divvy_trips_yr"] = out[[f"divvy_{p}" for p in PERIODS]].sum(axis=1)
    out["divvy_bikeft_yr"] = out.divvy_trips_yr * edges.length_ft.values
    out.to_parquet(INTERIM / f"divvy_edge_exposure{'' if VARIANT == 'preferred' else '_' + VARIANT}.parquet", index=False)
    log(f"saved exposure: {(out.divvy_trips_yr > 0).mean():.0%} of segments carry routed trips; "
        f"{out.divvy_bikeft_yr.sum() / 5280:,.0f} bike-miles/yr")


if __name__ == "__main__":
    main()
