"""Step 1c - Build an attributed street network (segments + intersections) in EPSG:3435.

Segment attributes
  road class, lanes, speed limit (OSM); bike facility per City snapshot (2019 ... current) and
  from OSM; motor-vehicle AADT and heavy-vehicle AADT (IDOT); transit stops within 250 ft;
  POIs within 500 ft; distance to the Loop.
Intersection attributes
  number of legs, traffic signal / stop sign / marked crossing within 100 ft (OSM).

Outputs: data/interim/network.gpkg (layers edges, nodes)
"""
from __future__ import annotations

import numpy as np
import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely.geometry import Point

from config import (AADT_MATCH_FT, BIKE_ROUTE_SNAPSHOTS, BIKEROUTE_MATCH_FT, CRS, CRS_WGS84,
                    FACILITY_RANK, INTERIM, LOOP_CENTER, POI_BUFFER_FT, TRANSIT_BUFFER_FT, log)

BASE = INTERIM / "base_layers.gpkg"
OUT = INTERIM / "network.gpkg"
NON_STREET = {"service", "footway", "pedestrian", "path", "track", "steps", "corridor",
              "bridleway", "busway", "cycleway"}  # cycleway/path re-admitted when off_street
SNAP_COLS = {"auur-f9g5": "fac_2019", "ard8-rcb7": "fac_2020", "8ec2-eaj2": "fac_2021",
             "9saw-v2cz": "fac_2022", "hvv9-38ut": "fac_2023plus"}


def first(v):
    if isinstance(v, list):
        return v[0]
    return v


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.map(first).astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def osm_facility(e: pd.DataFrame) -> pd.Series:
    def col(name):
        return e[name].map(first).astype(str).str.lower() if name in e else pd.Series("nan", index=e.index)

    hw = col("highway")
    bicycle = col("bicycle")
    cyc = col("cycleway") + "|" + col("cycleway:left") + "|" + col("cycleway:right") + "|" + col("cycleway:both")
    fac = pd.Series("none", index=e.index)
    fac[cyc.str.contains("shared_lane|share_busway")] = "shared"
    fac[cyc.str.contains(r"\blane\b")] = "painted"
    fac[cyc.str.contains("track|separate")] = "protected"
    fac[(hw == "cycleway") | ((hw == "path") & bicycle.isin(["designated", "yes"]))] = "off_street"
    return fac


def best_facility(a: pd.Series, b: pd.Series) -> pd.Series:
    ra, rb = a.map(FACILITY_RANK).fillna(0), b.map(FACILITY_RANK).fillna(0)
    return a.where(ra >= rb, b)


def match_bike_routes(edges: gpd.GeoDataFrame, routes: gpd.GeoDataFrame) -> pd.DataFrame:
    """Facility per edge and snapshot: the edge must run >= 50% of its length inside a 40-ft buffer."""
    out = pd.DataFrame(index=edges.index)
    for sid, col in SNAP_COLS.items():
        r = routes[routes.snapshot_id == sid][["facility", "geometry"]].copy()
        r["geometry"] = r.buffer(BIKEROUTE_MATCH_FT)
        cand = gpd.sjoin(edges[["geometry"]], r, predicate="intersects", how="inner")
        geom_r = r.geometry.loc[cand.index_right].values
        inter_len = cand.geometry.intersection(gpd.GeoSeries(geom_r, index=cand.index, crs=CRS)).length
        cand["share"] = inter_len / edges.geometry.loc[cand.index].length.replace(0, np.nan)
        cand = cand[cand.share >= 0.5]
        cand["rank"] = cand.facility.map(FACILITY_RANK).fillna(0)
        best = cand.sort_values("rank").groupby(level=0).facility.last()
        out[col] = best.reindex(edges.index).fillna("none")
    return out


def bearing(geom) -> float:
    x0, y0 = geom.coords[0][:2]
    x1, y1 = geom.coords[-1][:2]
    return np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 180


def match_aadt(edges: gpd.GeoDataFrame, aadt: gpd.GeoDataFrame) -> pd.DataFrame:
    """Nearest IDOT AADT line to the edge midpoint, within 60 ft and < 30 degrees apart."""
    aadt = aadt.explode(index_parts=False).reset_index(drop=True)
    aadt = aadt[aadt.AADT.fillna(0) > 0]
    mid = gpd.GeoDataFrame(geometry=edges.geometry.interpolate(0.5, normalized=True), crs=CRS)
    j = gpd.sjoin_nearest(mid, aadt[["AADT", "HCV_AADT", "geometry"]], max_distance=AADT_MATCH_FT,
                          how="inner", distance_col="d")
    eb = edges.geometry.loc[j.index].map(bearing).values
    ab = aadt.geometry.loc[j.index_right].map(bearing).values
    diff = np.abs(eb - ab)
    j = j[np.minimum(diff, 180 - diff) < 30]
    j = j.sort_values("d").groupby(level=0).first()
    return j[["AADT", "HCV_AADT"]].rename(columns={"AADT": "aadt", "HCV_AADT": "aadt_hcv"})


def count_within(target: gpd.GeoDataFrame, points: gpd.GeoDataFrame, dist: float, name: str) -> pd.Series:
    buf = gpd.GeoDataFrame(geometry=target.buffer(dist), crs=CRS)
    j = gpd.sjoin(points[["geometry"]], buf, predicate="within")
    return j.groupby("index_right").size().reindex(target.index).fillna(0).astype(int).rename(name)


def main() -> None:
    log("load OSM bike graph")
    G = ox.load_graphml(INTERIM / "osm_bike.graphml")
    Gu = ox.convert.to_undirected(G)
    nodes, edges = ox.convert.graph_to_gdfs(Gu)
    nodes, edges = nodes.to_crs(CRS), edges.to_crs(CRS)
    edges = edges.reset_index()
    edges.insert(0, "edge_id", np.arange(len(edges)))
    nodes = nodes.reset_index().rename(columns={"osmid": "node_id"})
    log(f"   {len(edges):,} segments, {len(nodes):,} nodes")

    e = gpd.GeoDataFrame({
        "edge_id": edges.edge_id, "u": edges.u, "v": edges.v, "key": edges["key"],
        "name": edges.get("name").map(first).astype(str).replace("nan", None),
        "highway": edges.highway.map(first).astype(str),
        "lanes": to_num(edges.get("lanes", pd.Series(index=edges.index))),
        "maxspeed_mph": to_num(edges.get("maxspeed", pd.Series(index=edges.index))),
        "oneway": edges.get("oneway").map(first).astype(str),
        "length_ft": edges.geometry.length,
    }, geometry=edges.geometry, crs=CRS)
    e["arterial"] = e.highway.isin(["primary", "primary_link", "secondary", "secondary_link",
                                    "trunk", "trunk_link"]).astype(int)
    e["fac_osm"] = osm_facility(edges)
    # Streets and trails where police-reported crashes are located; alleys, sidewalks,
    # parking aisles and footpaths stay in the graph for routing but are not crash locations.
    e["street"] = (~e.highway.isin(NON_STREET) | (e.fac_osm == "off_street")).astype(int)

    log("match City bike-route snapshots")
    routes = gpd.read_file(BASE, layer="bike_routes_history")
    e = e.join(match_bike_routes(e, routes))
    e["fac_current"] = best_facility(e.fac_2023plus, e.fac_osm)

    log("match IDOT AADT")
    e = e.join(match_aadt(e, gpd.read_file(BASE, layer="aadt")))
    log(f"   AADT on {e.aadt.notna().mean():.0%} of segments ({e.loc[e.arterial == 1, 'aadt'].notna().mean():.0%} of arterials)")

    log("transit and POI context")
    stops = gpd.read_file(BASE, layer="transit_stops")
    e = e.join(count_within(e, stops[stops["mode"] == "bus"], TRANSIT_BUFFER_FT, "bus_stops_250ft"))
    e = e.join(count_within(e, stops[stops["mode"] == "rail"], TRANSIT_BUFFER_FT * 4, "rail_stops_1000ft"))
    e = e.join(count_within(e, gpd.read_file(BASE, layer="osm_pois"), POI_BUFFER_FT, "pois_500ft"))
    loop = gpd.GeoSeries([Point(LOOP_CENTER)], crs=CRS_WGS84).to_crs(CRS).iloc[0]
    e["dist_loop_ft"] = e.geometry.interpolate(0.5, normalized=True).distance(loop)

    log("intersection attributes")
    st = e[(e.street == 1) & (e.u != e.v)]
    street_legs = pd.concat([st.u, st.v]).value_counts()
    n = gpd.GeoDataFrame({"node_id": nodes.node_id,
                          "legs": nodes.node_id.map(street_legs).fillna(0).astype(int),
                          "legs_all": nodes.street_count.astype(int)},
                         geometry=nodes.geometry, crs=CRS)
    n["is_junction"] = (n.legs >= 3).astype(int)  # street junctions only (alley mouths excluded)
    sig = gpd.read_file(BASE, layer="osm_signals")
    for tag, col in (("traffic_signals", "signal"), ("stop", "stop_sign"), ("crossing", "marked_crossing")):
        n[col] = (count_within(n, sig[sig.highway == tag], 100, col) > 0).astype(int)
    # Max facility class and max AADT on the legs of each node
    legs = pd.concat([e.loc[e.street == 1, ["u", "fac_current", "aadt", "arterial"]].rename(columns={"u": "node_id"}),
                      e.loc[e.street == 1, ["v", "fac_current", "aadt", "arterial"]].rename(columns={"v": "node_id"})])
    legs["fac_rank"] = legs.fac_current.map(FACILITY_RANK)
    agg = legs.groupby("node_id").agg(max_fac_rank=("fac_rank", "max"), max_aadt=("aadt", "max"),
                                      arterial_legs=("arterial", "sum"))
    n = n.merge(agg, on="node_id", how="left")
    n["dist_loop_ft"] = n.geometry.distance(loop)

    if OUT.exists():
        OUT.unlink()
    e.to_file(OUT, layer="edges", driver="GPKG")
    n.to_file(OUT, layer="nodes", driver="GPKG")
    log(f"saved network: {len(e):,} edges ({e.street.sum():,} street/trail, "
        f"{e.loc[e.street == 1, 'length_ft'].sum() / 5280:,.0f} mi), {len(n):,} nodes "
        f"({n.is_junction.sum():,} street junctions, {n.loc[n.is_junction == 1, 'signal'].sum():,} signalised)\n"
        f"facility miles (current):\n{e.groupby('fac_current').length_ft.sum().div(5280).round(1).to_string()}")


if __name__ == "__main__":
    main()
